"""Autoregressive IPA syllable logits from video and a syllable prefix."""

import math
from collections.abc import Mapping
from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn import functional as F


AttentionCache = tuple[Tensor, Tensor]
DecoderCache = tuple[AttentionCache, ...]


class PreparedVideo(NamedTuple):
    key_values: tuple[AttentionCache, ...]
    visible: Tensor


class VisualDecoderLayers:
    """Transformer layers shared by fixed and video-conditioned IPA embeddings."""

    def __init__(self, parameters: Mapping[str, Tensor], width: int, heads: int):
        if width < 1 or heads < 1 or width % heads:
            raise ValueError("Decoder width must be positive and divisible by its heads")
        self._parameters = parameters
        self.width = width
        layers = sorted({int(key.split(".", 2)[1]) for key in parameters if key.startswith("decoders.")})
        if not layers or layers != list(range(len(layers))):
            raise ValueError("Decoder layers must form a nonempty sequence starting at zero")
        self._layers = tuple(f"decoders.{layer}" for layer in layers)
        self.heads = heads
        self.head_width = self.width // heads

    def positioned(self, values: Tensor, start: int) -> Tensor:
        positions = torch.arange(start, start + values.shape[1], device=values.device, dtype=torch.float32)
        channels = torch.arange(0, self.width, 2, device=values.device, dtype=torch.float32)
        angles = positions[:, None] * torch.exp(channels * -(math.log(10000.0) / self.width))
        positions = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)[:, :self.width]
        return values * math.sqrt(self.width) + positions.to(values.dtype)

    def _linear(self, values: Tensor, prefix: str) -> Tensor:
        weights = self._parameters
        result = F.linear(values, weights[f"{prefix}.weight"], weights[f"{prefix}.bias"])
        down = weights.get(f"{prefix}.down.weight")
        up = weights.get(f"{prefix}.up.weight")
        if down is not None or up is not None:
            if down is None or up is None:
                raise ValueError(f"Incomplete low-rank weights for {prefix}")
            result = result + F.linear(F.linear(values, down), up)
        return result

    def _norm(self, values: Tensor, prefix: str) -> Tensor:
        return F.layer_norm(
            values, (self.width,), self._parameters[f"{prefix}.weight"],
            self._parameters[f"{prefix}.bias"], eps=1e-12,
        )

    def _project(self, values: Tensor, prefix: str) -> Tensor:
        return self._linear(values, prefix).unflatten(-1, (self.heads, self.head_width)).transpose(1, 2)

    def _project_key_values(self, values: Tensor, prefix: str) -> AttentionCache:
        return self._project(values, f"{prefix}.linear_k"), self._project(values, f"{prefix}.linear_v")

    def _attend(
        self, values: Tensor, key_values: AttentionCache, prefix: str, allowed: Tensor | None,
    ) -> Tensor:
        query = self._project(values, f"{prefix}.linear_q")
        key, value = key_values
        scores = (query @ key.transpose(-1, -2)) / math.sqrt(self.head_width)
        if allowed is None:
            weights = scores.softmax(dim=-1)
        else:
            scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
            weights = scores.softmax(dim=-1).masked_fill(~allowed, 0.0)
        context = (weights @ value).transpose(1, 2).flatten(-2)
        return self._linear(context, f"{prefix}.linear_out")

    def _layer(
        self, values: Tensor, prefix: str, source: AttentionCache, visible: Tensor,
        allowed: Tensor | None, previous: AttentionCache | None = None,
    ) -> tuple[Tensor, AttentionCache]:
        self_attention = f"{prefix}.self_attn"
        normalized = self._norm(values, f"{prefix}.norm1")
        key, value = self._project_key_values(normalized, self_attention)
        if previous is not None:
            previous_key, previous_value = previous
            key = torch.cat((previous_key, key), dim=2)
            value = torch.cat((previous_value, value), dim=2)
        history = (key, value)
        values = values + self._attend(normalized, history, self_attention, allowed)
        normalized = self._norm(values, f"{prefix}.norm2")
        values = values + self._attend(normalized, source, f"{prefix}.src_attn", visible)
        normalized = self._norm(values, f"{prefix}.norm3")
        hidden = self._linear(normalized, f"{prefix}.feed_forward.w_1").relu()
        return values + self._linear(hidden, f"{prefix}.feed_forward.w_2"), history

    def _prepare_video(self, visual: Tensor, visible: Tensor) -> PreparedVideo:
        visual = visual.masked_fill(~visible[..., None], 0.0)
        key_values = tuple(self._project_key_values(visual, f"{prefix}.src_attn") for prefix in self._layers)
        return PreparedVideo(key_values, visible[:, None, None, :])

    def prepare_video(self, visual: Tensor, visible: Tensor) -> PreparedVideo:
        """Project one video's frame features once for all decoding branches."""
        return self._prepare_video(visual.unsqueeze(0), visible.unsqueeze(0))

    def step_embedding(
        self, embedding: Tensor, position: int, video: PreparedVideo, cache: DecoderCache | None = None,
    ) -> tuple[Tensor, DecoderCache]:
        if cache is None:
            if position != 0:
                raise ValueError("The first decoder step must be at position zero")
        elif len(cache) != len(self._layers) or cache[0][0].shape[2] != position:
            raise ValueError("The decoder position must follow the cached token prefix")
        values = self.positioned(embedding[:, None], position)
        updated = []
        for layer, (prefix, source) in enumerate(zip(self._layers, video.key_values, strict=True)):
            previous = None if cache is None else cache[layer]
            values, history = self._layer(values, prefix, source, video.visible, None, previous)
            updated.append(history)
        return values[:, 0, :], tuple(updated)

    @staticmethod
    def select_cache(cache: DecoderCache, parents: Tensor) -> DecoderCache:
        """Select and duplicate prefix caches for the next set of branches."""
        return tuple((key.index_select(0, parents), value.index_select(0, parents)) for key, value in cache)


class IPASyllableDecoder(VisualDecoderLayers):
    """Run the pre-normalized syllable decoder with checkpoint tensors.

    The supplied tensors are used directly so gradients reach their owner.
    Input token IDs index the embedding, whose final row is BOS. The output
    has one raw logit per syllable group. A checkpoint may provide multiple
    output components for the same syllable.
    """

    def __init__(self, parameters: Mapping[str, Tensor], heads: int = 12):
        components, width = parameters["output_layer.weight"].shape
        super().__init__(parameters, width, heads)
        entries, embedding_width = parameters["embed.0.weight"].shape
        self.groups = entries - 1
        if self.groups < 1:
            raise ValueError("The decoder needs groups and a positive width divisible by its heads")
        if embedding_width != self.width:
            raise ValueError("The decoder embedding and readout must have the same width")
        self._component_groups = parameters.get("output_layer.component_groups")
        if self._component_groups is None:
            if components != self.groups:
                raise ValueError("The decoder embedding must contain one final BOS row")
        else:
            groups = self._component_groups
            if (groups.shape != (components,) or groups.dtype != torch.long
                    or groups.device != parameters["output_layer.weight"].device
                    or components < self.groups or (groups < 0).any() or (groups >= self.groups).any()
                    or (torch.bincount(groups, minlength=self.groups) == 0).any()):
                raise ValueError("Output components must cover each IPA syllable")

    def _embed(self, tokens: Tensor, start: int) -> Tensor:
        return self.positioned(F.embedding(tokens, self._parameters["embed.0.weight"]), start)

    def _readout(self, values: Tensor) -> Tensor:
        logits = self._linear(self._norm(values, "after_norm"), "output_layer")
        if self._component_groups is None:
            return logits
        groups = self._component_groups.expand_as(logits)
        shape = (*logits.shape[:-1], self.groups)
        maximum = logits.new_full(shape, -torch.inf)
        maximum.scatter_reduce_(-1, groups, logits.detach(), "amax")
        relative_mass = (logits - maximum.gather(-1, groups)).exp()
        total_mass = logits.new_zeros(shape).scatter_add_(-1, groups, relative_mass)
        return maximum + total_mass.log()

    def forward(
        self, tokens: Tensor, visual: Tensor, visible: Tensor, token_valid: Tensor | None = None,
    ) -> Tensor:
        """Score batched prefixes using causal token attention and visible video frames.

        ``token_valid`` marks tokens available to attention. Logits at invalid
        token positions can be discarded by the caller.
        """
        return self.forward_prepared(tokens, self._prepare_video(visual, visible), token_valid)

    def forward_prepared(
        self, tokens: Tensor, video: PreparedVideo, token_valid: Tensor | None = None,
    ) -> Tensor:
        """Score prefixes while reusing the projected video for every input in the batch."""
        length = tokens.shape[1]
        allowed = torch.ones((length, length), dtype=torch.bool, device=tokens.device).tril()
        if token_valid is not None:
            allowed = allowed & token_valid[:, None, None, :]
            tokens = tokens.masked_fill(~token_valid, self.groups)
        values = self._embed(tokens, 0)
        for prefix, source in zip(self._layers, video.key_values, strict=True):
            values, _ = self._layer(values, prefix, source, video.visible, allowed)
        return self._readout(values)

    def step(
        self, tokens: Tensor, position: int, video: PreparedVideo, cache: DecoderCache | None = None,
    ) -> tuple[Tensor, DecoderCache]:
        """Score the latest token per branch, starting with BOS at position zero."""
        embeddings = F.embedding(tokens, self._parameters["embed.0.weight"])
        values, updated = self.step_embedding(embeddings, position, video, cache)
        return self._readout(values), updated
