import math
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from lip3d.ipa_syllable_decoder import IPASyllableDecoder


class IPASyllableDecoderTest(unittest.TestCase):
    def setUp(self):
        self.generator = torch.Generator().manual_seed(73)
        self.width = 6
        self.heads = 2
        self.groups = 4
        self.layers = 2
        self.hidden = 11
        self.parameters = {"embed.0.weight": self.random(self.groups + 1, self.width)}

        def linear(prefix, inputs, outputs):
            self.parameters[f"{prefix}.weight"] = self.random(outputs, inputs)
            self.parameters[f"{prefix}.bias"] = self.random(outputs)

        def norm(prefix):
            self.parameters[f"{prefix}.weight"] = self.random(self.width) + 1.0
            self.parameters[f"{prefix}.bias"] = self.random(self.width)

        linear("output_layer", self.width, self.groups)
        norm("after_norm")
        for layer in range(self.layers):
            prefix = f"decoders.{layer}"
            for index in range(1, 4):
                norm(f"{prefix}.norm{index}")
            linear(f"{prefix}.feed_forward.w_1", self.width, self.hidden)
            linear(f"{prefix}.feed_forward.w_2", self.hidden, self.width)
            for attention in ("self_attn", "src_attn"):
                for projection in ("q", "k", "v", "out"):
                    name = f"{prefix}.{attention}.linear_{projection}"
                    linear(name, self.width, self.width)
                    if layer == 0 and projection in ("q", "v"):
                        self.parameters[f"{name}.down.weight"] = self.random(2, self.width)
                        self.parameters[f"{name}.up.weight"] = self.random(self.width, 2)

        self.decoder = IPASyllableDecoder(self.parameters, self.heads)
        self.visual = self.random(5, self.width)
        self.visible = torch.tensor([True, False, True, False, True])
        self.tokens = torch.tensor([[self.groups, 1, 2, 0], [self.groups, 3, 1, 2]])

    def random(self, *shape):
        return 0.3 * torch.randn(*shape, generator=self.generator, dtype=torch.float64)

    def test_matches_pytorch_decoder_with_the_same_checkpoint(self):
        parameters = self.parameters
        length = self.tokens.shape[1]
        positions = torch.tensor([
            [(math.sin if channel % 2 == 0 else math.cos)(
                position / (10000.0 ** (2 * (channel // 2) / self.width))
            ) for channel in range(self.width)]
            for position in range(length)
        ], dtype=torch.float64)
        values = parameters["embed.0.weight"][self.tokens] * math.sqrt(self.width) + positions
        visual = torch.stack((self.visual, self.visual.flip(0)))
        visible = torch.stack((self.visible, self.visible.roll(1)))
        future = torch.ones(length, length, dtype=torch.bool).triu(diagonal=1)

        def projection_weight(prefix):
            weight = parameters[f"{prefix}.weight"]
            if f"{prefix}.down.weight" in parameters:
                return weight + parameters[f"{prefix}.up.weight"] @ parameters[f"{prefix}.down.weight"]
            return weight

        def copy_pair(module, prefix):
            module.weight.copy_(parameters[f"{prefix}.weight"])
            module.bias.copy_(parameters[f"{prefix}.bias"])

        with torch.no_grad():
            for index in range(self.layers):
                prefix = f"decoders.{index}"
                layer = nn.TransformerDecoderLayer(
                    self.width, self.heads, self.hidden, dropout=0.0, layer_norm_eps=1e-12,
                    batch_first=True, norm_first=True, dtype=torch.float64,
                ).eval()
                copy_pair(layer.norm1, f"{prefix}.norm1")
                copy_pair(layer.norm2, f"{prefix}.norm2")
                copy_pair(layer.norm3, f"{prefix}.norm3")
                copy_pair(layer.linear1, f"{prefix}.feed_forward.w_1")
                copy_pair(layer.linear2, f"{prefix}.feed_forward.w_2")
                for attention, name in ((layer.self_attn, "self_attn"), (layer.multihead_attn, "src_attn")):
                    attention_prefix = f"{prefix}.{name}"
                    qkv = [f"{attention_prefix}.linear_{kind}" for kind in ("q", "k", "v")]
                    attention.in_proj_weight.copy_(torch.cat([projection_weight(part) for part in qkv]))
                    attention.in_proj_bias.copy_(torch.cat([parameters[f"{part}.bias"] for part in qkv]))
                    copy_pair(attention.out_proj, f"{attention_prefix}.linear_out")
                values = layer(values, visual, tgt_mask=future, memory_key_padding_mask=~visible)

            expected = F.layer_norm(
                values, (self.width,), parameters["after_norm.weight"], parameters["after_norm.bias"], 1e-12,
            )
            expected = F.linear(expected, parameters["output_layer.weight"], parameters["output_layer.bias"])
            actual = self.decoder.forward(self.tokens, visual, visible)

        torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-6)

    def test_incremental_logits_match_full_prefixes_after_parent_reordering(self):
        video = self.decoder.prepare_video(self.visual, self.visible)
        batch = len(self.tokens)
        expected = self.decoder.forward(
            self.tokens, self.visual.expand(batch, -1, -1), self.visible.expand(batch, -1),
        )
        torch.testing.assert_close(self.decoder.forward_prepared(self.tokens, video), expected)
        cache = None
        for position, tokens in enumerate(self.tokens.T):
            logits, cache = self.decoder.step(tokens, position, video, cache)
            torch.testing.assert_close(logits, expected[:, position])

        parents = torch.tensor([1, 1, 0])
        next_tokens = torch.tensor([2, 3, 1])
        cache = self.decoder.select_cache(cache, parents)
        logits, _ = self.decoder.step(next_tokens, self.tokens.shape[1], video, cache)
        branched = torch.cat((self.tokens[parents], next_tokens[:, None]), dim=1)
        expected = self.decoder.forward(
            branched, self.visual.expand(len(parents), -1, -1), self.visible.expand(len(parents), -1),
        )
        torch.testing.assert_close(logits, expected[:, -1])

    def test_multiple_output_components_sum_by_syllable(self):
        components = torch.tensor([0, 2, 1, 0, 3, 2, 0])
        weights = self.random(len(components), self.width)
        bias = self.random(len(components)) + 1000.0
        parameters = self.parameters | {
            "output_layer.weight": weights,
            "output_layer.bias": bias,
            "output_layer.component_groups": components,
        }
        decoder = IPASyllableDecoder(parameters, self.heads)
        values = self.random(2, 3, self.width).requires_grad_()
        normalized = F.layer_norm(values, (self.width,), parameters["after_norm.weight"],
                                  parameters["after_norm.bias"], eps=1e-12)
        raw = F.linear(normalized, weights, bias)
        expected = torch.stack([raw[..., components == group].logsumexp(-1)
                                for group in range(self.groups)], dim=-1)
        actual = decoder._readout(values)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), values)[0],
                                   torch.autograd.grad(expected.sum(), values)[0])

        video = decoder.prepare_video(self.visual, self.visible)
        batch_logits = decoder.forward_prepared(self.tokens, video)
        cache = None
        for position, tokens in enumerate(self.tokens.T):
            latest, cache = decoder.step(tokens, position, video, cache)
            torch.testing.assert_close(latest, batch_logits[:, position])

        parameters["output_layer.component_groups"] = components.clamp(max=2)
        with self.assertRaisesRegex(ValueError, "cover each IPA syllable"):
            IPASyllableDecoder(parameters, self.heads)

    def test_masked_frames_and_token_padding_cannot_change_valid_logits(self):
        visual = self.visual[None]
        visible = self.visible[None]
        tokens = self.tokens[:1]
        valid = torch.tensor([[True, True, False, True]])
        expected = self.decoder.forward(tokens, visual, visible, valid)

        damaged = visual.masked_fill(~visible[:, :, None], torch.nan)
        padding = tokens.masked_fill(~valid, -1)
        actual = self.decoder.forward(padding, damaged, visible, valid)
        torch.testing.assert_close(actual[valid], expected[valid])

        video = self.decoder.prepare_video(damaged[0], self.visible)
        logits, _ = self.decoder.step(tokens[:, 0], 0, video)
        torch.testing.assert_close(logits, expected[:, 0])

    def test_gradients_reach_supplied_low_rank_tensors_and_visible_frames(self):
        adapters = [tensor for name, tensor in self.parameters.items() if name.endswith(("down.weight", "up.weight"))]
        for tensor in adapters:
            tensor.requires_grad_()
        visual = self.visual.requires_grad_()
        logits = self.decoder.forward(self.tokens[:1], visual[None], self.visible[None])
        logits.square().mean().backward()

        for tensor in adapters:
            self.assertTrue(torch.isfinite(tensor.grad).all())
            self.assertGreater(tensor.grad.norm().item(), 0.0)
        torch.testing.assert_close(visual.grad[~self.visible], torch.zeros_like(visual.grad[~self.visible]))
        self.assertGreater(visual.grad[self.visible].norm().item(), 0.0)
