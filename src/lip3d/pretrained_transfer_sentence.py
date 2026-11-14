"""Sentence-level visual speech features from the published Auto-AVSR export."""
from __future__ import annotations

import numpy as np
import torch

from .common import sha256


class SentenceVisualFrontend:
    """Expose the pretrained Conformer representation before its subword CTC head.

    This is a pinned, standard-operator ONNX export, not downloaded Python code.
    Its visual hidden states are teacher targets; they are not 3-D geometry.
    """

    checkpoint_sha256 = 'da02d72ee472eb3d7d50f7dd309bfe81973acb4cac8bb770dd86aa97872f195b'
    hidden_output = '/encoder/after_norm/LayerNormalization_output_0'

    def __init__(self, checkpoint):
        import onnx
        import onnxruntime as ort

        # DEFENSE: the exported node name, width, preprocessing and quantization belong to this exact artifact.
        if sha256(checkpoint) != self.checkpoint_sha256:
            raise ValueError('Expected the pinned Auto-AVSR sentence encoder ONNX export')
        graph = onnx.load(checkpoint)
        graph.graph.output.append(onnx.helper.make_tensor_value_info(
            self.hidden_output, onnx.TensorProto.FLOAT, [1, 'T', 768]))
        options = ort.SessionOptions()
        options.intra_op_num_threads = torch.get_num_threads()
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(graph.SerializeToString(), options,
                                           providers=['CPUExecutionProvider'])

    def __call__(self, patches):
        # DEFENSE: this public export's positional table covers at most 500 input frames.
        if not 1 <= len(patches) <= 500:
            raise ValueError('The sentence teacher accepts 1–500 frames at 25 fps')
        video = (patches.astype(np.float32) / 255 - .421) / .165
        return self.session.run([self.hidden_output], {'video': video[None, None]})[0][0]
