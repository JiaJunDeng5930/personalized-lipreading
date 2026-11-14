import numpy as np
import torch
from .data import load_motion, features, resample_frames
from .ctc import greedy, log_softmax, posterior_payload
from .model import MotionCTC, ModelConfig


def read_posteriors(archive):
    """Read a single or equally mixed CTC sequence distribution."""
    if 'mixture_weights' in archive:
        weights = archive['mixture_weights']
        # DEFENSE: imported weighted mixtures cannot be scored by the equal-mixture contract.
        if not len(weights) or not np.allclose(weights, 1 / len(weights)):
            raise ValueError('Expected equal CTC mixture weights')
        return tuple(archive[f'log_probs_{i}'].astype(np.float64) for i in range(len(weights)))
    return archive['log_probs'].astype(np.float64)

class MotionRecognizer:

    def __init__(self, checkpoint, device='cpu'):
        self.state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        # DEFENSE: public checkpoints must identify the architecture before loading their tensors.
        if self.state.get('schema') != 'lip3d.motion-ctc.v1':
            raise ValueError('Unknown checkpoint schema')
        self.device = device
        self.symbols = self.state['symbols']
        self.model = MotionCTC(ModelConfig(**self.state['config'])).to(device).eval()
        self.model.load_state_dict(self.state['model'], strict=True)
        self.stats = {k: v.numpy() if isinstance(v, torch.Tensor) else v for k, v in self.state['stats'].items()}
        # The supplied v0.2 checkpoint was trained on native 25 Hz GRID videos.
        self.frame_rate = self.state.get('frame_rate', 25.0)

    @torch.inference_mode()
    def logits(self, path):
        raw, _ = load_motion(path, self.frame_rate, self.state.get('expression_checkpoint_sha256'))
        return self._motion_logits(raw)

    @torch.inference_mode()
    def _motion_logits(self, raw):
        x = features(raw, self.stats, self.state['with_deltas'])
        return self.model(torch.from_numpy(x).unsqueeze(0).to(self.device), torch.tensor([len(x)], device=self.device))[0].float().cpu().numpy()

    def predict(self, path, sample_id, temperature=1.0, beam=64, top_n=16, speed_ensemble=False):
        raw, _ = load_motion(path, self.frame_rate, self.state.get('expression_checkpoint_sha256'))
        scales = (1.0, 0.9, 1.1) if speed_ensemble else (1.0,)
        logits = [self._motion_logits(resample_frames(raw, round(len(raw) / speed))) for speed in scales]
        probabilities = tuple(log_softmax(view, temperature) for view in logits)
        sequence_model = probabilities if speed_ensemble else probabilities[0]
        payload = posterior_payload(sequence_model, self.symbols, sample_id, beam, top_n, temperature)
        if speed_ensemble:
            payload['speed_scales'] = list(scales)
            payload['mixture_weights'] = [1 / len(scales)] * len(scales)
            arrays = dict(speed_scales=np.asarray(scales), mixture_weights=np.asarray(payload['mixture_weights']))
            for i, (values, lp) in enumerate(zip(logits, probabilities)):
                arrays[f'logits_{i}'] = values
                arrays[f'log_probs_{i}'] = lp.astype(np.float32)
            phones = payload['candidates'][0]['phones']
        else:
            arrays = dict(logits=logits[0], log_probs=probabilities[0].astype(np.float32))
            phones = [self.symbols[t] for t in greedy(probabilities[0])]
        arrays['symbols'] = np.asarray(self.symbols)
        return payload, arrays, sequence_model, phones
