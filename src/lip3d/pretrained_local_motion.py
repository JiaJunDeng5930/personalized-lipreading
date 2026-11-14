"""Personal IPA learning with published TFHP geometry and local motion features.

The framewise representation and the 0.64-second motion representation are
separate comparisons. Neither uses the released speech-unit or audio heads.
"""
from pathlib import Path
import time

import numpy as np
import torch

from .common import read_jsonl, save_json, sha256, write_jsonl
from .data import load_motion
from .flame_geometry import flame_vertices
from .mandarin import symbols, text_tokens
from .mesh_speech import frame_mesh_encoder, mesh_network
from .personal_sequence import predict_motion


def prepare_encoder(checkpoint, mouth_selection, output):
    state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)['state_dict']
    prefix = 'input_encoder.mlp.model.'
    encoder = frame_mesh_encoder()
    encoder.load_state_dict({key.removeprefix(prefix): value for key, value in state.items()
                             if key.startswith(prefix)})
    mouth = torch.tensor([int(x) for x in Path(mouth_selection).read_text().split()])
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=encoder.state_dict(), mouth=mouth,
                    source_checkpoint_sha256=sha256(checkpoint),
                    mouth_selection_sha256=sha256(mouth_selection)), destination)
    return dict(parameters=sum(x.numel() for x in encoder.parameters()),
                mouth_vertices=len(mouth), feature_dimension=512)


def prepare_window_encoder(checkpoint, thunder_source, output):
    state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)['state_dict']
    prefix = 'sequence_encoder.encoder.'
    encoder = mesh_network(thunder_source)['encoder']
    encoder.load_state_dict({key.removeprefix(prefix): value for key, value in state.items()
                             if key.startswith(prefix)})
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=encoder.state_dict(), source_checkpoint_sha256=sha256(checkpoint)), destination)
    return dict(parameters=sum(x.numel() for x in encoder.parameters()),
                window_seconds=.64, central_frames=8, feature_dimension=512)


class FrameMeshFeatures:
    def __init__(self, encoder, geometry):
        state = torch.load(encoder, map_location='cpu', weights_only=True)
        self.encoder = frame_mesh_encoder().eval().requires_grad_(False)
        self.encoder.load_state_dict(state['model'])
        self.mouth = state['mouth']
        self.geometry = torch.load(geometry, map_location='cpu', weights_only=True)

    @torch.no_grad()
    def __call__(self, raw):
        # FLAME creates all surface vertices before selecting the mouth. Fixed
        # batches bound that temporary allocation independently of clip length.
        values = []
        for batch in torch.as_tensor(raw).split(64):
            mouth = flame_vertices(batch, self.geometry)[:, self.mouth].flatten(1)
            values.append(self.encoder(mouth))
        return torch.cat(values).numpy()


class AffineMeshFeatures:
    """Source-fitted approximation of the 512 framewise geometry features."""
    def __init__(self, mapping):
        state = torch.load(mapping, map_location='cpu', weights_only=True)
        self.mean, self.scale = state['mean'], state['scale']
        self.weights = state['weights']

    @torch.no_grad()
    def __call__(self, raw):
        x = (torch.as_tensor(raw)-self.mean)/self.scale
        design = torch.cat((torch.ones(len(x), 1, dtype=x.dtype), x), dim=1)
        return (design @ self.weights).numpy()


class WindowMeshFeatures:
    def __init__(self, frame_encoder, window_encoder, geometry, thunder_source):
        self.frames = FrameMeshFeatures(frame_encoder, geometry)
        self.encoder = mesh_network(thunder_source)['encoder'].eval().requires_grad_(False)
        state = torch.load(window_encoder, map_location='cpu', weights_only=True)
        self.encoder.load_state_dict(state['model'])

    @torch.no_grad()
    def __call__(self, raw):
        frames = torch.from_numpy(self.frames(raw))
        indices = torch.arange(0, len(frames), 8)[:, None] + torch.arange(-4, 12)[None]
        # KNOWN LIMITATION: motion outside the recording is unobserved. Hold
        # the first/last measured pose for that part of a boundary window.
        windows = frames[indices.clamp(0, len(frames)-1)].repeat_interleave(2, dim=1)
        result = []
        for batch in windows.split(16):
            valid = torch.ones(len(batch), 1, batch.shape[1], dtype=torch.bool)
            hidden, _ = self.encoder.forward_after_frontend(batch, valid)
            # The upstream encoder runs at 50 Hz. Average its two latent
            # positions for each actually observed 25 Hz frame, keeping only
            # the central eight frames of each independent 16-frame window.
            result.append(hidden[:, 8:24].reshape(len(batch), 8, 2, 512).mean(2))
        return torch.cat(result).reshape(-1, 512)[:len(raw)].numpy()


def extract(manifest, encoder, geometry, output):
    return extract_features(manifest, FrameMeshFeatures(encoder, geometry), output,
        dict(representation='tfhp_frame', encoder_sha256=sha256(encoder),
             geometry_sha256=sha256(geometry)))


def extract_affine(manifest, mapping, output):
    return extract_features(manifest, AffineMeshFeatures(mapping), output,
        dict(representation='tfhp_frame_affine', mapping_sha256=sha256(mapping)))


def extract_windows(manifest, frame_encoder, window_encoder, geometry, thunder_source, output):
    return extract_features(manifest,
        WindowMeshFeatures(frame_encoder, window_encoder, geometry, thunder_source), output,
        dict(representation='tfhp_window_16', window_seconds=.64, central_frames=8,
             frame_encoder_sha256=sha256(frame_encoder),
             window_encoder_sha256=sha256(window_encoder), geometry_sha256=sha256(geometry)))


def extract_features(manifest, network, output, descriptor):
    started = time.perf_counter()
    out = Path(output)
    (out / 'features').mkdir(parents=True, exist_ok=True)
    rows, frames = [], 0
    for row in read_jsonl(manifest):
        raw, timestamps = load_motion(row['features'])
        encoded = network(raw)
        destination = out / 'features' / (row['id'] + '.npz')
        # Keeping the original coordinates permits an exactly unchanged
        # initializer while the added representation acquires useful weights.
        np.savez_compressed(destination, motion=np.concatenate((raw, encoded), axis=1),
                            timestamps=timestamps)
        rows.append(dict(row, local_features=str(destination.resolve())))
        frames += len(raw)
        if len(rows) % 50 == 0:
            print(f'extracted {len(rows)} recordings in {time.perf_counter()-started:.1f}s', flush=True)
    write_jsonl(out / 'manifest.jsonl', rows)
    report = dict(recordings=len(rows), frames=frames, feature_dimension=565,
                  seconds=time.perf_counter()-started, **descriptor)
    save_json(out / 'extraction.json', report)
    return report


def load_features(path):
    with np.load(path, allow_pickle=False) as data:
        return data['motion'], data['timestamps']


def prepare(manifest, output):
    alphabet = symbols('ipa')
    lookup = {phone: i for i, phone in enumerate(alphabet)}
    items = []
    for row in read_jsonl(manifest):
        raw, _ = load_features(row['local_features'])
        items.append(dict(id=row['id'], speaker=row['speaker'], raw=torch.from_numpy(raw),
                          target=torch.tensor([lookup[p] for p in text_tokens(row['text'], 'ipa')]),
                          seconds=float(row['duration_seconds'])))
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(items=items, symbols=alphabet), destination)
    return dict(recordings=len(items), speakers=len({x['speaker'] for x in items}),
                reading_seconds=sum(x['seconds']+1. for x in items))


def extend(checkpoint, output):
    initial = torch.load(checkpoint, map_location='cpu', weights_only=True)
    weights = initial['model']['project.0.weight']
    dimension = weights.shape[1] // 2
    new_dimension = dimension + 512
    expanded = weights.new_zeros(weights.shape[0], new_dimension * 2)
    # Static coordinates and their differences occupy separate blocks. Inserting
    # new static columns must also move the existing difference columns.
    expanded[:, :dimension] = weights[:, :dimension]
    expanded[:, new_dimension:new_dimension+dimension] = weights[:, dimension:]
    initial['model']['project.0.weight'] = expanded
    initial['config'] = dict(initial['config'], input_dim=new_dimension * 2)
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=initial['model'], config=initial['config'],
                    initialize_sha256=sha256(checkpoint)), destination)
    return dict(original_coordinates=dimension, added_features=512)


def predict(manifest, checkpoint, output):
    observations = ((row['id'], *load_features(row['local_features']))
                    for row in read_jsonl(manifest))
    return predict_motion(observations, checkpoint, output)
