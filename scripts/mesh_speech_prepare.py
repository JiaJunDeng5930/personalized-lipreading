"""Convert the published TFHP-MouthToSpeech assets to tensor-only inference files."""
from __future__ import annotations

import argparse
import inspect
from pathlib import Path
import pickle
import subprocess

import numpy as np
import torch

from lip3d.common import save_json, sha256
from lip3d.mesh_speech import THUNDER_COMMIT, mesh_network


PUBLISHED_INPUT_SHA256 = {
    'checkpoint': '704bead81bc7116840310b2ec639834e925954a27d7dfaad57153547a6eb612c',
    'flame_model': 'efcd14cc4a69f3a3d9af8ded80146b5b6b50df3bd74cf69108213b144eba725b',
    'mouth_selection': 'd5003220398cfc3108ce426c73baea9a123ac600b6c6a1cd2657f711da63bc0d',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--thunder-source', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--flame-model', required=True)
    parser.add_argument('--mouth-selection', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    actual = {name: sha256(getattr(args, name)) for name in PUBLISHED_INPUT_SHA256}
    # DEFENSE: FLAME is an executable legacy pickle, and other speech releases use different training people.
    if actual != PUBLISHED_INPUT_SHA256:
        raise ValueError('Preparation requires the exact published TFHP checkpoint and FLAME files')
    source_commit = subprocess.check_output(
        ['git', '-C', args.thunder_source, 'rev-parse', 'HEAD'], text=True).strip()
    # DEFENSE: arbitrary upstream revisions can change the released encoder's numerical behavior.
    if source_commit != THUNDER_COMMIT:
        raise ValueError(f'Expected THUNDER revision {THUNDER_COMMIT}')
    # The released FLAME pickle requires Chumpy 0.70's old Python/NumPy names.
    # This conversion runs separately; inference only loads ordinary tensors.
    inspect.getargspec = inspect.getfullargspec
    for name, value in [('bool', bool), ('int', int), ('float', float), ('complex', complex),
                        ('object', object), ('str', str), ('unicode', str)]:
        # DEFENSE: NumPy 2 restores np.bool as np.bool_; overwriting it breaks SciPy's loader.
        if name not in np.__dict__:
            setattr(np, name, value)
    with Path(args.flame_model).open('rb') as stream:
        raw = pickle.load(stream, encoding='latin1')

    def tensor(value):
        if hasattr(value, 'toarray'):
            value = value.toarray()
        return torch.as_tensor(np.asarray(value), dtype=torch.float32)

    geometry = {key: tensor(raw[key]) for key in
                ['v_template', 'shapedirs', 'posedirs', 'J_regressor', 'weights']}
    geometry['posedirs'] = geometry['posedirs'].reshape(-1, geometry['posedirs'].shape[-1]).T.contiguous()
    geometry['parents'] = torch.tensor(raw['kintree_table'][0].astype(np.int64))
    geometry['parents'][0] = -1
    geometry['mouth'] = torch.tensor([int(value) for value in Path(args.mouth_selection).read_text().split()])
    torch.save(geometry, output / 'flame_geometry.pt')
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)['state_dict']
    network = mesh_network(args.thunder_source)
    prefixes = dict(mlp='input_encoder.mlp.model.', encoder='sequence_encoder.encoder.',
                    unit='prediction_heads.unit_classifier.proj_out.')
    for name, prefix in prefixes.items():
        network[name].load_state_dict({key.removeprefix(prefix): value for key, value in state.items()
                                      if key.startswith(prefix)}, strict=True)
    torch.save({'model': network.state_dict()}, output / 'mesh_backbone.pt')
    save_json(output / 'preparation.json', dict(
        source_repository='https://github.com/radekd91/thunder', source_commit=source_commit,
        source_checkpoint_sha256=actual['checkpoint'], flame_model_sha256=actual['flame_model'],
        mouth_selection_sha256=actual['mouth_selection'],
        backbone_sha256=sha256(output / 'mesh_backbone.pt'), geometry_sha256=sha256(output / 'flame_geometry.pt'),
        parameters=sum(parameter.numel() for parameter in network.parameters()),
    ))


if __name__ == '__main__':
    main()
