"""Import the CNVSRC visual encoder and project its Mandarin readouts onto IPA."""
from __future__ import annotations

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from .common import sha256
from .ipa_component_workflow import SCHEMA as COMPONENT_SCHEMA
from .ipa_syllable_search import SyllableInventory
from .visual_ctc_workflow import _load, _save


SCHEMA = 'lip3d.cnvsrc-ipa.v1'


class PackedWeights:
    """Read one group of float or row-quantized arrays at a time."""

    def __init__(self, archive):
        self.archive = archive
        self.keys = set(archive.files)

    def take(self, prefix):
        values = {}
        for name in sorted(self.keys):
            if not name.startswith(prefix) or name.endswith('.scale'):
                continue
            array = self.archive[name]
            if name + '.scale' in self.keys:
                scale = self.archive[name + '.scale']
                array = array.astype(np.float32) * scale.reshape((-1,) + (1,) * (array.ndim - 1))
            values[name[len(prefix):]] = array
        return values


def _quantized(name, tensor):
    data = tensor.detach().cpu().numpy()
    if data.ndim < 2 or data.size <= 4096 or data.dtype.kind != 'f':
        yield name, data
        return
    rows = data.reshape(data.shape[0], -1)
    scale = np.maximum(np.max(np.abs(rows), axis=1) / 127., np.finfo(np.float32).tiny)
    packed = np.empty(rows.shape, dtype=np.int8)
    for offset in range(0, len(rows), 128):
        part = slice(offset, offset + 128)
        packed[part] = np.rint(rows[part] / scale[part, None]).clip(-127, 127)
    yield name, packed.reshape(data.shape)
    yield name + '.scale', scale


def _forward_names(name):
    return name.startswith(('encoder.', 'decoder.decoders.', 'decoder.embed.0.', 'decoder.after_norm.',
                            'decoder.output_layer.', 'ctc.ctc_lo.'))


def _forward_weights(path):
    if Path(path).suffix == '.npz':
        with np.load(path, allow_pickle=False) as archive:
            for key in archive.files:
                if _forward_names(key):
                    yield key, archive[key]
        return
    loaded = _load(path)
    for key, tensor in loaded.get('state_dict', loaded).items():
        name = key.removeprefix('model.')
        if _forward_names(name):
            yield from _quantized(name, tensor)


def _pack_forward(weights, target):
    def write(file):
        with ZipFile(file, 'w', allowZip64=True) as archive:
            for name, array in _forward_weights(weights):
                with archive.open(name + '.npy', 'w', force_zip64=True) as member:
                    np.lib.format.write_array(member, np.ascontiguousarray(array), allow_pickle=False)
    _save(target, write)


def _readout(packed, tokens, inventory):
    from .mandarin import pronunciation
    from .phone_units import syllable_phones

    decoder = {key: torch.from_numpy(value) for key, value in packed.take('decoder.').items()}
    ctc = {key: torch.from_numpy(value) for key, value in packed.take('ctc.ctc_lo.').items()}
    pieces = ['<blank>', *(line.split()[0] for line in Path(tokens).read_text().splitlines()), '<eos>']
    embeddings = decoder.pop('embed.0.weight')
    if len(pieces) != len(embeddings) or len(set(pieces)) != len(pieces):
        raise ValueError('The CNVSRC vocabulary and visual checkpoint disagree')
    ids, groups, glyphs = [], [], {}
    for index, piece in enumerate(pieces):
        if len(piece) != 1 or not '\u4e00' <= piece <= '\u9fff':
            continue
        try:
            group = inventory.ids[syllable_phones(pronunciation(piece)[0]['pinyin'])]
        except (ValueError, KeyError):
            continue
        glyphs[piece] = len(ids)
        ids.append(index)
        groups.append(group)
    if not ids:
        raise ValueError('The CNVSRC vocabulary contains no matching Mandarin IPA')
    missing = sorted(set(range(len(inventory.groups))) - set(groups))
    selected = torch.tensor(ids)

    def projection(value, *, bias=False):
        extension = value.new_full((len(missing), *value.shape[1:]), -22. if bias else 0.)
        return torch.cat((value[selected], extension))

    parameters = {k: v for k, v in decoder.items() if k.startswith(('decoders.', 'after_norm.'))}
    parameters['component_embedding'] = projection(embeddings)
    parameters['initial_embedding'] = embeddings[[-1]]
    for suffix in ('weight', 'bias'):
        for name, original, special in (('output_layer', decoder['output_layer.' + suffix], [-1, 0]),
                                        ('frame_layer', ctc[suffix], [0, -1])):
            parameters[f'{name}.{suffix}'] = torch.cat((projection(original, bias=suffix == 'bias'), original[special]))
    return dict(parameters=parameters, groups=inventory.groups, groups_for_rows=torch.tensor(groups + missing),
                calibration_glyphs=glyphs)


def import_checkpoint(weights, tokens, inventory, stem, output):
    output = Path(output)
    paths = [output / name for name in ('forward.npz', 'stem.pt', 'readout.pt')]
    inputs = {Path(path).resolve() for path in (weights, tokens, inventory, stem)}
    if inputs.intersection(path.resolve() for path in paths):
        raise ValueError('Use an output directory separate from the input checkpoints')
    original = _load(inventory)
    if original.get('schema') != COMPONENT_SCHEMA:
        raise ValueError('Supply the IPA inventory from a component model')
    syllables = SyllableInventory(original['groups'])
    del original
    _pack_forward(weights, paths[0])
    with np.load(paths[0], allow_pickle=False) as archive:
        packed = PackedWeights(archive)
        frontend = torch.jit.load(str(stem), map_location='cpu').eval()
        appearance = packed.take('encoder.frontend.')
        frontend.load_state_dict({k: torch.from_numpy(appearance[k]).reshape_as(v)
                                  for k, v in frontend.state_dict().items()}, strict=True)
        _save(paths[1], lambda f: torch.jit.save(frontend, f))
        del frontend, appearance
        state = _readout(packed, tokens, syllables)
    state.update(schema=SCHEMA, source=sha256(weights), vocabulary=sha256(tokens),
                 stem=sha256(paths[1]), forward=sha256(paths[0]))
    _save(paths[2], lambda f: torch.save(state, f))
    return dict(readout=str(paths[2].resolve()), stem=str(paths[1].resolve()), syllables=len(syllables.groups),
                components=len(state['groups_for_rows']))
