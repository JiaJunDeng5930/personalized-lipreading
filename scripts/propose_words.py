"""Add phonetic word proposals using a declared vocabulary, without reading references."""
import argparse
import shutil
from pathlib import Path

import numpy as np

from lip3d.common import read_jsonl, save_json, sha256, write_jsonl
from lip3d.lexicon import WordDecoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--posterior-dir', required=True)
    parser.add_argument('--lexicon', required=True, help='One allowed word per line; never build this from held-out transcripts')
    parser.add_argument('--output', required=True)
    parser.add_argument('--beam', type=int, default=256)
    parser.add_argument('--top-n', type=int, default=8)
    parser.add_argument('--word-score', type=float, default=-1.0)
    args = parser.parse_args()
    source, output = Path(args.posterior_dir), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    payloads = read_jsonl(source / 'blind_payloads.jsonl')
    decoder = None
    for payload in payloads:
        name = payload['id'] + '.npz'
        with np.load(source / name, allow_pickle=False) as posterior:
            # DEFENSE: the lexicon decoder accepts one frame clock, whereas speed ensembles export several.
            if 'speed_scales' in posterior:
                raise ValueError('Lexicon word proposals require single-speed posteriors; use the exported mixture phoneme candidates directly')
            if decoder is None:
                decoder = WordDecoder(args.lexicon, posterior['symbols'].tolist(), payload['pronunciation_profile'], args.beam, args.word_score)
            payload['phonetic_word_candidates'] = decoder.decode(posterior['log_probs'], args.top_n)
        payload['word_candidate_semantics'] = 'Vocabulary-constrained CTC beam scores including a word insertion penalty; not probabilities'
        save_json(output / (payload['id'] + '.json'), payload)
        if source.resolve() != output.resolve():
            shutil.copyfile(source / name, output / name)
    write_jsonl(output / 'blind_payloads.jsonl', payloads)
    if source.resolve() != output.resolve():
        for name in ['private_id_map.json', 'predictions.jsonl', 'run.json']:
            shutil.copyfile(source / name, output / name)
    save_json(output / 'lexicon_run.json', dict(
        lexicon_sha256=sha256(args.lexicon), beam=args.beam, top_n=args.top_n,
        word_score=args.word_score, samples=len(payloads),
    ))


if __name__ == '__main__':
    main()
