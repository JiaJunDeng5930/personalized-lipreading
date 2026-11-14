"""Score reference IPA sequences against complete exported CTC evidence."""
import argparse
import json

import torch

from lip3d.ipa_evidence_scoring import score_evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = score_evidence(args.manifest, args.output)
    print(json.dumps({key: value for key, value in report.items() if key != 'records'},
                     ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
