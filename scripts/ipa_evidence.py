"""Export the complete IPA CTC distribution for an ordinary language decoder."""
import argparse
import json

from lip3d.ipa_evidence import export_evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    export = commands.add_parser('export')
    export.add_argument('--posterior', required=True)
    export.add_argument('--id', required=True, dest='sample_id')
    export.add_argument('--output', required=True)
    arguments = vars(parser.parse_args())
    arguments.pop('command')
    print(json.dumps(export_evidence(**arguments), ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
