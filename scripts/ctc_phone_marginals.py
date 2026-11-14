"""Export uncertain IPA positions by summing every CTC path."""
import argparse
import json

from lip3d.ctc_phone_marginals import export_marginals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--posterior', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--count', type=int)
    args = parser.parse_args()
    print(json.dumps(export_marginals(args.posterior, args.output, args.count)))


if __name__ == '__main__':
    main()
