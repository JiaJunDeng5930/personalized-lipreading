"""Download only selected external assets and verify their recorded SHA-256."""
import argparse
import hashlib
import json
import urllib.request
from pathlib import Path


def file_digest(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    assets = json.loads((Path(__file__).resolve().parents[1] / 'assets.lock.json').read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--groups', nargs='+', choices=sorted({asset['group'] for asset in assets.values()}), default=['video'])
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for name, asset in assets.items():
        if asset['group'] not in args.groups:
            continue
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            # DEFENSE: an existing download may be partial or belong to another upstream release.
            if file_digest(target) != asset['sha256']:
                raise ValueError(f'Checksum mismatch in existing file: {target}; remove it before downloading again')
            print(f'Verified {name}', flush=True)
            continue
        partial = target.with_name(target.name + '.partial')
        with urllib.request.urlopen(asset['url'], timeout=60) as response, partial.open('wb') as destination:
            while chunk := response.read(1024 * 1024):
                destination.write(chunk)
        # DEFENSE: an upstream error page or changed weight file is not the evaluated asset.
        if file_digest(partial) != asset['sha256']:
            raise ValueError(f'Download checksum mismatch: {partial}')
        partial.replace(target)
        print(f'Downloaded and verified {name}', flush=True)


if __name__ == '__main__':
    main()
