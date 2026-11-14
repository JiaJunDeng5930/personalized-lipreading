"""Package tracked source, trained project weights, and selected run evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True, help='Git checkout of the project')
    parser.add_argument('--output', required=True)
    parser.add_argument('--evidence', help='Curated result directory, archived under results/')
    args = parser.parse_args()
    project, output = Path(args.project).resolve(), Path(args.output).resolve()
    tracked = subprocess.check_output(['git', '-C', str(project), 'ls-files', '-z']).decode().split('\0')
    files = {name: project / name for name in tracked if name and name != 'SOURCE_SHA256.json'}
    if args.evidence:
        evidence = Path(args.evidence).resolve(strict=True)
        # DEFENSE: passing a report file where a directory is required would omit all requested evidence.
        if not evidence.is_dir():
            raise ValueError('--evidence must name a directory')
        files.update({f'results/{p.relative_to(evidence).as_posix()}': p
                      for p in evidence.rglob('*') if p.is_file()})
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in sorted(files.items())}
    output.parent.mkdir(parents=True, exist_ok=True)
    prefix = 'video_3d_phoneme_llm/'
    with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, path in sorted(files.items()):
            archive.write(path, prefix + name)
        archive.writestr(prefix + 'SOURCE_SHA256.json', json.dumps(hashes, indent=2) + '\n')
    with zipfile.ZipFile(output) as archive:
        # DEFENSE: a release with damaged or missing source must not be reported as verified.
        expected_names = {prefix + n for n in hashes} | {prefix + 'SOURCE_SHA256.json'}
        if archive.testzip() is not None or set(archive.namelist()) != expected_names:
            raise ValueError('Archive contents failed verification')
        for name, expected in hashes.items():
            if hashlib.sha256(archive.read(prefix + name)).hexdigest() != expected:
                raise ValueError(f'Archive content mismatch: {name}')
    print(json.dumps(dict(
        archive=str(output), bytes=output.stat().st_size, files=len(files) + 1,
        sha256=hashlib.sha256(output.read_bytes()).hexdigest(), all_archived_hashes_verified=True,
    ), indent=2))


if __name__ == '__main__':
    main()
