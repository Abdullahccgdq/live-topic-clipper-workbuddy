"""Build a portable source skill package; no installation or remote publishing."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import zipfile

from common import ClipError, full_sha256, read_json, write_json
from planner import VERSION

ROOT = Path(__file__).resolve().parents[1]
TOP = ('SKILL.md', 'README.md', 'CHANGELOG.md', 'VALIDATION.md')
SUBDIRS = ('scripts', 'tests', 'examples', 'schemas', 'references')
EXTENSIONS = {'.py', '.md', '.json', '.csv', '.srt'}
REQUIRED = TOP + ('scripts/scan.py', 'scripts/doctor.py', 'scripts/clipper.py', 'scripts/media.py', 'scripts/planner.py',
                  'scripts/common.py', 'scripts/inputs.py', 'scripts/asr.py',
                  'scripts/package_skill.py', 'scripts/audio.py', 'examples/job.external-audio.json', 'references/extraction-format.md',
                  'references/validation-summary.json', 'examples/job.import.json',
                  'examples/job.asr.json', 'examples/plan.example.json',
                  'examples/topics.csv', 'examples/transcript.srt',
                  'schemas/job.schema.json', 'schemas/plan.schema.json')


def build(output):
    output = Path(output).resolve()
    if output.exists() or output.with_suffix(output.suffix + '.verification.json').exists():
        raise ClipError('Package or verification output exists; choose a new filename')
    for relative in REQUIRED:
        if not (ROOT / relative).is_file():
            raise ClipError(f'Package resource missing: {relative}')
    files = [ROOT / name for name in TOP]
    for directory in SUBDIRS:
        files.extend(p for p in (ROOT / directory).rglob('*') if p.is_file()
                     and p.suffix in EXTENSIONS and not any(part.startswith('.') or part == '__pycache__'
                                                            for part in p.relative_to(ROOT / directory).parts))
    if any(p.is_symlink() for p in files):
        raise ClipError('Package source cannot be a symlink')
    files.sort()
    summary = read_json(ROOT / 'references/validation-summary.json')
    current_code = {p.relative_to(ROOT).as_posix(): full_sha256(p) for p in files if p.suffix == '.py'}
    if summary.get('version') != VERSION or summary.get('passed') is not True or summary.get('tested_files_sha256') != current_code:
        raise ClipError('Revalidate current source before building this version')
    records = [{'path': p.relative_to(ROOT).as_posix(), 'size_bytes': p.stat().st_size,
                'sha256': full_sha256(p)} for p in files]
    manifest = {'name': 'live-topic-clipper-workbuddy', 'version': VERSION, 'files': records}
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for file, record in zip(files, records):
            if full_sha256(file) != record['sha256']:
                raise ClipError(f'Source changed during build: {file}')
            archive.write(file, 'live-topic-clipper-workbuddy/' + record['path'])
        archive.writestr('live-topic-clipper-workbuddy/PACKAGE-MANIFEST.json', json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    import hashlib
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None or len(archive.namelist()) != len(records) + 1:
            raise ClipError('Package entry/CRC check failed')
        for record in records:
            payload = archive.read('live-topic-clipper-workbuddy/' + record['path'])
            if len(payload) != record['size_bytes'] or hashlib.sha256(payload).hexdigest() != record['sha256']:
                raise ClipError('Package content differs: ' + record['path'])
    report = {'version': VERSION, 'file': str(output), 'sha256': full_sha256(output),
              'size_bytes': output.stat().st_size, 'entries': len(records) + 1, 'all_entries_verified': True}
    write_json(output.with_suffix(output.suffix + '.verification.json'), report)
    print(json.dumps(report, ensure_ascii=False))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    try:
        build(parser.parse_args().output)
    except (ClipError, OSError, ValueError, zipfile.BadZipFile) as exc:
        print(f'Package failed; existing files retained: {exc}')
        raise SystemExit(2)
