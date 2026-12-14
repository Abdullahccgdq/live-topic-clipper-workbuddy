"""Standard-library I/O shared by live-topic-clipper. No installers or PIPEs."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import uuid


class ClipError(RuntimeError):
    """An actionable validation or execution failure."""


def read_json(path):
    try:
        with Path(path).open('r', encoding='utf-8-sig') as stream:
            return json.load(stream, parse_constant=lambda s: (_ for _ in ()).throw(ValueError(s)))
    except (OSError, ValueError, TypeError) as exc:
        raise ClipError(f'Cannot read valid JSON from {path}: {exc}') from exc


def json_hash(value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


def fingerprint(path):
    """Sample first/last MiB + stat/path. This is NOT a whole-file checksum."""
    path = Path(path).expanduser().resolve(strict=True)
    if not path.is_file():
        raise ClipError(f'Existing regular file required: {path}')
    before = path.stat()
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        digest.update(stream.read(1024 * 1024))
        stream.seek(max(0, before.st_size - 1024 * 1024))
        digest.update(stream.read(1024 * 1024))
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ClipError(f'File changed during identity sampling: {path}')
    return {'path': str(path), 'size': before.st_size, 'mtime_ns': before.st_mtime_ns,
            'sample_sha256': digest.hexdigest()}


def full_sha256(path):
    """For small package/data artifacts; never used by default on source footage."""
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def confined(root, relative):
    root = Path(root).expanduser().resolve()
    relative = Path(relative)
    if relative.is_absolute() or '..' in relative.parts:
        raise ClipError(f'Artifact path must be relative and confined: {relative}')
    target = root / relative
    resolved = target.resolve()
    if not resolved.is_relative_to(root) or resolved == root:
        raise ClipError(f'Artifact path escapes root: {target}')
    if target.is_symlink():
        raise ClipError(f'Refusing a symlink artifact: {target}')
    return target


def _publish(path, data):
    """Create one file without replacement or user-visible staging artifacts."""
    path = Path(path).expanduser().absolute()
    if path.is_symlink():
        raise ClipError(f'Refusing a symlink artifact: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    path = path.parent.resolve() / path.name
    if path.exists():
        if not path.is_file() or path.read_bytes() != data:
            raise ClipError(f'Existing artifact differs; use a new output_dir: {path}')
        return path
    try:
        with path.open('xb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError as exc:
        if path.is_file() and path.read_bytes() == data:
            return path
        raise ClipError(f'Concurrent artifact conflict; files retained: {path}') from exc
    return path


def write_json(path, data):
    path = Path(path)
    # Accept semantically identical JSON on resume regardless of indentation/BOM.
    if path.exists():
        if read_json(path) != data:
            raise ClipError(f'Existing JSON differs; use a new run/revision: {path}')
        return path
    content = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    return _publish(path, content.encode('utf-8'))


def write_text(path, text, *, bom=False):
    return _publish(path, text.encode('utf-8-sig' if bom else 'utf-8'))


def safe_name(text):
    result = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', str(text)).strip().rstrip(' .')
    result = result[:100].rstrip(' .') or 'untitled'
    if result.split('.')[0].upper() in {'CON', 'PRN', 'AUX', 'NUL', *[f'{p}{n}' for p in ('COM', 'LPT') for n in range(1, 10)]}:
        result = '_' + result
    return result


def clock(seconds, srt=False):
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds):
        raise ClipError('Timestamp must be finite numeric seconds')
    value = round(max(0, seconds) * 1000)
    hours, value = divmod(value, 3600000)
    minutes, value = divmod(value, 60000)
    sec, millis = divmod(value, 1000)
    return f'{hours:02}:{minutes:02}:{sec:02}{"," if srt else "."}{millis:03}'


def tool_path(value):
    candidate = shutil.which(str(value)) or str(value)
    path = Path(candidate).expanduser().resolve()
    if not path.is_file():
        raise ClipError(f'Existing executable required (no installation attempted): {value}')
    return str(path)


def run_command(argv, log_dir, label):
    if not argv or not all(isinstance(value, (str, os.PathLike)) for value in argv):
        raise ClipError('Subprocess arguments must be a nonempty list of paths/strings')
    argv = [str(value) for value in argv]
    log_dir = Path(log_dir).resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    stem = safe_name(label)[:80] + '.' + uuid.uuid4().hex
    stdout = confined(log_dir, stem + '.stdout.log')
    stderr = confined(log_dir, stem + '.stderr.log')
    write_json(confined(log_dir, stem + '.command.json'), {'argv': argv, 'shell': False})
    tick = time.perf_counter()
    try:
        with stdout.open('xb') as out, stderr.open('xb') as err:
            completed = subprocess.run(argv, stdin=subprocess.DEVNULL, stdout=out, stderr=err, shell=False, check=False)
    except OSError as exc:
        raise ClipError(f'Cannot execute {argv[0]}: {exc}; logs: {stdout}; {stderr}') from exc
    elapsed = time.perf_counter() - tick
    if completed.returncode:
        raise ClipError(f'Command failed ({completed.returncode}): {argv[0]}; logs: {stdout}; {stderr}')
    return stdout, stderr, elapsed


def probe_media(path, ffprobe, log_dir):
    stdout, stderr, _ = run_command([str(ffprobe), '-v', 'error', '-show_streams', '-show_format', '-of', 'json', str(path)], log_dir, 'probe-' + Path(path).stem)
    data = read_json(stdout)
    if not isinstance(data, dict) or not isinstance(data.get('streams'), list) or not isinstance(data.get('format'), dict):
        raise ClipError(f'Invalid ffprobe media result: {stdout}; {stderr}')
    return data
