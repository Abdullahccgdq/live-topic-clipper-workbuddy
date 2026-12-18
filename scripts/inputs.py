"""Read topic tables and video-relative transcripts without changing inputs.

Only XLSX import needs the optional, already installed ``openpyxl`` package.
No parser invents word timings or guesses that a topic was absent.
"""
from __future__ import annotations

from copy import deepcopy
import csv
import math
from pathlib import Path
import re

from common import ClipError, json_hash, read_json

TIMELINE = "seconds from original video start"
TIMELINE_ALIASES = {TIMELINE, "seconds from video start"}
_MIN_CUE_SECONDS = 0.001
_WORD_TOLERANCE = 0.05
_ALIASES = {
    "id": ("id", "topic_id", "编号", "话题id", "话题编号"),
    "title": ("title", "标题", "话题", "主题"),
    "content": ("content", "内容", "观点"),
    "notes": ("notes", "备注"),
}
_HEADER_NAMES = {alias.casefold(): name for name, aliases in _ALIASES.items() for alias in aliases}


def _number(value, label):
    try:
        valid = not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)
    except OverflowError:
        valid = False
    if not valid:
        raise ClipError(f"{label} must be a finite number, not a boolean or clock string")
    return float(value)


def _input_file(path):
    try:
        result = Path(path).expanduser().resolve(strict=True)
    except (OSError, ValueError, TypeError) as exc:
        raise ClipError(f"Existing input file required: {path}") from exc
    if not result.is_file():
        raise ClipError(f"Existing regular input file required: {result}")
    return result


def _header(value):
    return _HEADER_NAMES.get(str(value).strip().casefold()) if value is not None else None


def _blank(value):
    return value is None or (isinstance(value, str) and not value.strip())


def _topic_text(value, label):
    if _blank(value):
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ClipError(f"{label} must be text or a finite table value")
    _number(value, label)
    return str(value)


def _normalise_topics(rows):
    result, identifiers = [], set()
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ClipError(f"Topic {index} must be an object")
        values = {}
        for key, value in row.items():
            field = _header(key)
            if field is None:
                continue
            if field in values and not _blank(value) and not _blank(values[field]) and values[field] != value:
                raise ClipError(f"Topic {index}: conflicting aliases for {field}")
            if field not in values or not _blank(value):
                values[field] = value
        identifier = _topic_text(values.get("id"), f"Topic {index} id") or f"T{index:03d}"
        if identifier in identifiers:
            raise ClipError(f"Topic ids must be unique: {identifier}")
        content = _topic_text(values.get("content"), f"Topic {identifier} content")
        title = _topic_text(values.get("title"), f"Topic {identifier} title")
        if not title:
            title = content
        if not title:
            raise ClipError(f"Topic {identifier} title must be nonempty")
        identifiers.add(identifier)
        result.append({"id": identifier, "title": title,
                       "content": content,
                       "notes": _topic_text(values.get("notes"), f"Topic {identifier} notes")})
    return result


def _table_rows(headers, rows):
    if not headers or not any(_header(value) == "title" for value in headers):
        raise ClipError("Topic table needs a title/标题/话题 column")
    recognised = [_header(value) for value in headers]
    duplicates = [name for name in recognised if name is not None and recognised.count(name) > 1]
    if duplicates:
        raise ClipError(f"Duplicate topic table columns/aliases: {sorted(set(duplicates))}")
    result = []
    for index, values in enumerate(rows, 2):
        if all(_blank(value) for value in values):
            continue
        if len(values) > len(headers) and any(not _blank(v) for v in values[len(headers):]):
            raise ClipError(f"Topic table row {index} contains extra columns")
        result.append({name: values[column] if column < len(values) else None
                       for column, name in enumerate(recognised) if name is not None})
    return result


def _xlsx_rows(path):
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise ClipError("XLSX needs an existing openpyxl installation; use CSV/JSON instead. No installation attempted") from exc
    workbook = None
    try:
        workbook = load_workbook(path, read_only=True, data_only=False, keep_links=False)
        sheet = workbook.active
        cells = enumerate(sheet.iter_rows(), 1)
        headers = []
        for _, header_cells in cells:
            values = [cell.value for cell in header_cells]
            if any(not _blank(value) for value in values):
                headers = values
                break
        names = [_header(value) for value in headers]
        rows = []
        for index, row in cells:
            values = []
            for column, cell in enumerate(row):
                if column < len(names) and names[column] is not None and cell.data_type == "f":
                    raise ClipError(f"XLSX row {index} {names[column]} contains a formula; supply literal values")
                values.append(cell.value)
            rows.append(values)
        return _table_rows(headers, rows)
    except ClipError:
        raise
    except Exception as exc:
        raise ClipError(f"Cannot read XLSX topics from {path}: {exc}") from exc
    finally:
        if workbook is not None:
            workbook.close()


def load_topics(path):
    """Return canonical topics from JSON, UTF-8(-BOM) CSV, or optional XLSX."""
    path = _input_file(path)
    suffix = path.suffix.casefold()
    if suffix == ".json":
        data = read_json(path)
        rows = data.get("topics") if isinstance(data, dict) else data
        if not isinstance(rows, list):
            raise ClipError("Topic JSON must be a list or an object containing topics:[]")
    elif suffix == ".csv":
        try:
            with path.open("r", encoding="utf-8-sig", newline="") as stream:
                reader = csv.reader(stream, strict=True)
                rows = _table_rows(next(reader, ()), list(reader))
        except (OSError, UnicodeError, csv.Error) as exc:
            raise ClipError(f"Cannot read UTF-8 topic CSV {path}: {exc}") from exc
    elif suffix == ".xlsx":
        rows = _xlsx_rows(path)
    else:
        raise ClipError("Supported topic formats are JSON, CSV and XLSX")
    return _normalise_topics(rows)


def _probability(value, label):
    value = _number(value, label)
    if not 0 <= value <= 1:
        raise ClipError(f"{label} must be between zero and one")


def _normalise_segments(segments, duration):
    if not isinstance(segments, list):
        raise ClipError("Transcript segments must be a list")
    result, seen, removed = [], set(), 0
    for index, segment in enumerate(segments, 1):
        label = f"Transcript segment {index}"
        if not isinstance(segment, dict) or not isinstance(segment.get("text"), str) or not segment["text"].strip():
            raise ClipError(f"{label} needs nonempty text")
        start, end = _number(segment.get("start"), f"{label} start"), _number(segment.get("end"), f"{label} end")
        if not 0 <= start < end <= duration:
            raise ClipError(f"{label} must satisfy 0 <= start < end <= source duration ({duration}s). Check source alignment")
        # Test before deduplication so repeated clamped cues cannot disappear.
        if end - start <= _MIN_CUE_SECONDS + 1e-9:
            raise ClipError(f"{label} lasts 1 ms or less. Check alignment and regenerate timestamps without clamping")
        entry = deepcopy(segment)
        entry.update(start=start, end=end)
        if "avg_logprob" in entry:
            _number(entry["avg_logprob"], f"{label} avg_logprob")
        for key in ("no_speech_prob", "probability", "prob"):
            if key in entry:
                _probability(entry[key], f"{label} {key}")
        if "words" in entry:
            if not isinstance(entry["words"], list):
                raise ClipError(f"{label} words must be a list of real timed words")
            for word in entry["words"]:
                if not isinstance(word, dict):
                    raise ClipError(f"{label} has an invalid word")
                text = word.get("text", word.get("word"))
                if not isinstance(text, str) or not text.strip():
                    raise ClipError(f"{label} word needs text/word")
                ws, we = _number(word.get("start"), f"{label} word start"), _number(word.get("end"), f"{label} word end")
                if not 0 <= ws <= we or ws < start - _WORD_TOLERANCE or we > end + _WORD_TOLERANCE or we > duration:
                    raise ClipError(f"{label} word timings exceed its real segment/source range")
                for key in ("probability", "prob"):
                    if key in word:
                        _probability(word[key], f"{label} word {key}")
                if "text" not in word:
                    word["text"] = word["word"]
        duplicate_key = (start, end, entry["text"])
        if duplicate_key in seen:
            removed += 1
            continue
        seen.add(duplicate_key)
        result.append(entry)
    result.sort(key=lambda segment: (segment["start"], segment["end"]))
    ids = [segment.get("id") for segment in result]
    valid_ids = all(isinstance(identifier, str) and identifier.strip() and identifier == identifier.strip() for identifier in ids)
    if not valid_ids or len(set(ids)) != len(ids):
        for index, segment in enumerate(result, 1):
            segment["id"] = f"S{index:06d}"
    return result, removed


_SRT_TIME = r"(\d{2,}):([0-5]\d):([0-5]\d)[,.](\d{3})"
_SRT_RANGE = re.compile(rf"^\s*{_SRT_TIME}\s*-->\s*{_SRT_TIME}\s*$")


def _srt_segments(path):
    try:
        text = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n").replace("\r", "\n").strip()
    except (OSError, UnicodeError) as exc:
        raise ClipError(f"Cannot read UTF-8 SRT {path}: {exc}") from exc
    if not text:
        return []
    result = []
    for index, block in enumerate(re.split(r"\n[ \t]*\n", text), 1):
        lines = block.splitlines()
        if lines and lines[0].strip().isdigit():
            lines = lines[1:]
        match = _SRT_RANGE.fullmatch(lines[0]) if lines else None
        if not match or len(lines) < 2:
            raise ClipError(f"Malformed SRT cue {index}; expected a timestamp range and text")
        values = [int(value) for value in match.groups()]
        def seconds(parts):
            hours, minutes, secs, millis = parts
            return hours * 3600 + minutes * 60 + secs + millis / 1000
        result.append({"start": seconds(values[:4]), "end": seconds(values[4:]), "text": "\n".join(lines[1:])})
    return result


def load_transcript(path, duration):
    """Read JSON/SRT into a canonical original-video-second transcript.

    A present segments_sha256 is checked against the *input* list before any
    sorting, identifier normalisation or exact text-and-interval deduplication.
    """
    path = _input_file(path)
    duration = _number(duration, "Source duration")
    if duration <= 0:
        raise ClipError("Source duration must be positive")
    if path.suffix.casefold() == ".json":
        data = read_json(path)
        segments = data.get("segments") if isinstance(data, dict) else data
        if isinstance(data, dict):
            if "schema_version" in data and (type(data["schema_version"]) is not int or data["schema_version"] != 1):
                raise ClipError("Transcript schema_version must be 1")
            if "timeline" in data and (not isinstance(data["timeline"], str) or data["timeline"] not in TIMELINE_ALIASES):
                raise ClipError("Transcript timeline must use seconds from original video start")
            if "segments_sha256" in data:
                try:
                    valid_hash = isinstance(segments, list) and data["segments_sha256"] == json_hash(segments)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ClipError("Transcript input segments are not finite JSON-compatible values") from exc
                if not valid_hash:
                    raise ClipError("Transcript segments_sha256 does not match its input segments")
    elif path.suffix.casefold() == ".srt":
        segments = _srt_segments(path)
    else:
        raise ClipError("Supported transcript formats are JSON and SRT")
    segments, removed = _normalise_segments(segments, duration)
    return {"schema_version": 1, "timeline": TIMELINE, "segments": segments,
            "source": str(path), "removed_exact_duplicates": removed}
