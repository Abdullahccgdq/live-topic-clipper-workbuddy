"""Offline, resumable faster-whisper transcription with content-aware cache identities.

Only this CLI imports optional numpy/faster_whisper, and only when missing chunks
actually require inference. ``--merge-only`` uses the standard library alone.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time
import wave

from common import ClipError, fingerprint, json_hash, read_json, write_json

SCHEMA_VERSION = 1
IMPLEMENTATION = "live-topic-clipper-asr-v2"


def _number(value, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ClipError(f"{label} must be a finite number")
    return float(value)


def model_signature(path: Path | str) -> dict:
    """Describe every local model file; large files use common's sampled identity."""
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise ClipError(f"Existing local model directory required: {root}")
    files = [p for p in root.rglob("*") if p.is_file()]
    if not files:
        raise ClipError(f"Local model directory is empty: {root}")
    return {
        "path": str(root),
        "identity_scope": "all model file names and sampled file fingerprints; not full-content hashes",
        "files": [{"relative_path": p.relative_to(root).as_posix(), "fingerprint": fingerprint(p)}
                  for p in sorted(files, key=lambda p: p.relative_to(root).as_posix())],
    }


def _package_versions() -> dict:
    versions = {}
    for name in ("faster-whisper", "ctranslate2", "numpy"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def make_identity(*, audio: Path, model: Path, device: str, compute_type: str,
                  chunk_seconds: float, context_seconds: float, language: str,
                  vad_filter: bool = True) -> dict:
    """Public for controllers/tests; changing any effective decoding knob isolates cache."""
    return {
        "schema_version": SCHEMA_VERSION,
        "implementation": IMPLEMENTATION,
        "audio": fingerprint(audio),
        "model": model_signature(model),
        "settings": {
            "device": device, "compute_type": compute_type, "language": language,
            "chunk_seconds": chunk_seconds, "context_seconds": context_seconds,
            "task": "transcribe", "beam_size": 5, "word_timestamps": True,
            "vad_filter": vad_filter, "vad_parameters": {"min_silence_duration_ms": 700},
            "condition_on_previous_text": False, "cpu_threads": 8, "num_workers": 1,
            "sample_rate": 16000, "channels": 1, "sample_width": 2,
            "segment_assignment": "all_chunks_temporal_seam_reconciliation",
            "deduplication": "cross_chunk_text_and_temporal_overlap",
        },
        "packages": _package_versions(),
    }


def chunk_ranges(duration: float, chunk_seconds: float, context_seconds: float) -> list[dict]:
    duration = _number(duration, "duration")
    chunk_seconds = _number(chunk_seconds, "chunk_seconds")
    context_seconds = _number(context_seconds, "context_seconds")
    if duration <= 0 or chunk_seconds <= 0 or context_seconds < 0:
        raise ClipError("Positive duration/chunk size and nonnegative context required")
    result = []
    count = math.ceil(duration / chunk_seconds)
    for index in range(count):
        start, end = index * chunk_seconds, min(duration, (index + 1) * chunk_seconds)
        result.append({"index": index, "start": start, "end": end,
                       "read_start": max(0.0, start - context_seconds),
                       "read_end": min(duration, end + context_seconds)})
    return result


def _validate_segments(segments, lower: float, upper: float, label: str) -> list[dict]:
    if not isinstance(segments, list):
        raise ClipError(f"{label}: segments must be a list")
    result = []
    for index, segment in enumerate(segments):
        if not isinstance(segment, dict) or not isinstance(segment.get("text"), str):
            raise ClipError(f"{label}: invalid segment {index}")
        start = _number(segment.get("start"), f"{label} segment start")
        end = _number(segment.get("end"), f"{label} segment end")
        if start < lower - 0.025 or end > upper + 0.025 or start >= end:
            raise ClipError(f"{label}: segment {index} is outside its original audio range")
        entry = deepcopy(segment)
        # Do not fabricate words or fill gaps; timings come directly from the model.
        for key in ("avg_logprob", "no_speech_prob"):
            if key in entry:
                _number(entry[key], f"{label} {key}")
        words = entry.get("words", [])
        if not isinstance(words, list):
            raise ClipError(f"{label}: words must be a list")
        for word in words:
            if not isinstance(word, dict) or not isinstance(word.get("text"), str):
                raise ClipError(f"{label}: invalid real word timestamp")
            ws = _number(word.get("start"), "word start")
            we = _number(word.get("end"), "word end")
            if we < ws or ws < start - 0.05 or we > end + 0.05:
                raise ClipError(f"{label}: word timestamps exceed segment")
            if "probability" in word:
                probability = _number(word["probability"], "word probability")
                if not 0 <= probability <= 1:
                    raise ClipError(f"{label}: invalid word probability")
        result.append(entry)
    return result


def _validate_chunk(part, identity: dict, bounds: dict, path: Path) -> list[dict]:
    if not isinstance(part, dict) or part.get("schema_version") != SCHEMA_VERSION:
        raise ClipError(f"Invalid ASR chunk schema: {path}")
    key = json_hash(identity)
    if part.get("cache_key") != key or part.get("identity") != identity or part.get("bounds") != bounds:
        raise ClipError(f"ASR chunk identity/parameters do not match: {path}")
    if part.get("completed") is not True:
        raise ClipError(f"ASR chunk is not complete: {path}")
    segments = _validate_segments(part.get("segments"), bounds["read_start"], bounds["read_end"], str(path))
    if part.get("segments_sha256") != json_hash(segments):
        raise ClipError(f"ASR chunk contents failed checksum validation: {path}")
    return segments


def _seam_text_key(segment: dict) -> str:
    """Normalise harmless ASR whitespace/case differences, not the transcript text."""
    return " ".join(segment["text"].split()).casefold()


def _timing_interval(item: dict) -> tuple[float, float]:
    """Use measured word bounds when available; segment bounds can be padded."""
    words = item["segment"].get("words") or []
    if words:
        return min(word["start"] for word in words), max(word["end"] for word in words)
    segment = item["segment"]
    return segment["start"], segment["end"]


def _same_seam_utterance(left: dict, right: dict) -> bool:
    """Whether two cross-chunk hypotheses likely describe the same timed utterance."""
    if left["chunk"] == right["chunk"] or left["text_key"] != right["text_key"]:
        return False
    a_start, a_end = _timing_interval(left)
    b_start, b_end = _timing_interval(right)
    a_duration, b_duration = a_end - a_start, b_end - b_start
    shorter = min(a_duration, b_duration)
    if shorter <= 0:
        return False
    overlap = min(a_end, b_end) - max(a_start, b_start)
    if overlap / shorter < 0.5:
        return False
    center_delta = abs((a_start + a_end - b_start - b_end) / 2)
    if center_delta > min(0.5, max(0.25, shorter * 0.2)):
        return False
    # Normally the read windows overlap. Allow a small gap for the 25 ms segment
    # validation tolerance when users configure zero context.
    x, y = left["bounds"], right["bounds"]
    overlap_window = min(x.get("read_end", x["end"]), y.get("read_end", y["end"])) - max(
        x.get("read_start", x["start"]), y.get("read_start", y["start"]))
    return overlap_window >= -0.05


def _seam_quality(item: dict) -> tuple:
    """Prefer the strongest measured hypothesis without synthesising timestamps."""
    segment, bounds = item["segment"], item["bounds"]
    duration = segment["end"] - segment["start"]
    core_overlap = max(0.0, min(segment["end"], bounds["end"]) - max(segment["start"], bounds["start"]))
    confidence = segment.get("avg_logprob", -math.inf)
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not math.isfinite(confidence):
        confidence = -math.inf
    return (float(confidence), core_overlap / duration if duration > 0 else 0.0,
            len(segment.get("words", [])), -segment["start"])


def merge_segments(parts: list[tuple[dict, list[dict]]]) -> tuple[list[dict], int]:
    """Keep all chunks' segments and suppress only matching overlapping seam hypotheses.

    Midpoint ownership can discard both copies when tiny timestamp shifts place
    duplicate hypotheses on opposite sides of a chunk boundary. Reconcile the
    hypotheses themselves instead; identical text at distinct times and repeated
    text within one chunk remain separate occurrences.
    """
    candidates = []
    for chunk, (bounds, segments) in enumerate(parts):
        for segment in segments:
            entry = deepcopy(segment)
            candidates.append({"chunk": chunk, "bounds": bounds, "segment": entry,
                               "text_key": _seam_text_key(entry)})
    candidates.sort(key=lambda item: (_timing_interval(item)[0], _timing_interval(item)[1], item["chunk"]))

    retained, active_by_text, removed = [], {}, 0
    for candidate in candidates:
        text_key = candidate["text_key"]
        candidate_start, _ = _timing_interval(candidate)
        active = active_by_text.setdefault(text_key, [])
        # Since candidates are ordered by measured start, expired intervals
        # cannot match this or any later candidate.
        active[:] = [index for index in active
                     if _timing_interval(retained[index])[1] > candidate_start]
        matches = [index for index in active
                   if _same_seam_utterance(retained[index], candidate)]
        if not matches:
            retained.append(candidate)
            active.append(len(retained) - 1)
            continue
        # Match the nearest temporal hypothesis rather than allowing one long
        # segment to bridge and collapse two genuine repetitions.
        duplicate_index = min(matches, key=lambda index: abs(
            sum(_timing_interval(retained[index])) - sum(_timing_interval(candidate))))
        removed += 1
        if _seam_quality(candidate) > _seam_quality(retained[duplicate_index]):
            retained[duplicate_index] = candidate

    result = [item["segment"] for item in retained]
    result.sort(key=lambda segment: (segment["start"], segment["end"]))
    for number, segment in enumerate(result, 1):
        segment["id"] = f"S{number:06d}"
    return result, removed


def _event(cache_dir: Path, event: str, **fields) -> None:
    record = {"event": event, **fields}
    # The append-only log is informational; immutable chunk JSON is authoritative.
    with (cache_dir / "progress.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"time_unix": time.time(), **record}, ensure_ascii=False) + "\n")
    print(json.dumps(record, ensure_ascii=False), flush=True)


def _configure_offline() -> list:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    handles = []
    if os.name == "nt":
        site = Path(sys.prefix) / "Lib" / "site-packages"
        for directory in (site / "nvidia" / "cublas" / "bin", site / "nvidia" / "cudnn" / "bin"):
            if directory.is_dir():
                os.environ["PATH"] = str(directory) + os.pathsep + os.environ.get("PATH", "")
                handles.append(os.add_dll_directory(str(directory)))
    return handles


def transcribe(args: argparse.Namespace) -> Path:
    audio = Path(args.audio).expanduser().resolve()
    model_dir = Path(args.model).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    compute_type = args.compute_type or ("int8_float16" if args.device == "cuda" else "int8")
    with wave.open(str(audio), "rb") as source:
        if (source.getnchannels(), source.getsampwidth(), source.getframerate(), source.getcomptype()) != (1, 2, 16000, "NONE"):
            raise ClipError("ASR requires uncompressed 16 kHz mono PCM16 WAV; do not concatenate away silence")
        duration = source.getnframes() / 16000.0
    bounds_list = chunk_ranges(duration, args.chunk_seconds, args.context_seconds)
    identity = make_identity(audio=audio, model=model_dir, device=args.device, compute_type=compute_type,
                             chunk_seconds=args.chunk_seconds, context_seconds=args.context_seconds,
                             language=args.language, vad_filter=not args.no_vad)
    cache_key = json_hash(identity)
    cache_dir = output / cache_key
    cache_dir.mkdir(parents=True, exist_ok=True)
    write_json(cache_dir / "identity.json", identity)
    pending = []
    for bounds in bounds_list:
        path = cache_dir / f"chunk_{bounds['index']:06d}.json"
        if path.exists():
            _validate_chunk(read_json(path), identity, bounds, path)
        else:
            pending.append((bounds, path))
    if args.merge_only and pending:
        raise ClipError(f"Merge-only needs complete chunks: {len(pending)} missing in {cache_dir}")
    _event(cache_dir, "started", cache_key=cache_key, chunks=len(bounds_list), missing_chunks=len(pending))
    if pending:
        handles = _configure_offline()
        try:
            import numpy as np
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise ClipError("ASR dependencies unavailable in this interpreter; use an existing ASR Python, no installation is attempted") from exc
        model = WhisperModel(str(model_dir), device=args.device, compute_type=compute_type,
                             local_files_only=True, cpu_threads=8, num_workers=1)
        with wave.open(str(audio), "rb") as source:
            for bounds, path in pending:
                source.setpos(round(bounds["read_start"] * 16000))
                raw = source.readframes(round((bounds["read_end"] - bounds["read_start"]) * 16000))
                signal = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                tick = time.perf_counter()
                generated, _ = model.transcribe(signal, language=args.language, task="transcribe", beam_size=5,
                    word_timestamps=True, vad_filter=not args.no_vad,
                    vad_parameters={"min_silence_duration_ms": 700}, condition_on_previous_text=False)
                entries = []
                for segment in generated:
                    entry = {"start": float(segment.start + bounds["read_start"]),
                             "end": float(segment.end + bounds["read_start"]), "text": segment.text.strip(),
                             "avg_logprob": float(segment.avg_logprob), "no_speech_prob": float(segment.no_speech_prob),
                             "words": [{"start": float(w.start + bounds["read_start"]),
                                        "end": float(w.end + bounds["read_start"]), "text": w.word,
                                        "probability": float(w.probability)} for w in (segment.words or [])]}
                    # Zero-duration silence has no useful evidence; don't invent duration.
                    if entry["end"] > entry["start"] and entry["text"]:
                        entries.append(entry)
                entries = _validate_segments(entries, bounds["read_start"], bounds["read_end"], str(path))
                part = {"schema_version": SCHEMA_VERSION, "cache_key": cache_key, "identity": identity,
                        "bounds": bounds, "completed": True, "segments": entries,
                        "segments_sha256": json_hash(entries), "seconds_elapsed": time.perf_counter() - tick}
                write_json(path, part)
                _event(cache_dir, "chunk_done", index=bounds["index"], start=bounds["start"], end=bounds["end"],
                       seconds_elapsed=part["seconds_elapsed"], segments=len(entries), chunk_file=str(path))
        # Keep Windows directory handles alive until inference has completed.
        for handle in handles:
            handle.close()
    parts = []
    for bounds in bounds_list:
        path = cache_dir / f"chunk_{bounds['index']:06d}.json"
        parts.append((bounds, _validate_chunk(read_json(path), identity, bounds, path)))
    segments, removed = merge_segments(parts)
    aggregate = {"schema_version": SCHEMA_VERSION, "cache_key": cache_key, "identity": identity,
                 "timeline": "seconds from original video start", "audio": str(audio), "model": str(model_dir),
                 "start": 0.0, "end": duration, "completed": True, "chunk_count": len(bounds_list),
                 "segments": segments, "segments_sha256": json_hash(segments), "removed_exact_duplicates": removed}
    transcript_path = cache_dir / "transcript.json"
    # common.write_json refuses a different existing aggregate, never silently skips it.
    write_json(transcript_path, aggregate)
    _event(cache_dir, "finished", cache_key=cache_key, transcript=str(transcript_path),
           transcript_path=str(transcript_path), segments=len(segments), merged_only=args.merge_only)
    return transcript_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--compute-type", default=None)
    parser.add_argument("--chunk-seconds", type=float, default=600.0)
    parser.add_argument("--context-seconds", type=float, default=5.0)
    parser.add_argument("--language", default="zh")
    parser.add_argument("--no-vad", action="store_true")
    parser.add_argument("--merge-only", action="store_true")
    args = parser.parse_args(argv)
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")
        transcribe(args)
        return 0
    except (ClipError, OSError, ValueError, wave.Error) as exc:
        print(json.dumps({"event": "error", "message": str(exc)}, ensure_ascii=False), file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
