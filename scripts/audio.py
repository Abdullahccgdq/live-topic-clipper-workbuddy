"""One-time conservative external-audio processing on the video's relative timeline.

Automatic alignment uses bounded signal correlation, not semantic recognition.
All subprocess output is written to regular files; incomplete files are retained.
"""
from __future__ import annotations

from array import array
from fractions import Fraction
import math
import os
from pathlib import Path
import re
import sys
import wave

from common import (ClipError, fingerprint, full_sha256, json_hash, probe_media,
                    read_json, run_command, tool_path, write_json)

RATE = 48000
PROXY_RATE = 4000
MAX_DRIFT_PPM = 2000.0
MAX_RESIDUAL_SECONDS = 0.040
EDGE_ALLOWANCE_SECONDS = 0.100
IMPLEMENTATION = 'external-audio-workbuddy-1.1.0-multisync-v1'


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ClipError(f'{label} must be finite numeric seconds')
    return float(value)


def _stream(info, kind):
    return next((s for s in info.get('streams', []) if s.get('codec_type') == kind), None)


def _start(stream, fallback=0.0):
    return float(stream.get('start_time', fallback)) if stream is not None else fallback


def _duration(info):
    stream = _stream(info, 'audio')
    if stream is None:
        raise ClipError('External recording contains no audio stream')
    try:
        value = float(stream.get('duration', info.get('format', {}).get('duration', 0)))
    except (ValueError, TypeError):
        value = 0
    if not math.isfinite(value) or value <= 0:
        raise ClipError('Cannot determine external recording audio duration')
    return value


def _sync_settings(job):
    settings = dict(job.get('external_audio', {}).get('sync', {}))
    mode = settings.get('mode', 'auto')
    if mode not in {'auto', 'manual'}:
        raise ClipError('external_audio.sync.mode must be auto or manual')
    offset = _number(settings.get('offset_seconds', 0.0), 'offset_seconds')
    drift = _number(settings.get('drift_ppm', 0.0), 'drift_ppm')
    maximum = _number(settings.get('max_offset_seconds', 120.0), 'max_offset_seconds')
    if abs(drift) > MAX_DRIFT_PPM:
        raise ClipError(f'Clock drift exceeds supported +/-{MAX_DRIFT_PPM:g} ppm')
    if not 0 < maximum <= 3600:
        raise ClipError('max_offset_seconds must be >0 and <=3600')
    calibration = settings.get('calibration_source', '')
    if mode == 'manual':
        if not isinstance(calibration, str) or not calibration.strip():
            raise ClipError('Manual sync requires calibration_source stating who measured offset_seconds/drift_ppm; unverified zero values are not accepted')
        calibration = calibration.strip()
    return {'mode': mode, 'offset_seconds': offset, 'drift_ppm': drift,
            'max_offset_seconds': maximum, 'calibration_source': calibration}


def _run(ffmpeg, args, work, label):
    return run_command([ffmpeg, '-nostdin', '-hide_banner', '-nostats', '-loglevel', 'info', '-n',
                        *[str(v) for v in args]], work / 'logs', label)


def _proxy(ffmpeg, source, work, label, *, sample_rate=PROXY_RATE, lowpass=1100):
    output = work / (label + '.wav')
    # Strip the audio stream's initial PTS; the stream-to-video offset is applied
    # explicitly when selecting video-relative windows below.
    filters = ('asetpts=PTS-STARTPTS,highpass=f=90,'
               f'lowpass=f={lowpass},aresample={sample_rate}')
    _run(ffmpeg, ['-i', source, '-map', '0:a:0', '-vn', '-af', filters,
                  '-ac', '1', '-ar', str(sample_rate), '-c:a', 'pcm_s16le', output], work, label)
    return output


def _read_proxy(path, np, *, sample_rate=PROXY_RATE):
    with wave.open(str(path), 'rb') as stream:
        if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) != (1, 2, sample_rate):
            raise ClipError(f'Alignment proxy is not {sample_rate} Hz mono PCM16')
        return np.frombuffer(stream.readframes(stream.getnframes()), dtype='<i2').astype(np.float64) / 32768.0


def _ncc(reference, search, np):
    """Valid sliding normalized correlation; O(n log n), no scipy dependency."""
    x = reference - np.mean(reference)
    n = len(x)
    if n < 128 or len(search) < n:
        raise ClipError('Insufficient alignment samples')
    energy = float(np.dot(x, x))
    if math.sqrt(energy / n) < 1e-4:
        raise ClipError('Alignment window is silent or too quiet')
    size = 1 << (len(search) + n - 1).bit_length()
    cross = np.fft.irfft(np.fft.rfft(search, size) * np.conj(np.fft.rfft(x, size)), size)
    sums = np.concatenate(([0.0], np.cumsum(search)))
    sums2 = np.concatenate(([0.0], np.cumsum(search * search)))
    local = sums[n:] - sums[:-n]
    variance = np.maximum(sums2[n:] - sums2[:-n] - local * local / n, 0.0)
    denominator = np.sqrt(energy * variance)
    correlations = np.zeros(len(search) - n + 1)
    usable = denominator > 1e-12
    correlations[usable] = cross[:len(correlations)][usable] / denominator[usable]
    return np.clip(correlations, -1.0, 1.0)


def _match(reference, search, np, *, ambiguity=True):
    correlations = _ncc(reference, search, np)
    absolute = np.abs(correlations)
    index = int(np.argmax(absolute))
    best = float(absolute[index])
    second = 0.0
    if ambiguity:
        other = absolute.copy()
        radius = round(0.10 * PROXY_RATE)
        other[max(0, index - radius):min(len(other), index + radius + 1)] = 0
        second = float(np.max(other))
        if best < 0.40 or best - second < 0.08 or (second > 0 and best / second < 1.15):
            raise ClipError(f'Ambiguous or unrelated alignment window (correlation {best:.3f}, alternative {second:.3f})')
        # A sustained periodic tone can otherwise pass when only a narrow search
        # interval is available; inspect the reference's own repeated structure.
        centered = reference - np.mean(reference)
        fft_size = 1 << (2 * len(centered) - 1).bit_length()
        ac = np.fft.irfft(np.abs(np.fft.rfft(centered, fft_size)) ** 2, fft_size)
        lower, upper = round(0.010 * PROXY_RATE), min(round(0.40 * PROXY_RATE), len(centered) // 2)
        if upper > lower:
            lags = np.arange(lower, upper)
            periodic = np.abs(ac[lags]) / max(float(ac[0]), 1e-20) * len(centered) / (len(centered) - lags)
            if float(np.max(periodic)) > 0.94:
                raise ClipError('Periodic audio cannot establish a unique synchronization offset')
    elif best < 0.45:
        raise ClipError(f'Alignment refinement correlation too low: {best:.3f}')
    # Subsample interpolation gives a stable estimate with resampled/encoded
    # signals, without treating it as proof of exact source-sample identity.
    fraction = 0.0
    if 0 < index < len(absolute) - 1:
        a, b, c = [float(v) for v in absolute[index - 1:index + 2]]
        denominator = a - 2 * b + c
        if abs(denominator) > 1e-12:
            fraction = max(-0.5, min(0.5, 0.5 * (a - c) / denominator))
    return index + fraction, best, second, 1 if correlations[index] >= 0 else -1


def _coarse_match(reference, search, np):
    """Search the supported clocks before fitting their accumulated timeline drift.

    A two-second window can lose correlation even when its start is inside the
    search envelope: at 2000 ppm the waveform stretches by four milliseconds.
    A 500 ppm grid bounds the remaining local mismatch to half a millisecond;
    the fitted clock is then used for the existing continuous refinement.
    """
    positions = np.arange(len(reference))
    candidates = []
    for ppm in (0, -500, 500, -1000, 1000, -1500, 1500, -2000, 2000):
        scale = 1.0 + ppm / 1e6
        count = round(len(reference) * scale)
        stretched = (reference if ppm == 0 else
                     np.interp(np.arange(count) / scale, positions, reference))
        absolute = np.abs(_ncc(stretched, search, np))
        candidates.append((float(np.max(absolute)), scale, stretched, absolute))
    _, scale, stretched, _ = max(candidates, key=lambda row: row[0])
    found, correlation, alternative, polarity = _match(stretched, search, np)
    center = found + len(stretched) / 2
    radius = round(0.10 * PROXY_RATE)
    for _, _, candidate, absolute in candidates:
        other = absolute.copy()
        local_center = center - len(candidate) / 2
        lower = max(0, math.floor(local_center - radius))
        upper = min(len(other), math.ceil(local_center + radius) + 1)
        other[lower:upper] = 0
        alternative = max(alternative, float(np.max(other)))
    if correlation - alternative < 0.08 or (alternative > 0 and correlation / alternative < 1.15):
        raise ClipError(f'Ambiguous clock-search window (correlation {correlation:.3f}, alternative {alternative:.3f})')
    return found, correlation, alternative, polarity, scale


def _locate_recording(video_proxy, external, np, audio_delay, duration, ext_duration, window):
    """Coarsely locate a partial recording on the video timeline.

    Partial recordings (for example one of several split recorder files) cover only a
    slice of the video, so anchors cannot be sampled across the whole video timeline.
    A frame-energy envelope is matched instead of raw waveform: clock drift and
    different capture chains decorrelate long waveform windows, while the loudness
    contour of the same live segment stays recognizable. The returned value is an
    approximate offset in the convention video_seconds = external_seconds + offset.
    """
    hop_seconds = 0.05
    frame = round(PROXY_RATE * hop_seconds)

    def envelope(signal):
        count = len(signal) // frame
        if count < 16:
            return None
        frames = signal[:count * frame].reshape(count, frame)
        rms = np.sqrt(np.mean(frames * frames, axis=1))
        return np.log1p(rms * 100.0)

    video_env, ext_env = envelope(video_proxy), envelope(external)
    if ext_env is None or video_env is None or len(video_env) < len(ext_env):
        raise ClipError('Recording is too short or longer than the video for automatic location')
    reference = ext_env - float(np.mean(ext_env))
    n = len(reference)
    energy = float(np.dot(reference, reference))
    if energy <= 1e-12:
        raise ClipError('External recording is silent; cannot locate it on the video timeline')
    size = 1 << (len(video_env) + n - 1).bit_length()
    cross = np.fft.irfft(np.fft.rfft(video_env, size) * np.conj(np.fft.rfft(reference, size)), size)
    cross = cross[:len(video_env) - n + 1]
    sums = np.concatenate(([0.0], np.cumsum(video_env)))
    sums2 = np.concatenate(([0.0], np.cumsum(video_env * video_env)))
    local = sums[n:] - sums[:-n]
    variance = np.maximum(sums2[n:] - sums2[:-n] - local * local / n, 0.0)
    denominator = np.sqrt(energy * variance)
    absolute = np.zeros(len(cross))
    usable = denominator > 1e-12
    absolute[usable] = np.abs(cross[usable] / denominator[usable])
    index = int(np.argmax(absolute))
    best = float(absolute[index])
    other = absolute.copy()
    radius = round(1.0 / hop_seconds)
    other[max(0, index - radius):min(len(other), index + radius + 1)] = 0.0
    second = float(np.max(other)) if len(other) else 0.0
    if best < 0.45 or best - second < 0.08 or (second > 0 and best / second < 1.15):
        raise ClipError('Cannot locate external recording on the video timeline '
                        f'(envelope correlation {best:.3f}, alternative {second:.3f})')
    return audio_delay + index * hop_seconds


def _automatic_sync_recording(context, audio, ext_duration, work, ffmpeg, maximum):
    """Align one partial recording: anchors are sampled along the recording itself.

    Returns the same mapping convention as single-recording sync
    (external_seconds = scale * video_seconds + offset_seconds), with the fitted
    clock inverted from video = slope * external + intercept.
    """
    try:
        import numpy as np
    except ImportError as exc:
        raise ClipError('Automatic audio alignment needs existing numpy; use explicit manual mapping with measured values. No dependency was installed.') from exc
    info = context['source_info']
    original = _stream(info, 'audio')
    if original is None:
        raise ClipError('Multi-source alignment requires the original video audio for signal matching')
    duration = float(context['duration'])
    if duration < 6 or ext_duration < 3:
        raise ClipError('Automatic alignment requires at least 6 seconds of video and 3 seconds of recording')
    source = context['job']['video']
    video_proxy = _read_proxy(_proxy(ffmpeg, source, work, 'video-proxy'), np)
    external = _read_proxy(_proxy(ffmpeg, audio, work, 'external-proxy'), np)
    video_origin = _start(_stream(info, 'video'), float(info.get('format', {}).get('start_time', 0)))
    audio_delay = _start(original, video_origin) - video_origin
    window = min(2.0, max(1.0, duration / 12.0), max(0.5, ext_duration / 6.0))
    if window < 0.5:
        raise ClipError('Recording is too short for automatic alignment')
    count = round(window * PROXY_RATE)
    approximate = _locate_recording(video_proxy, external, np, audio_delay, duration, ext_duration, window)
    margin = 2.0
    anchors, failures = [], []
    for proposed in np.linspace(ext_duration * 0.06, ext_duration * 0.94, 7):
        chosen = None
        for shift in (0.0, -window * 0.6, window * 0.6):
            center = float(proposed + shift)
            start = center - window / 2
            i = round(start * PROXY_RATE)
            if start < 0 or start + window > ext_duration or i < 0 or i + count > len(external):
                continue
            segment = external[i:i + count]
            energy = float(np.mean(segment * segment))
            if energy >= 1e-8 and (chosen is None or energy > chosen[0]):
                chosen = (energy, center, start, segment)
        if chosen is None:
            failures.append({'recording_region_start': float(proposed), 'reason': 'No non-silent window near this region'})
            continue
        _, center, start, reference = chosen
        predicted = center + approximate
        drift_margin = max(abs(center), abs(predicted)) * MAX_DRIFT_PPM / 1e6
        lower_seconds = max(0.0, predicted - window / 2 - margin - drift_margin)
        upper_seconds = min(duration, predicted + window / 2 + margin + drift_margin)
        lower = max(0, round((lower_seconds - audio_delay) * PROXY_RATE))
        upper = min(len(video_proxy), round((upper_seconds - audio_delay) * PROXY_RATE))
        if upper - lower < count:
            failures.append({'recording_region_start': float(proposed), 'reason': 'Located position leaves the video timeline'})
            continue
        try:
            found, correlation, alternative, polarity, coarse_scale = _coarse_match(reference, video_proxy[lower:upper], np)
        except ClipError as exc:
            failures.append({'recording_region_start': float(proposed), 'reason': str(exc)})
            continue
        anchors.append({'external_seconds': start + window / 2,
                        'video_seconds': audio_delay + (lower + found + count * coarse_scale / 2) / PROXY_RATE,
                        'correlation': correlation, 'alternative_correlation': alternative,
                        'polarity': polarity, 'window_seconds': window,
                        'coarse_clock_scale': coarse_scale})
    if len(anchors) < 3:
        detail = '; '.join(str(f['reason']) for f in failures[:2])
        raise ClipError('Automatic synchronization needs at least 3 unique non-silent anchors across the recording'
                        + (f' ({detail})' if detail else ''))
    x = np.array([row['external_seconds'] for row in anchors])
    y = np.array([row['video_seconds'] for row in anchors])
    slopes = [(y[j] - y[i]) / (x[j] - x[i]) for i in range(len(x)) for j in range(i + 1, len(x))
              if x[j] - x[i] > max(0.5, ext_duration * 0.15)]
    if not slopes:
        raise ClipError('Alignment anchors do not span enough of the recording')
    slope = float(np.median(slopes))
    intercept = float(np.median(y - slope * x))
    residuals = np.abs(y - (slope * x + intercept))
    keep = residuals <= MAX_RESIDUAL_SECONDS
    if int(np.sum(keep)) < max(3, len(anchors) - 1):
        raise ClipError('Automatic synchronization is not linear within 40 ms; recording may contain edits or discontinuities')
    xk, yk = x[keep], y[keep]
    if not (float(np.min(xk)) <= ext_duration * 0.25 and float(np.max(xk)) >= ext_duration * 0.75
            and bool(np.any((xk >= ext_duration * 0.30) & (xk <= ext_duration * 0.70)))):
        raise ClipError('Automatic alignment lacks verified anchors near the beginning, middle and end of the recording')
    matrix = np.column_stack((xk, np.ones(len(xk))))
    slope, intercept = [float(v) for v in np.linalg.lstsq(matrix, yk, rcond=None)[0]]
    if slope <= 0:
        raise ClipError('Automatic synchronization produced a non-positive clock ratio')
    scale = 1.0 / slope
    drift = (scale - 1.0) * 1e6
    if abs(drift) > MAX_DRIFT_PPM:
        raise ClipError(f'Estimated drift {drift:.2f} ppm exceeds supported range')
    kept, rejected = [], []
    for i, row in enumerate(anchors):
        row = dict(row)
        row['residual_seconds'] = float(y[i] - (slope * x[i] + intercept))
        (kept if bool(keep[i]) else rejected).append(row)
    if max(abs(m['residual_seconds']) for m in kept) > MAX_RESIDUAL_SECONDS:
        raise ClipError('Refitted synchronization residual exceeds 40 ms')
    offset_seconds = -intercept / slope
    if abs(offset_seconds) > duration + maximum + MAX_RESIDUAL_SECONDS:
        raise ClipError('Estimated external recording position falls outside the video timeline')
    return {'mode': 'auto-partial', 'offset_seconds': offset_seconds, 'drift_ppm': drift, 'scale': scale,
            'mapping': 'external_seconds = scale * video_seconds + offset_seconds',
            'measurements': kept, 'rejected_measurements': rejected, 'unmatched_regions': failures,
            'video_audio_start_offset_seconds': audio_delay, 'proxy_sample_rate': PROXY_RATE,
            'max_residual_seconds': max(abs(v['residual_seconds']) for v in kept),
            'verification': 'sampled signal alignment along this recording; not full semantic or listening verification'}


def _fit(measurements, duration, np):
    if len(measurements) < 3:
        raise ClipError('Automatic synchronization needs at least 3 unique non-silent anchors across the recording; use explicit manual mapping')
    x = np.array([m['video_seconds'] for m in measurements])
    y = np.array([m['external_seconds'] for m in measurements])
    slopes = [(y[j] - y[i]) / (x[j] - x[i]) for i in range(len(x)) for j in range(i + 1, len(x))
              if x[j] - x[i] > max(0.5, duration * 0.15)]
    if not slopes:
        raise ClipError('Alignment anchors do not span enough of the recording')
    slope = float(np.median(slopes))
    offset = float(np.median(y - slope * x))
    residuals = np.abs(y - (slope * x + offset))
    keep = residuals <= MAX_RESIDUAL_SECONDS
    if int(np.sum(keep)) < max(3, len(measurements) - 1):
        raise ClipError('Automatic synchronization is not linear within 40 ms; recording may contain edits or discontinuities')
    xk, yk = x[keep], y[keep]
    if not (float(np.min(xk)) <= duration * 0.25 and float(np.max(xk)) >= duration * 0.75
            and bool(np.any((xk >= duration * 0.30) & (xk <= duration * 0.70)))):
        raise ClipError('Automatic alignment lacks verified anchors near the beginning, middle and end')
    matrix = np.column_stack((xk, np.ones(len(xk))))
    slope, offset = [float(v) for v in np.linalg.lstsq(matrix, yk, rcond=None)[0]]
    drift = (slope - 1.0) * 1e6
    if abs(drift) > MAX_DRIFT_PPM:
        raise ClipError(f'Estimated drift {drift:.2f} ppm exceeds supported range')
    kept, rejected = [], []
    for i, row in enumerate(measurements):
        row = dict(row)
        row['residual_seconds'] = float(y[i] - (slope * x[i] + offset))
        (kept if bool(keep[i]) else rejected).append(row)
    if max(abs(m['residual_seconds']) for m in kept) > MAX_RESIDUAL_SECONDS:
        raise ClipError('Refitted synchronization residual exceeds 40 ms')
    return slope, offset, kept, rejected


def _automatic_sync(context, audio, work, ffmpeg, maximum):
    try:
        import numpy as np
    except ImportError as exc:
        raise ClipError('Automatic audio alignment needs existing numpy; use external_audio.sync.mode=manual with measured offset/drift. No dependency was installed.') from exc
    info = context['source_info']
    original = _stream(info, 'audio')
    if original is None:
        raise ClipError('Automatic alignment requires the video original audio; use explicit manual mapping for a silent video')
    duration = float(context['duration'])
    if duration < 6:
        raise ClipError('Automatic alignment requires at least 6 seconds; use manual mapping for short clips')
    source = context['job']['video']
    video_proxy = _read_proxy(_proxy(ffmpeg, source, work, 'video-proxy'), np)
    external = _read_proxy(_proxy(ffmpeg, audio, work, 'external-proxy'), np)
    video_origin = _start(_stream(info, 'video'), float(info.get('format', {}).get('start_time', 0)))
    audio_delay = _start(original, video_origin) - video_origin
    window = min(2.0, duration / 12.0)
    count = round(window * PROXY_RATE)
    anchors, failures = [], []
    for proposed in np.linspace(duration * 0.08, duration * 0.92 - window, 7):
        # Select a high-energy nearby window rather than trusting a silence-prone
        # fixed timestamp. Each candidate remains in its own timeline region.
        candidates = []
        for shift in (0.0, -window * 0.6, window * 0.6):
            start = float(proposed + shift)
            i = round((start - audio_delay) * PROXY_RATE)
            if start >= 0 and start + window <= duration and 0 <= i <= len(video_proxy) - count:
                reference = video_proxy[i:i + count]
                candidates.append((float(np.mean(reference * reference)), start, reference))
        accepted = False
        for _, start, reference in sorted(candidates, key=lambda v: v[0], reverse=True):
            # maximum bounds the intercept at video zero. Clock drift can move
            # an anchor farther away later in a long recording, in either
            # direction; include the whole allowed window-time envelope.
            drift_margin = (start + window) * MAX_DRIFT_PPM / 1e6
            lower = max(0, math.floor((start - maximum - drift_margin) * PROXY_RATE))
            upper = min(len(external), math.ceil((start + maximum + drift_margin + window) * PROXY_RATE))
            if upper - lower < count:
                continue
            try:
                found, correlation, alternative, polarity, coarse_scale = _coarse_match(reference, external[lower:upper], np)
                anchors.append({'video_seconds': start + window / 2,
                                'external_seconds': (lower + found) / PROXY_RATE + coarse_scale * window / 2,
                                'correlation': correlation, 'alternative_correlation': alternative,
                                'polarity': polarity, 'window_seconds': window,
                                'coarse_clock_scale': coarse_scale})
                accepted = True
                break
            except ClipError as exc:
                last = str(exc)
        if not accepted:
            failures.append({'video_region_start': float(proposed), 'reason': locals().get('last', 'No overlapping proxy samples')})
    slope, offset, kept, rejected = _fit(anchors, duration, np)
    refined = []
    for row in kept:
        center = row['video_seconds']
        start = center - window / 2
        i = round((start - audio_delay) * PROXY_RATE)
        reference = video_proxy[i:i + count]
        margin = 0.08
        # Resample the external search region using the estimated recording clock
        # before the final local correlation, eliminating within-window drift.
        first = offset + slope * (start - margin)
        size = count + round(2 * margin * PROXY_RATE)
        positions = first * PROXY_RATE + slope * np.arange(size)
        if positions[0] < 0 or positions[-1] >= len(external) - 1:
            raise ClipError('Refinement window extends outside the external recording')
        lo = int(math.floor(float(positions[0])))
        hi = int(math.ceil(float(positions[-1]))) + 1
        search = np.interp(positions, np.arange(lo, hi), external[lo:hi])
        found, correlation, _, polarity = _match(reference, search, np, ambiguity=False)
        refined.append({'video_seconds': center,
                        'external_seconds': first + slope * (found / PROXY_RATE + window / 2),
                        'correlation': correlation, 'polarity': polarity, 'window_seconds': window})
    slope, offset, kept, extra_rejected = _fit(refined, duration, np)
    if abs(offset) > maximum + MAX_RESIDUAL_SECONDS:
        raise ClipError('Estimated external recording offset exceeds max_offset_seconds')
    return {'mode': 'auto', 'offset_seconds': offset, 'drift_ppm': (slope - 1) * 1e6,
            'scale': slope, 'mapping': 'external_seconds = scale * video_seconds + offset_seconds',
            'measurements': kept, 'rejected_measurements': rejected + extra_rejected,
            'unmatched_regions': failures, 'video_audio_start_offset_seconds': audio_delay,
            'proxy_sample_rate': PROXY_RATE, 'max_residual_seconds': max(abs(v['residual_seconds']) for v in kept),
            'verification': 'sampled signal alignment at beginning, middle and end; not full semantic or listening verification'}


def _coverage(sync, external_duration, video_duration):
    start = sync['offset_seconds']
    end = start + sync['scale'] * video_duration
    missing_head = max(0.0, -start / sync['scale'])
    missing_tail = max(0.0, (end - external_duration) / sync['scale'])
    if max(missing_head, missing_tail) > EDGE_ALLOWANCE_SECONDS + 1e-9:
        raise ClipError(f'External recording does not cover the video: missing head {missing_head:.3f}s, tail {missing_tail:.3f}s; provide a complete recording or revise the timeline')
    return {'external_duration_seconds': external_duration,
            'requested_external_start_seconds': start, 'requested_external_end_seconds': end,
            'missing_head_seconds': missing_head, 'missing_tail_seconds': missing_tail,
            'edge_allowance_seconds': EDGE_ALLOWANCE_SECONDS,
            'note': 'Only explicitly measured edge deficits <=0.1s may be padded; no internal edits or large missing sections are synthesized.'}


def _pcm_frames(info):
    audio = _stream(info, 'audio')
    if audio is None:
        raise ClipError('Prepared audio stream is missing')
    try:
        rate = int(audio['sample_rate'])
        frames = round(float(audio['duration_ts']) * float(Fraction(audio['time_base'])) * rate)
    except (KeyError, ValueError, TypeError, ZeroDivisionError) as exc:
        raise ClipError('Prepared PCM has no exact sample-duration metadata') from exc
    return frames, rate, int(audio.get('channels', 0)), audio.get('codec_name')


def _loudness(ffmpeg, audio, work, label):
    _, stderr, _ = _run(ffmpeg, ['-i', audio, '-map', '0:a:0', '-vn', '-af',
                               'ebur128=peak=true:framelog=verbose', '-f', 'null',
                               'NUL' if os.name == 'nt' else '/dev/null'], work, label)
    section = stderr.read_text(encoding='utf-8', errors='replace').rsplit('Summary:', 1)[-1]
    result = {}
    for key, pattern in {'integrated_lufs': r'\bI:\s*([-+\w.]+)\s*LUFS',
                         'loudness_range_lu': r'\bLRA:\s*([-+\w.]+)\s*LU',
                         'true_peak_dbtp': r'Peak:\s*([-+\w.]+)\s*dBFS'}.items():
        match = re.search(pattern, section)
        if not match:
            raise ClipError(f'Missing independent loudness result {key}: {stderr}')
        value = float(match.group(1))
        result[key] = value if math.isfinite(value) else None
    return result


def _multi_coverage(sync, external_duration, video_duration):
    scale = float(sync['scale'])
    offset = float(sync['offset_seconds'])
    start = max(0.0, -offset / scale)
    end = min(video_duration, (external_duration - offset) / scale)
    if end <= start + 0.05:
        raise ClipError('A recording has no positive verified overlap with the video timeline')
    return {'video_start_seconds': start, 'video_end_seconds': end,
            'external_duration_seconds': external_duration,
            'external_start_seconds': max(0.0, offset + scale * start),
            'external_end_seconds': min(external_duration, offset + scale * end)}


def _multi_segment(ffmpeg, source, output, *, video_start, video_end, sync=None, channels=2,
                   video_source=False, work=None, label='segment'):
    if video_source:
        filters = (f'asetpts=PTS-STARTPTS,atrim=start={video_start:.9f}:end={video_end:.9f},'
                   f'asetpts=PTS-STARTPTS,aresample={RATE}')
    else:
        scale = float(sync['scale'])
        ext_start = float(sync['offset_seconds']) + scale * video_start
        ext_end = float(sync['offset_seconds']) + scale * video_end
        if ext_start < -1e-5 or ext_end <= ext_start:
            raise ClipError('Invalid mapped recording segment')
        corrected_rate = max(1, round(RATE * scale))
        filters = (f'asetpts=PTS-STARTPTS,atrim=start={max(0.0, ext_start):.9f}:end={ext_end:.9f},'
                   f'asetpts=PTS-STARTPTS,aresample={RATE},asetrate={corrected_rate},'
                   f'aresample={RATE},asetpts=PTS-STARTPTS')
    _run(ffmpeg, ['-i', source, '-map', '0:a:0', '-vn', '-af', filters,
                   '-ar', str(RATE), '-ac', '2', '-c:a', 'pcm_s24le', '-rf64', 'auto', output],
          work, label)


def _prepare_multi_external_audio(context, recordings, work, marker, identity, signature, ffmpeg, ffprobe):
    duration = float(context['duration'])
    if not any(s.get('codec_type') == 'audio' for s in context['source_info'].get('streams', [])):
        raise ClipError('Multi-source synchronization requires the original video audio for signal matching')
    reports, records = [], []
    maximum = 3600.0
    for index, recording in enumerate(recordings, 1):
        source_work = work / f'recording-{index:03d}'
        source_work.mkdir(parents=True, exist_ok=True)
        info = probe_media(recording, ffprobe, source_work / 'logs')
        ext_duration = _duration(info)
        sync = _automatic_sync_recording(context, str(recording), ext_duration, source_work, ffmpeg, maximum)
        sync['coverage'] = _multi_coverage(sync, ext_duration, duration)
        channels = int(_stream(info, 'audio').get('channels', 0))
        if channels not in {1, 2}:
            raise ClipError(f'External recording {recording} must be mono or stereo')
        records.append({'path': recording, 'info': info, 'duration': ext_duration, 'sync': sync})
        reports.append({'index': index, 'file': recording.name, 'sync': sync})
    boundaries = {0.0, duration}
    for row in records:
        c = row['sync']['coverage']
        boundaries.update((c['video_start_seconds'], c['video_end_seconds']))
    points = sorted(boundaries)
    segment_dir = work / 'segments'
    segment_dir.mkdir(parents=True, exist_ok=True)
    segment_paths = []
    segment_report = []
    for number, (start, end) in enumerate(zip(points, points[1:]), 1):
        if end - start < 0.001:
            continue
        chosen = next((row for row in records
                       if row['sync']['coverage']['video_start_seconds'] <= (start + end) / 2 <= row['sync']['coverage']['video_end_seconds']), None)
        output = segment_dir / f'{number:04d}.wav'
        if chosen is None:
            _multi_segment(ffmpeg, str(context['job']['video']), output, video_start=start, video_end=end,
                           video_source=True, work=work, label=f'video-gap-{number:04d}')
            source_name = 'video-original-audio'
        else:
            _multi_segment(ffmpeg, str(chosen['path']), output, video_start=start, video_end=end,
                           sync=chosen['sync'], channels=2, work=work, label=f'external-{number:04d}')
            source_name = chosen['path'].name
        segment_paths.append(output)
        segment_report.append({'start': start, 'end': end, 'source': source_name})
    if not segment_paths:
        raise ClipError('No audio segments were produced for multi-source alignment')
    concat_list = work / 'segments.txt'
    concat_list.write_text(''.join("file '" + p.as_posix().replace("'", "'\\\\''") + "'\n" for p in segment_paths), encoding='utf-8')
    raw = work / 'aligned-multi-48k24bit.wav'
    _run(ffmpeg, ['-f', 'concat', '-safe', '0', '-i', concat_list, '-map', '0:a:0',
                   '-ar', str(RATE), '-ac', '2', '-c:a', 'pcm_s24le', '-rf64', 'auto', raw], work, 'concat-multi')
    n = round(duration * RATE)
    final = work / 'optimized-aligned-48k24bit.wav'
    filters = f'aresample={RATE},apad,atrim=end_sample={n},asetpts=PTS-STARTPTS'
    _run(ffmpeg, ['-i', raw, '-map', '0:a:0', '-vn', '-af', filters, '-map_metadata', '-1',
                   '-ar', str(RATE), '-ac', '2', '-c:a', 'pcm_s24le', '-rf64', 'auto', final], work, 'render-multi')
    final_info = probe_media(final, ffprobe, work / 'logs')
    if _pcm_frames(final_info) != (n, RATE, 2, 'pcm_s24le'):
        raise ClipError('Multi-source optimized recording has an unexpected sample count or format')
    if fingerprint(Path(context['job']['video'])) != identity['source'] or any(
            fingerprint(path) != expected for path, expected in zip(recordings, identity['external_audio'], strict=True)):
        raise ClipError('Original video or recording changed during multi-source processing; no reusable completion marker written')
    result_sync = {'mode': 'multi-auto', 'mapping': 'each recording independently signal-aligned; original video audio fills gaps',
                   'sources': reports, 'segments': segment_report,
                   'verification': 'each source sampled at beginning, middle and end where available; no listening verification'}
    report_path = work / 'audio-report.json'
    result = {'path': str(final), 'fingerprint': fingerprint(final), 'sync': result_sync,
              'duration': n / RATE, 'report_path': str(report_path), 'sample_rate': RATE,
              'channels': 2, 'frames': n, 'bits_per_sample': 24}
    report = {'completed': True, 'identity': identity, 'result': result,
              'verification': {'full_final_decode': True, 'exact_frames': n,
                               'input_sampled_fingerprints_unchanged': True,
                               'source_count': len(records)},
              'limitations': ['No actual listening verification or guarantee of identical timbre.',
                              'Overlapping verified sources use the first source in job order.',
                              'Internal source edits outside sampled windows can remain undetected.']}
    write_json(report_path, report)
    write_json(marker, {'signature': signature, 'result': result})
    return {**result, 'reused': False}


def prepare_external_audio(context):
    """Return a cached/created 48k24-bit recording on the video-relative timeline.

    Legacy single-recording jobs retain their existing mapping convention:
    external_seconds = scale * video_seconds + offset_seconds. New multi-source
    jobs are independently signal-aligned and use original video audio for gaps.
    """
    job = context['job']
    config = job.get('external_audio')
    if not isinstance(config, dict):
        raise ClipError('external_audio must be an object')
    multi = config.get('paths') is not None
    if multi:
        if 'path' in config:
            raise ClipError('Use external_audio.paths for multi-source jobs; do not mix path and paths')
        raw_paths = config.get('paths')
        if not isinstance(raw_paths, list) or not raw_paths or any(not isinstance(v, str) or not v for v in raw_paths):
            raise ClipError('external_audio.paths must be a non-empty list of absolute recording paths')
        recordings = [Path(v).expanduser().resolve(strict=True) for v in raw_paths]
        if any(not p.is_absolute() for p in recordings) or len({str(p).casefold() for p in recordings}) != len(recordings):
            raise ClipError('external_audio.paths must contain unique absolute paths')
        settings = {'mode': 'multi-auto', 'alignment': 'independent signal match; no manual calibration'}
    else:
        if not config.get('path'):
            raise ClipError('external_audio.path must name an existing recording')
        recordings = [Path(config['path']).expanduser().resolve(strict=True)]
        settings = _sync_settings(job)
    video = Path(job['video']).expanduser().resolve(strict=True)
    duration = _number(context['duration'], 'Video duration')
    if duration <= 0:
        raise ClipError('Video duration must be positive')
    work = Path(context['work']).resolve() / 'external-audio'
    marker = work / 'complete.json'
    ffmpeg = tool_path(job['tools']['ffmpeg'])
    ffprobe = tool_path(job['tools']['ffprobe'])
    source_fp = fingerprint(video)
    audio_fps = [fingerprint(path) for path in recordings]
    external_identity = audio_fps if multi else audio_fps[0]
    if source_fp != context['identity']['source']:
        raise ClipError('Video source changed before external audio preparation')
    identity = {'implementation': IMPLEMENTATION, 'code_sha256': full_sha256(__file__),
                'source': source_fp, 'external_audio': external_identity, 'sync': settings,
                'video_duration': duration, 'source_info': context['source_info'],
                'ffmpeg': fingerprint(ffmpeg), 'ffprobe': fingerprint(ffprobe)}
    signature = json_hash(identity)
    if marker.is_file():
        cache = read_json(marker)
        if cache.get('signature') != signature:
            raise ClipError('External audio cache belongs to different inputs/settings; retain it and use a new output_dir')
        result = cache.get('result', {})
        path = Path(result.get('path', ''))
        if path.parent != work or not path.is_file() or fingerprint(path) != result.get('fingerprint'):
            raise ClipError('Prepared external audio changed or is missing; retain it and use a new output_dir')
        if fingerprint(video) != source_fp or [fingerprint(p) for p in recordings] != audio_fps:
            raise ClipError('Input changed while checking the external audio cache')
        return {**result, 'reused': True}
    if work.exists() and any(work.iterdir()):
        raise ClipError('Incomplete external audio artifacts retained; use a new output_dir instead of overwriting them')
    work.mkdir(parents=True, exist_ok=True)
    write_json(work / 'identity.json', {'signature': signature, 'identity': identity})
    if multi:
        return _prepare_multi_external_audio(context, recordings, work, marker, identity, signature, ffmpeg, ffprobe)
    audio = recordings[0]
    audio_fp = audio_fps[0]
    info = probe_media(audio, ffprobe, work / 'logs')
    external_duration = _duration(info)
    channels = int(_stream(info, 'audio').get('channels', 0))
    if channels not in {1, 2}:
        raise ClipError('External recording must be mono or stereo; multichannel downmix needs an explicit plan')
    if settings['mode'] == 'auto':
        sync = _automatic_sync(context, audio, work, ffmpeg, settings['max_offset_seconds'])
    else:
        sync = {'mode': 'manual', 'offset_seconds': settings['offset_seconds'],
                'drift_ppm': settings['drift_ppm'], 'scale': 1 + settings['drift_ppm'] / 1e6,
                'mapping': 'external_seconds = scale * video_seconds + offset_seconds',
                'measurements': [], 'calibration_source': settings['calibration_source'],
                'verification': 'manual parameters come from job calibration_source; not independently signal-verified'}
    coverage = _coverage(sync, external_duration, duration)
    sync['coverage'] = coverage
    n = round(duration * RATE)
    # A rational pair of integer sample rates avoids asetrate's 48k integer-rate
    # rounding (which could accumulate tens of ms of drift on a long recording).
    ratio = Fraction(sync['scale']).limit_denominator(384000)
    multiplier = max(1, math.ceil(RATE / ratio.denominator))
    input_rate, output_rate = ratio.denominator * multiplier, ratio.numerator * multiplier
    applied_scale = output_rate / input_rate
    clock_error = abs(applied_scale - sync['scale']) * duration
    if clock_error > 0.005:
        raise ClipError('Clock correction cannot be represented within 5 ms for this duration; use a more suitable calibrated recording')
    sync['applied_scale'] = applied_scale
    sync['sample_rate_ratio'] = {'input': input_rate, 'output': output_rate,
                                'maximum_accumulated_rounding_seconds': clock_error}
    sync['clock_correction_note'] = 'Sample-clock rate correction changes speed and pitch only by the measured drift; no artistic pitch or timbre shift is applied.'
    offset = sync['offset_seconds']
    align_filters = ['asetpts=PTS-STARTPTS']
    if offset > 0:
        align_filters += [f'atrim=start={offset:.12f}', 'asetpts=PTS-STARTPTS']
    align_filters += [f'aresample={input_rate}', f'asetrate={output_rate}', f'aresample={RATE}',
                      f'aformat=sample_rates={RATE}:channel_layouts={"mono" if channels == 1 else "stereo"}']
    if offset < 0:
        align_filters += [f'adelay=delays={round(-offset / applied_scale * RATE)}S:all=1']
    align_filters += [f'atrim=end_sample={n}', 'asetpts=PTS-STARTPTS']
    aligned = work / 'aligned-48k-float.wav'
    _run(ffmpeg, ['-i', audio, '-map', '0:a:0', '-vn', '-af', ','.join(align_filters),
                  '-map_metadata', '-1', '-ar', str(RATE), '-ac', str(channels),
                  '-c:a', 'pcm_f32le', '-rf64', 'auto', aligned], work, 'align-recording')
    aligned_frames, sr, ch, codec = _pcm_frames(probe_media(aligned, ffprobe, work / 'logs'))
    # Filter padding below is only for FFT latency/tail flushing and this already
    # measured edge allowance. A grossly truncated alignment cannot be padded.
    shortfall = n - aligned_frames
    allowed_shortfall = math.ceil((coverage['missing_tail_seconds'] + 0.002 + clock_error) * RATE)
    if sr != RATE or ch != channels or codec != 'pcm_f32le' or shortfall < 0 or shortfall > allowed_shortfall:
        raise ClipError(f'Aligned recording sample count is incomplete ({aligned_frames}/{n}); no large silent padding was applied')
    coverage['aligned_frames_before_filter_flush'] = aligned_frames
    coverage['tail_padding_samples'] = shortfall
    clean = work / 'cleaned-48k-float.wav'
    graph = (f'[0:a:0]aresample={RATE},apad=pad_dur=0.25,highpass=f=40:p=1,asplit=2[w0][d0];'
             '[w0]afftdn=nr=8:nf=-50:tn=0:gs=12[w];'
             '[d0]adelay=delays=1200S:all=1[d];'
             '[w][d]amix=inputs=2:duration=shortest:weights=0.8 0.2:normalize=0,'
             f'aformat=sample_rates={RATE}:channel_layouts={"mono" if channels == 1 else "stereo"},'
             f'atrim=start_sample=1200:end_sample={n + 1200},asetpts=PTS-STARTPTS[out]')
    _run(ffmpeg, ['-i', aligned, '-filter_complex', graph, '-map', '[out]', '-map_metadata', '-1',
                  '-ar', str(RATE), '-ac', str(channels), '-c:a', 'pcm_f32le', '-rf64', 'auto', clean], work, 'conservative-clean')
    if _pcm_frames(probe_media(clean, ffprobe, work / 'logs')) != (n, RATE, channels, 'pcm_f32le'):
        raise ClipError('Denoised recording does not preserve the complete video timeline')
    clean_loudness = _loudness(ffmpeg, clean, work, 'clean-loudness')
    measured_i = clean_loudness['integrated_lufs']
    gain = min(6.0, max(0.0, -16.4 - measured_i + 0.1)) if measured_i is not None else 0.0
    final = work / 'optimized-aligned-48k24bit.wav'
    peak_filters = (f'volume={gain:.9f}dB,aresample=192000,'
                    'alimiter=limit=0.749894209:attack=5:release=80:level=false:latency=true,aresample=48000')
    _run(ffmpeg, ['-i', clean, '-map', '0:a:0', '-vn', '-map_metadata', '-1', '-af', peak_filters,
                  '-ar', str(RATE), '-ac', str(channels), '-c:a', 'pcm_s24le', '-rf64', 'auto', final], work, 'render-optimized')
    final_info = probe_media(final, ffprobe, work / 'logs')
    if _pcm_frames(final_info) != (n, RATE, channels, 'pcm_s24le'):
        raise ClipError('Final optimized recording has an unexpected sample count or format')
    loudness = _loudness(ffmpeg, final, work, 'independent-final-full-decode')
    if loudness['true_peak_dbtp'] is not None and loudness['true_peak_dbtp'] > -1.0:
        raise ClipError('Final independent true peak exceeds -1 dBTP')
    if fingerprint(video) != source_fp or fingerprint(audio) != audio_fp:
        raise ClipError('Original video or recording changed during processing; no reusable completion marker written')
    report_path = work / 'audio-report.json'
    result = {'path': str(final), 'fingerprint': fingerprint(final), 'sync': sync,
              'loudness': loudness, 'duration': n / RATE, 'report_path': str(report_path),
              'sample_rate': RATE, 'channels': channels, 'frames': n, 'bits_per_sample': 24}
    report = {'completed': True, 'identity': identity, 'result': result,
              'processing': {'align_filters': ','.join(align_filters), 'clean_graph': graph,
                             'clean_loudness': clean_loudness, 'fixed_gain_db': gain,
                             'final_filters': peak_filters, 'continuous_compression': False,
                             'noise_gate': False, 'reverb': False, 'speaker_separation': False,
                             'role_priority': 'preserve natural host timbre on mixed audio'},
              'verification': {'full_final_decode': True, 'exact_frames': n,
                               'input_sampled_fingerprints_unchanged': True,
                               'identity_check_is_full_file_hash': False},
              'limitations': ['No actual listening verification or guarantee of identical timbre.',
                              'Automatic synchronization samples multiple windows; internal edits outside those windows can remain undetected.',
                              'Mixed host/audience voices receive the same conservative processing; original clipping and codec losses cannot be guaranteed repaired.',
                              'A broad natural loudness range is retained; integrated loudness is measured, not forced into an acceptance target.']}
    write_json(report_path, report)
    write_json(marker, {'signature': signature, 'result': result})
    return {**result, 'reused': False}
