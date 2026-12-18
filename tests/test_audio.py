"""External-recording alignment/optimization tests using retained synthetic media."""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import math
import shutil
import sys
import unittest
from unittest.mock import patch
import uuid
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from common import ClipError, fingerprint, probe_media, run_command
from audio import prepare_external_audio, _automatic_sync, _coverage, _match
from media import export_clip

try:
    import numpy as np
except ImportError:
    np = None

WORKSPACE = ROOT.parent.parent
BIN = WORKSPACE / 'motion-render-test' / 'ffmpeg' / 'ffmpeg-9.1-essentials_build' / 'bin'
FFMPEG = shutil.which('ffmpeg') or str(BIN / 'ffmpeg.exe')
FFPROBE = shutil.which('ffprobe') or str(BIN / 'ffprobe.exe')


def write_wave(path, values, rate=48000):
    values = np.asarray(values)
    channels = values.shape[1] if values.ndim == 2 else 1
    with wave.open(str(path), 'wb') as stream:
        stream.setnchannels(channels)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes(np.clip(np.rint(values * 32767), -32768, 32767).astype('<i2').tobytes())


def write_pcm24(path, values, rate=48000):
    """Write a signed little-endian 24-bit WAV fixture without reading it back via wave."""
    values = np.asarray(values, dtype=np.float64)
    channels = values.shape[1] if values.ndim == 2 else 1
    samples = np.clip(np.rint(values * 8388607), -8388608, 8388607).astype(np.int32).reshape(-1)
    raw = np.empty(samples.size * 3, dtype=np.uint8)
    raw[0::3] = samples & 0xff
    raw[1::3] = (samples >> 8) & 0xff
    raw[2::3] = (samples >> 16) & 0xff
    with wave.open(str(path), 'wb') as stream:
        stream.setnchannels(channels)
        stream.setsampwidth(3)
        stream.setframerate(rate)
        stream.writeframes(raw.tobytes())


def read_pcm24(path, start, length, rate=48000):
    """Decode a raw s24le sample through FFmpeg; never use wave's 24-bit reader."""
    path = Path(path)
    info = probe_media(path, FFPROBE, path.parent / 'sample-probe-logs')
    audio = next(stream for stream in info['streams'] if stream.get('codec_type') == 'audio')
    channels = int(audio['channels'])
    target = path.parent / ('decoded-' + uuid.uuid4().hex + '.s24le')
    run_command([FFMPEG, '-nostdin', '-hide_banner', '-v', 'error', '-n',
                 '-i', str(path), '-ss', str(start), '-t', str(length),
                 '-map', '0:a:0', '-vn', '-ac', str(channels), '-ar', str(rate),
                 '-c:a', 'pcm_s24le', '-f', 's24le', str(target)],
                path.parent / 'sample-decode-logs', 'decode-sample')
    raw = target.read_bytes()
    usable = (len(raw) // (3 * channels)) * (3 * channels)
    if usable <= 0:
        return np.empty(0, dtype=np.float64)
    a = np.frombuffer(raw[:usable], dtype=np.uint8).reshape(-1, 3)
    n = a[:, 0].astype(np.int32) | (a[:, 1].astype(np.int32) << 8) | (a[:, 2].astype(np.int32) << 16)
    signed = (n ^ 0x800000) - 0x800000
    return signed.reshape(-1, channels).mean(axis=1) / 8388608.0


def pcm_facts(path, logs):
    """Independently derive exact PCM frames and format from FFprobe metadata."""
    info = probe_media(path, FFPROBE, logs)
    audio = next(stream for stream in info['streams'] if stream.get('codec_type') == 'audio')
    rate = int(audio['sample_rate'])
    frames = round(float(audio['duration_ts']) * float(Fraction(audio['time_base'])) * rate)
    return frames, rate, int(audio['channels']), audio['codec_name']


class CoverageArithmeticTests(unittest.TestCase):
    """Coverage validation is pure arithmetic and intentionally has no media gate."""

    def test_small_edge_allowance_is_explicit(self):
        sync = {'scale': 1.0, 'offset_seconds': -0.03}
        report = _coverage(sync, 9.94, 10.0)
        self.assertAlmostEqual(report['missing_head_seconds'], 0.03)
        self.assertAlmostEqual(report['missing_tail_seconds'], 0.03)
        with self.assertRaisesRegex(ClipError, 'does not cover'):
            _coverage({'scale': 1.0, 'offset_seconds': -0.2}, 10, 10)


@unittest.skipUnless(np is not None, 'Existing numpy required; no installation attempted')
class SignalAlgorithmTests(unittest.TestCase):
    """Signal-only checks need numpy but do not require FFmpeg binaries."""

    def test_periodic_signal_has_no_unique_offset(self):
        rate = 4000
        periodic = np.sin(np.arange(12000) * (2 * np.pi * 220 / rate)) * 0.2
        with self.assertRaisesRegex(ClipError, 'Ambiguous|Periodic'):
            _match(periodic[:4000], periodic, np)


@unittest.skipUnless(np is not None, 'Existing numpy required; no installation attempted')
class AutomaticSyncAlgorithmTests(unittest.TestCase):
    """Exercise real _match/_fit with only proxy extraction replaced by memory arrays."""

    @staticmethod
    def bandlimited_nonperiodic(seconds, rate=4000, seed=120):
        rng = np.random.default_rng(seed)
        n = round(seconds * rate)
        base = rng.normal(size=n)
        spectrum = np.fft.rfft(base)
        frequencies = np.fft.rfftfreq(n, 1 / rate)
        spectrum *= ((frequencies > 130) & (frequencies < 900))
        signal = np.fft.irfft(spectrum, n)
        points = max(3, math.ceil(seconds * 5))
        envelope = np.interp(np.arange(n), np.linspace(0, n - 1, points),
                             rng.uniform(0.2, 1.0, points))
        signal *= envelope
        signal *= 0.28 / max(float(np.max(np.abs(signal))), 1e-12)
        return signal

    def test_six_hundred_second_drift_at_near_max_offset_uses_envelope(self):
        duration, rate, maximum, offset = 600.0, 4000, 0.15, 0.14
        video_proxy = self.bandlimited_nonperiodic(duration, rate, seed=551)
        contexts = []
        for drift_ppm in (1200.0, -1300.0):
            scale = 1.0 + drift_ppm / 1e6
            external_duration = offset + scale * duration + 0.35
            external_times = np.arange(round(external_duration * rate), dtype=np.float64) / rate
            video_times = np.arange(len(video_proxy), dtype=np.float64) / rate
            external_proxy = np.interp((external_times - offset) / scale, video_times,
                                       video_proxy, left=0.0, right=0.0)
            contexts.append((drift_ppm, scale, external_proxy))

        for drift_ppm, scale, external_proxy in contexts:
            proxies = {'video-proxy': video_proxy, 'external-proxy': external_proxy}

            def fake_proxy(_ffmpeg, _source, _work, label):
                return label

            def fake_read_proxy(path, _np):
                return proxies[path]

            context = {
                'job': {'video': 'in-memory-video'},
                'source_info': {'streams': [
                    {'codec_type': 'video', 'start_time': '0'},
                    {'codec_type': 'audio', 'start_time': '0'},
                ], 'format': {'start_time': '0'}},
                'duration': duration,
            }
            with patch('audio._proxy', side_effect=fake_proxy), \
                    patch('audio._read_proxy', side_effect=fake_read_proxy):
                result = _automatic_sync(context, 'in-memory-audio', Path('unused-work'), 'unused-ffmpeg', maximum)

            self.assertAlmostEqual(result['offset_seconds'], offset, delta=0.012)
            self.assertAlmostEqual(result['drift_ppm'], drift_ppm, delta=30.0)
            self.assertLessEqual(result['max_residual_seconds'], 0.040)
            anchors = sorted(result['measurements'], key=lambda row: row['video_seconds'])
            self.assertGreaterEqual(len(anchors), 3)
            first, middle, last = anchors[0], anchors[len(anchors) // 2], anchors[-1]
            self.assertLess(first['video_seconds'], duration * 0.20)
            self.assertGreater(middle['video_seconds'], duration * 0.40)
            self.assertLess(middle['video_seconds'], duration * 0.60)
            self.assertGreater(last['video_seconds'], duration * 0.80)
            for anchor in (first, middle, last):
                expected_external = offset + scale * anchor['video_seconds']
                self.assertAlmostEqual(anchor['external_seconds'], expected_external, delta=0.012)
                self.assertGreater(anchor['correlation'], 0.80)
                self.assertLessEqual(abs(anchor['residual_seconds']), 0.040)


@unittest.skipUnless(np is not None and Path(FFMPEG).is_file() and Path(FFPROBE).is_file(),
                     'Existing numpy and FFmpeg/FFprobe required; no installation attempted')
class ExternalAudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = ROOT / '.validation' / ('audio-' + uuid.uuid4().hex[:12])
        cls.root.mkdir(parents=True, exist_ok=False)
        print('Retained audio test artifacts: ' + str(cls.root), flush=True)

    def case(self, name):
        path = self.root / name
        path.mkdir()
        return path

    def signal(self, seconds, rate=48000, seed=120):
        rng = np.random.default_rng(seed)
        n = round(seconds * rate)
        base = rng.normal(size=n)
        spectrum = np.fft.rfft(base)
        f = np.fft.rfftfreq(n, 1 / rate)
        spectrum *= ((f > 130) & (f < 850))
        x = np.fft.irfft(spectrum, n)
        envelope = np.interp(np.arange(n), np.linspace(0, n - 1, max(3, math.ceil(seconds * 6))),
                             rng.uniform(0.15, 1.0, max(3, math.ceil(seconds * 6))))
        x *= envelope
        return x * (0.27 / max(np.max(np.abs(x)), 1e-12))

    def video(self, root, x, rate=48000, audio=True, origin=0):
        duration = len(x) / rate
        ref = root / 'reference.wav'
        write_wave(ref, x, rate)
        video = root / 'video.mp4'
        command = [FFMPEG, '-nostdin', '-hide_banner', '-v', 'error', '-n',
                   '-f', 'lavfi', '-i', f'color=c=navy:size=96x64:rate=25:duration={duration}']
        if audio:
            command += ['-i', str(ref), '-map', '0:v:0', '-map', '1:a:0']
        command += ['-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p']
        if audio:
            command += ['-c:a', 'aac', '-b:a', '96k']
        if origin:
            command += ['-output_ts_offset', str(origin)]
        command += [str(video)]
        run_command(command, root / 'fixture-logs', 'make-video')
        return video, probe_media(video, FFPROBE, root / 'fixture-logs')

    def context(self, root, video, info, recording, duration, mode='manual', offset=0, drift=0, max_offset=2.0):
        return {'job': {'video': str(video), 'external_audio': {'path': str(recording),
                        'sync': {'mode': mode, 'offset_seconds': offset, 'drift_ppm': drift,
                                 'max_offset_seconds': max_offset,
                                 'calibration_source': 'unit-test fixture measured values'}},
                        'tools': {'ffmpeg': FFMPEG, 'ffprobe': FFPROBE}},
                'work': root / 'private', 'duration': duration, 'source_info': info,
                'identity': {'source': fingerprint(video)}}

    def test_auto_encoded_video_offset_and_clock_drift_full_pipeline(self):
        root = self.case('auto-drift')
        rate, duration = 48000, 40.0
        x = self.signal(duration + 1, rate)
        video, info = self.video(root, x[:round(duration * rate)])
        offset, scale = 0.371, 1.000600
        u = np.arange(round((offset + scale * duration + 0.20) * rate)) / rate
        external = np.interp((u - offset) / scale * rate, np.arange(len(x)), x, left=0, right=0)
        recording = root / 'recording.wav'
        write_wave(recording, external, rate)
        context = self.context(root, video, info, recording, duration, mode='auto')
        result = prepare_external_audio(context)
        self.assertAlmostEqual(result['sync']['offset_seconds'], offset, delta=0.006)
        self.assertAlmostEqual(result['sync']['drift_ppm'], 600, delta=70)
        self.assertGreaterEqual(len(result['sync']['measurements']), 3)
        self.assertLessEqual(result['sync']['max_residual_seconds'], 0.040)
        self.assertEqual(result['frames'], round(duration * rate))
        self.assertEqual(result['channels'], 1)
        for t in [1.0, 20.0, 38.0]:
            y = read_pcm24(result['path'], t, 0.3)
            a = x[round(t * rate):round(t * rate) + len(y)]
            self.assertGreater(np.corrcoef(a, y)[0, 1], 0.88)
        again = prepare_external_audio(context)
        self.assertTrue(again['reused'])
        self.assertEqual(again['fingerprint'], result['fingerprint'])

    def test_manual_without_video_audio_preserves_frames_tail_and_cache(self):
        root = self.case('manual-no-source-audio')
        duration, rate, offset = 7.0, 48000, 0.25
        x = self.signal(duration + 0.7, rate)
        video, info = self.video(root, x[:round(duration * rate)], audio=False, origin=5)
        recording = root / 'recording.wav'
        stereo = np.column_stack((x, x * 0.8))
        write_wave(recording, stereo, rate)
        context = self.context(root, video, info, recording, duration, offset=offset)
        before_video, before_audio = fingerprint(video), fingerprint(recording)
        result = prepare_external_audio(context)
        self.assertEqual(result['frames'], round(duration * rate))
        self.assertEqual(result['channels'], 2)
        self.assertEqual(result['bits_per_sample'], 24)
        self.assertFalse(result['reused'])
        self.assertLessEqual(result['loudness']['true_peak_dbtp'], -1.0)
        self.assertEqual(pcm_facts(result['path'], root / 'independent-probe'),
                         (round(duration * rate), rate, 2, 'pcm_s24le'))
        for t in [0.2, 3.2, 6.6]:
            y = read_pcm24(result['path'], t, 0.2)
            a = x[round((t + offset) * rate):round((t + offset) * rate) + len(y)]
            self.assertGreater(np.corrcoef(a, y)[0, 1], 0.95)
        self.assertEqual(fingerprint(video), before_video)
        self.assertEqual(fingerprint(recording), before_audio)
        self.assertTrue(prepare_external_audio(context)['reused'])
        with open(result['path'], 'ab') as stream:
            stream.write(b'changed')
        with self.assertRaisesRegex(ClipError, 'changed or is missing'):
            prepare_external_audio(context)

    def test_prepare_stereo24_then_export_replaces_audio_with_waveform_and_duration(self):
        root = self.case('stereo24-export')
        duration, rate, offset = 8.0, 48000, 0.12
        left = self.signal(duration + 0.6, rate, seed=741)
        right = self.signal(duration + 0.6, rate, seed=742) * 0.72
        stereo = np.column_stack((left, right))
        video, info = self.video(root, left[:round(duration * rate)])
        recording = root / 'stereo24.wav'
        write_pcm24(recording, stereo, rate)
        self.assertEqual(pcm_facts(recording, root / 'input-probe'),
                         (len(stereo), rate, 2, 'pcm_s24le'))
        context = self.context(root, video, info, recording, duration, offset=offset)
        before_video, before_audio = fingerprint(video), fingerprint(recording)
        prepared = prepare_external_audio(context)
        self.assertEqual(pcm_facts(prepared['path'], root / 'prepared-probe'),
                         (round(duration * rate), rate, 2, 'pcm_s24le'))
        self.assertEqual(prepared['frames'], round(duration * rate))
        exported = export_clip(
            source=video, source_info=info,
            clip={'clip_id': 'C-STEREO24', 'stem': 'stereo24', 'start': 1.0, 'end': 4.0},
            ffmpeg=FFMPEG, ffprobe=FFPROBE, target_dir=root / 'delivery', work_dir=root / 'export-private',
            export_settings={'mode': 'accurate', 'preset': 'fast', 'crf': 18}, external_audio=prepared)
        self.assertTrue(exported['audio_replaced'])
        self.assertTrue(exported['reencoded'])
        self.assertEqual(exported['probe_facts']['audio']['channels'], 2)
        self.assertEqual(exported['probe_facts']['audio']['codec_name'], 'aac')
        self.assertAlmostEqual(exported['duration'], 3.0, delta=exported['precision_seconds'])
        self.assertAlmostEqual(float(exported['probe_facts']['audio']['duration']), exported['duration'], delta=0.1)
        expected = read_pcm24(prepared['path'], 1.0 + 0.45, 0.25)
        observed_start = exported['video_start_time'] + 0.45 - exported['audio_start_time']
        observed = read_pcm24(exported['file'], observed_start, 0.25)
        self.assertGreater(np.corrcoef(expected, observed)[0, 1], 0.78)
        self.assertEqual(fingerprint(video), before_video)
        self.assertEqual(fingerprint(recording), before_audio)

    def test_missing_coverage_refused_without_large_silent_padding(self):
        root = self.case('missing-coverage')
        x = self.signal(8)
        video, info = self.video(root, x)
        recording = root / 'recording.wav'
        write_wave(recording, x[:48000 * 6])
        context = self.context(root, video, info, recording, 8)
        with self.assertRaisesRegex(ClipError, 'does not cover'):
            prepare_external_audio(context)
        self.assertFalse((root / 'private' / 'external-audio' / 'optimized-aligned-48k24bit.wav').exists())
        # The rejected artifacts remain; a retry never overwrites them.
        with self.assertRaisesRegex(ClipError, 'Incomplete external audio'):
            prepare_external_audio(context)

    def test_silent_proxy_rejected(self):
        root = self.case('silent')
        x = np.zeros(48000 * 10)
        video, info = self.video(root, x)
        recording = root / 'recording.wav'
        write_wave(recording, x)
        context = self.context(root, video, info, recording, 10, mode='auto')
        work = root / 'proxy-work'
        with self.assertRaisesRegex(ClipError, 'at least 3'):
            _automatic_sync(context, recording, work, FFMPEG, 2)

    def test_multi_partial_recordings_auto_align_and_fill_gaps(self):
        root = self.case('multi-partial')
        rate, duration = 48000, 60.0
        x = self.signal(duration + 1, rate, seed=909)
        video, info = self.video(root, x[:round(duration * rate)])
        specs = [(5.0, 18.0, 0.85, 1.000200), (22.0, 44.0, -1.30, 1.0), (47.0, 58.0, 2.10, 0.999800)]
        paths = []
        for index, (v_start, v_end, shift, scale) in enumerate(specs, 1):
            u = np.arange(round((v_end - v_start - shift) * rate / scale)) / rate
            v = v_start + shift + scale * u
            signal = np.interp(v * rate, np.arange(len(x)), x, left=0, right=0)
            path = root / f'part-{index}.wav'
            write_wave(path, signal, rate)
            paths.append(str(path))
        context = {'job': {'video': str(video), 'external_audio': {'paths': paths},
                           'tools': {'ffmpeg': FFMPEG, 'ffprobe': FFPROBE}},
                   'work': root / 'private', 'duration': duration, 'source_info': info,
                   'identity': {'source': fingerprint(video)}}
        prepared = prepare_external_audio(context)
        self.assertEqual(prepared['sync']['mode'], 'multi-auto')
        self.assertEqual(len(prepared['sync']['sources']), 3)
        for source in prepared['sync']['sources']:
            self.assertLessEqual(source['sync']['max_residual_seconds'], 0.040)
        for t in (10.0, 30.0, 52.0, 20.0):
            y = read_pcm24(prepared['path'], t, 0.3)
            a = x[round(t * rate):round(t * rate) + len(y)]
            self.assertGreater(np.corrcoef(a, y)[0, 1], 0.80)

    def test_manual_sync_requires_calibration_source(self):
        from audio import _sync_settings
        with self.assertRaisesRegex(ClipError, 'calibration_source'):
            _sync_settings({'external_audio': {'path': 'rec.wav', 'sync': {
                'mode': 'manual', 'offset_seconds': 0.0, 'drift_ppm': 0.0}}})
        settings = _sync_settings({'external_audio': {'path': 'rec.wav', 'sync': {
            'mode': 'manual', 'offset_seconds': 0.25, 'drift_ppm': 600, 'calibration_source': '用户实测：剪辑软件对轨'}}})
        self.assertEqual(settings['calibration_source'], '用户实测：剪辑软件对轨')

    def test_unrelated_recording_rejected(self):
        root = self.case('unrelated')
        video, info = self.video(root, self.signal(12, seed=2))
        recording = root / 'recording.wav'
        write_wave(recording, self.signal(12, seed=3))
        context = self.context(root, video, info, recording, 12, mode='auto')
        with self.assertRaisesRegex(ClipError, 'at least 3'):
            _automatic_sync(context, recording, root / 'proxy-work', FFMPEG, 2)


if __name__ == '__main__':
    unittest.main(verbosity=2)
