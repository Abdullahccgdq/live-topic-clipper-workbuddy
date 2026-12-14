"""End-to-end CLI checks using a tiny, fictional synthetic source."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys
import unittest
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from common import ClipError, full_sha256, read_json, run_command, write_json, write_text
from clipper import description, display_time, subtitle_text

DEFAULT_BIN = ROOT.parent.parent / 'motion-render-test' / 'ffmpeg' / 'ffmpeg-9.1-essentials_build' / 'bin'
FFMPEG = os.environ.get('CLIPPER_FFMPEG') or shutil.which('ffmpeg') or str(DEFAULT_BIN / 'ffmpeg.exe')
FFPROBE = os.environ.get('CLIPPER_FFPROBE') or shutil.which('ffprobe') or str(DEFAULT_BIN / 'ffprobe.exe')


class SubtitleTests(unittest.TestCase):
    def test_clip_relative_srt_uses_real_words_when_present(self):
        transcript = {'segments': [{'start': 0, 'end': 4, 'text': '甲乙丙',
                                  'words': [{'start': 0, 'end': 1, 'text': '甲'},
                                            {'start': 1, 'end': 2, 'text': '乙'},
                                            {'start': 2, 'end': 4, 'text': '丙'}]}]}
        text = subtitle_text(transcript, 1, 2)
        self.assertIn('00:00:00,000 --> 00:00:01,000', text)
        self.assertIn('乙', text)
        self.assertNotIn('甲', text)
        self.assertNotIn('丙', text)

    def test_segment_without_words_is_not_fabricated(self):
        text = subtitle_text({'segments': [{'start': 1, 'end': 5, 'text': '整句内容'}]}, 2, 4)
        self.assertIn('00:00:00,000 --> 00:00:02,000', text)
        self.assertIn('整句内容', text)

    def test_no_transcript_interval_has_an_empty_srt(self):
        self.assertEqual(subtitle_text({'segments': []}, 1, 2), '')


class DescriptionTests(unittest.TestCase):
    def fixture(self):
        context = {'topics': [{'id': 'A', 'title': '外层话题'}, {'id': 'B', 'title': '内嵌话题'}],
                   'job': {'video': 'fictional-source.mp4', 'export': {'mode': 'copy'}},
                   'source_info': {'streams': [{'codec_type': 'video'}, {'codec_type': 'audio'}]}}
        plan = {'clips': [
            {'clip_id': 'C001', 'topic_id': 'A', 'stem': '001', 'start': 63.2, 'end': 123.7,
             'match_start': 65.0, 'next_topic_start': 123.7},
            {'clip_id': 'C002', 'topic_id': 'B', 'stem': '001', 'start': 80, 'end': 90,
             'match_start': 81, 'next_topic_start': 90},
            {'clip_id': 'C003', 'topic_id': 'A', 'stem': '002', 'start': 3601.2, 'end': 3663,
             'match_start': 3603, 'next_topic_start': None}]}
        completed = {'C001': {'actual_source_start': 60, 'actual_source_end': 125.4, 'duration': 65.6},
                     'C003': {'actual_source_start': 3599.8, 'actual_source_end': 3665.1, 'duration': 65.3}}
        return context, plan, completed

    def test_display_rounds_seconds_and_carries_minutes_and_hours(self):
        for value, expected in [(0, '0分0秒'), (9.4, '0分9秒'), (59.5, '1分0秒'),
                                (3599.5, '1小时0分0秒'), (3723.4, '1小时2分3秒')]:
            with self.subTest(seconds=value):
                self.assertEqual(display_time(value), expected)

    def test_concise_description_uses_actual_ranges_and_measured_duration(self):
        context, plan, completed = self.fixture()
        self.assertEqual(description(context, 'A', plan, completed),
                         '话题：外层话题\n原片：fictional-source.mp4\n片段数：2\n音轨来源：原视频音轨\n\n'
                         '片段 001\n原片起点：1分0秒\n原片终点：2分5秒\n片长：1分6秒\n\n'
                         '片段 002\n原片起点：1小时0分0秒\n原片终点：1小时1分5秒\n片长：1分5秒\n\n')

    def test_audio_source_distinguishes_original_external_and_silent(self):
        for streams, external, expected in [
                ([{'codec_type': 'audio'}], False, '原视频音轨'),
                ([{'codec_type': 'video'}], False, '无音轨'),
                ([{'codec_type': 'audio'}], True, '外部录音（full-recording.wav）'),
                ([{'codec_type': 'video'}], True, '外部录音（full-recording.wav）')]:
            with self.subTest(streams=streams, external=external):
                context, plan, completed = self.fixture()
                context['source_info']['streams'] = streams
                if external:
                    context['job']['external_audio'] = {'path': 'full-recording.wav'}
                self.assertEqual(description(context, 'A', plan, completed).splitlines()[3],
                                 '音轨来源：' + expected)

    def test_missing_measured_range_does_not_fall_back_to_plan(self):
        context, plan, completed = self.fixture()
        del completed['C001']['actual_source_start']
        with self.assertRaises(KeyError):
            description(context, 'A', plan, completed)


@unittest.skipUnless(Path(FFMPEG).is_file() and Path(FFPROBE).is_file(), 'Provide existing FFMPEG/FFPROBE paths')
class ControllerIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = ROOT / '.validation' / ('controller-' + uuid.uuid4().hex[:8])
        cls.work.mkdir(parents=True)
        cls.logs = cls.work / 'logs'
        cls.source = cls.work / 'fictional-source.mp4'
        run_command([FFMPEG, '-nostdin', '-hide_banner', '-v', 'error', '-n',
                     '-f', 'lavfi', '-i', 'testsrc2=size=160x90:rate=10:duration=36',
                     '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=48000:duration=36',
                     '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p',
                     '-c:a', 'aac', '-shortest', str(cls.source)], cls.logs, 'build-source')
        write_text(cls.work / 'topics.csv', 'id,title,content\nA,外层话题,A相关\nB,内嵌话题,B相关\nC,未出现话题,C相关\n')
        transcript = {'segments': [{'start': 1, 'end': 10, 'text': 'A 第一段开头'},
                                   {'start': 10, 'end': 14, 'text': 'A 中嵌入的 B'},
                                   {'start': 14, 'end': 26, 'text': '回到 A 并继续'},
                                   {'start': 26, 'end': 30, 'text': '不在话题表的独立话题'},
                                   {'start': 30, 'end': 36, 'text': 'A 第二次出现'}]}
        write_json(cls.work / 'transcript.json', transcript)

    def setup_job(self, suffix, mode=None, subtitles=None):
        out = self.work / suffix
        path = self.work / (suffix + '.job.json')
        data = {'schema_version': 2, 'project_id': 'Synthetic extraction test',
                'video': str(self.source), 'topics': str(self.work / 'topics.csv'),
                'output_dir': str(out), 'tools': {'ffmpeg': FFMPEG, 'ffprobe': FFPROBE},
                'transcript': str(self.work / 'transcript.json')}
        if subtitles is not None:
            data['subtitles'] = subtitles
        if mode is not None:
            data['export'] = {'mode': mode}
        write_json(path, data)
        return path, out

    def assert_subtitles_follow_actual_media(self, out):
        from common import clock, probe_media
        segments = read_json(self.work / 'transcript.json')['segments']
        records = [read_json(path)['result'] for path in (out / '.work').rglob('*.media.json')]
        self.assertTrue(records)
        for result in records:
            path = Path(result['file'])
            info = probe_media(path, FFPROBE, self.logs)
            video = next(s for s in info['streams'] if s.get('codec_type') == 'video')
            start, end = result['actual_source_start'], result['actual_source_end']
            offset = float(video['start_time'])
            expected = []
            for segment in segments:
                lower, upper = max(start, segment['start']), min(end, segment['end'])
                if lower < upper:
                    expected.append(f'{len(expected)+1}\n{clock(lower-start+offset, True)} --> {clock(upper-start+offset, True)}\n{segment["text"]}')
            self.assertEqual(path.with_suffix('.srt').read_text(encoding='utf-8'), '\n\n'.join(expected)+'\n')
        return records

    def command(self, *arguments):
        stdout, stderr, _ = run_command([sys.executable, '-B', str(ROOT / 'scripts/clipper.py'), *map(str, arguments)], self.logs, 'cli-' + str(arguments[0]))
        events = [json.loads(line) for line in stdout.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
        self.assertEqual(stderr.stat().st_size, 0)
        return events

    def test_nested_multiple_topic_delivery_and_resume(self):
        job, out = self.setup_job('nested', subtitles=True)
        prepared = self.command('prepare', '--job', job)[-1]
        self.assertEqual(prepared['source_duration'], 36)
        context = self.command('context', '--job', job, '--at', '21')[-1]
        self.assertEqual(context['preceding_window'], {'start': 1, 'end': 21})
        plan = {'schema_version': 2, 'run_id': prepared['run_id'], 'clips': [
            {'topic_id': 'A', 'match_start': 21, 'start': 1, 'next_topic_start': 26},
            {'topic_id': 'B', 'match_start': 11, 'start': 10, 'next_topic_start': 14},
            {'topic_id': 'A', 'match_start': 31, 'start': 30, 'next_topic_start': None}],
            'not_found_topic_ids': ['C']}
        plan_path = self.work / 'nested.plan.json'
        write_json(plan_path, plan)
        completed = self.command('export', '--job', job, '--plan', plan_path)[-1]
        self.assertEqual((completed['topics'], completed['clips']), (2, 3))
        delivery = out / '交付'
        names = {p.relative_to(delivery).as_posix() for p in delivery.rglob('*') if p.is_file()}
        self.assertEqual(names, {'A_外层话题/说明.txt', 'A_外层话题/外层话题_001.mov', 'A_外层话题/外层话题_001.srt',
                                 'A_外层话题/外层话题_002.mov', 'A_外层话题/外层话题_002.srt',
                                 'B_内嵌话题/说明.txt', 'B_内嵌话题/内嵌话题.mov', 'B_内嵌话题/内嵌话题.srt'})
        a = (delivery / 'A_外层话题/说明.txt').read_text(encoding='utf-8')
        b = (delivery / 'B_内嵌话题/说明.txt').read_text(encoding='utf-8')
        self.assertEqual(a.splitlines()[:4], ['话题：外层话题', '原片：fictional-source.mp4',
                                             '片段数：2', '音轨来源：原视频音轨'])
        self.assertEqual(b.splitlines()[:4], ['话题：内嵌话题', '原片：fictional-source.mp4',
                                             '片段数：1', '音轨来源：原视频音轨'])
        self.assertEqual([line for line in a.splitlines() if line.startswith('片段 ')],
                         ['片段 001', '片段 002'])
        for text in (a, b):
            for removed in ('匹配点', '选定', '包含该话题片段', '本段包含在', '降噪', '听校'):
                self.assertNotIn(removed, text)
            self.assertNotRegex(text, r'\d+:\d+:\d+|\d+\.\d+秒')
        self.assertIn('A 中嵌入的 B', (delivery / 'A_外层话题/外层话题_001.srt').read_text(encoding='utf-8'))
        self.assertIn('A 中嵌入的 B', (delivery / 'B_内嵌话题/内嵌话题.srt').read_text(encoding='utf-8'))
        # Copy mode can include lead-in before the first spoken segment. Check
        # every cue against the independently probed playback origin and actual
        # source range instead of forcing the first cue to playback zero.
        records = self.assert_subtitles_follow_actual_media(out)
        self.assertTrue(all(not result['reencoded'] for result in records))
        outer = next(result for result in records if Path(result['file']).relative_to(delivery).as_posix() == 'A_外层话题/外层话题_001.mov')
        self.assertLess(outer['actual_source_start'], outer['requested_start'])
        self.assertGreater(outer['actual_source_end'], outer['requested_end'])
        before = {str(p): full_sha256(p) for p in delivery.rglob('*.mov')}
        self.command('export', '--job', job, '--plan', plan_path)
        self.assertEqual(before, {str(p): full_sha256(p) for p in delivery.rglob('*.mov')})
        checked = self.command('check', '--job', job, '--plan', plan_path)[-1]
        self.assertEqual(checked['clips'], 3)
        self.assertEqual(checked['not_found_topic_ids'], ['C'])
        # Preserve the original complete delivery and exercise incomplete copied subtitle.
        copied = self.work / 'copied-damaged-delivery'
        shutil.copytree(delivery, copied)
        (copied / 'A_外层话题/外层话题_001.srt').write_text('模拟不完整字幕', encoding='utf-8')
        import clipper
        context_obj = clipper.open_run(job)
        plan_obj = clipper.extraction_plan(context_obj, plan_path)
        context_obj['job'] = {**context_obj['job'], 'output_dir': str(self.work / 'copied-damaged-wrapper')}
        # A separate wrapper keeps original data intact; use the copied directory as its delivery.
        wrapper_delivery = Path(context_obj['job']['output_dir']) / '交付'
        wrapper_delivery.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(copied, wrapper_delivery)
        with self.assertRaisesRegex(ClipError, 'Subtitle no longer matches'):
            clipper.check_delivery(context_obj, plan_obj)
        write_json(self.work / 'nested.report.json', {'passed': True, 'clips': 3, 'topics': 2,
                                                    'nested_outer_preserved': True, 'resume_unchanged': True,
                                                    'damaged_subtitle_rejected': True, 'delivery': str(delivery)})

    def test_accurate_cli_subtitles_and_requested_boundaries(self):
        job, out = self.setup_job('accurate', mode='accurate', subtitles=True)
        prepared = self.command('prepare', '--job', job)[-1]
        plan_path = self.work / 'accurate.plan.json'
        write_json(plan_path, {'schema_version': 2, 'run_id': prepared['run_id'],
                              'clips': [{'topic_id': 'A', 'match_start': 21, 'start': 1, 'next_topic_start': 26},
                                        {'topic_id': 'B', 'match_start': 11, 'start': 10, 'next_topic_start': 14}],
                              'not_found_topic_ids': ['C']})
        completed = self.command('export', '--job', job, '--plan', plan_path)[-1]
        self.assertEqual((completed['topics'], completed['clips']), (2, 2))
        records = self.assert_subtitles_follow_actual_media(out)
        for result in records:
            self.assertTrue(result['reencoded'])
            self.assertEqual(result['actual_source_start'], result['requested_start'])
            self.assertEqual(result['actual_source_end'], result['requested_end'])
        self.assertEqual(self.command('check', '--job', job, '--plan', plan_path)[-1]['clips'], 2)

    def test_default_export_and_media_check_without_subtitles(self):
        job, out = self.setup_job('default')
        prepared = self.command('prepare', '--job', job)[-1]
        path = self.work / 'default.plan.json'
        write_json(path, {'schema_version': 2, 'run_id': prepared['run_id'],
                          'clips': [{'topic_id': 'B', 'match_start': 11, 'start': 10, 'next_topic_start': 14}],
                          'not_found_topic_ids': ['A', 'C']})
        self.assertFalse(self.command('export', '--job', job, '--plan', path)[-1]['subtitles'])
        self.assertEqual({p.name for p in (out / '交付').rglob('*') if p.is_file()}, {'内嵌话题.mov', '说明.txt'})
        self.assertFalse(self.command('check', '--job', job, '--plan', path, '--mode', 'media')[-1]['subtitles'])

    def test_zero_found_topics_does_not_invent_video(self):
        job, out = self.setup_job('zero')
        prepared = self.command('prepare', '--job', job)[-1]
        plan_path = self.work / 'zero.plan.json'
        write_json(plan_path, {'schema_version': 2, 'run_id': prepared['run_id'], 'clips': [],
                               'not_found_topic_ids': ['A', 'B', 'C']})
        completed = self.command('export', '--job', job, '--plan', plan_path)[-1]
        self.assertEqual(completed['clips'], 0)
        self.assertEqual(list((out / '交付').rglob('*.mov')), [])


if __name__ == '__main__':
    unittest.main()
