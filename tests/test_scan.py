"""Exercise CLI, task order, resume and planner without creating test artifacts."""
from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import scan


class ScanTests(unittest.TestCase):
    def setUp(self):
        self.files = {}
        self.work = Path.cwd() / 'virtual-scan-run'
        self.root = self.work / 'scan'
        self.entry = self.root / 'step-00000001.json'
        self.submit = Path('input.json')
        self.context = dict(run_id='run', work=self.work, duration=1234,
                            topics=[dict(id=t, title=t, notes='', content='') for t in ('A','B')])
        self.transcript = {'segments':[dict(start=1199, end=1201, text='boundary')]}
        self.first = dict(run_id='run', part=1, candidates=[dict(topic_id='A', match_start=1199)])
        self.second = dict(run_id='run', part=2, candidates=[dict(topic_id='A', match_start=1200)])
        self.clip = dict(start=1190, match_start=1199, next_topic_start=1202)
        self.a = dict(run_id='run', topic_id='A', clips=[self.clip])
        self.b = dict(run_id='run', topic_id='B', clips=[])

        def save(path, data):
            self.assertEqual(self.files.setdefault(path, deepcopy(data)), data)
            return path

        for obj, key, fn in [
            (scan.clipper, 'open_run', lambda job: self.context),
            (scan.clipper, 'current_transcript', lambda ctx: self.transcript),
            (scan.clipper, 'write_json', save), (scan.clipper, 'write_text', save),
            (scan, 'write_json', save), (scan, 'read_json', lambda p: deepcopy(self.files[p])),
            (Path, 'exists', lambda p: p in self.files),
            (Path, 'glob', lambda p, pattern: [f for f in self.files if f.parent == p and f.match(pattern)])]:
            mock = patch.object(obj, key, fn)
            mock.start()
            self.addCleanup(mock.stop)

    def call(self, data=None, fail=False):
        args = ['--job', 'job.json']
        if data is not None:
            self.files[self.submit] = data
            args.extend(['--submit', str(self.submit)])
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = scan.main(args)
        self.assertEqual(code, 2 if fail else 0, err.getvalue())
        if fail:
            self.assertTrue(json.loads(err.getvalue())['error'])
            self.assertFalse(out.getvalue())
        else:
            return json.loads(out.getvalue())

    def audit_skip(self, prompt):
        self.assertEqual(prompt['phase'], 'audit')
        entries = [dict(id=row['id'], decision='skip', reason='no listed topic matches')
                   for row in prompt['candidates']]
        return self.call(dict(run_id='run', audit=entries))

    def test_materials_resume_and_plan(self):
        start = self.call()
        self.assertEqual((start['part'], start['end'], start['total']), (1,1200,5))
        second = self.call(self.first)
        self.assertEqual(second, self.call())
        self.assertEqual(second, self.call(self.first))
        self.assertEqual((second['start'], second['end']), (1200,1234))
        current = self.call(self.second)
        self.assertEqual(current['topic_id'], 'A')
        self.assertEqual([r['match_start'] for r in current['candidates']], [1199,1200])
        for path in current['materials']:
            self.assertIn('boundary', self.files[Path(path)])
        self.assertEqual(self.call(self.a)['topic_id'], 'B')
        prompt = self.call(self.b)
        self.assertEqual(prompt['phase'], 'audit')
        done = self.audit_skip(prompt)
        self.assertEqual(done, self.call())
        self.assertEqual(done, self.call(self.b))
        self.assertEqual(done['phase'], 'done')
        self.assertEqual(self.files[Path(done['plan'])], dict(schema_version=2, run_id='run',
                         clips=[dict(self.clip, topic_id='A')], not_found_topic_ids=['B']))

    def test_part_errors_do_not_advance(self):
        for bad in [self.second, self.a, dict(self.first, part=True), dict(self.first, run_id='old'),
                    dict(self.first, extra=0), dict(self.first, candidates=self.first['candidates'] * 2),
                    dict(self.first, candidates=[dict(topic_id='X', match_start=0)])]:
            self.call(bad, True)
        for value in [-1, 1200, False, '1', float('inf')]:
            self.call(dict(self.first, candidates=[dict(topic_id='A', match_start=value)]), True)
        self.assertEqual(self.call()['completed'], 0)

    def test_no_overwrite_or_skip(self):
        self.call(self.first)
        self.call(dict(self.first, candidates=[]), True)
        self.call(self.a, True)
        self.assertEqual(self.call()['completed'], 1)

    def test_reject_bad_intervals(self):
        self.call(self.first)
        self.call(self.second)
        for clips in [[dict(self.clip, start=1200)], [dict(self.clip, next_topic_start=1235)],
                      [dict(self.clip, topic_id='A')], [self.clip]*2, [{}], None]:
            self.call(dict(self.a, clips=clips), True)
        self.assertEqual(self.call()['completed'], 2)

    def test_recheck_can_add_missing_hits_and_nesting(self):
        self.call(dict(self.first, candidates=[]))
        self.call(dict(self.second, candidates=[]))
        self.call(dict(self.a, clips=[dict(self.clip, next_topic_start=None),
                                     dict(start=1, match_start=3, next_topic_start=6)]))
        prompt = self.call(dict(self.b, clips=[self.clip]))
        done = self.audit_skip(prompt)
        self.assertEqual(done['clips'], 3)
        self.assertEqual(done['not_found_topic_ids'], [])

    def test_materials_include_keyword_hints(self):
        transcript = {'segments': [dict(start=0.0, end=2.0, text='普通闲聊开场'),
                                   dict(start=100.0, end=102.0, text='女性出轨率远高于男性')]}
        context = dict(work=self.work, duration=120, run_id='run',
                       topics=[dict(id='T1', title='女性出轨率高吗', content='', notes='')])
        parts = scan.clipper.search_materials(context, transcript)
        text = self.files[Path(parts[0])]
        self.assertIn('程序预筛关键词线索', text)
        self.assertIn('T1', text)
        self.assertIn('女性出轨率远高于男性', text)

    def test_keyword_hits_surface_repeat_occurrence(self):
        segments = [dict(start=float(n * 20), end=float(n * 20 + 2), text=f'普通闲聊内容第{n}段') for n in range(1, 12)]
        segments[5] = dict(start=100.0, end=102.0, text='女性出轨率远高于男性')
        segments[9] = dict(start=180.0, end=182.0, text='你说女性出轨率比较高')
        hits = scan.keyword_hits({'segments': segments},
                                 dict(id='T042', title='你说女性出轨率高，我以为男性出轨率高，就很好奇是事实吗。',
                                      content='', notes=''))
        self.assertTrue(any(h['start'] <= 100.0 <= h['end'] for h in hits), hits)
        self.assertFalse(any('普通闲聊' in h['text'] for h in hits), hits)

    def test_keyword_hits_are_deterministic_across_hash_seeds(self):
        scripts = str(Path(scan.__file__).resolve().parent)
        code = (
            "import json,sys\n"
            f"sys.path.insert(0, {scripts!r})\n"
            "from planner import keyword_hits\n"
            "segments=[dict(start=float(n*20),end=float(n*20+2),text='普通闲聊内容第%d段'%n) for n in range(1,12)]\n"
            "segments[5]=dict(start=100.0,end=102.0,text='女性出轨率远高于男性 男性出轨率 精神层面 物理层面 后悔离婚 女性出轨')\n"
            "segments[8]=dict(start=170.0,end=172.0,text='精神层面 物理层面 后悔离婚 女性出轨率')\n"
            "topic=dict(id='T',title='你说女性出轨率高，我以为男性出轨率高，就很好奇是事实吗。',"
            "content='非常后悔离婚 精神层面最大 物理层面',notes='')\n"
            "print(json.dumps(keyword_hits({'segments':segments},topic),ensure_ascii=False))\n"
        )
        outputs = set()
        for seed in ('0', '1', '2', '3'):
            result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True,
                                    encoding='utf-8', env=dict(os.environ, PYTHONHASHSEED=seed), check=True)
            outputs.add(result.stdout)
        self.assertEqual(len(outputs), 1, outputs)

    def test_repeat_nested_review_and_long_call(self):
        start = self.call()
        self.assertIn('nested', start['instruction'])
        self.assertIn('one topic per time block', start['instruction'])
        self.call(dict(self.first, candidates=[dict(topic_id='A', match_start=65),
                                               dict(topic_id='A', match_start=1199)]))
        review = self.call(dict(self.second, candidates=[]))
        self.assertEqual(review['parts_without_hits'], [2])
        self.assertEqual(len(review['candidates']), 2)
        self.assertIn('A-B-A', review['instruction'])
        self.assertIn('keyword_hits', review['instruction'])
        self.assertIn('keyword_hits', review)
        outer = dict(start=5, match_start=65, next_topic_start=100)
        nested = self.call(dict(self.a, clips=[outer, self.clip]))
        self.assertEqual(nested['parts_without_hits'], [1, 2])
        self.assertEqual(nested['prior_clips'][0], dict(outer, topic_id='A'))
        self.assertEqual(nested, self.call())
        prompt = self.call(dict(self.b, clips=[dict(start=70, match_start=75, next_topic_start=85)]))
        done = self.audit_skip(prompt)
        self.assertEqual([row['topic_id'] for row in self.files[Path(done['plan'])]['clips']], ['A', 'B', 'A'])

    def test_audit_reviews_candidates_and_adds_clip(self):
        self.transcript = {'segments': [dict(start=600.0, end=602.0, text='女性出轨率远高于男性')]}
        self.context['topics'] = [dict(id='A', title='A', notes='', content=''),
                                  dict(id='B', title='女性出轨率', notes='', content='女性出轨率远高于男性')]
        self.first = dict(run_id='run', part=1, candidates=[dict(topic_id='A', match_start=1199)])
        self.second = dict(run_id='run', part=2, candidates=[])
        self.a = dict(run_id='run', topic_id='A', clips=[self.clip])
        self.b = dict(run_id='run', topic_id='B', clips=[])
        for item in [self.first, self.second, self.a, self.b]:
            prompt = self.call(item)
        self.assertEqual(prompt['phase'], 'audit')
        self.assertEqual(len(prompt['candidates']), 1)
        row = prompt['candidates'][0]
        self.assertEqual((row['kind'], row['topic_id']), ('hit', 'B'))
        self.assertIn('女性出轨率', row['text'])
        self.assertEqual(row['topic_title'], '女性出轨率')
        self.assertEqual(row['topic_content'], '女性出轨率远高于男性')
        self.assertIn('女性出', row['content_overlap'])
        self.assertIn('bulk-skip', prompt['instruction'])
        self.assertIn('topic_content', prompt['instruction'])
        self.call(dict(run_id='run', audit=[]), True)
        self.call(dict(run_id='run', audit=[dict(id=row['id'], decision='skip', reason=' ')]), True)
        done = self.call(dict(run_id='run', audit=[dict(id=row['id'], decision='include', topic_id='B',
                                                         match_start=600.0, start=595.0, next_topic_start=610.0)]))
        self.assertEqual(done['phase'], 'done')
        clips = self.files[Path(done['plan'])]['clips']
        self.assertEqual([(c['topic_id'], c['start'], c['next_topic_start']) for c in clips],
                         [('B', 595.0, 610.0), ('A', 1190.0, 1202.0)])

    def test_damaged_history(self):
        self.call(self.first)
        self.call(self.second)
        self.files[self.entry]['data']['candidates'] = []
        self.call(fail=True)
        del self.files[self.entry]
        self.call(fail=True)

    def test_plan_recovery_and_conflict(self):
        for item in [self.first, self.second, self.a, self.b]:
            result = self.call(item)
        self.assertEqual(result['phase'], 'audit')
        result = self.audit_skip(result)
        path = Path(result['plan'])
        del self.files[path]
        self.assertEqual(self.call(), result)
        self.files[path]['clips'] = []
        self.call(fail=True)


if __name__ == '__main__':
    unittest.main()
