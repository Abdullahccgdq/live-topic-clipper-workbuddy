"""Short synthetic export/synchronization integration tests; artifacts retained."""
from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import struct
import sys
import unittest
from unittest.mock import patch
import uuid
import wave

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT / 'scripts'))
from common import ClipError, fingerprint, probe_media, run_command
from media import export_clip, source_duration


def _tools():
    bundled = PACKAGE_ROOT.parent.parent / 'motion-render-test/ffmpeg/ffmpeg-9.1-essentials_build/bin'
    return tuple(shutil.which(name) or (str(bundled / (name+'.exe')) if (bundled/(name+'.exe')).is_file() else None)
                 for name in ('ffmpeg', 'ffprobe'))


FFMPEG, FFPROBE = _tools()


@unittest.skipUnless(FFMPEG and FFPROBE, 'Existing FFmpeg/FFprobe required; no installation attempted')
class MediaExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.run_root = PACKAGE_ROOT / '.validation' / ('media21-' + uuid.uuid4().hex)
        cls.run_root.mkdir(parents=True, exist_ok=False)

    def root(self, label):
        path = self.run_root / label
        path.mkdir(exist_ok=False)
        return path

    def source(self, root, *, audio=True, origin=0, delay=0.0, hdr=False,
               rate='25', gop=25, bframes=2, pcm=False, chirp=False, open_gop=False):
        source = root/'source.mov'
        command = [FFMPEG, '-nostdin', '-hide_banner', '-loglevel', 'error', '-n',
                   '-f', 'lavfi', '-i', f'testsrc2=size=160x90:rate={rate}:duration=8']
        if audio:
            command += ['-itsoffset', str(delay)]
            if chirp:
                command += ['-i', self.external(root)['path']]
            else:
                command += ['-f', 'lavfi', '-i',
                            'sine=frequency=440:sample_rate=48000:duration=8']
            command += ['-map', '0:v:0', '-map', '1:a:0']
        else:
            command += ['-map', '0:v:0']
        command += ['-c:v', 'libx264', '-preset', 'fast', '-g', str(gop), '-keyint_min', str(gop),
                    '-sc_threshold', '0', '-bf', str(bframes), '-pix_fmt', 'yuv422p10le' if hdr else 'yuv420p']
        params = ['open-gop=1'] if open_gop else []
        if hdr:
            command += ['-color_primaries', 'bt2020', '-color_trc', 'arib-std-b67', '-colorspace', 'bt2020nc',
                        '-movflags', '+write_colr']
            params.append('colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc')
        if params:
            command += ['-x264-params', ':'.join(params)]
        if audio:
            command += (['-c:a', 'pcm_s16be'] if pcm else ['-c:a', 'aac', '-b:a', '96k']) + ['-shortest']
        if origin:
            command += ['-output_ts_offset', str(origin)]
        command += [str(source)]
        run_command(command, root/'fixture-logs', 'fixture')
        return source, probe_media(source, FFPROBE, root/'source-probe')

    def export(self, source, info, root, *, start=.8, end=2.37, mode='accurate', external=None, **kw):
        result = export_clip(source=source, source_info=info,
            clip={'clip_id':'C001','topic_id':'T001','topic_title':'测试话题',
                  'start':start,'end':end,'match_start':start,'stem':'001'},
            ffmpeg=FFMPEG, ffprobe=FFPROBE, target_dir=root/'delivery', work_dir=root/'private',
            export_settings={'mode':mode,'preset':'fast','crf':18}, external_audio=external, **kw)
        return result

    def external(self, root, seconds=8):
        path = root/'aligned.wav'
        with wave.open(str(path),'wb') as out:
            out.setparams((1,2,48000,0,'NONE','not compressed'))
            data = bytearray()
            for n in range(round(seconds*48000)):
                t=n/48000
                value=.2*math.sin(2*math.pi*(700*t+60*t*t))
                data.extend(struct.pack('<h',round(value*32767)))
            out.writeframes(data)
        return {'path':str(path),'fingerprint':fingerprint(path),'duration':seconds}

    def decode(self, path, root, label):
        target=root/(label+'.wav')
        run_command([FFMPEG,'-hide_banner','-nostdin','-loglevel','error','-n','-i',str(path),
                     '-map','0:a:0','-ar','48000','-ac','1','-c:a','pcm_s16le',str(target)],root/'decode-logs',label)
        with wave.open(str(target),'rb') as w:
            return struct.unpack('<'+'h'*w.getnframes(),w.readframes(w.getnframes()))

    def test_source_duration_nonzero_origin(self):
        self.assertEqual(source_duration({'format':{'start_time':'5','duration':'13'},
              'streams':[{'codec_type':'video','start_time':'5','duration':'8'}]}),8)

    def test_accurate_export_and_cache_does_not_repeat_probe(self):
        root=self.root('accurate-cache'); source,info=self.source(root)
        result=self.export(source,info,root)
        self.assertTrue(result['reencoded']); self.assertFalse(result['audio_replaced'])
        self.assertEqual(result['source_start'],.8); self.assertEqual(result['source_end'],2.37)
        self.assertAlmostEqual(result['duration'],1.57,delta=result['precision_seconds'])
        self.assertEqual(result['subtitle_start'],.8)
        with patch('media.probe_media',side_effect=AssertionError('cache must reuse measured facts')):
            resumed=self.export(source,info,root)
        self.assertTrue(resumed['reused'])
        self.assertEqual({k:v for k,v in result.items() if k!='reused'}, {k:v for k,v in resumed.items() if k!='reused'})
        self.assertEqual([p.name for p in (root/'delivery').iterdir()],['001.mov'])

    def test_copy_bframes_expands_boundaries_and_keeps_hdr(self):
        root=self.root('copy-hdr'); source,info=self.source(root,hdr=True)
        result=self.export(source,info,root,mode='copy',start=1.34,end=4.43)
        self.assertFalse(result['reencoded']); self.assertFalse(result['audio_replaced'])
        self.assertLessEqual(result['actual_source_start'],1.34)
        self.assertGreaterEqual(result['actual_source_end'],4.43-1/25)
        self.assertEqual(result['subtitle_start'],result['actual_source_start'])
        self.assertEqual(result['subtitle_end'],result['actual_source_end'])
        self.assertGreater(result['subtitle_end']-result['subtitle_start'],4.43-1.34)
        self.assertEqual(result['probe_facts']['video']['pix_fmt'],'yuv422p10le')
        self.assertEqual(result['probe_facts']['video']['color_transfer'],'arib-std-b67')
        command_files=list((root/'private'/'logs').glob('export*.command.json'))
        command=json.loads(command_files[0].read_text(encoding='utf-8'))['argv']
        self.assertEqual(command[command.index('-c:v')+1],'copy')
        self.assertEqual(command[command.index('-c:a')+1],'copy')

    def test_external_copy_replaces_audio_at_actual_video_time(self):
        root=self.root('replace-copy'); source,info=self.source(root)
        external=self.external(root)
        result=self.export(source,info,root,mode='copy',start=1.34,end=4.43,external=external)
        self.assertTrue(result['audio_replaced']); self.assertFalse(result['reencoded'])
        decoded=self.decode(result['file'],root,'decoded')
        # Compare a chirp window to the known aligned input at the actual video
        # time. The native 440 Hz sine cannot pass this waveform match.
        video_offset=result['video_start_time']
        # Decoding only the audio track writes WAV from the first audio PTS,
        # rather than retaining the MOV container's initial timestamp gap.
        i=round((video_offset+.6-result['audio_start_time'])*48000); n=16000
        y=[float(value) for value in decoded[i:i+n]]
        t0=result['actual_source_start']+.6
        x=[.2*32767*math.sin(2*math.pi*(700*(t0+j/48000)+60*(t0+j/48000)**2)) for j in range(len(y))]
        y_mean=sum(y)/len(y); x_mean=sum(x)/len(x)
        y=[value-y_mean for value in y]; x=[value-x_mean for value in x]
        denominator=math.sqrt(sum(value*value for value in x)*sum(value*value for value in y))
        corr=sum(a*b for a,b in zip(x,y))/denominator
        self.assertGreater(corr,.90,(corr,result))
        self.assertLess(abs(result['audio_video_offset']),.10)

    def test_external_accurate_and_video_without_original_audio(self):
        root=self.root('replace-noaudio'); source,info=self.source(root,audio=False)
        external=self.external(root)
        result=self.export(source,info,root,external=external)
        self.assertTrue(result['audio_replaced']); self.assertTrue(result['reencoded'])
        self.assertEqual(result['probe_facts']['audio']['codec_name'],'aac')
        self.assertAlmostEqual(result['duration'],1.57,delta=.1)

    def test_pcm24_extensible_and_rf64_export_and_cache(self):
        root=self.root('pcm24-rf64'); source,info=self.source(root)
        original=self.external(root)
        for rf64 in ('never','always'):
            audio=root/('pcm24-'+rf64+'.wav')
            run_command([FFMPEG,'-nostdin','-hide_banner','-v','error','-n',
                         '-i',original['path'],'-ac','2','-ar','48000',
                         '-c:a','pcm_s24le','-rf64',rf64,str(audio)],root/'fixture-logs','pcm24-'+rf64)
            with audio.open('rb') as stream:
                header=stream.read(256)
            self.assertEqual(header[:4],b'RF64' if rf64=='always' else b'RIFF')
            fmt=header.index(b'fmt ')
            self.assertEqual(struct.unpack_from('<H',header,fmt+8)[0],65534)
            external={'path':str(audio),'fingerprint':fingerprint(audio),'duration':8}
            for mode in ('copy','accurate'):
                destination=root/(rf64+'-'+mode)
                result=self.export(source,info,destination,mode=mode,start=1.34,end=4.43,external=external)
                self.assertTrue(result['audio_replaced'])
                self.assertEqual(result['reencoded'],mode=='accurate')
                self.assertEqual(result['probe_facts']['audio']['channels'],2)
                self.assertAlmostEqual(result['duration'],result['actual_source_end']-result['actual_source_start'],delta=.1)
                with patch('media.probe_media',side_effect=AssertionError('cached external WAV must not be reprobed')):
                    resumed=self.export(source,info,destination,mode=mode,start=1.34,end=4.43,external=external)
                self.assertTrue(resumed['reused'])

    def test_compressed_wav_refused_before_mux(self):
        root=self.root('compressed-wav'); source,info=self.source(root)
        original=self.external(root)
        compressed=root/'compressed.wav'
        run_command([FFMPEG,'-nostdin','-hide_banner','-v','error','-n',
                     '-i',original['path'],'-c:a','adpcm_ima_wav',str(compressed)],root/'fixture-logs','compressed')
        with self.assertRaisesRegex(ClipError,'aligned PCM WAV'):
            self.export(source,info,root,external={'path':str(compressed)})
        self.assertFalse((root/'delivery'/'001.mov').exists())

    def test_copy_nonzero_origin_tail(self):
        root=self.root('copy-nonzero'); source,info=self.source(root,origin=5)
        result=self.export(source,info,root,start=6.3,end=8,mode='copy')
        self.assertLessEqual(result['actual_source_start'],6.3)
        self.assertAlmostEqual(result['actual_source_end'],8,delta=.08)
        self.assertLess(abs(result['audio_video_offset']),.1)

    def test_accurate_nonzero_origin_and_delayed_audio(self):
        root=self.root('accurate-delay'); source,info=self.source(root,origin=5,delay=.35)
        result=self.export(source,info,root,start=.1,end=1.5)
        audio=next(s for s in info['streams'] if s['codec_type']=='audio')
        video=next(s for s in info['streams'] if s['codec_type']=='video')
        expected=float(audio['start_time'])-float(video['start_time'])-.1
        self.assertAlmostEqual(result['audio_video_offset'],expected,delta=.10)

    def test_copy_video_only_has_no_synthetic_audio(self):
        root=self.root('copy-noaudio'); source,info=self.source(root,audio=False)
        result=self.export(source,info,root,mode='copy')
        self.assertIsNone(result['probe_facts']['audio'])

    def test_external_missing_coverage_rejected_before_mux(self):
        root=self.root('external-short'); source,info=self.source(root)
        external=self.external(root,seconds=2.5)
        with self.assertRaisesRegex(ClipError,'does not cover'):
            self.export(source,info,root,mode='copy',external=external)
        self.assertFalse((root/'delivery'/'001.mov').exists())

    def test_copy_camera_rate_pcm_head_and_tail(self):
        root=self.root('camera-rate-pcm')
        source,info=self.source(root,hdr=True,rate='60000/1001',gop=30,bframes=3,pcm=True)
        result=self.export(source,info,root,mode='copy',start=1.34,end=4.43)
        self.assertTrue(result['copy_boundary_check']['head_payload_and_timestamps_checked'])
        self.assertEqual(result['probe_facts']['audio']['codec_name'],'pcm_s16be')
        self.assertLess(abs(result['audio_tail_check']['observed_end']-result['audio_tail_check']['expected_end']),.025)
        self.assertAlmostEqual(result['duration'],result['actual_source_end']-result['actual_source_start'],delta=.02)

    def test_copy_external_nonzero_origin_physical_end_waveform(self):
        root=self.root('copy-external-origin-tail')
        source,info=self.source(root,origin=5,rate='60000/1001',gop=30,bframes=3)
        duration=source_duration(info)
        external=self.external(root,seconds=9)
        result=self.export(source,info,root,mode='copy',start=6.3,end=duration,external=external)
        self.assertAlmostEqual(result['actual_source_end'],duration,delta=.02)
        decoded=self.decode(result['file'],root,'decoded')
        for relative in (.25,1.0):
            i=round((result['video_start_time']+relative-result['audio_start_time'])*48000)
            y=[float(v) for v in decoded[i:i+10000]]
            t0=result['actual_source_start']+relative
            x=[.2*32767*math.sin(2*math.pi*(700*(t0+j/48000)+60*(t0+j/48000)**2)) for j in range(len(y))]
            self.assertEqual(len(y),10000)
            mx,my=sum(x)/len(x),sum(y)/len(y)
            x=[v-mx for v in x]; y=[v-my for v in y]
            corr=sum(a*b for a,b in zip(x,y))/math.sqrt(sum(a*a for a in x)*sum(b*b for b in y))
            self.assertGreater(corr,.90,(relative,corr,result))

    def assert_chirp_aligned(self, result, root, relative):
        decoded = self.decode(result['file'], root, 'decoded')
        i = round((result['video_start_time'] + relative - result['audio_start_time']) * 48000)
        y = [float(v) for v in decoded[i:i+10000]]
        self.assertEqual(len(y), 10000)
        t0 = result['actual_source_start'] + relative
        x = [.2*32767*math.sin(2*math.pi*(700*(t0+j/48000)+60*(t0+j/48000)**2)) for j in range(len(y))]
        mx, my = sum(x)/len(x), sum(y)/len(y)
        x = [v-mx for v in x]; y = [v-my for v in y]
        corr = sum(a*b for a,b in zip(x,y)) / math.sqrt(sum(a*a for a in x)*sum(b*b for b in y))
        self.assertGreater(corr, .90, (corr, result))

    def test_copy_short_all_i_packet_sample(self):
        root = self.root('copy-short-all-i')
        source, info = self.source(root, audio=False, gop=1, bframes=0)
        result = self.export(source, info, root, mode='copy', start=1.001, end=1.03)
        self.assertTrue(result['copy_boundary_check']['head_payload_and_timestamps_checked'])
        self.assertAlmostEqual(result['actual_source_start'], 1, delta=1e-6)
        self.assertAlmostEqual(result['actual_source_end'], 1.04, delta=1e-6)
        self.assertEqual(result['probe_facts']['video']['nb_frames'], '1')

    def test_copy_native_open_gop_chirp_alignment(self):
        root = self.root('copy-native-open-gop-chirp')
        source, info = self.source(root, pcm=True, chirp=True, open_gop=True,
                                  rate='60000/1001', gop=30, bframes=3, origin=5)
        result = self.export(source, info, root, mode='copy', start=1.34, end=4.43)
        self.assert_chirp_aligned(result, root, .6)
        check = result['copy_boundary_check']
        self.assertTrue(check['head_payload_and_timestamps_checked'])
        self.assertGreater(check['tail_packet_timestamps_checked'], 0)
        self.assertLess(check['presentation_end_tolerance_seconds'], .001)
        self.assertLessEqual(abs(result['audio_tail_check']['observed_end']-
                                 result['audio_tail_check']['expected_end']),
                             result['audio_tail_check']['tolerance_seconds'])

    def test_copy_missing_tail_packet_is_rejected_without_cache(self):
        import media
        root = self.root('missing-tail-packet'); source, info = self.source(root)
        original = media._packets
        def missing_packet(*args, **kwargs):
            packets = original(*args, **kwargs)
            return packets[:-1] if args[3] == 'output-tail' else packets
        with patch('media._packets', side_effect=missing_packet):
            with self.assertRaisesRegex(ClipError, 'tail packet timestamps differ'):
                self.export(source, info, root, mode='copy', start=1.34, end=4.43)
        self.assertTrue((root/'delivery/001.mov').is_file())
        self.assertFalse((root/'private/001.media.json').exists())

    def test_copy_external_demuxer_fallback_uses_negative_offset(self):
        import media
        root = self.root('external-fallback')
        source, info = self.source(root, audio=False, origin=5)
        external = self.external(root)
        original = media._copy_bounds
        def earlier_seek(*args, **kwargs):
            bounds = original(*args, **kwargs)
            # Seek inside the same GOP: FFmpeg still reads its preceding K
            # packet, but subtracts this later seek from packet timestamps.
            bounds['seek_timestamp'] += .25
            bounds['video_seconds'] -= .25
            sample = media._copy_seek_head(source, FFMPEG, root/'seek-logs', bounds['seek_timestamp'])
            self.assertAlmostEqual(sample[0]['pts'], bounds['seek_packets'][0]['pts'])
            bounds['seek_packets'] = sample
            return bounds
        with patch('media._copy_bounds', side_effect=earlier_seek):
            result = self.export(source, info, root, mode='copy', start=2.34, end=4.43, external=external)
        self.assert_chirp_aligned(result, root, .6)
        command = json.loads(next((root/'private/logs').glob('export*.command.json')).read_text(encoding='utf-8'))['argv']
        self.assertNotIn('-itsoffset', command)
        self.assertEqual(command[command.index('-af')+1], 'asetpts=PTS+(-0.250000000)/TB')

    def test_copy_first_packet_mismatch_is_rejected_without_cache(self):
        import media
        root=self.root('head-mismatch'); source,info=self.source(root)
        original=media._copy_output_head
        def wrong_head(*args):
            packets=original(*args)
            packets[0]['data_hash']='SHA256:'+'0'*64
            return packets
        with patch('media._copy_output_head',side_effect=wrong_head):
            with self.assertRaisesRegex(ClipError,'first packet payload differs'):
                self.export(source,info,root,mode='copy',start=1.34,end=4.43)
        self.assertTrue((root/'delivery/001.mov').is_file())
        self.assertFalse((root/'private/001.media.json').exists())

    def test_changed_settings_and_audio_cannot_reuse(self):
        root=self.root('signature'); source,info=self.source(root)
        self.export(source,info,root)
        with self.assertRaisesRegex(ClipError,'does not match'):
            self.export(source,info,root,mode='copy')
        with self.assertRaisesRegex(ClipError,'does not match'):
            self.export(source,info,root,external=self.external(root))

    def test_changed_output_blocks_cache(self):
        root=self.root('tamper'); source,info=self.source(root)
        result=self.export(source,info,root)
        with Path(result['file']).open('ab') as stream:
            stream.write(b'changed')
        with self.assertRaisesRegex(ClipError,'fingerprint changed'):
            self.export(source,info,root)

    def test_untracked_and_invalid_range_preserved(self):
        root=self.root('untracked'); source,info=self.source(root)
        (root/'delivery').mkdir(); target=root/'delivery'/'001.mov'; target.write_bytes(b'preserved')
        with self.assertRaisesRegex(ClipError,'no matching private media cache'):
            self.export(source,info,root)
        self.assertEqual(target.read_bytes(),b'preserved')
        with self.assertRaisesRegex(ClipError,'inside source-relative'):
            self.export(source,info,root,start=2,end=9)


if __name__=='__main__':
    unittest.main(verbosity=2)
