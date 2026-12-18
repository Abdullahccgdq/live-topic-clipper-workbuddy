"""Read-only dependency checks. Run only with trusted local tool paths."""
import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path


def inspect(job=None):
    errors = []
    tools = {k: shutil.which(k) for k in ('ffmpeg','ffprobe')}
    modules = {k: importlib.util.find_spec(k) is not None for k in ('numpy','openpyxl','faster_whisper')}
    if sys.version_info < (3,10):
        errors.append('Python 3.10+ required')
    if job:
        from clipper import load_job
        from common import ClipError
        from inputs import load_topics
        try:
            _, cfg = load_job(job)
            tools = cfg['tools']
            load_topics(Path(cfg['topics']))
            if 'external_audio' in cfg and cfg['external_audio'].get('sync',{}).get('mode','auto') == 'auto' and not modules['numpy']:
                errors.append('Automatic sync requires numpy')
            if 'asr' in cfg:
                code = 'import sys,numpy,faster_whisper;sys.exit(int(sys.version_info < (3,10)))'
                if not usable([cfg['asr']['python'],'-B','-c',code]):
                    errors.append('Check asr.python, numpy and faster_whisper')
        except (ClipError, OSError, ValueError, TypeError) as e:
            errors.append(str(e))
    for name,path in tools.items():
        if not path or not usable([str(path),'-version']):
            errors.append('Missing or unusable '+name)
    return dict(ok=not errors,python=sys.version.split()[0],tools=tools,optional_modules=modules,errors=errors)


def usable(cmd):
    try:
        return subprocess.run(cmd,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=30).returncode==0
    except (OSError,subprocess.TimeoutExpired):
        return False


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job')
    result=inspect(parser.parse_args().job)
    print(json.dumps(result,default=str))
    sys.exit(0 if result['ok'] else 2)
