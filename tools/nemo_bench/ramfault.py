"""Private lab-only: exercise real vision bindings and command boundary failures."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import base64
import http.client
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from unittest.mock import patch

sys.path.insert(0, str(Path.cwd()))
from serve.nemo.engine import Engine
from serve.nemo.server import Server
from serve.nemo.tekken import Tekken

progress = Path(os.environ['STRATA_PROGRESS'])
model = os.environ['p']
assert __debug__ and os.environ['NEMO_STATE_TEST'] == '1'


def done(name):
    print(name, flush=True)
    with progress.open('a') as f:
        print(name, file=f)


def start():
    spawn = subprocess.Popen
    with patch.object(subprocess, 'Popen', lambda *a, **k: spawn(*a, **{**k, 'stderr': sys.stderr})):
        return Engine('./native/strata-nemo', model, 500000)


def vision(e):
    from PIL import Image
    from serve.nemo.vision import Vision, parse
    v = Vision(sys.argv[2])
    def run(color, expected):
        images = []
        ids = [1, 1000]
        if color:
            buf = io.BytesIO()
            Image.new('RGB', (56, 56), color).save(buf, 'PNG')
            uri = 'data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()
            ids += parse({'url': uri}, len(ids), images)
        ids += [1012]*24
        v.bind(e, images, lambda: None)
        reused = e.prefill(ids, lambda: None)
        assert reused == (len(ids) if expected else 0), (expected, reused)
        return tuple(e._round_trip(cmd, 60) for cmd in (b'D\n', b'J\n'))
    text = run(None, False)
    red = run('red', False)
    assert red == run('red', True)
    blue = run('blue', False)
    assert red != blue and blue == run('blue', True)
    assert text == run(None, True)
    assert red == run('red', False)
    assert text == run(None, True)
    done('PASS vision')


def faults(e):
    with Server(('127.0.0.1', 0), e, Tekken(model), 'mistral-5-nano') as server:
        def post(body, path='/v1/chat/completions'):
            client = http.client.HTTPConnection(*server.server_address, timeout=60)
            client.request('POST', path, json.dumps(body), {'Content-Type': 'application/json'})
            response = client.getresponse()
            assert response.status == 200, response.status
            return response
        def request(text, stream=False):
            return post(dict(messages=[dict(role='user', content=text)], seed=123, max_tokens=8, stream=stream))
        def short(i):
            with request(str(i)*30) as resp:
                return json.load(resp)['choices']
        t = threading.Thread(target=server.serve_forever)
        t.start()
        try:
            expected = [short(i) for i in range(3)]
            with ThreadPoolExecutor(3) as pool:
                assert list(pool.map(short, range(3))) == expected
            done('PASS concurrent')
            for disconnect in (False, True):
                parked, release = threading.Event(), threading.Event()
                original = e._exchange
                commands = []
                def gate(line):
                    commands.append(line.split()[0])
                    reply = original(line)
                    if reply[0] == 'MORE' and not parked.is_set():
                        parked.set()
                        assert release.wait(25)
                    return reply
                with patch.object(e, '_exchange', gate):
                    resp = request((' red' if disconnect else ' blue')*12000, True)
                    try:
                        assert parked.wait(45)
                        if disconnect:
                            resp.close()
                        else:
                            with post({'id': resp.getheader('X-Request-Id')}, '/v1/cancel') as answer:
                                assert json.load(answer)['cancelled']
                    finally:
                        release.set()
                    if not disconnect:
                        assert b'request cancelled' in resp.read()
                    assert short(0) == expected[0]
                    assert 'X' in commands, commands
                done('PASS disconnect' if disconnect else 'PASS cancel')
        finally:
            server.shutdown()
            t.join()


with closing(start()) as engine:
    if sys.argv[1] == 'vision':
        vision(engine)
    else:
        faults(engine)
