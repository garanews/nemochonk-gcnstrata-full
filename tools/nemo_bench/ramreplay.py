"""Loopback-only seeded HTTP replay. Never emit prompts or completions."""
import hashlib
import http.client
import json
import os
from pathlib import Path
import sys
import threading
import time
from contextlib import closing

sys.path.insert(0, str(Path.cwd()))
from serve.nemo.engine import Engine
from serve.nemo.server import Server
from serve.nemo.tekken import Tekken

progress = Path(os.environ['STRATA_PROGRESS'])
model = os.environ['p']
clock = time.monotonic


def replay(server, path, i):
    body = json.loads(path.read_bytes())
    body.update(seed=1234+i, max_tokens=32, stream=True, stream_options={'include_usage': True})
    body.pop('max_completion_tokens', None)
    payload = json.dumps(body).encode()
    with closing(http.client.HTTPConnection(*server.server_address, timeout=600)) as client:
        start = clock()
        client.request('POST', '/v1/chat/completions', payload, {'Content-Type': 'application/json'})
        response = client.getresponse()
        assert response.status == 200, (i, response.status)
        ttft = None
        digest = hashlib.sha256()
        timing = None
        for line in response:
            if not line.startswith(b'data: ') or line.startswith(b'data: [DONE]'):
                continue
            frame = json.loads(line[6:])
            if 'timings' in frame:
                timing = frame['timings']
            for choice in frame.get('choices', []):
                delta = choice['delta']
                if delta and 'role' not in delta and ttft is None:
                    ttft = clock()-start
                for call in delta.get('tool_calls', []):
                    call.pop('id', None)
                digest.update(json.dumps(choice, sort_keys=True).encode())
        assert timing and ttft is not None, i
        print(json.dumps(dict(i=i, ttft=ttft, digest=digest.hexdigest(), **timing)), flush=True)
        with progress.open('a') as f:
            print('replay', i, file=f)


with closing(Engine('./native/strata-nemo', model, 500000)) as engine:
    with Server(('127.0.0.1', 0), engine, Tekken(model), 'mistral-5-nano') as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            for i, path in enumerate(sorted(Path(sys.argv[1]).glob('*.req.json'))):
                replay(server, path, i)
        finally:
            server.shutdown()
            thread.join()
