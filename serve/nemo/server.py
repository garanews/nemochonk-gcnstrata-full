"""OpenAI chat completions over HTTP/1.1. One request per connection."""

import hmac
import json
import math
import random
import secrets
import select
import socket
import threading
import time
import uuid
from contextlib import contextmanager, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .chat import EngineError, Invalid, Output, dumps, render, require, tool_policy
from .engine import Cancelled
from .progress import Progress


KEEPALIVE_S = 10.0
MAX_CONNECTIONS = 32
MAX_PREPARING = 2
MAX_JOBS = 8
SAMPLING_DEFAULTS = {'temperature': 1.0, 'top_p': 1.0, 'top_k': 0, 'min_p': 0.0}


class Server(ThreadingHTTPServer):
    # Drain workers before shutting down the subprocess.
    daemon_threads = False

    def __init__(self, address, engine, tok, model, keys=()):
        self.vision = None
        self.engine = engine
        self.tok = tok
        self.model = model
        self.keys = keys
        if len(keys) > 1:
            tok.cache_blocks = False
        self.spaces = [secrets.token_bytes(32) for _ in keys or (None,)]
        self.connections = set()
        self.connection_lock = threading.RLock()
        self.preparing = 0
        self.jobs = {}
        self.total = 0
        self.latest = None
        self.recent = __import__('collections').deque(maxlen=50)
        self.progress = None
        self.log_progress = None
        self.mutex = threading.Lock()
        self.stopping = threading.Event()
        super().__init__(address, Handler)

    def health(self):
        # Engine construction waits for READY before the listener is created.
        loaded = self.engine.proc.poll() is None and not self.stopping.is_set()
        return {'status': 'ok' if loaded else 'unavailable', 'loaded': loaded,
                'model': self.model, 'max_context': self.engine.ctx,
                'api_key': bool(self.keys), 'images': self.vision is not None}

    @contextmanager
    def slot(self, check, progress):
        with self.engine.session(check) as engine:
            with self.mutex:
                self.progress = progress
            try:
                yield engine
            finally:
                with self.mutex:
                    self.progress = None

    def note(self, p):
      try:
        rec = {'t': int(time.time()), 'state': getattr(p, 'tag', '?'),
               'prompt': getattr(p, 'prompt', 0), 'reused': getattr(p, 'reused', 0) or 0,
               'mode': getattr(p, 'mode', ''), 'out': getattr(p, 'generated', 0),
               'reasoning': getattr(p, 'reasoning', 0),
               'pp_tps': round(getattr(p, 'pp_rate', 0) or 0, 1),
               'tg_tps': round(getattr(p, 'tg_rate', 0) or 0, 1),
               'mtp': [getattr(p, 'accepted', 0), getattr(p, 'offered', 0)],
               'ttft_s': round(getattr(p, 'ttft', 0) or 0, 2),
               'dur_s': round(getattr(p, 'total_s', 0) or 0, 1)}
        with self.mutex:
            self.recent.append(rec)
      except Exception:
        pass

    def slots(self):
        if not self.health()['loaded']:
            return []
        with self.mutex:
            size = self.progress.prompt if self.progress else None
            return [{'id': 0, 'n_ctx': self.engine.ctx, 'is_processing': size is not None,
                     'n_prompt_tokens': size if size is not None else (self.latest or {}).get('prompt_total', 0)}]

    def metrics(self):
        # AgentOps counters only. No prompts, IDs, arguments or output text.
        with self.mutex:
            admitted = len(self.jobs) + self.preparing
            running = int(self.engine.lock.locked())
            live = {'state': 'busy' if admitted else 'idle', 'running': running, 'queued': admitted - running}
            if self.progress:
                live['progress'] = self.progress.live
            return {'engine': {'context': self.engine.ctx}, 'totals': {'requests': self.total},
                    'live': live,
                    'requests': [self.latest] if self.latest else [],
                    'recent': list(self.recent)[::-1][:25]}

    def process_request(self, request, client_address):
        # Bound workers before ThreadingMixIn creates a thread, even for peers
        # that have not sent a request line yet. Never block the accept loop.
        with self.connection_lock:
            full = len(self.connections) >= MAX_CONNECTIONS
            if not full:
                self.connections.add(request)
        if full:
            with suppress(OSError):
                request.send(b'HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\n'
                             b'Content-Length: 0\r\n\r\n', socket.MSG_DONTWAIT)
            self.shutdown_request(request)
            return
        super().process_request(request, client_address)

    def shutdown_request(self, request):
        try:
            super().shutdown_request(request)
        finally:
            with self.connection_lock:
                self.connections.discard(request)

    def server_close(self):
        self.stopping.set()
        # Unblock incomplete headers/bodies, preserving writes for final errors.
        with self.connection_lock:
            for conn in self.connections:
                with suppress(OSError):
                    conn.shutdown(socket.SHUT_RD)
        # Let normal cancellation drain first. Don't wait a full IPC deadline
        # on intentional shutdown; service_actions is no longer running here.
        if self.engine.lock.acquire(timeout=2):
            self.engine.lock.release()
        else:
            self.engine.proc.kill()
        super().server_close()
        if self.log_progress is not None:
            self.log_progress.close()
            self.log_progress = None

    def handle_error(self, request, client_address):
        # Never dump raw request lines, headers, prompts or backend diagnostics.
        pass


def unique_object(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), 'duplicate JSON key')
    return obj


def finite_number(value):
    number = float(value)
    require(math.isfinite(number), 'invalid JSON number')
    return number


def options(req, ctx, size):
    limit = req.get('max_completion_tokens')
    if limit is None:
        limit = req.get('max_tokens')
    if limit is None:
        limit = ctx - size
    require(type(limit) is int and limit > 0, 'expected a positive token limit')
    temp = SAMPLING_DEFAULTS['temperature'] if req.get('temperature') is None else req['temperature']
    top_p = SAMPLING_DEFAULTS['top_p'] if req.get('top_p') is None else req['top_p']
    top_k = req.get('top_k', SAMPLING_DEFAULTS['top_k'])
    min_p = req.get('min_p', SAMPLING_DEFAULTS['min_p'])
    seed = req.get('seed')
    require(type(temp) in (int, float) and 0 <= temp <= 2, 'invalid temperature')
    require(type(top_p) in (int, float) and 0 < top_p <= 1, 'invalid top_p')
    require(type(top_k) is int and 0 <= top_k <= 262144, 'invalid top_k')
    require(type(min_p) in (int, float) and 0 <= min_p <= 1, 'invalid min_p')
    require(seed is None or type(seed) is int, 'invalid seed')
    require(type(req.get('n', 1)) is int and req.get('n', 1) == 1, 'only n=1 is supported')
    for key, default in (('repetition_penalty', 1), ('frequency_penalty', 0), ('presence_penalty', 0)):
        value = req.get(key, default)
        require(type(value) in (int, float) and value == default, 'unsupported sampling option')
    require(req.get('logprobs', False) is False and req.get('logit_bias', {}) == {}, 'unsupported sampling option')
    require(req.get('response_format') in (None, {'type': 'text'}), 'only text output is supported')
    stops = req.get('stop')
    if stops is None:
        stops = []
    if isinstance(stops, str):
        stops = [stops]
    require(isinstance(stops, list) and len(stops) <= 4 and
            all(isinstance(s, str) and 0 < len(s) <= 256 for s in stops), 'invalid stop')
    stream = req.get('stream', False)
    stream_options = req.get('stream_options')
    if stream_options is None:
        stream_options = {}
    require(type(stream) is bool and isinstance(stream_options, dict), 'invalid streaming options')
    require(type(stream_options.get('include_usage', False)) is bool, 'invalid include_usage')
    return (min(limit, ctx - size), temp, top_p, top_k, min_p, random.Random(seed), stops,
            stream, stream_options.get('include_usage', False),
            tool_policy(req))


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    timeout = 30
    streaming = False

    def log_message(self, *args):
        pass

    def headers_for(self, status, mime, size=None):
        self.close_connection = True
        self.send_response(status)
        self.send_header('Connection', 'close')
        self.send_header('Content-Type', mime)
        self.send_header('Cache-Control', 'no-store')
        if size is not None:
            self.send_header('Content-Length', str(size))
        if hasattr(self, 'job_id'):
            self.send_header('X-Request-Id', self.job_id)
        self.end_headers()

    def reply(self, obj, status=200):
        data = dumps(obj).encode()
        self.headers_for(status, 'application/json', len(data))
        self.wfile.write(data)

    def event(self, obj):
        self.wfile.write(b'data: ' + dumps(obj).encode() + b'\n\n')

    def error(self, code, message):
        obj = {'error': {'message': message, 'type': 'server_error' if code >= 500 else 'invalid_request_error',
                         'code': code}}
        if self.streaming:
            self.event(obj)
            self.wfile.write(b'data: [DONE]\n\n')
        else:
            self.reply(obj, code)

    def authorized(self):
        auth = self.headers.get('Authorization', '').split(None, 1)
        given = self.headers.get('x-api-key', '').strip()
        if len(auth) == 2 and auth[0].lower() == 'bearer':
            given = auth[1].strip()
        for i, key in enumerate(self.server.keys or (None,)):
            if key is None or hmac.compare_digest(given.encode(), key.encode()):
                self.space = self.server.spaces[i]
                return True
        self.error(401, 'unauthorized')
        return False

    def do_GET(self):
        path = self.path.partition('?')[0]
        if path in ('/', '/monitor'):
            import os as _os
            try:
                data = open(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'monitor.html'), 'rb').read()
            except OSError:
                data = b'monitor.html missing'
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)
        elif path in ('/health', '/api/health'):
            health = self.server.health()
            self.reply(health, 200 if health['loaded'] else 503)
        elif self.authorized():
            if path == '/v1/status':
                status = self.server.health()
                with self.server.mutex:
                    status['activity'] = {'in_flight': len(self.server.jobs) + self.server.preparing}
                self.reply(status)
            elif path == '/slots':
                self.reply(self.server.slots())
            elif path == '/props':
                if not self.server.health()['loaded']:
                    self.error(503, 'the engine is not running')
                    return
                self.reply({'total_slots': 1, 'model_alias': self.server.model, 'modalities': {'vision': self.server.vision is not None},
                            'default_generation_settings': {'n_ctx': self.server.engine.ctx,
                                                            'params': {**SAMPLING_DEFAULTS, 'n_predict': -1}}})
            elif path == '/metrics':
                self.reply(self.server.metrics())
            elif path == '/api-info':
                import os as _os
                e = self.server.engine
                ver = ''
                try:
                    import datetime
                    ver = datetime.datetime.utcfromtimestamp(_os.path.getmtime(getattr(e, 'binary', ''))).strftime('%Y-%m-%d')
                except OSError:
                    pass
                self.reply({'model': self.server.model,
                          'context': self.server.engine.ctx,
                          'engine': getattr(e, 'binary', 'strata-nemo'), 'engine_build': ver,
                          'vision': self.server.vision is not None,
                          'mtp': 'chained (QUALIFIED NEMO_MTP/CHAIN/TOP1/EARLY_HEAD/FORK)',
                          'kv': 'E4M3 + FP16 index (NEMO_Q8I)',
                          'max_connections': 32})
            elif path == '/api-gpu':
                import os as _os
                def _rd(dv, *rels):
                    for rel in rels:
                        try:
                            return int(open(_os.path.join(dv, rel)).read().strip())
                        except (OSError, ValueError):
                            pass
                    return None
                gpus = []
                for rn in sorted(_os.listdir('/dev/dri')):
                    if not rn.startswith('renderD'):
                        continue
                    dv = '/sys/class/drm/%s/device' % rn
                    t = pw = None
                    hm = _os.path.join(dv, 'hwmon')
                    try:
                        for h in _os.listdir(hm):
                            t = t if t is not None else _rd(hm, h + '/temp1_input')
                            if pw is None:
                                for f in ('power1_average', 'power1_input'):
                                    pw = _rd(hm, h + '/' + f)
                                    if pw is not None:
                                        break
                    except OSError:
                        pass
                    vu, vt = _rd(dv, 'mem_info_vram_used'), _rd(dv, 'mem_info_vram_total')
                    gpus.append({'dev': rn, 'busy': _rd(dv, 'gpu_busy_percent'), 'vram_used': vu,
                                 'vram_total': vt, 'temp_c': None if t is None else t // 1000,
                                 'power_w': None if pw is None else pw // 1000000})
                mem = {}
                try:
                    for line in open('/proc/meminfo'):
                        k = line.split(':')[0]
                        if k in ('MemTotal', 'MemAvailable'):
                            mem[k.lower() + '_kb'] = int(line.split()[1])
                except OSError:
                    pass
                self.reply({'gpus': gpus, 'mem': mem})
            elif path in ('/models', '/v1/models'):
                host_hdr = self.headers.get('Host', '')
                port = host_hdr.split(':')[-1] if ':' in host_hdr else ''
                data = [{
                    'id': self.server.model,
                    'name': self.server.model,
                    'object': 'model',
                    'created': 0,
                    'owned_by': 'strata',
                    'root': self.server.model,
                    'modalities': {'input': ['text', 'image'] if self.server.vision else ['text'],
                                   'output': ['text']},
                    'context_length': self.server.engine.ctx
                }]
                if port in ('8010', '8011'):
                    data.append({
                        'id': f'{self.server.model}-{port}',
                        'name': f'{self.server.model}-{port}',
                        'object': 'model',
                        'created': 0,
                        'owned_by': 'strata',
                        'root': self.server.model,
                        'modalities': {'input': ['text', 'image'] if self.server.vision else ['text'],
                                       'output': ['text']},
                        'context_length': self.server.engine.ctx
                    })
                self.reply({'object': 'list', 'data': data})
            elif path.startswith('/v1/models/') or path.startswith('/models/'):
                req_m = path.split('/')[-1]
                self.reply({
                    'id': req_m or self.server.model,
                    'name': req_m or self.server.model,
                    'object': 'model',
                    'created': 0,
                    'owned_by': 'strata',
                    'root': self.server.model,
                    'modalities': {'input': ['text', 'image'] if self.server.vision else ['text'],
                                   'output': ['text']},
                    'context_length': self.server.engine.ctx
                })
            else:
                self.error(404, 'not found')

    def body(self, maximum=16 * 1024 * 1024):
        lengths = self.headers.get_all('Content-Length', [])
        require(len(lengths) == 1 and lengths[0].isascii() and lengths[0].isdigit()
                and 'Transfer-Encoding' not in self.headers, 'expected Content-Length')
        size = int(lengths[0])
        require(0 < size <= maximum, 'invalid request size')
        raw = self.rfile.read(size)
        require(len(raw) == size)
        obj = json.loads(raw.decode(), object_pairs_hook=unique_object,
                         parse_float=finite_number, parse_constant=finite_number)
        require(isinstance(obj, dict))
        return obj

    def prepare(self):
        request = self.body()
        _m = request.get('model', self.server.model)
        require(isinstance(_m, str) and (_m == self.server.model or _m.startswith(self.server.model)),
                'unknown model')   # deploy patch: accept model-id suffixes like mistral-5-nano-8010 (Copilot LM sends the picker id)
        self.images = [] if self.server.vision else None
        ids = render(self.server.tok, request, self.server.engine.ctx, self.images)
        settings = options(request, self.server.engine.ctx, len(ids))
        self.job_id = 'chatcmpl-' + uuid.uuid4().hex
        self.cancel = threading.Event()
        self.peer = select.poll()
        self.peer.register(self.connection, select.POLLIN if request.get('stream') else 0)
        return ids, settings, request.get('reasoning_effort') or 'high'

    def do_POST(self):
        received = time.monotonic()
        if not self.authorized():
            return
        path = self.path.partition('?')[0]
        try:
            if path == '/v1/cancel' or (path.startswith('/v1/chat/completions/') and path.endswith('/cancel')):
                key = self.body(4096).get('id') if path == '/v1/cancel' else path.split('/')[-2]
                require(isinstance(key, str))
                with self.server.mutex:
                    job = self.server.jobs.get(key)
                    if job:
                        job.set()
                self.reply({'cancelled': bool(job)}, 200 if job else 404)
                return
            if path not in ('/v1/chat/completions', '/chat/completions'):
                self.error(404, 'not found')
                return
            with self.server.mutex:
                busy = (self.server.preparing >= MAX_PREPARING or
                        len(self.server.jobs) + self.server.preparing >= MAX_JOBS)
                if not busy:
                    self.server.preparing += 1
            if busy:
                self.error(429, 'server busy')
                return
            try:
                ids, settings, effort = self.prepare()
            except BaseException:
                with self.server.mutex:
                    self.server.preparing -= 1
                raise
        except Invalid as exc:
            self.error(400, str(exc))
            return
        except (ValueError, RecursionError, TypeError, OverflowError):
            self.error(400, 'invalid request')
            return
        with self.server.mutex:
            self.server.preparing -= 1
            self.server.jobs[self.job_id] = self.cancel
            self.server.total += 1
            number = self.server.total
            pending = len(self.server.jobs) - 1
        progress = Progress(number, received, len(ids), self.server.log_progress)
        try:
            finish = self.complete(ids, progress, effort, pending, *settings)
        except Cancelled:
            progress.end('CANCEL', f'stage={progress.stage}')
            self.server.note(progress)
            self.error(409, 'request cancelled')
        except EngineError:
            progress.end('ERROR', f'stage={progress.stage} code=502')
            self.server.note(progress)
            self.error(502, 'native engine failed')
        except OSError:
            progress.end('CANCEL', f'stage={progress.stage} cause=connection')
            self.server.note(progress)
            raise
        except Exception:
            progress.end('ERROR', f'stage={progress.stage} cause=internal')
            self.server.note(progress)
            raise
        else:
            progress.end('DONE', f'finish={finish}')
            self.server.note(progress)
        finally:
            with self.server.mutex:
                del self.server.jobs[self.job_id]

    @contextmanager
    def keepalive(self):
        if not self.streaming:
            yield
            return
        # A blocking command or buffered decode can exceed an HTTP idle timeout. Only
        # write SSE comments here; the handler owns all native IPC and resets.
        done = threading.Event()

        def heartbeat():
            while not done.wait(KEEPALIVE_S):
                try:
                    with self.comment_lock:
                        self.wfile.write(b': keep-alive\n\n')
                except OSError:
                    self.cancel.set()
                    return

        worker = threading.Thread(target=heartbeat)
        worker.start()
        try:
            yield
        finally:
            done.set()
            worker.join()

    def check(self):
        if self.cancel.is_set() or self.server.stopping.is_set():
            raise Cancelled()
        # A FIN can be a valid shutdown(SHUT_WR), not a disconnect. A reset
        # or failed write is definitive. Probe a streaming FIN once with a
        # legal SSE comment; never send speculative headers for JSON replies.
        for _, events in self.peer.poll(0):
            if events & (select.POLLERR | select.POLLHUP | select.POLLNVAL):
                raise ConnectionAbortedError()
            if events & select.POLLIN:
                self.peer.modify(self.connection, 0)  # Keep watching for resets, not read EOF.
                with self.comment_lock:
                    self.wfile.write(b':\n\n')
                if self.peer.poll(10):
                    raise ConnectionAbortedError()

    def complete(self, ids, progress, effort, pending, limit, temp, top_p, top_k, min_p, rng,
                 stops, stream, include_usage, allow_tools):
        progress.log('REQ', f'prompt={len(ids)} effort={effort} stream={int(stream)} '
                            f'limit={limit} pending={pending}')
        base = {'id': self.job_id, 'model': self.server.model, 'created': int(time.time()),
                'object': 'chat.completion.chunk' if stream else 'chat.completion'}
        content, reasoning, calls = [], [], []
        output = Output(self.server.tok, stops, allow_tools, ids)

        def emit(delta, finish=None):
            if stream:
                choice = {'index': 0, 'delta': delta, 'finish_reason': finish}
                with self.comment_lock:
                    self.event({**base, 'choices': [choice]})
                    if progress.first_delta is None and delta and 'role' not in delta:
                        progress.first_delta = time.monotonic() - progress.started
            elif 'content' in delta:
                content.append(delta['content'])
            elif 'reasoning_content' in delta:
                reasoning.append(delta['reasoning_content'])
            elif 'tool_calls' in delta:
                call, = delta['tool_calls']
                if 'id' in call:
                    calls.append({k: v for k, v in call.items() if k != 'index'})
                else:
                    calls[-1]['function']['arguments'] += call['function']['arguments']

        if stream:
            self.headers_for(200, 'text/event-stream; charset=utf-8')
            self.comment_lock = threading.Lock()
            self.streaming = True
            emit({'role': 'assistant'})
        queued_at = time.monotonic()
        with self.keepalive(), self.server.slot(self.check, progress) as engine:
            progress.start(queued_at)
            started = time.monotonic()
            # A single credential is already partitioned by process lifetime.
            # Never silently downgrade multi-key engines to an unscoped pipe.
            if len(self.server.keys) > 1 or getattr(engine, 'ram_enabled', False):
                if engine.bind_space(self.space) and self.server.vision:
                    self.server.vision.cache.clear()
                    self.server.vision.used = 0
            visual = hits = ms = 0
            if self.server.vision:
                visual, hits, ms = self.server.vision.bind(engine, self.images, self.check)
            previous = engine.position
            reused = engine.prefill(ids, self.check, progress.more)
            prompt_s = time.monotonic() - started
            progress.prefilled(reused, previous, prompt_s, getattr(engine, 'cache_source', None))
            decode_s = 0.0
            for count in range(1, limit + 1):
                self.check()
                started = time.monotonic()
                token = engine.sample(temp, top_p, top_k, rng.getrandbits(63), min_p)
                now = time.monotonic()
                decode_s += now - started
                progress.sampled(count, decode_s, now, engine)
                self.check()
                deltas = output.feed(token)
                progress.decoded(output.mode == 'reasoning', output.reasoning_tokens, now)
                for delta in deltas:
                    emit(delta)
                if output.done:
                    break
            if not output.done:
                for delta in output.finish():
                    emit(delta)
            fresh = len(ids) - reused
            offered = getattr(engine, 'drafts_offered', 0)
            accepted = getattr(engine, 'drafts_accepted', 0)
            with self.server.mutex:
                self.server.latest = {'prompt_total': len(ids), 'prompt_read': fresh, 'reused': reused,
                                      'engine_generated': count, 'output_tokens': count,
                                      'drafts_offered': offered, 'drafts_accepted': accepted,
                                      'reasoning_tokens': output.reasoning_tokens, 'reasoning_recoveries': 0}
        progress.stage = 'response'
        timings = {'prompt_n': fresh, 'cache_n': reused, 'predicted_n': count,
                   'draft_n': offered, 'draft_n_accepted': accepted,
                   'prompt_ms': prompt_s * 1000, 'predicted_ms': decode_s * 1000,
                   'prompt_per_second': fresh / prompt_s if prompt_s else None,
                   'predicted_per_second': count / decode_s if decode_s else None}
        finish = ('tool_calls' if output.index >= 0 and not output.stopped else 'stop') if output.done else 'length'
        usage = {'prompt_tokens': len(ids), 'completion_tokens': count, 'total_tokens': len(ids) + count,
                 'prompt_tokens_details': {'cached_tokens': reused},
                 'completion_tokens_details': {'reasoning_tokens': output.reasoning_tokens}}
        if visual:
            timings.update(vision_ms=ms, vision_cache_hits=hits)
            usage['prompt_tokens_details']['image_tokens'] = visual
        if stream:
            emit({}, finish)
            if include_usage:
                self.event({**base, 'choices': [], 'usage': usage, 'timings': timings})
            self.wfile.write(b'data: [DONE]\n\n')
        else:
            message = {'role': 'assistant', 'content': ''.join(content) or (None if calls else '')}
            if reasoning:
                message['reasoning_content'] = message['reasoning'] = ''.join(reasoning)
            if calls:
                message['tool_calls'] = calls
            choice = {'index': 0, 'message': message, 'finish_reason': finish}
            self.reply({**base, 'choices': [choice], 'usage': usage, 'timings': timings})
        return finish
