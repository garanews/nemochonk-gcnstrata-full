"""python3 -m serve.nemo --engine /path/bin --model /path/model.gguf --ctx 8192"""

import sys
import time
import argparse
import ipaddress
import json
import os
import signal
import struct
import sys
from contextlib import closing

from .chat import EngineError
from .engine import Engine
from .progress import ProgressLog
from .server import Server, unique_object
from .tekken import Tekken


# Fixed execution policy for --config only. Most native toggles check
# presence, so even "0" is an override, not a way of disabling a feature.
QUALIFIED = {
    'NEMO_BALANCE': '1',
    'NEMO_BRANCH': '1',
    'NEMO_CDF': '1',
    'NEMO_CHAIN': '1',
    'NEMO_CHUNK': '16384',
    'NEMO_CUTS': '0,11,21,32,44',
    'NEMO_DSA_FUSE': '1',
    'NEMO_DSA_MQA': '4',
    'NEMO_DSA_RADIX': '1',
    'NEMO_DSA_TILE': '1',
    'NEMO_EARLY_HEAD': '1',
    'NEMO_FORK': '1',
    'NEMO_GDP_FUSE': '1',
    'NEMO_LOCK_EMBED': '1',
    'NEMO_MICRO': '256',
    'NEMO_MTP': '1',
    'NEMO_MX_BATCH': '1',
    'NEMO_MX_PLANE': '1',
    'NEMO_PIPE_KV': '1',
    'NEMO_Q8I': '1',
    'NEMO_Q8_FAST': '2',
    'NEMO_SPLIT_HEAD': '1',
    'NEMO_TOP1': '1',
    'NEMO_TOPK': '1',
    'NEMO_WIDE': '1',
}


# Deploy 2026-12-21: native engine aborts mid-decode on some Copilot conversations
# (GD/mtp_verified exit summary, token ~9). Speculation keys below are dropped after
# >=2 engine deaths within an hour -> engine runs QUALIFIED-minus-speculation (legacy
# single-token replies are a supported adapter path). Self-heals: deaths age out of the
# window; operators can `rm /state/deaths` + restart to force full speed now.
SPECULATION = {'NEMO_BRANCH', 'NEMO_CHAIN', 'NEMO_EARLY_HEAD', 'NEMO_FORK',
               'NEMO_GDP_FUSE', 'NEMO_MTP', 'NEMO_TOP1', 'NEMO_TOPK'}
DEATHS = '/state/deaths'

def _recent_deaths(window=3600.0, need=2):
    try:
        with open(DEATHS) as f:
            now = time.time()
            return sum(1 for line in f if line.strip() and now - float(line) < window) >= need
    except (OSError, ValueError):
        return False

def production_policy(env):
    qualified = QUALIFIED
    if env.get('STRATA_DEGRADED') == '1' or _recent_deaths():
        qualified = {k: v for k, v in QUALIFIED.items() if k not in SPECULATION}
        print('[MODE] degraded: speculation OFF (engine deaths >=2 within 1h)',
              file=sys.stderr, flush=True)
    if any(k.startswith('NEMO_') and qualified.get(k) != v for k, v in env.items()):
        raise ValueError('unqualified Nemo runtime option')
    env.update(qualified)


class StrataServer(Server):
    """The standalone service owns its engine and participates in Strata discovery."""

    def health(self):
        return {**super().health(), 'service': 'strata', 'api_monitor': False}

    def service_actions(self):
        # Run in serve_forever's thread. Unwind both context managers so the
        # supervisor sees failure only after pending handlers have drained.
        if self.engine.proc.poll() is not None:
            try:
                with open(DEATHS, 'a') as f:
                    f.write(f'{time.time()}\n')
            except OSError:
                pass
            raise SystemExit('NemoChonk engine exited unexpectedly')


def production_config(path):
    with open(path, encoding='utf-8') as file:
        cfg = json.load(file, object_pairs_hook=unique_object)
    fixed = {'arch': 'nemo', 'exe': '/qualified-strata', 'model_name': 'mistral-5-nano',
             'context': 500000, 'bind': '0.0.0.0', 'port': 8080}
    optional = {}
    if isinstance(cfg, dict) and 'ram_cache_mib' in cfg:
        mib = cfg.pop('ram_cache_mib')
        if type(mib) is not int or not 0 <= mib <= 49152:
            raise ValueError('invalid RAM budget')
        optional_mib = mib
    else:
        optional_mib = 0
    # Pinned, pre-faulted part of the RAM cache. Absent or 0: private mappings.
    arena_mib = cfg.pop('ram_arena_mib', 0) if isinstance(cfg, dict) else 0
    if type(arena_mib) is not int or not 0 <= arena_mib <= optional_mib:
        raise ValueError('invalid RAM arena')
    if isinstance(cfg, dict) and 'vision' in cfg:
        optional['vision'] = cfg.pop('vision')
    if 'vision' in optional and 'vision_gpu' in cfg:
        optional['vision_gpu'] = cfg.pop('vision_gpu')
    if not isinstance(cfg, dict) or cfg.keys() != fixed.keys() | {'model'}:
        raise ValueError('invalid fields')
    for name, value in fixed.items():
        if name == 'context':        # patched deploy: accept any ctx up to model max (1048576)
            if not isinstance(cfg[name], int) or not 2 <= cfg[name] <= 1048576:
                raise ValueError('invalid setting')
            continue
        if type(cfg[name]) is not type(value) or cfg[name] != value:
            raise ValueError('invalid setting')
    model = cfg['model']
    for path in (model, *optional.values()):
        if (not isinstance(path, str) or not os.path.isabs(path) or path.startswith('//')
                or path == '/' or os.path.normpath(path) != path or not path.isprintable()):
            raise ValueError('invalid model path')
    return argparse.Namespace(model=model, engine=cfg['exe'], model_id=cfg['model_name'],
                              ctx=cfg['context'], host=cfg['bind'], port=cfg['port'], **optional, **({'ram_cache_mib': optional_mib} if optional_mib else {}),
                              **({'ram_arena_mib': arena_mib} if arena_mib else {}))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Native NemoChonk text chat server',
                                     allow_abbrev=False, argument_default=argparse.SUPPRESS)
    parser.add_argument('--config', action='append', help='production JSON; use alone')
    parser.add_argument('--model')
    parser.add_argument('--vision-gpu', help='trusted local Pixtral HIP shared library')
    parser.add_argument('--vision', help='pinned Pixtral safetensors (CPU)')
    parser.add_argument('--engine')
    parser.add_argument('--ctx', type=int)
    parser.add_argument('--host')
    parser.add_argument('--port', type=int)
    parser.add_argument('--model-id')
    parser.add_argument('--log-progress', action='store_true', help='emit content-free request progress to stderr')
    parser.add_argument('--api-key', help='comma-separated keys (prefer STRATA_API_KEY)')
    args = parser.parse_args(argv)
    if hasattr(args, 'config'):
        if len(args.config) != 1 or len(vars(args)) != 1:
            parser.error('--config must be used alone, exactly once')
        try:
            args = production_config(args.config[0])
        except (OSError, ValueError, RecursionError):
            parser.error('invalid or unreadable Nemo production config')
        key = os.environ.get('STRATA_API_KEY', '')
        if not key or ',' in key or not key.isascii() or not key.isprintable() or ' ' in key:
            parser.error('production requires one nonempty STRATA_API_KEY')
        try:
            production_policy(os.environ)
            if getattr(args, 'ram_cache_mib', 0):
                os.environ['NEMO_RAM_MIB'] = str(args.ram_cache_mib)
            if getattr(args, 'ram_arena_mib', 0):
                os.environ['NEMO_RAM_ARENA_MIB'] = str(args.ram_arena_mib)
        except ValueError as exc:
            parser.error(str(exc))
        args.log_progress = True
        return args, [key]

    if hasattr(args, 'vision_gpu') and not hasattr(args, 'vision'):
        parser.error('--vision-gpu requires --vision')
    if not hasattr(args, 'model') or not hasattr(args, 'engine'):
        parser.error('provide --model and --engine or --config')
    defaults = dict(ctx=8192, host='127.0.0.1', port=8080, model_id='mistral-5-nano',
                    api_key=os.environ.get('STRATA_API_KEY'))
    args = argparse.Namespace(**(defaults | vars(args)))
    if not 2 <= args.ctx <= 1048576 or not 0 <= args.port <= 65535:
        parser.error('invalid context or port')
    keys = [key.strip() for key in (args.api_key or '').split(',') if key.strip()]
    if args.api_key is not None and not keys:
        parser.error('empty API key')
    if not keys and args.host != 'localhost':
        try:
            local = ipaddress.ip_address(args.host).is_loopback
        except ValueError:
            local = False
        if not local:
            parser.error('set STRATA_API_KEY for non-loopback serving')

    return args, keys


def main():
    args, keys = parse_args()
    if args.engine == '/qualified-strata' and 'NEMO_MTP' in os.environ:
        # Fail closed if the deployed service cannot keep the host embedding
        # table resident. No lock is needed for target-only GPU lookup.
        os.environ['NEMO_LOCK_EMBED'] = '1'

    def terminate(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    try:
        tok = Tekken(args.model)
        with closing(Engine(args.engine, args.model, args.ctx)) as engine:
            with StrataServer((args.host, args.port), engine, tok, args.model_id, keys) as server:
                if getattr(args, 'vision', None):
                    from .vision import Vision
                    if [tok.special[k] for k in ('[IMG]', '[IMG_BREAK]', '[IMG_END]')] != [10, 12, 13]:
                        raise ValueError('incompatible image tokens')
                    server.vision = Vision(args.vision, getattr(args, 'vision_gpu', None))
                if getattr(args, 'log_progress', False):
                    server.log_progress = ProgressLog()
                print(f'NemoChonk ready on port {server.server_port}', file=sys.stderr, flush=True)
                server.serve_forever()
    except KeyboardInterrupt:
        return 0
    except (OSError, EngineError):
        sys.exit('NemoChonk startup failed; check model, engine and listen address')
    except (KeyError, ValueError, IndexError, struct.error):
        sys.exit('Invalid NemoChonk GGUF tokenizer metadata')


if __name__ == '__main__':
    main()
