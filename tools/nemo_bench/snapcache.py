"""Private single-writer lab snapshot cache. Never used by production."""
from array import array
import hashlib
import json
import os
from pathlib import Path


class Cache:
    def __init__(self, path, model, elf, ctx, prepare=False):
        self.root = Path(path).absolute()
        if self.root.is_symlink():
            raise ValueError('use a private directory in declared scratch')
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        st = self.root.stat()
        if st.st_uid != os.getuid() or st.st_mode & 0o077:
            raise ValueError('snapshot directory must be private')
        self.cap = int(os.getenv('SNAP_GIB', '9')) << 30
        self.ctx = ctx
        # Only reuse a receipt for the same immutable GGUF inode/version.
        info = os.stat(model)
        identity = [info.st_dev, info.st_ino, info.st_size, info.st_ctime_ns]
        receipt = self.root / 'weights.json'
        try:
            rec = json.loads(receipt.read_text())
        except (OSError, ValueError):
            rec = {}
        if rec.get('identity') != identity:
            if not prepare:
                raise RuntimeError("prepare weights receipt outside lease: python3 snapcache.py DIR MODEL")
            with open(model, 'rb') as f:
                sha = hashlib.file_digest(f, 'sha256').hexdigest()
            rec = dict(identity=identity, sha=sha)
            tmp = receipt.with_suffix('.tmp')
            tmp.write_text(json.dumps(rec))
            tmp.replace(receipt)
        self.model = rec['sha']
        self.arith = os.getenv('NEMO_SNAP_ARITH', elf)
        for digest in (self.model, self.arith):
            if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
                raise ValueError('expected lowercase sha256')
        os.environ.update(NEMO_STATE_TEST='1', NEMO_SNAP_DIR=str(self.root),
                          NEMO_SNAP_MODEL=self.model, NEMO_SNAP_ARITH=self.arith)
        flags = sorted((k, v) for k, v in os.environ.items()
                       if k.startswith('NEMO_') and not k.startswith('NEMO_SNAP_'))
        self.namespace = json.dumps([ctx, self.arith, self.model, flags]).encode()
        for tmp in self.root.glob('.publish-[0-9]*'):
            tmp.unlink()

    def identify(self, seq):
        digest = hashlib.sha256(array('i', seq)).hexdigest()
        key = hashlib.sha256(self.namespace + b'prompt' + digest.encode()).hexdigest()
        return key, digest

    def room(self, n):
        need = (320 << 20) + n * 8000
        if need > self.cap:
            return False
        files = sorted((f for f in self.root.iterdir() if len(f.name) == 64 and
                        all(c in '0123456789abcdef' for c in f.name) and not f.is_symlink()),
                       key=lambda f: f.stat().st_mtime_ns)
        used = sum(f.stat().st_size for f in files)
        while True:
            stat = os.statvfs(self.root)
            available = int(next(x for x in Path('/proc/meminfo').read_text().splitlines()
                                 if x.startswith('MemAvailable:')).split()[1]) * 1024
            if available < (80 << 30) + need:
                return False
            if used + need <= self.cap and stat.f_bavail * stat.f_frsize >= (40 << 30) + need:
                return True
            if not files:
                return False
            victim = files.pop(0)
            used -= victim.stat().st_size
            victim.unlink()

    def transfer(self, engine, seq, save=False):
        key, digest = self.identify(seq)
        if save and not self.room(len(seq)):
            return False
        cmd = f'{"SW" if save else "SL"} {key} {digest}\n'.encode()
        reply = engine._round_trip(cmd, 300).strip()
        if reply.startswith(('MISS ', 'ERR ')):
            return False
        if reply != f'OK {len(seq)}':
            raise RuntimeError(reply)
        if not save:
            engine._mirror = array('i', seq)
            engine.position = len(seq)
            engine.drafts_offered = engine.drafts_accepted = 0
            engine._stats_reply = True
            os.utime(self.root / key, None)
        return True


if __name__ == '__main__':
    import sys
    Cache(sys.argv[1], sys.argv[2], '0' * 64, 0, prepare=True)
