"""Private D9 test only. Read Ethernet IPv4 TCP from tcpdump -U -w - on
one bridge, filtered to dst host API and dst port. Never persist packets,
headers, or unmarked bodies. D8 closes after one Content-Length request.

Only for an isolated, authorized test on the API host, with a unique random
ASCII marker in test messages. Use a private parent directory and disable
core dumps. Never write pcap to disk. Example (substitute bridge and IP):
  timeout 420 sudo -n tcpdump -p -i BRIDGE -U -s0 -w - \
    'tcp dst port 8080 and dst host IP' | python3 ocm_capture.py NEWDIR MARKER
Best effort: no IP fragments, TLS, pipelining, or overlapping retransmit
reassembly. Check against server counts/order. Not for production telemetry.
"""
import json
import os
import re
import struct
import sys
from pathlib import Path


def capture(stream, dest, tag):
    os.umask(0o077)
    dest.mkdir(mode=0o700)
    header = stream.read(24)
    assert header[:4] == b'\xd4\xc3\xb2\xa1' and header[20:] == b'\1\0\0\0'
    flows = {}
    count = 0
    while h := stream.read(16):
        sec, us, n, _ = struct.unpack('<4I', h)
        ip = stream.read(n)[14:]
        if len(ip) < 40 or ip[0] >> 4 != 4 or ip[9] != 6:
            continue
        tcp = ip[(ip[0] & 15)*4:int.from_bytes(ip[2:4], 'big')]
        if len(tcp) < 20:
            continue
        key = ip[12:20] + tcp[:4]
        seq = int.from_bytes(tcp[4:8], 'big')
        if tcp[13] & 2:
            flows[key] = (seq+1, bytearray(), {})
        if key not in flows:
            continue
        base, data, queue = flows[key]
        chunk = tcp[(tcp[12] >> 4)*4:]
        if chunk:
            queue[(seq-base) % 2**32] = chunk
        while len(data) in queue:
            data.extend(queue.pop(len(data)))
        if tcp[13] & 5 or len(data) > 16 << 20 or len(queue) > 1024:
            flows.pop(key, None)
        end = data.find(b'\r\n\r\n', 0, 16384)
        if end < 0:
            continue
        length = re.search(rb'(?im)^content-length: *(\d+)', data[:end])
        if not data.startswith(b'POST ') or not length:
            flows.pop(key, None)
            continue
        size = int(length[1])
        if len(data) < end+4+size:
            continue
        flows.pop(key, None)
        body = data[end+4:end+4+size]
        if tag not in body:
            continue
        req = json.loads(body)
        if (not isinstance(req.get('messages'), list) or
                tag.decode('ascii') not in str(req['messages'])):
            continue
        count += 1
        (dest / f'{count:04}.req.json').write_bytes(body)
        print(count, sec, len(body), flush=True)


if __name__ == '__main__':
    marker = sys.argv[2].encode('ascii')
    assert len(marker) >= 12
    capture(sys.stdin.buffer, Path(sys.argv[1]), marker)
