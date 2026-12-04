"""
EXL3_TP_SEND_STATS=1: cost of the TP command pipes, per command function. Parent side: pickling (ForkingPickler,
the same as Connection.send) and the pipe write, plus message size. Worker side: idle wait for the next command,
then read + unpickle, and the result send. Printed every EXL3_TP_SEND_STATS_EVERY messages (default 3000) as
" -- tp send stats (...)" lines. Measurement runs only; default off, then plain conn.send / conn.recv.
"""
from __future__ import annotations
import collections, os, time
from multiprocessing.connection import Connection
from multiprocessing.reduction import ForkingPickler

ON = os.environ.get("EXL3_TP_SEND_STATS", "0") not in ("", "0")
EVERY = int(os.environ.get("EXL3_TP_SEND_STATS_EVERY", "3000") or 3000)
_st = collections.defaultdict(lambda: [0, 0, 0.0, 0.0, 0.0])      # count, bytes, pickle s, write s, max write s
_n = [0]


def _name(msg):
    if isinstance(msg, tuple) and msg:
        return getattr(msg[0], "__name__", type(msg[0]).__name__)
    return type(msg).__name__ if not isinstance(msg, str) else msg


def _dump(tag, st):
    rows = sorted(st.items(), key = lambda kv: -(kv[1][2] + kv[1][3]))
    out = [f" -- tp send stats ({tag}, {sum(v[0] for v in st.values())} msgs):"]
    for k, (c, b, tp, tw, mw) in rows[:12]:
        out.append(f"      {k:40s} n {c:6d}  {b / max(c, 1):8.0f} B  pickle {1e6 * tp / max(c, 1):6.1f} us  "
                   f"write {1e6 * tw / max(c, 1):6.1f} us (max {1e6 * mw:7.0f})")
    print("\n".join(out), flush = True)


def send(conn, msg, tag = "parent"):
    if not ON or not isinstance(conn, Connection):
        conn.send(msg)
        return
    t0 = time.perf_counter()
    buf = ForkingPickler.dumps(msg)
    t1 = time.perf_counter()
    conn.send_bytes(buf)
    t2 = time.perf_counter()
    s = _st[_name(msg)]
    s[0] += 1; s[1] += len(buf); s[2] += t1 - t0; s[3] += t2 - t1; s[4] = max(s[4], t2 - t1)
    _n[0] += 1
    if _n[0] % EVERY == 0:
        _dump(tag, _st)


_wst = collections.defaultdict(lambda: [0, 0.0, 0.0, 0.0, 0.0])    # count, wait s, recv s, result send s, max recv
_wn = [0]
_wlast = [None]


def worker_recv(conn, device):
    """Blocking recv of the next command; with stats: idle wait and read+unpickle timed separately"""
    if not ON:
        return conn.recv()
    t0 = time.perf_counter()
    conn.poll(None)
    t1 = time.perf_counter()
    msg = conn.recv()
    t2 = time.perf_counter()
    k = _name(msg)
    s = _wst[k]; s[0] += 1; s[1] += t1 - t0; s[2] += t2 - t1; s[4] = max(s[4], t2 - t1)
    _wlast[0] = k
    return msg


def worker_send(conn, result, device):
    if not ON:
        conn.send(result)
        return
    t0 = time.perf_counter()
    conn.send(result)
    k = _wlast[0]
    if k is not None:
        _wst[k][3] += time.perf_counter() - t0
    _wn[0] += 1
    if _wn[0] % EVERY == 0:
        rows = sorted(_wst.items(), key = lambda kv: -kv[1][2])
        out = [f" -- tp send stats (worker {device}, {_wn[0]} msgs):"]
        for k, (c, w, r, rs, mr) in rows[:12]:
            out.append(f"      {k:40s} n {c:6d}  idle wait {1e6 * w / max(c, 1):8.0f} us  read+unpickle "
                       f"{1e6 * r / max(c, 1):6.1f} us (max {1e6 * mr:6.0f})  result send {1e6 * rs / max(c, 1):6.1f} us")
        print("\n".join(out), flush = True)
