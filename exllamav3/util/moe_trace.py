"""
EXL3_MOE_TRACE=<dir>: record the expert selection of every decode/verify MoE call (rows <= EXL3_MOE_TRACE_ROWS,
default 16), for moe_balance.py, which replays it against other expert placements.

Every TP rank writes moe_meta_<pid>.json (its expert range per layer). The rank holding expert 0 also writes the
selections, moe_sel_<pid>_<part>.npz, every EXL3_MOE_TRACE_FLUSH calls (default 2048) and at exit. With replicated
routing every rank selects the same experts, so one rank's record is the whole picture. Costs one small device copy
per MoE call and a sync per flush; for measurement runs only. Default off.
"""
from __future__ import annotations
import atexit, json, os, threading
import torch

DIR = os.environ.get("EXL3_MOE_TRACE", "")
ROWS = int(os.environ.get("EXL3_MOE_TRACE_ROWS", "16"))
FLUSH = int(os.environ.get("EXL3_MOE_TRACE_FLUSH", "2048"))

_lock = threading.Lock()
_meta = {}
_buf = []
_part = 0


def _write_meta():
    path = os.path.join(DIR, f"moe_meta_{os.getpid()}.json")
    with open(path + ".tmp", "w") as f:
        json.dump(_meta, f)
    os.replace(path + ".tmp", path)


def _flush():
    global _buf, _part
    if not _buf:
        return
    import numpy as np
    buf, _buf = _buf, []
    layers = np.array([b[0] for b in buf], dtype = np.int16)
    rows = np.array([b[1].shape[0] for b in buf], dtype = np.int16)
    sel = torch.cat([b[1] for b in buf]).cpu().numpy()
    np.savez(os.path.join(DIR, f"moe_sel_{os.getpid()}_{_part:04d}.npz"), layer = layers, rows = rows, sel = sel)
    _part += 1


def record(module, selected_experts, params):
    if not DIR or params.get("tp_warmup") or params.get("activate_all_experts"):
        return
    with _lock:
        key = module.key
        m = _meta.get(key)
        if m is None:
            os.makedirs(DIR, exist_ok = True)
            first = module.routing_first or 0
            nloc = module.num_local_experts if module.num_local_experts is not None else module.num_experts
            m = _meta[key] = {
                "idx": len(_meta),
                "num_experts": module.num_experts,
                "top_k": module.num_experts_per_tok,
                "first": first,
                "last": first + nloc,
                "intermediate_size": module.intermediate_size,
                "device": str(module.device),
                "records": first == 0 and nloc > 0,
            }
            _write_meta()
        if not m["records"] or selected_experts.shape[0] > ROWS:
            return
        _buf.append((m["idx"], selected_experts.detach().to(torch.int16).clone()))
        if len(_buf) >= FLUSH:
            _flush()


if DIR:
    def _at_exit():
        with _lock:
            try:
                _flush()
            except Exception as e:
                print(f" !! EXL3_MOE_TRACE: final flush failed: {e}")
    atexit.register(_at_exit)
    print(f" -- EXL3_MOE_TRACE: pid {os.getpid()} -> {DIR} (rows <= {ROWS})", flush = True)
