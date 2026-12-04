"""exllamav3/model/prof_hook.py -- per rank: where does a decode step's time go?

v4: EXL3_PROBE=1 times a tiny kernel, a copy and gr_mix on fresh tensors in each rank's own process.
v3: mode 3 also reports per ext function: starved % (GPU idle when the host enqueued the call),
    done % (kernels finished before the host returned), GPU and host microseconds per call.

Install: at the very BOTTOM of exllamav3/model/model_tp_fn.py add
    from .prof_hook import wrap_forward
    mp_model_forward = wrap_forward(mp_model_forward)

Environment (set in the service, restart, send ONE request with a long answer, 500+ tokens):
    EXL3_PROF=1          events only: host and GPU timing per forward call, almost no overhead
    EXL3_PROF=2          events + torch.profiler trace (GPU kernel busy time, kernel count)
                         (on the rocm-sdk 10.1 wheel the profiler records CPU ops only)
    EXL3_PROF=3          events + GPU time per exllamav3_ext function and per torch-op stretch:
                         every ext call (main thread) is bracketed by two CUDA events; the stretch
                         between two ext calls is torch ops, collectives on other paths or idle
    EXL3_PROF=4          mode 3 + GPU time per exllamav3 module class (forward(), inclusive and
                         exclusive of nested modules) + where the pg_* collectives are called from
    EXL3_PROF_START=150  forward calls of this process before the window (must land in decode)
    EXL3_PROF_STEPS=40   calls in the window
    EXL3_PROF_EVERY=N    repeat: after a report, skip N calls and measure the next window (0 = back to
                         back). Unset = one window only. For A/B changes on a RUNNING service
                         (CPU pinning, governor, C-states): every window prints its own line
    EXL3_PROF_DIR=...    where the trace goes (default: the working directory; /tmp is private
                         under systemd PrivateTmp=yes)

Printed per rank (` -- prof(dev N): ...`):
    interval     wall time between the starts of consecutive forward calls (the step time)
    host fwd     wall time spent inside the forward call on the host
    host outside interval - host fwd: generator, sampling, scheduling, IPC, waiting for rank 0
    gpu span     per call, GPU time from the call's first enqueued work to its last (CUDA events);
                 includes idle gaps and all-reduce waits inside the call
    gpu gap      per call, GPU time between the end of one call's work and the start of the next
    kernel busy  (mode 2) union of kernel intervals in the window / number of calls, and kernels/call
"""
import os, time, json, functools, threading, collections
import torch

_COMM_KEYS = ("pg_", "all_reduce", "allreduce", "nccl", "rccl", "barrier", "gather", "broadcast")


def _shape_sig(args, kw):
    """Shapes of the first two tensors among the call's arguments (one level into dicts/lists)."""
    out = []
    def look(x):
        if len(out) >= 2:
            return
        if isinstance(x, torch.Tensor):
            out.append(tuple(x.shape))
        elif isinstance(x, dict):
            for v in x.values(): look(v)
        elif isinstance(x, (list, tuple)) and len(x) < 16:
            for v in x: look(v)
    for a in args: look(a)
    for v in kw.values(): look(v)
    return tuple(out)


def wrap_forward(fn):
    mode = int(os.environ.get("EXL3_PROF", "0") or 0)
    if mode == 0:
        return fn
    start = int(os.environ.get("EXL3_PROF_START", "150"))
    nsteps = int(os.environ.get("EXL3_PROF_STEPS", "40"))
    outdir = os.environ.get("EXL3_PROF_DIR", os.getcwd())
    every = os.environ.get("EXL3_PROF_EVERY")
    every = int(every) if every not in (None, "") else None
    st = {"i": 0, "prof": None, "t0": [], "dt": [], "ev": [], "shapes": collections.Counter(), "s0": start}

    @functools.wraps(fn)
    def inner(*args, **kw):
        i = st["i"]; st["i"] += 1
        start = st["s0"]                      # first call of the current window
        in_win = start <= i < start + nsteps
        if i == start and mode == 2:
            from torch.profiler import profile, ProfilerActivity
            st["prof"] = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                                 record_shapes=False, with_stack=False)
            st["prof"].start()
        if i == start - 1 and os.environ.get("EXL3_PROBE", "0") != "0" and not st.get("probed"):
            st["probed"] = True
            try:
                _probe()
            except Exception as ex:                                            # noqa: BLE001
                print(f" -- probe: failed: {type(ex).__name__}: {ex}", flush=True)
        if i == start and mode >= 3:
            st["attr"] = _Attr(classes=(mode >= 4))
            st["attr"].patch()
        if in_win:
            try:
                st["shapes"][_shape_sig(args, kw)] += 1
            except Exception:                                                  # noqa: BLE001
                pass
            if st.get("attr") is not None:
                st["attr"].mark_call()
            e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            t0 = time.perf_counter()
        out = fn(*args, **kw)
        if in_win:
            st["dt"].append(time.perf_counter() - t0)
            st["t0"].append(t0)
            e1.record()
            st["ev"].append((e0, e1))
        if i == start + nsteps - 1:
            torch.cuda.synchronize()
            prof = st["prof"]
            if prof is not None:
                prof.stop()
            attr = st.get("attr")
            if attr is not None:
                attr.unpatch()
            try:
                _report(st, prof, outdir)
                if attr is not None:
                    attr.report(nsteps, sum(a.elapsed_time(b) for a, b in st["ev"]) / nsteps)
            except Exception as ex:                                            # noqa: BLE001
                print(f" -- prof: report failed: {type(ex).__name__}: {ex}", flush=True)
            st["prof"] = None
            st["attr"] = None
            if every is not None:
                st["t0"], st["dt"], st["ev"] = [], [], []
                st["shapes"] = collections.Counter()
                st["s0"] = i + 1 + every
        return out

    return inner


def _merged(intervals):
    tot, cur_s, cur_e = 0.0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                tot += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        tot += cur_e - cur_s
    return tot


def _report(st, prof, outdir):
    dev = torch.cuda.current_device()
    n = len(st["t0"])
    interval = (st["t0"][-1] - st["t0"][0]) / max(n - 1, 1) * 1e3
    host_fwd = sum(st["dt"]) / n * 1e3
    ev = st["ev"]
    span = sum(a.elapsed_time(b) for a, b in ev) / n
    gaps = [ev[k][1].elapsed_time(ev[k + 1][0]) for k in range(n - 1)]
    gap = sum(gaps) / max(len(gaps), 1)
    def q(xs):
        xs = sorted(xs)
        if not xs:
            return "n/a"
        return f"p10 {xs[len(xs) // 10]:.1f} p50 {xs[len(xs) // 2]:.1f} p90 {xs[(9 * len(xs)) // 10]:.1f}"
    ivs = [(st["t0"][k + 1] - st["t0"][k]) * 1e3 for k in range(n - 1)]
    spans = [a.elapsed_time(b) for a, b in ev]
    big = sum(1 for g in gaps if g > 10.0)
    msg = (f" -- prof(dev {dev}): {n} calls | interval {interval:.1f} ms ({q(ivs)}) | host fwd {host_fwd:.1f} | "
           f"gpu span {span:.1f} ({q(spans)}) | gpu gap {gap:.1f} ({q(gaps)}; {big} gaps > 10 ms)")
    if prof is not None:
        path = os.path.join(outdir, f"exl3_prof_rank{dev}.json")
        try:
            prof.export_chrome_trace(path)
            with open(path) as f:
                tr = json.load(f)
            evs = tr["traceEvents"] if isinstance(tr, dict) else tr
            cats = {}
            comp, comm = [], []
            for e in evs:
                if e.get("ph") != "X":
                    continue
                c = str(e.get("cat", "")).lower()
                cats[c] = cats.get(c, 0) + 1
                if c != "kernel":
                    continue
                s, d = float(e.get("ts", 0)), float(e.get("dur", 0))
                (comm if any(k in str(e.get("name", "")).lower() for k in _COMM_KEYS) else comp).append((s, s + d))
            if comp or comm:
                msg += (f" | kernel busy {_merged(comp) / n / 1e3:.1f} ms/call compute "
                        f"({len(comp) / n:.0f} kernels/call), {_merged(comm) / n / 1e3:.1f} comm/wait"
                        f" | trace {path}")
            else:
                top = sorted(cats.items(), key=lambda x: -x[1])[:8]
                msg += f" | NO kernel events in trace; event categories: {top} | trace {path}"
        except Exception as ex:                                                # noqa: BLE001
            msg += f" | trace failed: {type(ex).__name__}: {ex}"
    print(msg, flush=True)


class _Attr:
    """GPU time per exllamav3_ext function, from CUDA events around every call on the main thread.

    The host runs ahead of the GPU (the step showed ~12 ms of enqueueing against ~32 ms of GPU work),
    so the delta between the two events of a call is the GPU time of that call's kernels, and the
    delta from one call's end event to the next call's start event is the GPU time of whatever ran
    in between: torch ops or idle GPU.
    After a host sync the queue is empty for a moment and that idle lands in the next stretch."""

    def __init__(self, classes=False):
        from ..ext import exllamav3_ext as ext
        self.ext = ext
        self.orig = {}
        self.rec = []                       # (label, start_event, end_event)
        self.main = threading.get_ident()
        self.last_end = None                # end event of the previous ext call (or call start)
        self.last_name = "<call start>"
        self.classes = classes
        self.cls_orig = []                  # (cls, original forward)
        self.cls_rec = []                   # (class name, e0, e1, [(c0, c1) of direct children])
        self.stack = []
        self.sites = collections.Counter()  # (ext name, caller) -> count
        self.starved = collections.Counter()  # ext name -> calls that found the GPU idle (queue empty)
        self.done = collections.Counter()     # ext name -> calls whose work was finished on return
        self.host = collections.defaultdict(float)  # ext name -> host seconds inside the call
        self.gr_caps, self.gr_seen = [], set()      # args of the first 8 distinct gr_mix sites (EXL3_PROBE)
        self.site_t = collections.defaultdict(list)  # (ext name, caller) -> [(e0, e1)]
        # EXL3_PROBE_MOE=1: time BC_BlockSparseMLP.run_bszN and keep every call's selected experts
        self.moe_on = os.environ.get("EXL3_PROBE_MOE", "0") != "0"
        self.moe, self.moe_orig, self.moe_ranges = [], None, {}
        self.dup = os.environ.get("EXL3_PROBE_DUP", "0") != "0"
        self.dups, self.dup_ws = [], {}
        # EXL3_PROBE_BURST=1: every 25th gr_mix of the window, 16 tiny kernels on the forward's stream and
        # 16 on a private side stream (ordered with events), timed with their own events
        self.burst = os.environ.get("EXL3_PROBE_BURST", "0") != "0"
        self.n_gr, self.bursts, self.side, self.tiny = 0, [], None, None

    def _burst(self):
        cur = torch.cuda.current_stream()
        if self.side is None:
            self.side = torch.cuda.Stream()
            self.tiny = torch.zeros(256, device=cur.device)
        m0 = torch.cuda.Event(enable_timing=True); m1 = torch.cuda.Event(enable_timing=True)
        m0.record(cur)
        for _ in range(16):
            self.tiny.add_(1.0)
        m1.record(cur)
        self.side.wait_stream(cur)
        s0 = torch.cuda.Event(enable_timing=True); s1 = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(self.side):
            s0.record(self.side)
            for _ in range(16):
                self.tiny.add_(1.0)
            s1.record(self.side)
        cur.wait_stream(self.side)
        self.bursts.append((m0, m1, s0, s1))

    def _dup_ws(self, a):
        key = (tuple(a[6].shape), None if a[7] is None else tuple(a[7].shape), tuple(a[8].shape), a[6].device)
        w = self.dup_ws.get(key)
        if w is None:
            w = self.dup_ws[key] = (torch.empty_like(a[6]), None if a[7] is None else torch.empty_like(a[7]),
                                    torch.empty_like(a[8]))
        return w

    def mark_call(self):
        e = torch.cuda.Event(enable_timing=True); e.record()
        if self.last_end is not None:
            self.rec.append(("~ between calls (after " + self.last_name + ")", self.last_end, e))
        self.last_end, self.last_name = e, "<call start>"

    def patch(self):
        for name in dir(self.ext):
            if name.startswith("_"):
                continue
            f = getattr(self.ext, name)
            if not callable(f) or isinstance(f, type):
                continue
            self.orig[name] = f
            setattr(self.ext, name, self._wrap(name, f))
        if self.classes:
            self._patch_classes()
        if self.moe_on:
            try:
                cls = self.ext.BC_BlockSparseMLP
                orig = cls.run_bszN
                rec, main = self.moe, self.main

                def run_bszN(bc, y, sel, rw):
                    if threading.get_ident() != main:
                        return orig(bc, y, sel, rw)
                    e0 = torch.cuda.Event(enable_timing=True); e0.record()
                    r = orig(bc, y, sel, rw)
                    e1 = torch.cuda.Event(enable_timing=True); e1.record()
                    rec.append((id(bc), sel.clone(), e0, e1))
                    return r
                cls.run_bszN = run_bszN
                self.moe_orig = (cls, orig)
            except Exception as ex:                                            # noqa: BLE001
                print(f" -- moe probe: cannot patch run_bszN: {type(ex).__name__}: {ex}", flush=True)

    def _patch_classes(self):
        import sys, inspect
        seen = set()
        for mname, mod in list(sys.modules.items()):
            if mod is None or not mname.startswith(("exllamav3.modules", "exllamav3.model")):
                continue
            if mname.endswith("prof_hook"):
                continue
            for cname, cls in list(vars(mod).items()):
                if not inspect.isclass(cls) or cls in seen or cls.__module__ != mname:
                    continue
                fwd = cls.__dict__.get("forward")
                if fwd is None or not callable(fwd):
                    continue
                seen.add(cls)
                self.cls_orig.append((cls, fwd))
                setattr(cls, "forward", self._wrap_cls(cls.__name__, fwd))
        # EXL3_PROF_METHODS="pkg.module:Class.method,...": time further methods as rows of their own
        import importlib
        for spec in filter(None, (x.strip() for x in os.environ.get("EXL3_PROF_METHODS", "").split(","))):
            try:
                mpath, qual = spec.split(":")
                cname, attr = qual.split(".")
                cls = getattr(importlib.import_module(mpath), cname)
                f = cls.__dict__[attr]
                if isinstance(f, (staticmethod, classmethod)):
                    continue
                self.cls_orig.append((cls, f, attr))
                setattr(cls, attr, self._wrap_cls(f"{cname}.{attr}", f))
            except Exception as ex:                                            # noqa: BLE001
                print(f" -- prof: cannot wrap {spec}: {type(ex).__name__}: {ex}", flush=True)

    def _wrap_cls(self, label, f):
        def w(*a, **k):
            if threading.get_ident() != self.main:
                return f(*a, **k)
            if self.moe_on and label == "BlockSparseMLP" and len(self.moe_ranges) < 4:
                cfg = getattr(a[0], "experts_cfg", None)
                if cfg is not None:
                    self.moe_ranges[getattr(a[0], "key", "?")] = (getattr(cfg, "min_expert", None), getattr(cfg, "max_expert", None))
            e0 = torch.cuda.Event(enable_timing=True); e0.record()
            kids, coll = [], []
            self.stack.append((kids, coll))
            try:
                r = f(*a, **k)
            finally:
                self.stack.pop()
                e1 = torch.cuda.Event(enable_timing=True); e1.record()
                self.cls_rec.append((label, e0, e1, kids, coll))
                if self.stack:
                    # the ctypes all-reduce counts as a collective of its caller, not as a nested module
                    self.stack[-1][0].append((e0, e1))
            return r
        return w

    def unpatch(self):
        for name, f in self.orig.items():
            setattr(self.ext, name, f)
        self.orig.clear()
        if self.moe_orig is not None:
            self.moe_orig[0].run_bszN = self.moe_orig[1]
            self.moe_orig = None
        for item in self.cls_orig:
            cls, f = item[0], item[1]
            attr = item[2] if len(item) > 2 else "forward"
            setattr(cls, attr, f)
        self.cls_orig.clear()

    def _wrap(self, name, f):
        def w(*a, **k):
            if threading.get_ident() != self.main:
                return f(*a, **k)
            e0 = torch.cuda.Event(enable_timing=True); e0.record()
            # starved: the GPU already reached this call's start event when the host got here, i.e. the
            # queue was empty and the GPU sat idle waiting for the host to enqueue this call
            self.starved[name] += 1 if e0.query() else 0
            if self.last_end is not None:
                self.rec.append(("~ torch/other after " + self.last_name, self.last_end, e0))
            site = None
            if self.classes and name.startswith(("pg_", "ngram")):
                site = (name, _caller())
                self.sites[site] += 1
            if name == "gr_mix" and len(self.gr_caps) < 8 and len(a) == 9 and not k \
                    and a[2].data_ptr() not in self.gr_seen:
                self.gr_seen.add(a[2].data_ptr())
                self.gr_caps.append(tuple(a))          # references only: replayed after the window
            if self.burst and name == "gr_mix":
                self.n_gr += 1
                if self.n_gr % 25 == 0:
                    self._burst()
            dup = self.dup and name == "gr_mix" and len(a) == 9 and not k
            if dup:
                # EXL3_PROBE_DUP=1: the same gr_mix once BEFORE and once AFTER the real call, into private
                # workspaces (the real outputs are untouched). The real call's own events stay e0/e1
                wsb = self._dup_ws(a)
                d0 = torch.cuda.Event(enable_timing=True); d0.record()
                f(a[0], a[1], a[2], a[3], a[4], a[5], *wsb)
                d1 = torch.cuda.Event(enable_timing=True); d1.record()
                e0 = d1                                  # the real call starts after the 'before' copy
            th = time.perf_counter()
            r = f(*a, **k)
            self.host[name] += time.perf_counter() - th
            e1 = torch.cuda.Event(enable_timing=True); e1.record()
            if dup:
                f(a[0], a[1], a[2], a[3], a[4], a[5], *wsb)
                d2 = torch.cuda.Event(enable_timing=True); d2.record()
                self.dups.append((d0, d1, e1, d2))
            # done: the call's kernels had already finished when the host returned from it
            self.done[name] += 1 if e1.query() else 0
            self.rec.append((name, e0, e1))
            if site is not None:
                self.site_t[site].append((e0, e1))
                if name.startswith("pg_") and self.stack:
                    self.stack[-1][1].append((e0, e1))   # collective time of the innermost module
            self.last_end, self.last_name = e1, name
            return r
        return w

    def report(self, nsteps, span):
        tot, cnt = collections.defaultdict(float), collections.Counter()
        for label, a, b in self.rec:
            tot[label] += a.elapsed_time(b)
            cnt[label] += 1
        ext_ms = sum(v for k, v in tot.items() if not k.startswith("~")) / nsteps
        oth_ms = sum(v for k, v in tot.items() if k.startswith("~ torch")) / nsteps
        dev = torch.cuda.current_device()
        lines = [f" -- prof3(dev {dev}): gpu span {span:.1f} ms/call = ext calls {ext_ms:.1f} "
                 f"+ stretches between ext calls {oth_ms:.1f} (torch ops, idle); "
                 f"{sum(c for k, c in cnt.items() if not k.startswith('~')) / nsteps:.0f} ext calls/call"]
        n_all = sum(c for k, c in cnt.items() if not k.startswith("~"))
        n_st = sum(self.starved.values())
        lines.append(f" -- prof3(dev {dev}): GPU idle waiting for the host at {100 * n_st / max(n_all, 1):.0f}% of ext calls "
                     f"(starved = queue empty when the host enqueued the call; done = kernels finished before the host returned)")
        for label, v in sorted(tot.items(), key=lambda x: -x[1])[:30]:
            extra = ""
            if not label.startswith("~") and cnt[label]:
                extra = (f"   starved {100 * self.starved[label] / cnt[label]:3.0f}%  done {100 * self.done[label] / cnt[label]:3.0f}%"
                         f"  gpu {1000 * v / cnt[label]:6.1f} us  host {1e6 * self.host[label] / cnt[label]:6.1f} us")
            lines.append(f" -- prof3(dev {dev}):   {v / nsteps:7.2f} ms/call  {cnt[label] / nsteps:6.1f}x  {label}{extra}")
        if self.classes and self.cls_rec:
            inc, exc, col, cc = (collections.defaultdict(float), collections.defaultdict(float),
                                 collections.defaultdict(float), collections.Counter())
            for label, a, b, kids, coll in self.cls_rec:
                t = a.elapsed_time(b)
                ct = sum(c0.elapsed_time(c1) for c0, c1 in coll)
                inc[label] += t
                exc[label] += t - sum(c0.elapsed_time(c1) for c0, c1 in kids) - ct
                col[label] += ct
                cc[label] += 1
            lines.append(f" -- prof4(dev {dev}): per class, GPU ms per forward call: WORK exclusive of nested modules and "
                         f"collectives | collectives called directly | (inclusive) count")
            for label, v in sorted(exc.items(), key=lambda x: -x[1])[:25]:
                lines.append(f" -- prof4(dev {dev}):   work {v / nsteps:7.2f} | coll {col[label] / nsteps:6.2f} | ({inc[label] / nsteps:7.2f})  "
                             f"{cc[label] / nsteps:6.1f}x  {label}")
            tw = sum(exc.values()) / nsteps
            tc = sum(col.values()) / nsteps
            lines.append(f" -- prof4(dev {dev}):   total work {tw:.2f} ms | total collectives {tc:.2f} ms per forward call")
        if self.sites:
            lines.append(f" -- prof4(dev {dev}): collectives / ngram by caller, calls per forward call")
            for (name, where), c in sorted(self.sites.items(), key=lambda x: -x[1])[:15]:
                ts = self.site_t.get((name, where), [])
                tm = sum(a.elapsed_time(b) for a, b in ts)
                lines.append(f" -- prof4(dev {dev}):   {c / nsteps:6.1f}x  {tm / nsteps:6.2f} ms  "
                             f"({1000 * tm / max(len(ts), 1):6.1f} us/call)  {name}  <- {where}")
        print("\n".join(lines), flush=True)
        if self.moe:
            try:
                self._moe_report(nsteps, dev)
            except Exception as ex:                                            # noqa: BLE001
                print(f" -- moe probe: report failed: {type(ex).__name__}: {ex}", flush=True)
        if self.bursts:
            mb = sorted(x[0].elapsed_time(x[1]) * 1000 / 16 for x in self.bursts)
            sb = sorted(x[2].elapsed_time(x[3]) * 1000 / 16 for x in self.bursts)
            print(f" -- burst(dev {dev}): tiny kernel inside the forward, {len(mb)} bursts x 16: "
                  f"forward stream p50 {mb[len(mb) // 2]:.2f} us (p10 {mb[len(mb) // 10]:.2f}) | "
                  f"side stream p50 {sb[len(sb) // 2]:.2f} us (p10 {sb[len(sb) // 10]:.2f}) | "
                  f"forward stream id {torch.cuda.current_stream().stream_id}", flush=True)
        if self.dups:
            bef = sum(x[0].elapsed_time(x[1]) for x in self.dups) / len(self.dups) * 1000
            real = sum(x[1].elapsed_time(x[2]) for x in self.dups) / len(self.dups) * 1000
            aft = sum(x[2].elapsed_time(x[3]) for x in self.dups) / len(self.dups) * 1000
            print(f" -- dup(dev {dev}): gr_mix inside the forward, same inputs, {len(self.dups)} calls: "
                  f"copy BEFORE {bef:.1f} us | real call {real:.1f} us | copy AFTER {aft:.1f} us", flush=True)
        if self.gr_caps and os.environ.get("EXL3_PROBE", "0") != "0":
            try:
                _gr_replay(self.gr_caps)
            except Exception as ex:                                            # noqa: BLE001
                print(f" -- replay: failed: {type(ex).__name__}: {ex}", flush=True)


def _caller():
    """First two frames outside the TP backend / this file: who asked for the collective."""
    import sys
    f = sys._getframe(2)
    out = []
    while f is not None and len(out) < 2:
        fn = f.f_code.co_filename
        if not fn.endswith(("model_tp_backend.py", "prof_hook.py")):
            out.append(f"{os.path.basename(fn)}:{f.f_lineno} {f.f_code.co_name}")
        f = f.f_back
    return " <- ".join(out)


def _probe():
    """EXL3_PROBE=1: once, right before the window, time three things inside THIS process on fresh tensors:
    a tiny kernel (per-launch GPU cost), a 64 MiB device copy (bandwidth), and gr_mix at the model's shape
    (EXL3_PROBE_D / EXL3_PROBE_LR, default 2560 / 320) over 8 fresh weight sets. A long matmul is queued
    first so the host is ahead and the events measure GPU time only ('host ahead' must be True).
    Compare ranks: slow here too -> the process/queue is slow; fast here -> the model's own tensors are."""
    from ..ext import exllamav3_ext as ext
    dev = torch.cuda.current_device()
    D = int(os.environ.get("EXL3_PROBE_D", "2560")); LR = int(os.environ.get("EXL3_PROBE_LR", "320"))
    H, R = 4, 2
    M = LR + H
    torch.cuda.synchronize()
    a = torch.randn((4096, 4096), device=dev, dtype=torch.half); b = torch.randn_like(a)

    def measure(fn, n):
        for _ in range(8):
            torch.matmul(a, b)                       # ~ms of queued work: the host gets ahead
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        for k in range(n):
            fn(k)
        e1.record()
        ahead = not e0.query()
        torch.cuda.synchronize()
        return e0.elapsed_time(e1) * 1000.0 / n, ahead

    tiny = torch.zeros(256, device=dev)
    t_tiny, a1 = measure(lambda k: tiny.add_(1.0), 400)
    src = torch.empty(64 << 20, dtype=torch.uint8, device=dev); dst = torch.empty_like(src)
    t_cp, a2 = measure(lambda k: dst.copy_(src), 20)
    sets = []
    for _ in range(8):
        fn = (torch.randn((M, H * D), device=dev) * 0.02).half()
        upt = (torch.randn((H, D // 4, LR, 4), device=dev) * 0.05).half()
        w = (1.0 + 0.1 * torch.randn((H * D,), device=dev)).half()
        sets.append((fn, upt, w))
    streams = torch.randn((R, H, D), device=dev)
    wss = [(streams * st_[2].float().view(1, H, D)).contiguous() for st_ in sets]
    dots = torch.empty((R, M + 1, H), dtype=torch.float, device=dev)
    post = torch.empty((R, H), dtype=torch.float, device=dev)
    mixed = torch.empty((R, D), dtype=torch.half, device=dev)

    def gr(k):
        fn, upt, w = sets[k % 8]
        ext.gr_mix(streams, wss[k % 8], fn, upt, w, 1e-6, dots, post, mixed)
    t_gr, a3 = measure(gr, 200)
    print(f" -- probe(dev {dev}, pid {os.getpid()}): tiny kernel {t_tiny:.2f} us | 64 MiB copy {t_cp:.1f} us "
          f"({2 * (64 << 20) / (t_cp * 1e-6) / 1e9:.0f} GB/s) | gr_mix fresh R={R} {t_gr:.1f} us | "
          f"host ahead {a1 and a2 and a3}", flush=True)
    del a, b, tiny, src, dst, sets, streams, wss, dots, post, mixed


def _gr_replay(caps):
    """Replay the captured gr_mix calls of 8 real sites (cycled, so cold like in the step) between two
    forward calls, swapping groups of arguments for fresh tensors of the same shape:
        model all                 the real call: weights, streams/xw and workspaces of the model
        model weights | fresh rest  -> slow here = the weight tensors are slow to read
        fresh weights | model rest  -> slow here = the streams/xw or workspaces are
        model w+act   | fresh ws    -> separates activations from workspaces
    gr_mix only writes its workspaces (dots/post/mixed), which are scratch between calls."""
    from ..ext import exllamav3_ext as ext
    dev = torch.cuda.current_device()
    torch.cuda.synchronize()
    a = torch.randn((4096, 4096), device=dev, dtype=torch.half); b = torch.randn_like(a)
    n = len(caps)

    def fresh(t):
        if t is None:
            return None
        return torch.randn_like(t) * 0.02 if t.is_floating_point() else t.clone()

    W = [(fresh(c[2]), fresh(c[3]), (1.0 + fresh(c[4])).to(c[4].dtype)) for c in caps]   # proj, upx, w
    A = [(torch.randn_like(c[0]), fresh(c[1])) for c in caps]                           # streams, xw
    S = [(torch.empty_like(c[6]), None if c[7] is None else torch.empty_like(c[7]), torch.empty_like(c[8])) for c in caps]

    def call(k, w, act, ws):
        c = caps[k % n]
        ext.gr_mix(*(act if act else (c[0], c[1])), *(w if w else (c[2], c[3], c[4])), c[5], *(ws if ws else (c[6], c[7], c[8])))

    variants = [
        ("model all", lambda k: call(k, None, None, None)),
        ("model weights | fresh rest", lambda k: call(k, None, A[k % n], S[k % n])),
        ("fresh weights | model rest", lambda k: call(k, W[k % n], None, None)),
        ("model w+act | fresh ws", lambda k: call(k, None, None, S[k % n])),
        ("all fresh", lambda k: call(k, W[k % n], A[k % n], S[k % n])),
    ]
    out = []
    for label, fn in variants:
        for _ in range(8):
            torch.matmul(a, b)
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        for k in range(160):
            fn(k)
        e1.record()
        ahead = not e0.query()
        torch.cuda.synchronize()
        out.append(f"{label} {e0.elapsed_time(e1) * 1000.0 / 160:.1f} us{'' if ahead else ' (host NOT ahead)'}")
    c0 = caps[0]
    info = " ".join(f"{nm}@{t.data_ptr() & ((2 << 20) - 1):#x}" for nm, t in
                    (("streams", c0[0]), ("proj", c0[2]), ("upx", c0[3]), ("w", c0[4]), ("dots", c0[6])) if t is not None)
    print(f" -- replay(dev {dev}): gr_mix over {n} real sites | " + " | ".join(out), flush=True)
    print(f" -- replay(dev {dev}): site 0 shapes streams {tuple(c0[0].shape)} proj {tuple(c0[2].shape)} upx {tuple(c0[3].shape)}"
          f" | offsets in 2 MiB page: {info}", flush=True)


def _moe_probe_report(attr, nsteps, dev):
    """EXL3_PROBE_MOE=1. Every rank: GPU time of run_bszN per row count, and its local expert range.
    The rank EXL3_PROBE_MOE_DEV (default 1) also analyses the routing itself (identical on every rank):
    how unevenly the picks fall on the ranks' expert ranges per call (the slowest rank gates each layer),
    how skewed expert usage is, and what a usage-balanced static assignment would give (built from the
    first half of the window, evaluated on the second). Writes the usage histogram to
    EXL3_PROF_DIR/exl3_moe_hist.json."""
    recs = attr.moe
    by_r = collections.defaultdict(list)
    for _, sel, e0, e1 in recs:
        by_r[int(sel.shape[0])].append(e0.elapsed_time(e1) * 1000.0)
    parts = [f"R={r}: {len(v) / nsteps:.1f}x {sum(v) / len(v):.1f} us" for r, v in sorted(by_r.items())]
    tot = sum(sum(v) for v in by_r.values()) / 1000.0 / nsteps
    rng = "; ".join(f"[{a}, {b})" for a, b in list(attr.moe_ranges.values())[:2])
    print(f" -- moe(dev {dev}): run_bszN {tot:.2f} ms per forward call | " + " | ".join(parts)
          + f" | local expert range of the first layers: {rng or 'n/a'}", flush=True)
    if dev != int(os.environ.get("EXL3_PROBE_MOE_DEV", "1")):
        return
    E = int(os.environ.get("EXL3_PROBE_MOE_E", "512"))
    W = int(os.environ.get("EXL3_PROBE_MOE_RANKS", "3"))
    layer_of, calls = {}, []
    for key, sel, _, _ in recs:
        c = sel.cpu().reshape(-1)
        if c.numel() == 0 or int(c.max()) >= E or int(c.min()) < 0:
            continue
        calls.append((layer_of.setdefault(key, len(layer_of)), c))
    L = len(layer_of)
    if not calls or not L:
        return
    half = len(calls) // 2
    hist_a = torch.zeros((L, E), dtype=torch.long)
    hist = torch.zeros((L, E), dtype=torch.long)
    for i, (l, c) in enumerate(calls):
        b = torch.bincount(c, minlength=E)
        hist[l] += b
        if i < half:
            hist_a[l] += b
    sizes = [E // W + (1 if r < E % W else 0) for r in range(W)]
    contig = torch.repeat_interleave(torch.arange(W), torch.tensor(sizes))
    snake = (list(range(W)) + list(range(W - 1, -1, -1))) * (E // (2 * W) + 1)
    bal = torch.empty((L, E), dtype=torch.long)
    for l in range(L):
        order = torch.argsort(hist_a[l], descending=True, stable=True)
        bal[l, order] = torch.tensor(snake[:E])
    mx_c = mx_b = tot_s = 0.0
    n = 0
    for l, c in calls[half:]:
        cc = torch.bincount(contig[c], minlength=W)
        cb = torch.bincount(bal[l][c], minlength=W)
        mx_c += float(cc.max()); mx_b += float(cb.max()); tot_s += float(c.numel()); n += 1
    mx_c /= n; mx_b /= n; tot_s /= n
    srt = torch.sort(hist.float(), dim=1, descending=True).values
    top10 = float((srt[:, : E // 10].sum(1) / srt.sum(1).clamp(min=1)).mean())
    used = float((hist > 0).float().sum(1).mean())
    per_step = len(calls) / nsteps
    us_slot = float(os.environ.get("EXL3_PROBE_MOE_US_PER_SLOT", "5.0"))
    print(f" -- moe(dev {dev}): routing over {L} layers, {len(calls)} calls: {tot_s:.1f} slots/call, even share {tot_s / W:.2f} per rank | "
          f"slowest rank: contiguous ranges {mx_c:.2f} (+{100 * (mx_c * W / tot_s - 1):.0f}%), usage-balanced {mx_b:.2f} "
          f"(+{100 * (mx_b * W / tot_s - 1):.0f}%, held out) | est. saving {us_slot * (mx_c - mx_b) * per_step / 1000:.2f} ms per forward call "
          f"at {us_slot:.0f} us/slot", flush=True)
    print(f" -- moe(dev {dev}): usage skew: top 10% of experts take {100 * top10:.0f}% of the picks (uniform = 10%), "
          f"{used:.0f} of {E} experts used per layer in the window", flush=True)
    try:
        path = os.path.join(os.environ.get("EXL3_PROF_DIR", os.getcwd()), "exl3_moe_hist.json")
        with open(path, "w") as f:
            json.dump({"E": E, "ranks": W, "calls": len(calls), "hist": hist.tolist()}, f)
        print(f" -- moe(dev {dev}): usage histogram written to {path}", flush=True)
    except Exception as ex:                                                    # noqa: BLE001
        print(f" -- moe(dev {dev}): could not write the histogram: {ex}", flush=True)


_Attr._moe_report = _moe_probe_report
