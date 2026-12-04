"""
EXL3_HOST_SAMPLE=<dir>: sample the Python stack of the generator thread every EXL3_HOST_SAMPLE_US microseconds
(default 500) with wall-clock timestamps, into <dir>/hostpy_<pid>.txt, for kt_hostpy.py. That script matches the
samples to the stretches where rank 0's GPU sits idle with nothing submitted (kcount KCOUNT_HOST=1), i.e. the host
turnaround between steps. While sampling, the interpreter's switch interval is lowered to
EXL3_HOST_SAMPLE_SWITCH seconds (default 0.0005) so the sampler gets the GIL in time. Measurement runs only;
default off.
"""
from __future__ import annotations
import atexit, os, sys, threading, time

DIR = os.environ.get("EXL3_HOST_SAMPLE", "")
IV = max(100, int(os.environ.get("EXL3_HOST_SAMPLE_US", "500"))) / 1e6
SWITCH = float(os.environ.get("EXL3_HOST_SAMPLE_SWITCH", "0.0005"))
_started = False


def start(tag: str = ""):
    global _started
    if not DIR or _started:
        return
    _started = True
    target = threading.get_ident()
    tname = threading.current_thread().name
    os.makedirs(DIR, exist_ok = True)
    path = os.path.join(DIR, f"hostpy_{os.getpid()}.txt")
    f = open(path, "a", buffering = 1 << 20)
    f.write(f"# pid {os.getpid()} thread {tname} ({tag}) interval_us {IV * 1e6:.0f}\n")
    stacks = {}
    if SWITCH > 0:
        sys.setswitchinterval(SWITCH)

    def run():
        frames_of = sys._current_frames
        n = 0
        while True:
            time.sleep(IV)
            fr = frames_of().get(target)
            t = time.time()
            if fr is None:
                continue
            st = []
            d = 0
            while fr is not None and d < 48:
                c = fr.f_code
                st.append(f"{os.path.basename(c.co_filename)}:{c.co_name}:{fr.f_lineno}")
                fr = fr.f_back; d += 1
            key = ";".join(reversed(st))
            sid = stacks.get(key)
            if sid is None:
                sid = stacks[key] = len(stacks)
                f.write(f"K {sid} {key}\n")
            f.write(f"P {t * 1e6:.0f} {sid}\n")
            n += 1
            if n % 2000 == 0:
                f.flush()

    threading.Thread(target = run, name = "exl3_host_sampler", daemon = True).start()
    atexit.register(f.flush)
    print(f" -- EXL3_HOST_SAMPLE: pid {os.getpid()} thread {tname} every {IV * 1e6:.0f} us -> {path}", flush = True)
