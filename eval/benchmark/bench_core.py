"""The step-time benchmark's timing core: the development tree's tools/bench_final/bench_core.py (the run behind
Fig. 1c), verbatim but for provenance(), which records the installed packages instead of a git checkout. NablaEngine's paper-kit
protocol (its scripts/paper_bench/common.py timeit, 70d0c8c), with the arms of one process interleaved round by round.

  - warm-up: at least WARM_CALLS calls and WARM_S seconds per arm (after the whole set's 1.5 s clock warm-up);
  - n calls per round, chosen from the warm-up's time per call so a round lasts about TARGET_S (1 <= n <= 200), as the kit;
  - ROUNDS + 1 rounds of n back-to-back calls and one synchronisation, round 0 dropped; the arms take turns per round;
  - per arm: the median and p10 / p90 over the kept rounds (ms per call = per control step), the SM clock over its rounds.

The clock: one `nvidia-smi -lms 100` child for the whole process (the kit's sampler), each sample matched to the rounds by its
wall time. The device's state (power limit, other compute processes) is read at the start and the end.
"""
import datetime
import json
import os
import pathlib
import socket
import subprocess
import time

import numpy as np
import torch

WARM_CALLS, WARM_S, ROUNDS, TARGET_S, N_LO, N_HI = 5, 1.0, 5, 0.25, 1, 200
SMI_Q = "timestamp,clocks.sm,clocks.mem,power.draw,enforced.power.limit,temperature.gpu,clocks_event_reasons.active"


class Clock:
    """nvidia-smi -lms 100 into a file; samples() parses (epoch s, sm MHz, mem MHz, W, limit W, C, reasons)"""

    def __init__(self, path):
        self.path = pathlib.Path(path)
        self.f = open(self.path, "w")
        self.p = subprocess.Popen(["nvidia-smi", f"--query-gpu={SMI_Q}", "--format=csv,noheader,nounits", "-lms", "100"],
                                  stdout=self.f, stderr=subprocess.DEVNULL)

    def stop(self):
        self.p.terminate()
        self.p.wait(timeout=10)
        self.f.close()

    def samples(self):
        out = []
        for line in self.path.read_text().splitlines():
            x = [s.strip() for s in line.split(",")]
            if len(x) != 7:
                continue
            ts = datetime.datetime.strptime(x[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
            out.append((ts, float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[5]), x[6]))
        assert out, f"no clock samples in {self.path}"
        return out


def device_state():
    q = "name,driver_version,power.limit,power.default_limit,enforced.power.limit,clocks.max.sm,memory.total"
    r = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()
    return dict(smi=r, compute_apps=[a for a in apps.splitlines() if a.strip() and str(os.getpid()) not in a])


def provenance():
    import importlib.metadata as md
    return dict(diffneusim=md.version("diffneusim"), host=socket.gethostname(), gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                cuda=torch.version.cuda, pid=os.getpid(), start=datetime.datetime.now().isoformat(timespec="seconds"))


def _sync_round(fn, n):
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t0 = time.time()
    e0.record()
    for _ in range(n):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / n, t0, time.time()


def time_arms(arms, clock, rounds=ROUNDS):
    """arms: {name: fn}, each fn enqueues one call (a graph replay or an eager step). Returns {name: record}."""
    t_end = time.time() + 1.5   # the clock warm-up for the whole set (an idle GPU starts low)
    while time.time() < t_end:
        for fn in arms.values():
            fn()
        torch.cuda.synchronize()
    n, warm = {}, {}
    for k, fn in arms.items():   # the kit's warm-up per arm, which also sets n
        c, t0 = 0, time.perf_counter()
        while c < WARM_CALLS or time.perf_counter() - t0 < WARM_S:
            fn()
            torch.cuda.synchronize()
            c += 1
        dt = time.perf_counter() - t0
        warm[k] = dict(calls=c, s=round(dt, 3))
        n[k] = int(min(N_HI, max(N_LO, round(TARGET_S / (dt / c)))))
    per = {k: [] for k in arms}
    for _ in range(rounds + 1):
        for k, fn in arms.items():
            per[k].append(_sync_round(fn, n[k]))
    S = clock.samples()
    out = {}
    for k, rr in per.items():
        kept = rr[1:]
        ms = np.array([r[0] for r in kept])
        clk = [s[1] for s in S if any(r[1] <= s[0] <= r[2] for r in kept)]
        out[k] = dict(ms_median=float(np.median(ms)), ms_p10=float(np.percentile(ms, 10)), ms_p90=float(np.percentile(ms, 90)),
                      ms_rounds=[round(float(x), 5) for x in ms], n=n[k], kept_rounds=rounds, warmup=warm[k],
                      sm_clock_median=float(np.median(clk)) if clk else None, sm_clock_min=float(min(clk)) if clk else None,
                      clock_samples=len(clk))
    return out


def graph_of(fn):
    """a CUDA graph of fn (captured after one warm call on a side stream, as b3_gate.py does)"""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


def first_n(Z, keys, n):
    """the first n states of a corpus (the held-out corpora are stored in random order, so this is a uniform subset), tiled
    when n exceeds the corpus (flagged)"""
    ns = len(Z[keys[0]])
    idx = np.arange(n) % ns
    return {k: np.ascontiguousarray(Z[k][idx]) for k in keys}, dict(states=ns, n=n, tiled=n > ns)


def write(path, rec):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, indent=1, default=str))
    print(f"[bench] wrote {path}", flush=True)
