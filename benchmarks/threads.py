"""The threads of the numeric factorization (#11): the time of the analysis (once per
sparsity pattern, single-threaded), of the numeric factorization and of the solve with
1, 2, 4, ... threads, for the matrices of ``benchmark.py``.

    python benchmarks/threads.py [--single] [--repeat 3] [--threads 1,2,4,8] hex8:20 hex8:30

faer factorizes the supernodes one after another and runs the dense kernels of a
supernode on the threads, so the threads pay off for the large supernodes of large 3D
models (the top separators of the nested dissection). The table has the times of the
numeric factorization (with the speedup against one thread) and of the solve, and a
line with the processor and its threads.
"""

import argparse
import os
import platform
import subprocess
import sys
import time

import numpy as np
from benchmark import best, environment, matrix
from felupe_faer._core import Solver


def processor():
    "The name of the processor, if the platform tells it."
    try:
        if sys.platform.startswith("linux"):
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        if sys.platform == "android" or hasattr(sys, "getandroidapilevel"):
            soc = subprocess.run(
                ["getprop", "ro.soc.model"], capture_output=True, text=True
            ).stdout.strip()
            if soc:
                return soc
        if sys.platform == "darwin":
            return subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
            ).stdout.strip()
    except OSError:
        pass
    return platform.processor() or "unknown processor"


def counts(maximum):
    "1, 2, 4, ... up to the number of threads of the processor (and it)."
    threads = [1]
    while threads[-1] * 2 < maximum:
        threads.append(threads[-1] * 2)
    if maximum > 1:
        threads.append(maximum)
    return threads


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", nargs="*", default=["hex8:20", "hex8:30", "tet10:14"])
    parser.add_argument("--single", action="store_true", help="factorize in float32")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument(
        "--threads",
        type=lambda text: [int(t) for t in text.split(",")],
        help="e.g. 1,2,4,8 (default: 1, 2, 4, ..., all)",
    )
    args = parser.parse_args(argv)
    for case in args.cases:
        if ":" not in case:
            parser.error(
                f"a case is mesh:n, e.g. hex8:20, not {case!r} (--threads 1,2,4)"
            )

    cpus = os.cpu_count() or 1
    threads = args.threads or counts(cpus)
    print(environment())
    print(f"{processor()}, {cpus} threads, {'float32' if args.single else 'float64'}\n")
    header = " | ".join(f"{t} thread{'s' if t > 1 else ''}" for t in threads)
    print(f"| model | n | nnz(L) | analysis | {header} | solve (1 / {threads[-1]}) |")
    print("|" + "---|" * (len(threads) + 5))

    for case in args.cases:
        kind, n = case.split(":")
        A = matrix(kind, int(n))
        indptr, indices = A.indptr.astype(np.int64), A.indices.astype(np.int64)
        b = np.ones(A.shape[0])
        times, solves = [], []
        for t in threads:
            t0 = time.perf_counter()
            solver = Solver(
                indptr,
                indices,
                A.shape[0],
                kind="ldlt",
                single=args.single,
                ordering="metis",
                threads=t,
            )
            analysis = time.perf_counter() - t0
            if t == 1:
                analysis_1, factor_nnz = analysis, solver.factor_nnz
            factorize, _ = best(lambda: solver.factorize(A.data), args.repeat)
            solve, _ = best(lambda: solver.solve(b, 10, 1.5e-8), args.repeat)
            times.append(factorize)
            solves.append(solve)
        cells = " | ".join(
            f"{f:.3f} s" + ("" if i == 0 else f" ({times[0] / f:.1f}x)")
            for i, f in enumerate(times)
        )
        print(
            f"| {case} | {A.shape[0]} | {factor_nnz / 1e6:.1f} M | {analysis_1:.3f} s | "
            f"{cells} | {solves[0]:.3f} / {solves[-1]:.3f} s |",
            flush=True,
        )


if __name__ == "__main__":
    main()
