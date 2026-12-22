import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "src"))

import simd

# (N, generations, replicates)
CASES = [(1_000, 200, 10), (10_000, 200, 10), (100_000, 100, 10)]
SEED = 1


def best_time(run, repeats=3):
    best, best_counts = float("inf"), None
    for _ in range(repeats):
        start = time.perf_counter()
        counts = run()
        elapsed = time.perf_counter() - start
        if elapsed < best:
            best, best_counts = elapsed, counts
    return best, best_counts


def drift_binomial(seed, copies, start, generations, replicates):
    # Direct binomial counts rather than per-copy sampling.
    rng = np.random.default_rng(seed)
    counts = np.zeros((generations + 1, replicates), dtype=np.int64)
    counts[0] = start
    for gen in range(1, generations + 1):
        counts[gen] = rng.binomial(copies, counts[gen - 1] / copies)
    return counts


def main():
    has_c = simd._simd is not None
    has_avx2 = simd.simd_available()
    print(f"CPU: {platform.processor() or platform.machine()}, C extension: {has_c}, AVX2: {has_avx2}")
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, {platform.system()} {platform.release()}")
    print()
    print("| N | generations | replicates | NumPy per-copy (s) | plain C (s) | AVX2 (s) | NumPy binomial (s) | AVX2 vs per-copy | AVX2 vs C | same per-copy counts |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for N, generations, replicates in CASES:
        copies = 2 * N
        start = N  # p0 = 0.5
        args = (SEED, copies, start, generations, replicates)
        t_numpy, plain = best_time(lambda: simd.drift_plain(*args))
        t_binomial, _ = best_time(lambda: drift_binomial(*args))
        t_c, c = best_time(lambda: simd.drift_c(*args, use_avx2=False)) if has_c else (None, None)
        t_avx2, avx2 = best_time(lambda: simd.drift_c(*args, use_avx2=True)) if has_avx2 else (None, None)
        same = all(np.array_equal(plain, a) for a in (c, avx2) if a is not None)
        c_time = f"{t_c:.6f}" if t_c is not None else "n/a"
        avx_time = f"{t_avx2:.6f}" if t_avx2 is not None else "n/a"
        speed_numpy = f"{t_numpy / t_avx2:.1f}x" if t_avx2 is not None else "n/a"
        speed_c = f"{t_c / t_avx2:.1f}x" if t_avx2 is not None else "n/a"
        agreement = ("yes" if same else "NO") if has_c else "n/a"
        print(f"| {N:,} | {generations} | {replicates} | {t_numpy:.6f} | {c_time} | {avx_time} | {t_binomial:.6f} | {speed_numpy} | {speed_c} | {agreement} |")
        if not same:
            raise SystemExit("per-copy backends produced different counts")


if __name__ == "__main__":
    main()
