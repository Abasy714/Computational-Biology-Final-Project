from operator import index

import numpy as np

from wright_fisher import FixedResult, new_seed

try:
    import _simd
except ImportError:
    _simd = None

GOLDEN = np.uint32(0x9E3779B9)
UINT32_MAX = 2**32 - 1
INT32_MAX = 2**31 - 1


def check_inputs(seed, copies, start, generations, replicates):
    seed, copies, start, generations, replicates = map(index, (seed, copies, start, generations, replicates))
    if not 0 <= seed <= UINT32_MAX:
        raise ValueError("seed must be a 32-bit unsigned integer")
    if not 1 <= copies <= UINT32_MAX or not 0 <= start <= copies:
        raise ValueError("invalid number of gene copies or starting allele count")
    if not 0 <= generations < INT32_MAX or not 1 <= replicates <= INT32_MAX:
        raise ValueError("invalid number of generations or replicates")
    return seed, copies, start, generations, replicates


def mix32(x):
    # Match the uint32 hash in _simd.c.
    x = x ^ (x >> 16)
    x = x * np.uint32(0x85EBCA6B)
    x = x ^ (x >> 13)
    x = x * np.uint32(0xC2B2AE35)
    x = x ^ (x >> 16)
    return x


def simd_available():
    return _simd is not None and _simd.has_avx2()


def backend_name(use_simd=True):
    if not use_simd or _simd is None:
        return "NumPy per-copy"
    return "AVX2" if simd_available() else "plain C"


def drift_plain(seed, copies, start, generations, replicates):
    seed, copies, start, generations, replicates = check_inputs(seed, copies, start, generations, replicates)
    counts = np.zeros((generations + 1, replicates), dtype=np.int64)
    counts[0] = start
    if start in (0, copies) or generations == 0:
        counts[:] = start
        return counts
    steps = np.arange(copies, dtype=np.uint32) * GOLDEN
    reps = np.arange(replicates, dtype=np.uint32)
    for gen in range(1, generations + 1):
        keys = mix32(np.uint32(seed) ^ mix32(np.uint32(gen) ^ mix32(reps)))
        for rep in range(replicates):
            parents = int(counts[gen - 1, rep])
            if parents in (0, copies):
                counts[gen, rep] = parents
            else:
                # Use integer thresholds for matching C and NumPy results.
                threshold = (parents << 32) // copies
                counts[gen, rep] = np.count_nonzero(mix32(keys[rep] + steps) < threshold)
    return counts


def drift_c(seed, copies, start, generations, replicates, use_avx2=True):
    if _simd is None:
        raise RuntimeError("the optional C extension is not built")
    seed, copies, start, generations, replicates = check_inputs(seed, copies, start, generations, replicates)
    counts = np.zeros((generations + 1, replicates), dtype=np.int64)
    _simd.drift(seed, copies, start, generations, replicates, counts, use_avx2)
    return counts


def wright_fisher_simd(N, p0, generations, replicates=1, seed=None, ploidy=2, use_simd=True):
    N, ploidy, generations, replicates = map(index, (N, ploidy, generations, replicates))
    if N < 1 or generations < 0 or replicates < 1:
        raise ValueError("need N >= 1, generations >= 0 and replicates >= 1")
    if ploidy < 1:
        raise ValueError("ploidy must be at least 1")
    if not 0 <= p0 <= 1:
        raise ValueError("p0 must be between 0 and 1")
    if seed is None:
        seed = new_seed()
    copies = ploidy * N
    seed, copies, start, generations, replicates = check_inputs(seed, copies, round(p0 * copies), generations, replicates)

    if use_simd and _simd is not None:
        counts = drift_c(seed, copies, start, generations, replicates)
    else:
        counts = drift_plain(seed, copies, start, generations, replicates)
    return FixedResult(counts / copies, N, ploidy, p0, seed)
