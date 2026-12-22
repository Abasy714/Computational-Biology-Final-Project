import numpy as np


def new_seed():
    # a random seed, printed later so the run can be repeated
    return int(np.random.SeedSequence().entropy % 2**32)


def wright_fisher(N, p0, generations, replicates=1, seed=None, ploidy=2):
    if seed is None:
        seed = new_seed()
    rng = np.random.default_rng(seed)

    copies = ploidy * N  # 2N gene copies for diploids
    freqs = np.zeros((generations + 1, replicates))
    freqs[0] = round(p0 * copies) / copies

    for gen in range(1, generations + 1):
        # each new copy picks a random parent copy, so the count is binomial
        counts = rng.binomial(copies, freqs[gen - 1])
        freqs[gen] = counts / copies

    # one column per replicate, one row per generation
    return freqs

