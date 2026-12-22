import csv

import matplotlib.pyplot as plt
import numpy as np


def new_seed():
    # a random seed, printed later so the run can be repeated
    return int(np.random.SeedSequence().entropy % 2**32)


class FixedResult:
    def __init__(self, freqs, N, ploidy, p0, seed):
        self.freqs = freqs  # rows = generations, columns = replicates
        self.N = N
        self.ploidy = ploidy
        self.p0 = p0
        self.seed = seed
        self.generations = len(freqs) - 1
        self.replicates = freqs.shape[1]

        # fixed / lost / segregating for every replicate
        self.outcome = []
        self.end_generation = []
        for rep in range(self.replicates):
            path = list(freqs[:, rep])
            final = path[-1]
            if final == 1.0:
                self.outcome.append("fixed")
            elif final == 0.0:
                self.outcome.append("lost")
            else:
                self.outcome.append("segregating")
            # first generation where p hit 0 or 1 (None if it never did)
            hit = next((gen for gen, p in enumerate(path) if p in (0.0, 1.0)), None)
            self.end_generation.append(hit)

    def summary(self):
        lines = [f"Wright-Fisher, N={self.N} ({self.ploidy * self.N} gene copies), p0={self.p0}, "
                 f"{self.generations} generations, {self.replicates} replicates, seed={self.seed}"]
        for rep in range(self.replicates):
            when = ""
            if self.end_generation[rep] is not None:
                when = f" at generation {self.end_generation[rep]}"
            lines.append(f"  replicate {rep}: {self.outcome[rep]}{when} (final p = {self.freqs[-1, rep]:.4f})")
        lines.append(f"fixed: {self.outcome.count('fixed')}, lost: {self.outcome.count('lost')}, "
                     f"still segregating: {self.outcome.count('segregating')}")
        return "\n".join(lines)

    def to_csv(self, path):
        with open(path, "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["generation"] + [f"rep{r}" for r in range(self.replicates)])
            for gen, row in enumerate(self.freqs):
                writer.writerow([gen] + [f"{p:.6g}" for p in row])


def wright_fisher(N, p0, generations, replicates=1, seed=None, ploidy=2):
    if N < 1 or generations < 0 or replicates < 1:
        raise ValueError("need N >= 1, generations >= 0 and replicates >= 1")
    if not 0 <= p0 <= 1:
        raise ValueError("p0 must be between 0 and 1")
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

    return FixedResult(freqs, N, ploidy, p0, seed)


def plot_fixed(result, path=None):
    colours = {"fixed": "tab:green", "lost": "tab:red", "segregating": "tab:gray"}
    fig, ax = plt.subplots(figsize=(8, 4.5))
    gens = range(result.generations + 1)
    for rep in range(result.replicates):
        ax.plot(gens, result.freqs[:, rep], color=colours[result.outcome[rep]], alpha=0.6, lw=1)

    # legend with how many replicates ended each way
    for name, colour in colours.items():
        n = result.outcome.count(name)
        if n:
            ax.plot([], [], color=colour, label=f"{name} ({n})")

    ax.set_xlim(0, result.generations)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("generation")
    ax.set_ylabel("allele frequency")
    ax.set_title(f"Wright-Fisher drift: N={result.N}, p0={result.p0}, "
                 f"{result.replicates} replicates (seed {result.seed})")
    ax.legend(loc="best")
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150)
    return fig
