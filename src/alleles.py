import csv
import warnings

import matplotlib.pyplot as plt
import numpy as np
import yaml

from wright_fisher import new_seed

WILDTYPE = "wildtype"

# selection coefficients s (fitness = 1 + s), sources are in docs/02
SELECTION_PRESETS = {
    "strongly_beneficial": 0.05,
    "beneficial": 0.01,
    "neutral": 0.0,
    "weakly_deleterious": -0.001,
    "deleterious": -0.01,
    "strongly_deleterious": -0.05,
}


def selection_value(value):
    # accepts a preset name like "beneficial" or a plain number
    if value in SELECTION_PRESETS:
        return SELECTION_PRESETS[value]
    try:
        s = float(value)
    except ValueError:
        raise ValueError(f"unknown selection {value!r}, use a number or one of {sorted(SELECTION_PRESETS)}")
    if s < -1:
        raise ValueError("selection coefficient must be >= -1")
    return s


class Allele:
    def __init__(self, name, s=0.0, start_generation=0, population=None, initial_frequency=None,
                 initial_count=None, mutation_from_wildtype=0.0, mutation_to_wildtype=0.0):
        self.name = name
        self.s = selection_value(s)
        self.start_generation = int(start_generation)
        self.population = population  # None means the first population
        self.initial_frequency = None if initial_frequency is None else float(initial_frequency)
        self.initial_count = None if initial_count is None else int(initial_count)
        self.mutation_from_wildtype = float(mutation_from_wildtype)
        self.mutation_to_wildtype = float(mutation_to_wildtype)

        if self.start_generation < 0:
            raise ValueError(f"{name}: start_generation must be >= 0")
        if self.initial_frequency is not None and self.initial_count is not None:
            raise ValueError(f"{name}: give initial_frequency or initial_count, not both")
        if self.initial_frequency is not None and not 0 <= self.initial_frequency <= 1:
            raise ValueError(f"{name}: initial_frequency must be between 0 and 1")
        if not 0 <= self.mutation_from_wildtype <= 1 or not 0 <= self.mutation_to_wildtype <= 1:
            raise ValueError(f"{name}: mutation rates must be between 0 and 1")

    def start_copies(self, total_copies):
        # how many copies the allele starts with (one copy if nothing is given)
        if self.initial_frequency is not None:
            return round(self.initial_frequency * total_copies)
        if self.initial_count is not None:
            return self.initial_count
        return 1


def load_alleles(path):
    with open(path) as file:
        config = yaml.safe_load(file) or {}
    items = config.get("alleles", []) if isinstance(config, dict) else config

    alleles = []
    for item in items:
        item = dict(item)
        if "selection" in item:
            item["s"] = item.pop("selection")
        alleles.append(Allele(**item))

    names = [a.name for a in alleles]
    if len(set(names)) != len(names) or WILDTYPE in names:
        raise ValueError(f"allele names must be unique and not {WILDTYPE!r}")
    return alleles


def mutation_matrix(alleles, gen):
    # row i = where copies of allele i end up after mutation (index 0 is the wild type)
    n = len(alleles) + 1
    matrix = np.zeros((n, n))
    for i, allele in enumerate(alleles, start=1):
        if gen >= allele.start_generation:
            matrix[0, i] = allele.mutation_from_wildtype
        matrix[i, 0] = allele.mutation_to_wildtype

    for i in range(n):
        leaving = sum(matrix[i])
        if leaving > 1:
            raise ValueError("total mutation rate out of the wild type is more than 1")
        matrix[i, i] = 1 - leaving
    return matrix


class SinglePopulation:
    # a "demography" with one population of fixed size, used by simulate_alleles
    def __init__(self, N, generations, name="pop0"):
        if N < 1 or generations < 0:
            raise ValueError("need N >= 1 and generations >= 0")
        self.N = N
        self.deme_names = [name]
        self.n_generations = generations

    def sizes(self, gen):
        return np.array([float(self.N)])

    def mixing(self, gen):
        return np.eye(1)

    def time_ago(self, gen):
        return float(self.n_generations - gen)


class SimulationResult:
    def __init__(self, freqs, sizes, allele_names, deme_names, seed, ploidy, times_ago):
        self.freqs = freqs  # [generation, replicate, population, allele]
        self.sizes = sizes  # [generation, population]
        self.allele_names = allele_names
        self.deme_names = deme_names
        self.seed = seed
        self.ploidy = ploidy
        self.times_ago = times_ago
        self.generations = freqs.shape[0] - 1
        self.replicates = freqs.shape[1]

    def mean_frequency(self):
        # mean over replicates (NaN where a population doesn't exist yet)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean(self.freqs, axis=1)

    def summary(self):
        lines = [f"{self.generations} generations, {self.replicates} replicates, "
                 f"ploidy {self.ploidy}, seed={self.seed}"]
        for d, deme in enumerate(self.deme_names):
            if self.sizes[-1, d] == 0:
                alive = [gen for gen in range(self.generations + 1) if self.sizes[gen, d] > 0]
                if alive:
                    lines.append(f"population {deme}: ended at generation {max(alive)}")
                continue
            lines.append(f"population {deme} (final N = {self.sizes[-1, d]:.0f}):")
            for a, allele in enumerate(self.allele_names):
                final = list(self.freqs[-1, :, d, a])
                lines.append(f"  {allele:>20s}: mean final freq {sum(final) / len(final):.4f}; "
                             f"fixed in {final.count(1.0)}, lost in {final.count(0.0)} "
                             f"of {self.replicates} replicates")
        return "\n".join(lines)

    def to_csv(self, path):
        with open(path, "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["generation", "time_ago", "replicate", "population", "allele", "frequency"])
            for gen in range(self.generations + 1):
                for d, deme in enumerate(self.deme_names):
                    if self.sizes[gen, d] == 0:
                        continue
                    for rep in range(self.replicates):
                        for a, allele in enumerate(self.allele_names):
                            writer.writerow([gen, f"{self.times_ago[gen]:g}", rep, deme, allele,
                                             f"{self.freqs[gen, rep, d, a]:.6g}"])


def gene_copies(sizes, ploidy):
    # population sizes -> whole numbers of gene copies (at least 1 if the population exists)
    copies = [0 if n <= 0 else max(1, round(ploidy * n)) for n in sizes]
    return np.array(copies)


def add_new_alleles(counts, copies, alleles, names, gen):
    # alleles that start this generation replace some wild-type copies
    for a, allele in enumerate(alleles, start=1):
        if allele.start_generation != gen:
            continue
        d = names.index(allele.population)
        if copies[d] == 0:
            raise ValueError(f"allele {allele.name} starts in population {allele.population} "
                             f"at generation {gen}, but that population does not exist then")
        new = min(allele.start_copies(copies[d]), copies[d])
        for rep in range(len(counts)):
            taken = min(counts[rep, d, 0], new)
            counts[rep, d, 0] -= taken
            counts[rep, d, a] += taken


def save_freqs(freqs_now, counts, copies):
    for d, n in enumerate(copies):
        if n > 0:
            freqs_now[:, d, :] = counts[:, d, :] / n


def simulate(model, alleles=None, replicates=1, seed=None, ploidy=2):
    # model gives the population sizes and who descends from whom each generation:
    # SinglePopulation for one population, DemesModel for a demes file
    alleles = list(alleles or [])
    if seed is None:
        seed = new_seed()
    rng = np.random.default_rng(seed)

    names = list(model.deme_names)
    for allele in alleles:
        if allele.population is None:
            allele.population = names[0]
        if allele.population not in names:
            raise ValueError(f"allele {allele.name}: unknown population {allele.population!r}")

    n_gens = model.n_generations
    n_pops = len(names)
    n_alleles = len(alleles) + 1  # +1 for the wild type
    fitness = np.array([1.0] + [1 + allele.s for allele in alleles])

    freqs = np.full((n_gens + 1, replicates, n_pops, n_alleles), np.nan)
    sizes = np.zeros((n_gens + 1, n_pops))

    # generation 0: all wild type, then add the alleles that start at 0
    sizes[0] = model.sizes(0)
    copies = gene_copies(sizes[0], ploidy)
    counts = np.zeros((replicates, n_pops, n_alleles), dtype=int)
    counts[:, :, 0] = copies
    add_new_alleles(counts, copies, alleles, names, 0)
    save_freqs(freqs[0], counts, copies)

    for gen in range(1, n_gens + 1):
        parent_freqs = np.zeros((replicates, n_pops, n_alleles))
        for d, n in enumerate(copies):
            if n > 0:
                parent_freqs[:, d, :] = counts[:, d, :] / n

        sizes[gen] = model.sizes(gen)
        copies = gene_copies(sizes[gen], ploidy)
        mixing = model.mixing(gen)
        mutation = mutation_matrix(alleles, gen)

        counts = np.zeros((replicates, n_pops, n_alleles), dtype=int)
        for rep in range(replicates):
            for d in range(n_pops):
                if copies[d] == 0:
                    continue
                # 1. parental gene pool: ancestry, pulses and migration
                pool = mixing[d] @ parent_freqs[rep]
                if sum(pool) <= 0:
                    raise ValueError(f"generation {gen}: population {names[d]} has no parents")
                # 2. selection
                pool = pool * fitness
                pool = pool / sum(pool)
                # 3. mutation
                pool = pool @ mutation
                pool = pool / sum(pool)
                # 4. drift: draw the new generation
                counts[rep, d] = rng.multinomial(copies[d], pool)

        add_new_alleles(counts, copies, alleles, names, gen)
        save_freqs(freqs[gen], counts, copies)

    times = [model.time_ago(gen) for gen in range(n_gens + 1)]
    return SimulationResult(freqs, sizes, [WILDTYPE] + [a.name for a in alleles], names, seed, ploidy, times)


def simulate_alleles(N, generations, alleles, replicates=1, seed=None, ploidy=2):
    # several alleles in one population of fixed size N
    return simulate(SinglePopulation(N, generations), alleles, replicates=replicates, seed=seed, ploidy=ploidy)


def plot_simulation(result, path=None):
    # one panel per population that exists at some point
    pops = [d for d in range(len(result.deme_names)) if max(result.sizes[:, d]) > 0]
    fig, axes = plt.subplots(len(pops), 1, figsize=(8, 2.6 * len(pops) + 0.6), sharex=True, squeeze=False)
    gens = range(result.generations + 1)
    mean = result.mean_frequency()
    colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for ax, d in zip(axes[:, 0], pops):
        # dots for populations that only last a generation or two
        alive_for = sum(result.sizes[:, d] > 0)
        marker = "o" if alive_for < 3 else None
        for a, name in enumerate(result.allele_names):
            colour = colours[a % len(colours)]
            if result.replicates > 1:
                ax.plot(gens, result.freqs[:, :, d, a], color=colour, alpha=0.15, lw=0.7)
            ax.plot(gens, mean[:, d, a], color=colour, lw=2, marker=marker, label=name)
        ax.set_ylim(-0.02, 1.02)
        ax.set_ylabel("frequency")
        ax.set_title(f"population {result.deme_names[d]}", fontsize=10)

    axes[0, 0].legend(loc="upper right", fontsize=8)
    axes[-1, 0].set_xlabel("generation (forward in time)")
    fig.suptitle(f"{result.replicates} replicates, seed {result.seed}", fontsize=10)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150)
    return fig
