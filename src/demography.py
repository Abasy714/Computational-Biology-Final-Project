import math
import warnings

import demes
import numpy as np

# demes counts time backwards ("generations ago"), the simulation runs forwards.
# with T = the oldest event in the file, generation g of the simulation is time T - g.


def is_alive(deme, time):
    return deme.end_time <= time < deme.start_time


def epoch_size(epoch, time):
    # population size inside one epoch at a given time
    start, end = epoch.start_size, epoch.end_size
    if epoch.size_function == "constant" or start == end:
        return float(start)
    fraction = (epoch.start_time - time) / (epoch.start_time - epoch.end_time)  # 0 at the start, 1 at the end
    if epoch.size_function == "exponential":
        return float(start * (end / start) ** fraction)
    if epoch.size_function == "linear":
        return float(start + (end - start) * fraction)
    raise ValueError(f"unsupported size_function {epoch.size_function!r}")


class DemesModel:
    def __init__(self, graph, start_time=None):
        if not isinstance(graph, demes.Graph):
            graph = demes.load(graph)
        self.graph = graph.in_generations()
        self.demes = list(self.graph.demes)
        self.deme_names = [d.name for d in self.demes]

        for d in self.demes:
            if any(e.selfing_rate or e.cloning_rate for e in d.epochs):
                warnings.warn(f"deme {d.name}: selfing/cloning rates are ignored")

        oldest = self.oldest_event()
        if start_time is None:
            start_time = oldest
        if start_time < oldest:
            raise ValueError(f"start_time must be at least {oldest:g} (the oldest event in the file)")
        self.T = math.ceil(start_time)
        if self.T <= 0:
            raise ValueError("this demes file has no event before time 0, pass start_time "
                             "(the number of generations to simulate)")
        self.n_generations = self.T

    def oldest_event(self):
        # the oldest finite time in the file (deme starts, epoch ends, migrations, pulses)
        times = [0.0]
        for d in self.demes:
            times.append(d.start_time)
            times += [e.end_time for e in d.epochs]
        for m in self.graph.migrations:
            times += [m.start_time, m.end_time]
        times += [p.time for p in self.graph.pulses]
        return max(t for t in times if math.isfinite(t))

    def time_ago(self, gen):
        return float(self.T - gen)

    def sizes(self, gen):
        # size of every population in generation gen (0 if it doesn't exist)
        time = self.T - gen
        sizes = np.zeros(len(self.demes))
        for i, d in enumerate(self.demes):
            if not is_alive(d, time):
                continue
            for epoch in d.epochs:
                if epoch.end_time <= time < epoch.start_time:
                    sizes[i] = epoch_size(epoch, time)
                    break
        return sizes

    def mixing(self, gen):
        # mixing[i, j] = fraction of population i's parents that come from population j
        time = self.T - gen
        parent_time = time + 1
        n = len(self.demes)

        # 1. ancestry: a population that already existed is its own parent,
        #    a new one (split / merge) takes its parents from its ancestors
        ancestry = np.zeros((n, n))
        for i, d in enumerate(self.demes):
            if not is_alive(d, time):
                continue
            if is_alive(d, parent_time):
                ancestry[i, i] = 1.0
                continue
            if not d.ancestors:
                raise ValueError(f"deme {d.name} starts at time {d.start_time:g} without ancestors")
            for ancestor, proportion in zip(d.ancestors, d.proportions):
                a = self.deme_names.index(ancestor)
                if not is_alive(self.demes[a], parent_time):
                    raise ValueError(f"ancestor {ancestor} of {d.name} does not exist at time {parent_time}")
                ancestry[i, a] += proportion

        # 2. pulses: a one-off move of a fraction of the parents
        for pulse in self.graph.pulses:
            if not time < pulse.time <= parent_time:
                continue
            dest = self.deme_names.index(pulse.dest)
            row = ancestry[dest] * (1 - sum(pulse.proportions))
            for source, proportion in zip(pulse.sources, pulse.proportions):
                row[self.deme_names.index(source)] += proportion
            ancestry[dest] = row

        # 3. continuous migration: rate m from source into dest every generation
        migration = np.eye(n)
        for m in self.graph.migrations:
            if m.end_time <= time < m.start_time:
                source = self.deme_names.index(m.source)
                dest = self.deme_names.index(m.dest)
                migration[dest, dest] -= m.rate
                migration[dest, source] += m.rate
        if min(np.diag(migration)) < 0:
            raise ValueError(f"total migration rate into a deme is more than 1 at time {time}")

        mixing = migration @ ancestry
        for i, d in enumerate(self.demes):
            if not is_alive(d, time):
                mixing[i] = 0.0
        return mixing

    def timeline(self):
        lines = [f"simulation runs {self.T} generations: generation g = time {self.T} - g (generations ago)"]
        for d in self.demes:
            if not math.isfinite(d.start_time) or d.start_time > self.T:
                start = "the start"
            else:
                start = f"generation {self.T - math.ceil(d.start_time) + 1} (time {d.start_time:g})"
            if d.end_time <= 0:
                end = "the end"
            else:
                end = f"generation {self.T - math.ceil(d.end_time)} (time {d.end_time:g})"
            lines.append(f"  {d.name}: exists from {start} until {end}")
        return "\n".join(lines)


def simulate_demography(demes_file, alleles=None, replicates=1, seed=None, ploidy=2, start_time=None):
    # run the demography from a demes file (a file name or a DemesModel)
    from alleles import Allele, simulate

    if isinstance(demes_file, DemesModel):
        model = demes_file
    else:
        model = DemesModel(demes_file, start_time=start_time)
    if alleles is None:
        alleles = [Allele("A", initial_frequency=0.5)]  # one neutral allele at 50%
    return simulate(model, alleles, replicates=replicates, seed=seed, ploidy=ploidy)
