# Part 1 - Fixed-size population

The first part looks at genetic drift on its own. Population size stays constant, and there is no selection, mutation or migration. We want to see how an allele can disappear or become fixed even when it has no effect on fitness.

## The model

Let $N$ be the number of individuals and $c$ the ploidy. The number of gene copies is $M=cN$ (for diploids, $M=2N$). If $X_t$ of those copies belong to the allele we are following, its frequency is $p_t=X_t/M$.

The Wright-Fisher model samples a new set of gene copies independently, with replacement, from the previous generation:

$$
X_{t+1}\mid p_t \sim \operatorname{Binomial}(M,p_t),\qquad p_{t+1}=\frac{X_{t+1}}{M}.
$$

Some useful results from the model:

| Quantity | Equation | What it means |
| --- | --- | --- |
| Mean | $E[p_{t+1}\mid p_t]=p_t$ | Drift has no preferred direction. |
| Variance | $\operatorname{Var}(p_{t+1}\mid p_t)=p_t(1-p_t)/M$ | Sampling variation is larger in smaller populations. |
| Heterozygosity | $E[H_t]=H_0(1-1/M)^t$, where $H=2p(1-p)$ | Diversity decreases over time. |
| Fixation probability | $P(\text{fixation})=p_0$ | Applies to a neutral allele. |

Here $p_0$ denotes the actual starting frequency after rounding to a whole number of gene copies. Once the frequency reaches 0 or 1, it stays there because nothing in this model can introduce the missing allele again.

The approximate expected time to fixation or loss is:

$$
\bar t(p_0)\approx-2M[p_0\ln p_0+(1-p_0)\ln(1-p_0)].
$$

For $p_0=0.5$, this is about $1.39M$ generations. It is an expectation, not a deadline for every replicate.

## How it is implemented

In `src/wright_fisher.py`, the `wright_fisher` function starts by rounding the initial allele count. It then uses NumPy's `rng.binomial` to sample new counts at each generation and divides them by the total number of copies to recover the frequencies.

The frequency array has one row per generation (including generation 0) and one column per replicate. `FixedResult` classifies each replicate as fixed, lost or segregating and records the first generation that reached 0 or 1.

A seed initializes the random number generator. This allows us to compare the same simulation twice without the results changing at random.

## How to run it

```bash
python main.py fixed --N 100 --p0 0.5 --generations 400 --replicates 20 --seed 1
```

| Argument | Meaning | Default |
| --- | --- | --- |
| `--N` | Population size in individuals | Required |
| `--p0` | Initial allele frequency | Required |
| `--generations` | Number of generations | Required |
| `--replicates` | Number of independent runs | 10 |
| `--seed` | Random seed | Randomly chosen if omitted |
| `--ploidy` | Gene copies per individual | 2 |
| `--out` | Output directory | `results` |
| `--prefix` | Output filename prefix | `fixed` |

Use `--show` to display the plot, or `--no-plot` to skip it. The CSV contains one row per generation and a frequency column for each replicate.

From Python (after installing the package):

```python
import evosim

result = evosim.wright_fisher(N=100, p0=0.5, generations=400, replicates=20, seed=1)
print(result.summary())
result.to_csv("drift.csv")
evosim.plot_fixed(result, "drift.png")
```

## Example result

```bash
python main.py fixed --N 50 --p0 0.5 --generations 400 --replicates 20 --seed 1
```

![Drift in a population of 50 individuals](img/fixed.png)

Each line is a different replicate. Green means the allele fixed, red means it was lost, and grey means it was still segregating at the end. A good way to see the effect of population size is to repeat the experiment with `--N 1000`. The larger population should generally drift more slowly.

## Reference

Kimura, M. and Ohta, T. (1969). The average number of generations until fixation of a mutant gene in a finite population. *Genetics*, 61, 763-771.
