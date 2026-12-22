# Part 3 - Multiple alleles, selection and mutation

Unlike the fixed-population model, this simulation can track several alleles at once. Each allele can have a different selection coefficient, can mutate to and from the wild type, and can appear in a particular population at a chosen generation.

The wild type is allele 0 and has a fitness of 1. Other alleles are described in a YAML configuration file.

## Allele configuration

```yaml
alleles:
  - name: lactase
    selection: beneficial
    population: pop0
    start_generation: 0
    initial_frequency: 0.05
    mutation_from_wildtype: 1.0e-5
    mutation_to_wildtype: 1.0e-5
```

| Field | Meaning | Default |
| --- | --- | --- |
| `name` | Unique name (cannot be `wildtype`) | Required |
| `selection` or `s` | Fitness coefficient or a preset | 0 |
| `population` | Population where the allele appears | First population |
| `start_generation` | Generation when the allele is introduced | 0 |
| `initial_frequency` or `initial_count` | Initial allele frequency or number of copies | 1 copy |
| `mutation_from_wildtype` | Mutation rate from wild type to the allele | 0 |
| `mutation_to_wildtype` | Mutation rate from the allele to wild type | 0 |

An allele with `initial_count: 0` can still appear later through mutation, provided its mutation rate from wild type is positive. Mutation into an allele starts at its specified generation.

### Selection presets

These are the values defined in `SELECTION_PRESETS` in `src/alleles.py`. They are illustrative choices based on the cited literature, rather than exact estimates for every gene or population.

| Preset | $s$ | Basis |
| --- | ---: | --- |
| `strongly_beneficial` | +0.05 | Within the range of estimates reported for lactase persistence [1] |
| `beneficial` | +0.01 | Slightly below the lower end of those estimates [1] |
| `neutral` | 0 | No difference in fitness |
| `weakly_deleterious` | -0.001 | Within the moderately deleterious range [2] |
| `deleterious` | -0.01 | Approximate boundary of the strongly deleterious class [2] |
| `strongly_deleterious` | -0.05 | Strongly deleterious range [2] |

## What happens in each generation

The simulation first calculates the parental allele frequencies. In a single population these are simply the previous generation's frequencies. With several populations, the parental pool is calculated by the [demography model](03-demography.md).

### Selection

For allele $k$, the relative fitness is $w_k=1+s_k$. Selection changes its frequency from $q_k$ to:

$$
q_k'=\frac{q_kw_k}{\bar w},\qquad \bar w=\sum_j q_jw_j.
$$

For two alleles, this gives $\Delta p=sp(1-p)/(1+sp)$, which is approximately $sp(1-p)$ for small $s$.

This is a genic selection model. The simulation uses relative allele fitness and does not model individual genotypes explicitly.

### Mutation

Mutation is represented as a matrix $M$, with the rows describing the original allele and the columns the allele it becomes:

$$
q_j''=\sum_i q_i'M_{ij},\qquad M_{ii}=1-\sum_{j\ne i}M_{ij}.
$$

The nonzero off-diagonal elements represent wild-type-to-allele and allele-to-wild-type mutation rates. Direct mutations between two non-wild-type alleles are not modeled.

In the two-allele case with no selection, forward rate $u$ and backward rate $v$, the expected deterministic mutation equilibrium is $u/(u+v)$. Genetic drift still causes variation around it.

### Genetic drift

After selection and mutation, the new generation is sampled from a multinomial distribution using the allele probabilities $q''$. If $C=cN$ is the number of gene copies:

$$
(n_0,\ldots,n_{K-1})\sim\operatorname{Multinomial}(C;q_0'',\ldots,q_{K-1}''),\qquad p_k^{\mathrm{next}}=n_k/C.
$$

This is the multiple-allele version of the binomial sampling in [Part 1](01-fixed-population.md).

Finally, when an allele reaches its introduction generation, the specified number of available wild-type copies is converted into copies of the new allele. The corresponding implementation is in `simulate_alleles` and its helper functions in `src/alleles.py`.

## Running the examples

### Selection

```bash
python main.py alleles --N 2000 --generations 400 --alleles docs/examples/alleles_selection.yaml --replicates 20 --seed 1 --prefix selection
```

![Beneficial, neutral and deleterious allele trajectories](img/selection.png)

The three alleles start at 10% each, and the remaining 70% is wild type. The beneficial allele tends to increase while the deleterious allele declines. The neutral allele can also lose frequency because it competes with a fitter allele. The thick lines show the mean over the replicates and the thin lines show individual runs.

### Mutation and introduction of an allele

```bash
python main.py alleles --N 1000 --generations 400 --alleles docs/examples/alleles_mutation.yaml --replicates 20 --seed 2 --prefix mutation
```

In this file, `recurrent` starts with zero copies and can arise through mutation. Before other selection effects, its expected equilibrium is $0.002/(0.002+0.008)=0.2$. A second allele called `sweep` is introduced at generation 100 with a positive selection coefficient. Even a beneficial allele can disappear through drift while it is rare.

The command saves a CSV with columns `generation, time_ago, replicate, population, allele, frequency`, plus a plot. Common arguments such as `--seed`, `--replicates`, `--ploidy` and `--out` work in the same way as Part 1.

The same model can be used directly from Python after installing the package:

```python
import evosim

alleles = evosim.load_alleles("docs/examples/alleles_selection.yaml")
result = evosim.simulate_alleles(2000, 400, alleles, replicates=20, seed=1)
print(result.summary())
```

The frequency array has dimensions `(generations + 1, replicates, populations, alleles)`.

## References

1. Bersaglieri, T. et al. (2004). Genetic signatures of strong recent positive selection at the lactase gene. *American Journal of Human Genetics*, 74, 1111-1120. https://doi.org/10.1086/421051
2. Boyko, A. R. et al. (2008). Assessing the evolutionary impact of amino acid mutations in the human genome. *PLoS Genetics*, 4, e1000083. https://doi.org/10.1371/journal.pgen.1000083
