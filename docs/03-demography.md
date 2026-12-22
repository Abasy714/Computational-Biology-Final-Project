# Part 2 - Population demography

The fixed-population model assumes that the same population exists at the same size throughout the experiment. This part removes that assumption. Populations can grow, shrink, split, merge or exchange migrants.

Population history is described using the [Demes YAML format](https://popsim-consortium.github.io/demes-spec-docs/). The `demes` Python package loads and validates the configuration. Our `DemesModel` class then translates that history into a forward-time simulation.

## Time in the simulation

Demes uses time measured backwards from the present. If the simulation starts $T$ generations ago, its forward generation $g$ corresponds to time $t=T-g$.

The oldest finite event is used as the starting time unless `--start-time` is supplied. Values originally specified in years are converted to generations using the graph's generation time. A population exists at time $t$ when its end time is less than or equal to $t$, and its start time is greater than $t$.

To see when each population exists before running a simulation:

```bash
python main.py demes docs/examples/pulse_merge.yaml --timeline
```

## Population size and ancestry

Each deme has one or more epochs. The model calculates its size $N(t)$ according to the size function of the current epoch. For an epoch going from size $N_s$ at time $t_s$ to size $N_e$ at time $t_e$, the formulas are:

$$
\begin{aligned}
N_{\mathrm{constant}}(t)&=N_s,\\
N_{\mathrm{exponential}}(t)&=N_s\left(\frac{N_e}{N_s}\right)^{\frac{t_s-t}{t_s-t_e}},\\
N_{\mathrm{linear}}(t)&=N_s+(N_e-N_s)\frac{t_s-t}{t_s-t_e}.
\end{aligned}
$$

An extinct or not-yet-created population has size zero. For a living population, the number of gene copies is calculated by rounding $cN(t)$ with a minimum of one copy.

For every generation, `DemesModel.mixing` constructs a matrix describing where the parents of each population came from:

- If a population already existed in the previous generation, its parents come from the same population.
- When a population is created by a split, its initial parental pool comes from its ancestor.
- When a new population is created by a merger or admixture, it inherits from multiple ancestors in the specified proportions.
- A pulse transfers a specified fraction of the parental pool at once.
- Continuous migration transfers a fraction in every generation during its active time interval.

With $P$ denoting ancestry and pulse contributions and $M^{\mathrm{mig}}$ representing continuous migration, the combined parental mixture is $A=M^{\mathrm{mig}}P$. The allele probabilities before selection in population $d$ are

$$
q_d=\sum_e A_{de}p_e,\qquad \sum_e A_{de}=1
$$

for every living destination population $d$.

To apply a pulse from sources $s_i$ with specified proportions $\alpha_i$, the model replaces the corresponding fraction of the original destination row:

$$
P_d\leftarrow\left(1-\sum_i\alpha_i\right)P_d+\sum_i\alpha_i e_{s_i}.
$$

Here $e_{s_i}$ is the unit row vector for the source population. Continuous migration uses the specified migration rates as off-diagonal weights and leaves the remaining probability in the destination's own population.

Once the parental frequencies are calculated, the simulation applies [selection, mutation, genetic drift and allele introduction](02-alleles-selection-mutation.md) to obtain the next generation. Population size may be different for each destination and generation.

## Example configurations

| File in `docs/examples/` | Description |
| --- | --- |
| `bottleneck_growth.yaml` | A population experiences a bottleneck followed by exponential growth. |
| `split_migration.yaml` | An ancestral population splits into A and B, with growth and continuous migration. |
| `pulse_merge.yaml` | A and B evolve separately, exchange a one-off pulse, then merge into C. |
| `alleles_demes.yaml` | An allele introduced specifically in A and a beneficial allele in the ancestor. |

### Example 1: Split and migration

```bash
python main.py demes docs/examples/split_migration.yaml --alleles docs/examples/alleles_selection.yaml --replicates 10 --seed 4 --prefix split_migration
```

![Split and continuous migration](img/split_migration.png)

The ancestral population exists in generation 0. Population A has size 500, while B grows from 200 to 2000. Genetic drift is initially stronger in B because it is smaller. The beneficial allele tends to spread in both populations.

### Example 2: Split, pulse and merger

```bash
python main.py demes docs/examples/pulse_merge.yaml --alleles docs/examples/alleles_demes.yaml --replicates 10 --seed 3 --prefix pulse_merge
```

![Split, pulse and merger](img/pulse_merge.png)

The example starts with an ancestral population, followed by A and B in generations 1 through 450. The `markerA` allele is introduced in A at generation 10. It remains absent in B until generation 351, when the pulse transfers 20% of A's gene pool to B. The new population C inherits from both A and B at generation 451.

### Using the model from Python

```python
import evosim

model = evosim.DemesModel("docs/examples/pulse_merge.yaml")
alleles = evosim.load_alleles("docs/examples/alleles_demes.yaml")
print(model.timeline())
result = evosim.simulate_demography(model, alleles, replicates=10, seed=1)
print(result.summary())
```

The result contains allele frequency trajectories and the size of each population at every generation. The CLI exports the frequencies as CSV and produces one plot panel per population.

## Limitations

- The simulation uses whole generations. A fractional-time event is applied in the generation whose time interval contains it.
- Selfing and cloning rates in Demes files are ignored, with a warning.
- An allele has the same selection coefficient in every population.
- The simulator models allele-frequency changes, rather than individual pedigrees.
