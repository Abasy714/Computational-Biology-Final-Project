# EvoSim

Computational Biology course project: a Python simulator for population genetics. The idea is to follow allele frequencies over several generations and see what happens when we change population size, selection, mutation or migration.

The project is based on the Wright-Fisher model. It has three simulation modes and a simple graphical interface.

| Part | What it simulates                                                     | Documentation                                      |
| ---- | --------------------------------------------------------------------- | -------------------------------------------------- |
| 1    | Genetic drift in a fixed-size population, including fixation and loss | [Wright-Fisher model](docs\01-fixed-population.md) |
| 2    | Changing population sizes, splits, mergers and migration              | [Demography](docs/03-demography.md)                |
| 3    | Multiple alleles, selection, mutation and allele introduction         | [Alleles](docs/02-alleles-selection-mutation.md)   |

## Getting started

Python 3.9 or newer is required. Clone the repository and install the dependencies:

```bash
git clone https://github.com/Abasy714/Computational-Biology-Final-Project.git
cd Computational-Biology-Final-Project
python -m venv .venv
```

Activate the virtual environment depending on your terminal:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# Git Bash on Windows
source .venv/Scripts/activate

# Linux or macOS
# source .venv/bin/activate
```

Then install the project and the test dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

You can also run the program using `python main.py` without installing it as a package.

## Running a simulation

### Fixed population

```bash
python main.py fixed --N 100 --p0 0.5 --generations 400 --replicates 20 --seed 1
```

This runs 20 independent populations, each starting with an allele frequency of 0.5. The output tells us whether the allele was fixed, lost or still segregating in each replicate.

### Changing population size and migration

```bash
python main.py demes docs/examples/pulse_merge.yaml --alleles docs/examples/alleles_demes.yaml --replicates 10 --seed 1
```

The YAML files describe the populations and the alleles. The simulation follows how the populations split, exchange migrants and merge over time.

### Selection and mutation

```bash
python main.py alleles --N 2000 --generations 400 --alleles docs/examples/alleles_selection.yaml --replicates 20 --seed 1
```

This example compares beneficial, neutral and deleterious alleles that start at the same frequency.

By default, the program prints a summary and saves a CSV file and a plot in `results/`. Using the same seed allows us to repeat an experiment. Use `--help` after a command to see its available arguments, or `--no-plot` if you only need the CSV.

## Graphical interface

```bash
python main.py gui
```

The GUI has a tab for each simulation mode. Enter the parameters, select the YAML files where needed and press **Run**. The plot and simulation summary appear in the same window. Results can also be exported as CSV.

![EvoSim GUI](docs/img/gui.png)

## Tests

Run the automated tests from the root of the repository:

```bash
python -m pytest -q
```

The tests cover repeatability with a fixed seed, fixation and loss, allele frequencies, selection and mutation, population growth and migration, and the command-line output files.

To check just one part, for example:

```bash
python -m pytest tests/test_wright_fisher.py -q
```

## Project structure

```text
main.py                Entry point
requirements.py        Dependency installation helper
requirements.txt       Python dependencies
pyproject.toml          Package and test configuration
src/
    wright_fisher.py   Fixed-size population simulation
    demography.py      Population history and migration
    alleles.py         Multiple alleles, selection and mutation
    evosim.py          Command-line interface
    gui.py             Tkinter interface
tests/                 Automated tests
docs/                  Model explanations
    examples/          YAML configurations used in the simulations
    img/               Example plots and GUI screenshot
```

The equations and worked examples are included in the documentation for each part.
