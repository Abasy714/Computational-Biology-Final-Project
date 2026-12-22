import argparse
import os
import sys
from pathlib import Path

import matplotlib

# these imports also let you write `import evosim` and call evosim.wright_fisher(...) etc.
from alleles import SELECTION_PRESETS, Allele, load_alleles, plot_simulation, simulate_alleles
from demography import DemesModel, simulate_demography
from wright_fisher import plot_fixed, wright_fisher

__version__ = "1.0.0"
EXAMPLES = Path(__file__).resolve().parents[1] / "docs" / "examples"


def add_common_options(parser):
    parser.add_argument("--replicates", type=int, default=10, help="number of replicates (default 10)")
    parser.add_argument("--seed", type=int, default=None, help="random seed, to repeat a run exactly")
    parser.add_argument("--ploidy", type=int, default=2, help="gene copies per individual (default 2)")
    parser.add_argument("--out", default="results", help="folder for the CSV and the plot (default: results)")
    parser.add_argument("--prefix", default=None, help="file name prefix (default: the command name)")
    parser.add_argument("--no-plot", action="store_true", help="don't draw a plot")
    parser.add_argument("--show", action="store_true", help="also open the plot in a window")


def build_parser():
    parser = argparse.ArgumentParser(prog="evosim", description="Wright-Fisher evolutionary simulator. "
                                     "Run it with no command to see an example run.")
    commands = parser.add_subparsers(dest="command")

    fixed = commands.add_parser("fixed", help="drift in a population of fixed size")
    fixed.add_argument("--N", type=int, required=True, help="population size (individuals)")
    fixed.add_argument("--p0", type=float, required=True, help="initial allele frequency")
    fixed.add_argument("--generations", type=int, required=True, help="maximum number of generations")
    add_common_options(fixed)

    alleles = commands.add_parser("alleles", help="several alleles with selection and mutation")
    alleles.add_argument("--N", type=int, required=True, help="population size (individuals)")
    alleles.add_argument("--generations", type=int, required=True, help="number of generations")
    alleles.add_argument("--alleles", required=True, help="allele file (YAML), see docs/examples/alleles_*.yaml")
    add_common_options(alleles)

    demes = commands.add_parser("demes", help="simulate a demes demography")
    demes.add_argument("file", help="demes YAML file, see docs/examples/")
    demes.add_argument("--alleles", default=None, help="allele file (YAML), default: one neutral allele at 50%%")
    demes.add_argument("--start-time", type=float, default=None,
                       help="start this many generations before present (default: oldest event in the file)")
    demes.add_argument("--timeline", action="store_true", help="only print when each population exists")
    add_common_options(demes)

    commands.add_parser("gui", help="open the graphical interface")
    commands.add_parser("info", help="show the version")
    return parser


def save_outputs(result, out, prefix, plot=None):
    print(result.summary())
    os.makedirs(out, exist_ok=True)
    csv_path = os.path.join(out, f"{prefix}_frequencies.csv")
    result.to_csv(csv_path)
    print(f"frequencies written to {csv_path}")
    if plot is None:
        return
    png_path = os.path.join(out, f"{prefix}.png")
    plot(result, png_path)
    print(f"plot written to {png_path}")


def run_everything(seed=1, out="results"):
    # what `python main.py` does with no command: example runs with seed 1
    print("=== Wright-Fisher drift, N = 100, p0 = 0.5 ===")
    result = wright_fisher(N=100, p0=0.5, generations=200, replicates=10, seed=seed)
    save_outputs(result, out, "fixed", plot_fixed)

    print("\n=== beneficial vs neutral vs deleterious alleles, N = 1000 ===")
    alleles = [Allele("beneficial", s="beneficial", initial_frequency=0.1),
               Allele("neutral", s="neutral", initial_frequency=0.1),
               Allele("deleterious", s="deleterious", initial_frequency=0.1)]
    result = simulate_alleles(1000, 300, alleles, replicates=10, seed=seed)
    save_outputs(result, out, "alleles", plot_simulation)

    demes_file = EXAMPLES / "pulse_merge.yaml"
    if demes_file.exists():
        print("\n=== demography from", demes_file.name, "===")
        model = DemesModel(demes_file)
        print(model.timeline())
        result = simulate_demography(model, load_alleles(EXAMPLES / "alleles_demes.yaml"),
                                     replicates=10, seed=seed)
        save_outputs(result, out, "demes", plot_simulation)
    else:
        print("\n(demography skipped: run `evosim demes <file.yaml>` with your own demes file)")


def main(argv=None):
    args = build_parser().parse_args(argv)
    show = getattr(args, "show", False) or args.command is None
    if not show:
        matplotlib.use("Agg")  # just save the plots, no windows
    import matplotlib.pyplot as plt

    if args.command is None:
        run_everything()

    elif args.command == "info":
        print(f"evosim {__version__}")
        return 0

    elif args.command == "gui":
        from gui import main as open_gui
        open_gui()
        return 0

    elif args.command == "fixed":
        result = wright_fisher(N=args.N, p0=args.p0, generations=args.generations,
                               replicates=args.replicates, seed=args.seed, ploidy=args.ploidy)
        save_outputs(result, args.out, args.prefix or "fixed", None if args.no_plot else plot_fixed)

    elif args.command == "alleles":
        result = simulate_alleles(args.N, args.generations, load_alleles(args.alleles),
                                  replicates=args.replicates, seed=args.seed, ploidy=args.ploidy)
        save_outputs(result, args.out, args.prefix or "alleles", None if args.no_plot else plot_simulation)

    elif args.command == "demes":
        model = DemesModel(args.file, start_time=args.start_time)
        print(model.timeline())
        if args.timeline:
            return 0
        alleles = load_alleles(args.alleles) if args.alleles else None
        result = simulate_demography(model, alleles, replicates=args.replicates, seed=args.seed,
                                     ploidy=args.ploidy)
        save_outputs(result, args.out, args.prefix or "demes", None if args.no_plot else plot_simulation)

    if show:
        plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())
