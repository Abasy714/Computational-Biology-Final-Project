import argparse
import sys
from pathlib import Path

# Allow running from a checkout.
sys.path.insert(0, str(Path(__file__).parent / "src"))

from simd import backend_name, simd_available, wright_fisher_simd
from wright_fisher import plot_fixed


def main():
    parser = argparse.ArgumentParser(description="fixed-size Wright-Fisher drift with the AVX2 sampling (bonus)")
    parser.add_argument("--N", type=int, required=True, help="population size (individuals)")
    parser.add_argument("--p0", type=float, required=True, help="initial allele frequency")
    parser.add_argument("--generations", type=int, required=True, help="maximum number of generations")
    parser.add_argument("--replicates", type=int, default=10)
    parser.add_argument("--ploidy", type=int, default=2)
    parser.add_argument("--seed", type=int, help="random seed, for repeatable runs")
    parser.add_argument("--plain", action="store_true", help="use the plain NumPy version instead of C/AVX2")
    parser.add_argument("--plot", help="save the plot to this file")
    args = parser.parse_args()

    print("AVX2 available:", simd_available())
    print("Backend:", backend_name(use_simd=not args.plain))
    result = wright_fisher_simd(N=args.N, p0=args.p0, generations=args.generations,
                                replicates=args.replicates, seed=args.seed, ploidy=args.ploidy, use_simd=not args.plain)
    print(result.summary())
    if args.plot:
        plot_fixed(result, args.plot)
        print("plot saved to", args.plot)


if __name__ == "__main__":
    main()
