# Hardware optimization with AVX2

The fixed-population simulator uses NumPy's binomial function. For the hardware bonus, we tried a different sampler: generate one pseudo-random number per gene copy and count how many copies inherit the allele. We implemented this sampler in NumPy, C and AVX2, then compared the counts and execution times.

## How the sampler works

For a population of $N$ individuals with ploidy $c$, there are $M=cN$ gene copies. If the previous generation has $n$ copies of the allele, its frequency is $p=n/M$.

A 32-bit counter-based hash produces one pseudo-random number for each copy:

$$
u_i = \operatorname{mix32}(k+i\cdot2654435769 \bmod 2^{32}).
$$

The key $k$ is calculated from the seed, generation and replicate. The `mix32` function uses the integer shifts, XORs and multiplications of the MurmurHash3 finalizer. We count the copies whose value is below the threshold

$$
t=\left\lfloor\frac{n\cdot 2^{32}}{M}\right\rfloor,\qquad n_{g+1}=\sum_{i=0}^{M-1}\mathbf{1}(u_i<t).
$$

The probability threshold approximates $p$ to within $2^{-32}$. When the allele is fixed or lost, the next generation keeps that same count. The model still represents neutral genetic drift. The random sampling method is different, so the trajectories do not match NumPy's binomial function for the same seed.

## Three versions

| Version | File and function | Implementation |
| --- | --- | --- |
| NumPy per-copy | `src/simd.py`, `drift_plain()` | Generates an array of counters and counts the values below the threshold. |
| Plain C | `src/_simd.c`, `count_plain()` | Processes one gene copy at a time. |
| AVX2 | `src/_simd.c`, `count_avx2()` | Processes eight 32-bit counters at a time in a 256-bit register. |

The AVX2 loop performs the same hash operations and comparisons as the scalar loop. It flips the highest bit of the random values and the threshold before comparing them, because AVX2's `_mm256_cmpgt_epi32` instruction compares signed integers. Remaining copies that do not fit in a group of eight are handled by the scalar loop.

All three per-copy versions use the same integer operations and seed, so their allele counts can be compared directly. The automated tests cover even and odd population copy counts, absorbing states, invalid parameters, fallback behavior and fixation probability.

## Running it

From the project directory, install the package and build the optional C extension:

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
python setup.py build_ext --inplace
```

A C compiler is needed to build the native extension (for example, the MSVC C/C++ build tools on Windows). The program still runs in NumPy if the extension cannot be built. If the extension is built but the processor does not support AVX2, it uses plain C. The CPU check also verifies that the operating system supports the necessary AVX register state on Windows.

```bash
python run_simd.py --N 10000 --p0 0.5 --generations 400 --replicates 20 --seed 1
python run_simd.py --N 10000 --p0 0.5 --generations 400 --replicates 20 --seed 1 --plain
python run_simd.py --N 1000 --p0 0.5 --generations 300 --seed 1 --plot simd.png
```

The command prints the backend selected for that run and its simulation results. `--plain` forces the NumPy per-copy implementation. `--plot` saves the frequency trajectories to a PNG file.

From Python after installation:

```python
from simd import simd_available, wright_fisher_simd

print(simd_available())
result = wright_fisher_simd(10000, 0.5, 400, replicates=20, seed=1)
print(result.summary())
```

## Benchmark

Run the comparison with:

```bash
python benchmark.py
```

The benchmark uses seed 1, an initial allele frequency of 0.5 and diploid populations. Each backend is run three times; the fastest run is recorded. It also compares the complete allele-count arrays from the three per-copy implementations. The ordinary NumPy binomial method is timed separately because it samples counts directly, without visiting every gene copy.

The following measurements are from an Intel Core i7-13800H system running Windows x64, Python 3.11.9, NumPy 2.4.6 and MSVC 2022 (14.43). AVX2 was detected on this machine.

| N | Generations | Replicates | NumPy per-copy (s) | Plain C (s) | AVX2 (s) | NumPy binomial (s) | AVX2 / NumPy per-copy speed-up | AVX2 / C speed-up | Same per-copy counts |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1,000 | 200 | 10 | 0.023056 | 0.002799 | 0.000560 | 0.001218 | 41.2x | 5.0x | yes |
| 10,000 | 200 | 10 | 0.108914 | 0.028220 | 0.005436 | 0.001209 | 20.0x | 5.2x | yes |
| 100,000 | 100 | 10 | 1.307655 | 0.141942 | 0.026902 | 0.000606 | 48.6x | 5.3x | yes |

The AVX2 version was about five times faster than the plain C loop and 20-49 times faster than the NumPy per-copy implementation on these inputs. The original NumPy binomial sampler was still faster for the two larger cases because it does not do the per-copy work. The benefit demonstrated here is the speed-up of the same per-copy sampling algorithm, rather than a speed-up over every possible way to simulate drift.

The timings will vary with the processor, compiler and other running programs. On machines without AVX2, the benchmark prints `n/a` for the AVX2 measurements rather than reporting timings for the plain C fallback as AVX2 results.

## Testing

```bash
python -m pytest tests/test_simd.py -q
```

The tests check that the per-copy implementations agree for the same seed and that the model still behaves as expected under neutral drift. Native and AVX2-specific tests are skipped if the required backend is unavailable. The counter-based generator is used only for this bonus demonstration; the tests are not a full statistical validation of the generator for every population or simulation length.
