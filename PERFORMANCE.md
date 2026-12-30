# Performance — Ardon-R2 vs R

**Sections 1–5 re-timed 2026-12-30 for v0.4.4 against R 4.6.2; the GPU
section is from v0.3.8 (2026-07-15).**

Head-to-head timing of Ardon-R2 against CRAN R on one 6-core AVX2 laptop
(AMD Ryzen 5 4500U, no AVX-512, held 2375 MHz on AC power before and after
every pass). R 4.6.2 with its default reference BLAS/LAPACK; R2 v0.4.4 as
shipped in the installer.

**One core and all cores.** R runs every row here on one core. R2 uses all
of them by itself when the work is large enough, so each table has both:
*one core* (`RAYON_NUM_THREADS=1`) compares the code, *all cores* is what a
user gets.

**One script, both engines.** [`benchmarks/v042/suite.R`](benchmarks/v042/suite.R)
runs unchanged in R and in R2, on deterministic inputs (no RNG), so both
engines compute on identical data. Each row is the median of 5 timed
blocks, each block repeated until it lasts at least 250 ms (R's clock on
Windows ticks in 10 ms steps); milliseconds per call. Three passes, R, R2 on
one core and R2 on all cores interleaved; ranges are the three passes; **R/R2 > 1 means R2 is
faster**. "Agree" compares a digest of each result (the sum of the
absolute values; coefficients for a model): *identical* to all 17 digits,
or the relative gap. Reproduce:

```sh
R2_BIN=target/release/r2.exe bash benchmarks/v042/run.sh 3
```

**This file is R-vs-R2.** For R2 against PyTorch and JAX on LLM training,
see **[`benchmarks/llm/REPORT.md`](benchmarks/llm/REPORT.md)** — that is the
single source for those numbers, and none of them appear here.

## Summary

Every one of the 56 suite rows gives R's answer: 41 bit-identical digests,
the other 15 within 2e-14 relative except `nlm` (9e-14) and `aov` (7e-13).
Those gaps are
summation order (R's `sum` accumulates in 80-bit long double, R2's in
double-double; R2's compiled loops reassociate) and, for `sin`, `dnorm`,
`qt` and `dbinom` (1e-16 to 1e-15), R2's own maths kernels, which are
within 1 ulp of the exact value rather than copies of R's libm.

- **Built-ins, element-wise maths, distributions (30 rows):** on one core R2
  is ahead on 28, up to 17×, level on `order` and behind on `sqrt` (0.85×);
  on all cores ahead on 29, up to 46×.
- **Data handling:** R2 ahead on 7 of 10 (`merge` 14×, `aggregate` 5.6×);
  R ahead on `by` (1.7×), `unique` (1.4×) and `match` (1.6×). These rows run
  on one core either way.
- **Models:** `glm` 3.3–3.8× and `aov` 1.1× R2; `lm` R 2.2×.
- **Optimisers and root finders on small problems:** R 5–7× — see §3.
- **Linear algebra at n = 1000:** R2 2.0–11× on one core, 2.7–36× on all
  (against R's reference BLAS; see the MKL comparison below).
- **User code:** compiled formulas and loops R2 1.9–21,000×; a loop that
  writes one element per step, R 20× — see §5.

## 1. Built-in operations

Both engines run native code here (R's C, R2's Rust).

| Row | R ms | R2, one core | R2, all cores | R/R2, one core | R/R2, all cores | Agree |
|---|---:|---:|---:|---:|---:|---|
| `x + y` (1e7) | 24.0–28.8 | 25.3–26.7 | 21.1–23.0 | **1.10×** | **1.27×** | identical |
| `sum` (1e7) | 12.5–13.5 | 4.44–4.91 | 4.23–4.77 | **2.7×** | **3.0×** | identical |
| `mean` (1e7) | 26.2 | 10.1–11.2 | 9.92–10.9 | **2.3×** | **2.6×** | identical |
| `cumsum` (1e6) | 6.50–7.25 | 2.77–3.01 | 2.76–2.92 | **2.4×** | **2.5×** | identical |
| `var` (1e6) | 4.88 | 2.39–2.56 | 2.42–2.57 | **2.0×** | **1.98×** | identical |
| `sd` (1e6) | 4.75–5.12 | 2.40–2.64 | 2.42–2.60 | **2.0×** | **1.97×** | identical |
| `cor` (1e6) | 10.8–11.0 | 3.51–3.55 | 3.66–3.91 | **3.1×** | **3.0×** | 1e-16 |
| `sort` (1e6) | 70.0–75.0 | 57.6–60.9 | 57.2–58.4 | **1.21×** | **1.21×** | identical |
| `order` (1e6) | 45.0 | 44.9–46.7 | 44.2–49.8 | 0.99× | 0.99× | identical |
| `colSums` (1000²) | 1.25–1.35 | 0.92–0.99 | 0.91–0.94 | **1.46×** | **1.46×** | identical |
| `rowSums` (1000²) | 2.31–2.40 | 1.13–1.24 | 1.12–1.14 | **2.0×** | **2.0×** | identical |
| `mean(x, na.rm = TRUE)` (1e6) | 9.75–11.5 | 0.64–0.69 | 0.64–0.66 | **16×** | **16×** | identical |
| `sum(x, na.rm = TRUE)` (1e6) | 1.30–1.40 | 0.55–0.63 | 0.56–0.59 | **2.4×** | **2.4×** | identical |
| `A %*% B` (500²) | 48.8–52.5 | 6.63–7.02 | 2.65–3.09 | **7.5×** | **18×** | identical |

### Element-wise maths and distributions (1e6 values; `qgamma`, `qt` 1e5)

| Row | R ms | R2, one core | R2, all cores | R/R2, one core | R/R2, all cores | Agree |
|---|---:|---:|---:|---:|---:|---|
| `exp` | 18.5–19.5 | 4.02–4.31 | 2.48–3.07 | **4.5×** | **7.4×** | identical |
| `log` | 26.2–28.0 | 4.93–5.25 | 2.50–2.64 | **5.3×** | **10×** | identical |
| `sqrt` | 6.75–8.50 | 7.80–8.11 | 2.82–3.29 | 0.85× | **2.3×** | identical |
| `sin` | 35.0–36.2 | 5.76–6.21 | 2.54–3.38 | **6.1×** | **14×** | 2e-16 |
| `x^2.5` | 110–118 | 6.58–6.72 | 2.08–3.05 | **17×** | **46×** | identical |
| `dnorm` | 51.2–53.8 | 16.1 | 4.01–4.95 | **3.2×** | **11×** | 1e-16 |
| `pnorm` | 90.0–95.0 | 18.3–18.4 | 4.56–5.91 | **4.9×** | **17×** | identical |
| `qnorm` | 32.5–33.8 | 12.9–13.2 | 3.23–4.24 | **2.6×** | **8.9×** | identical |
| `dgamma` | 155–170 | 38.6–38.8 | 9.47–11.3 | **4.3×** | **15×** | identical |
| `pgamma` | 170–180 | 66.6–68.0 | 15.3–18.0 | **2.6×** | **10×** | identical |
| `qgamma` | 102 | 25.5–26.0 | 10.5–13.9 | **4.0×** | **8.9×** | identical |
| `pbeta` | 280–300 | 87.6–87.9 | 21.0–24.0 | **3.2×** | **12×** | identical |
| `pt` | 310–320 | 118 | 28.5–32.6 | **2.6×** | **10×** | identical |
| `qt` | 112 | 29.4–30.0 | 12.7–13.1 | **3.8×** | **8.6×** | 3e-16 |
| `pchisq` | 175–180 | 66.0–66.3 | 16.5–17.5 | **2.7×** | **10×** | identical |
| `dbinom` | 290–300 | 84.2–85.8 | 35.0–40.7 | **3.4×** | **8.1×** | 1e-15 |

R2's maths functions are its own (no libm), within 1 ulp and parallel over
the cores; R's are serial. `qt` was 5× slower than R at v0.4.2.

## 2. Data handling

| Row | R ms | R2, one core | R2, all cores | R/R2, one core | R/R2, all cores | Agree |
|---|---:|---:|---:|---:|---:|---|
| `tapply(x, g, mean)` (1e6, 1000 groups) | 70.0–75.0 | 36.0–37.2 | 35.9–54.2 | **2.1×** | **2.1×** | identical |
| `aggregate(x ~ g, df, mean)` (1e6) | 270 | 47.7–48.5 | 47.5–92.7 | **5.6×** | **5.6×** | identical |
| `by(df, g, f)` (1e5, 100 groups) | 10.2–10.5 | 17.6–17.8 | 17.7–27.1 | 0.58× | 0.58× | identical |
| `table` (1e6) | 27.5–30.0 | 5.67–5.85 | 5.70–9.51 | **5.1×** | **5.1×** | identical |
| `factor` (1e6) | 14.0–14.5 | 4.89–4.94 | 4.85–7.45 | **2.8×** | **2.9×** | identical |
| `unique` (1e6 integers) | 9.75 | 13.1–13.4 | 13.1–21.3 | 0.74× | 0.74× | identical |
| `match` (1e6 in 1000) | 3.62–3.75 | 5.94–6.08 | 5.91–7.92 | 0.63× | 0.63× | identical |
| `%in%` (1e6 in 334) | 14.0–15.0 | 6.00–6.19 | 5.98–6.52 | **2.4×** | **2.4×** | identical |
| `merge` (1e5 × 1000 keys) | 120–125 | 8.52–9.00 | 8.37–10.9 | **14×** | **14×** | identical |
| `split` (1e6, 1000 groups) | 60.0–62.5 | 32.9–35.1 | 33.3–40.8 | **1.84×** | **1.82×** | identical |

`match` still trails R's integer hash. Single passes on all cores were slower
on several rows (the upper ends of those ranges); the ratios use the medians.

## 3. Models and optimisers

| Row | R ms | R2, one core | R2, all cores | R/R2, one core | R/R2, all cores | Agree |
|---|---:|---:|---:|---:|---:|---|
| `lm(y ~ a + b + c)` (1e5) | 9.75–10.2 | 22.6–23.9 | 22.6–25.3 | 0.45× | 0.44× | 1e-14 |
| `glm(binomial)` (1e5) | 185–190 | 48.4–51.6 | 51.6–59.2 | **3.8×** | **3.3×** | 8e-15 |
| `aov(y ~ f)` + `summary` (1e5) | 32.5–33.8 | 28.5–29.8 | 28.7–39.3 | **1.11×** | **1.13×** | 7e-13 |
| `optim` Nelder–Mead (Rosenbrock) | 0.17–0.18 | 1.04–1.05 | 1.04–1.27 | 0.17× | 0.17× | identical |
| `optim` BFGS | 0.17 | 0.98–1.00 | 0.99–1.31 | 0.17× | 0.15× | identical |
| `nlm` | 0.09 | 0.50–0.51 | 0.50–0.60 | 0.18× | 0.17× | 9e-14 |
| `nlminb` | 0.10 | 0.58–0.59 | 0.58–0.63 | 0.17× | 0.17× | identical |
| `integrate(dnorm, -Inf, Inf)` | 0.04 | 0.02 | 0.02 | **2.1×** | **2.1×** | identical |
| `uniroot` (tol 1e-12) | 0.04 | 0.18–0.19 | 0.19–0.26 | 0.22× | 0.20× | identical |

Every optimiser lands on R's answer, all but `nlm` to the last digit.
**The gap is the cost of running small R functions many times**: these fits
are a few hundred calls of a tiny objective. A million calls of
`function(v) v + 1` cost 0.65–0.69 µs each in R2 and 0.22–0.28 µs in R, less
the empty loop. `integrate` (vectorised: few calls) is R2's. The same
overhead shows in `by` (one call per group) and §5's element loop. Making
interpreted calls and steps cheap is the next speed task.

## 4. Linear algebra at n = 1000

The same user-level calls on deterministic, full-rank 1000×1000 matrices
(condition number ~1e4), median of 5, ms, interleaved with the suite
([`benchmarks/linalg_vs_r.R`](benchmarks/linalg_vs_r.R)).

| Call | R ms | R2, one core | R2, all cores | R/R2, one core | R/R2, all cores |
|---|---:|---:|---:|---:|---:|
| `A %*% A` | 510–520 | 46.9–48.2 | 14.0–15.8 | **11×** | **36×** |
| `solve(S)` (inverse) | 700 | 144–146 | 106–114 | **4.8×** | **6.5×** |
| `chol(S)` | 130 | 30.4–31.3 | 29.0–30.4 | **4.2×** | **4.5×** |
| `qr(A)` | 440 | 123 | 69.4–82.4 | **3.6×** | **5.6×** |
| `eigen(S, symmetric = TRUE)` | 990–1,000 | 430–449 | 280–287 | **2.3×** | **3.5×** |
| `svd(A, nu = 0, nv = 0)` | 830–840 | 404–421 | 300–342 | **2.0×** | **2.7×** |
| `svd(A)` | 2,420–2,440 | 830–973 | 536–539 | **2.9×** | **4.5×** |

Against R built on an optimized BLAS (OpenBLAS, MKL) these gaps would be
far smaller. R2's own routines against Intel MKL (PyTorch 2.13 float64, six
threads, `benchmarks/lapack_cases.py`, quiet machine, 2026-11-07):

| n = 1000 | LU | Cholesky | QR | eigen, vectors | SVD values | SVD, vectors |
|---|---:|---:|---:|---:|---:|---:|
| R2 / MKL speed | 0.22× | 0.31× | 0.21× | 0.26× | 0.23× | 0.73× |

At n = 500 the same six are 0.15×, 0.32×, 0.21×, 0.44×, 0.33× and 0.38×.

## 5. User code — formulas, loops, composed helpers

The same code, character for character. R interprets it (bytecode); R2
compiles what it can to native kernels and interprets the rest.

| Row | R ms | R2, one core | R2, all cores | R/R2, one core | R/R2, all cores | Agree |
|---|---:|---:|---:|---:|---:|---|
| Variance formula `sum((x-mean(x))^2)/(n-1)` (1e6) | 6.00–6.75 | 1.61–1.64 | 1.62–2.13 | **4.0×** | **3.6×** | 2e-14 |
| Correlation one-liner (1e6) | 23.1–25.0 | 2.67–2.69 | 2.90–3.64 | **9.1×** | **7.7×** | 1e-14 |
| Variance loop, `mean(x)` inside (1e4) | 300 | 0.01 | 0.01–0.02 | **≈ 21,000×** | **≈ 19,000×** | 1e-15 |
| Dot-product loop (1e6) | 48.8 | 1.86–1.90 | 1.94–2.17 | **26×** | **23×** | 2e-14 |
| Gradient descent, 500 iterations (1e6) | 2,290–2,500 | 251–255 | 255–298 | **9.2×** | **8.5×** | 3e-15 |
| Fill loop `out[j] <- j^2` (1e6) | 46.2 | 884–896 | 890–974 | 0.05× | 0.05× | identical |
| Standardize via composed helpers (1e6) | 9.25–10.0 | 4.98–5.14 | 5.15–6.15 | **1.90×** | **1.85×** | 1e-14 |

The variance loop recomputes `mean(x)` every step: R does the O(n²) work,
R2 hoists the reduction. Loops that reduce compile to native code; **a loop
that writes an element per step is interpreted**, at about 0.9 µs a step.

**Slower than at v0.4.2:** the dot-product loop (0.75 → 1.9 ms), the variance
formula (1.0 → 1.6) and the correlation one-liner (1.7 → 2.9). The cause is
not found yet and is the first item of the next speed task.

## 6. GPU — CPU vs integrated GPU (element maps, f32)

*The LLM training step also runs on the GPU end to end (`R2_GPU=1`) and
is 1.34-1.37x faster than PyTorch-DirectML at 7M parameters, 1.5-2.0x at
40M, on the same integrated GPU — `benchmarks/llm/REPORT.md` §4b. The
table below is the older element-map dispatcher.*

Machine: AMD Radeon integrated GPU (Vulkan). **Integrated GPUs need no
dedicated hardware** — wgpu reaches any Vulkan/DX12/Metal device.

| Size | CPU (elems/s) | GPU (elems/s) | Routed to GPU? | GPU vs CPU accuracy |
|---|---:|---:|:--:|---:|
| small (4 096) | 303 M | 308 M | no (below threshold) | 0.0 (exact) |
| medium (262 144) | 260 M | 0.51 M | yes | 1.79e-7 |
| large (4.19 M) | 55.9 M | (device limit) | — | — |

**Honest reading:** the GPU path is **accurate** (1.79e-7, f32 epsilon) and
**works on integrated hardware**, but is **not yet fast** — each call
re-initializes the device and transfers data, so a single element-map pass
loses to the CPU (and the largest size hit a device limit). This is a
correct *foundation*: the accuracy contract holds, the CPU fallback is
automatic, and the small case correctly stays on CPU by policy. Making the
GPU a *win* needs device/queue caching, resident buffers, and batched
kernels — tracked as follow-up work. Statistics are **never** GPU-routed
(f32 would break R-faithful accuracy); only ML-class element maps are
eligible.

## Accuracy

Every release is gated by a differential harness that runs identical scripts
under R2 and CRAN R and compares numerically (`tests/differential/run.sh`):
**124/124 cases pass against R 4.6.2 at v0.4.4** (matrix arithmetic, indexing,
statistics, lm/glm, data frames, strings, control flow, numeric edge
semantics, closures/environments, default args, indexed-loop math, matrix
metadata, merge/join semantics, factors, sorting and collation, element
assignment, linear algebra, SVD accuracy, a 555-value grid of distribution
functions with far tails, and whole-output cases for printing).

**Digit-level agreement** on identical fixed input (not RNG — the two
engines' random streams differ by design, so accuracy is measured on the
computation, `benchmarks/v038/accuracy.r2`):

| Quantity | R2 vs R agreement |
|---|---|
| `sqrt(2)`, `qnorm(0.975)`, `sin(1)` | **bit-identical (17 sig figs)** |
| `mean`, `sd`, `median`, `sum`, quantiles | 16–17 sig figs |
| `var`, `cor`, `cov`, `prod`, `lm` coef/R², `exp`, `log` | 15–16 sig figs |
| `pnorm` (normal CDF), `erf`/`erfc` | **15–16 sig figs, incl. extreme tail** |

Everything is full double precision, differing only in the last 1–2 ULP
from summation order. `pnorm` uses **R's exact algorithm** — Cody's SPECFUN
`pnorm_both`, evaluated *directly on the z-score* with R's own normal-CDF
coefficient set (not a generic `erf(x/√2)`, which loses ~1 ULP to the `÷√2`
rounding and mishandles the tail split-exp). The upper tail is returned
directly (`phi_upper`), so right-tail p-values avoid the `1 − Φ`
cancellation. Result: the normal CDF and every p-value built on it (t/z
tests, `lm`, mixed models) agree with R to 15–16 figures **including the
extreme tail** — `pnorm(-8)` is now correct to ~1e-13 relative (it was
~2% wrong when routed through erf). `erf`/`erfc` themselves use Cody's 1969
approximation (~1e-16). `qnorm`, the inverse CDF, is bit-identical
(Wichura's AS241). The t, F, binomial, Poisson and exponential d/p/q
functions agree with R to 1e-13 on 551 of 555 grid values (far tails and
`log.p` included), and on the other four, all `qf`, a 60-digit reference sides with
R2. Uniform, Weibull, lognormal, Cauchy, logistic, geometric, negative binomial
and hypergeometric were compared on 4,462 values. The beta and
gamma families were compared with R on 16,730 values, shapes from 1e-3 to 1e5:
where the two differed by more than 1e-11, a 340-digit reference sided with R2,
apart from two quantiles below the smallest double, where R2 gives 0 and R's
nonzero value misses its target. Accuracy is the release gate, not an
afterthought.

## Build

- Full CLI release (no-LTO CI profile, cold): **5m 44s** on this 6-core box.
- The shipped installer profile (fat LTO) links slower but produces the
  distributed binaries; CI uses the no-LTO profile for realistic JIT
  behaviour without the multi-GB link cost.

## Headline

Against R 4.6.2, Ardon-R2 v0.4.4 on **one core** is ahead on 28 of 30
built-in, maths and distribution rows (up to 17×) and 2.0–11× on linear
algebra against R's reference BLAS/LAPACK; on **all cores** that is 29 of 30
(up to 46×) and 2.7–36×. It is 1.8–14× ahead on most data handling (`merge`,
`aggregate`, `table`), 3.3–3.8× on `glm`, and 1.9–21,000× on compiled user
formulas and loops — while giving R's answer on every row (41 of 56
bit-identical, the rest rounding; 124/124 differential cases).

**R is ahead where R functions are called many times**: the optimisers
and `uniroot` on small problems (5–7×), `by` (1.7×), and loops that write
an element per step (20×): the interpreter's cost per call and per step.
Also `lm` (2.2×), `unique` and `match` (1.4–1.6×).
Those are the next performance tasks, in that order of reach.

*One machine, three interleaved passes; reproduce with
`benchmarks/v042/run.sh`.*
