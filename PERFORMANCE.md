# Performance — Ardon-R2 vs R

**Sections 1–5 re-timed 2026-12-04 for v0.4.2 against R 4.6.2; the GPU
section is from v0.3.8 (2026-07-15); accuracy re-verified at v0.4.0.**

Head-to-head timing of Ardon-R2 against CRAN R on one 6-core AVX2 laptop
(AMD Ryzen 5 4500U, no AVX-512, held 2375 MHz on AC power before and after
every pass). R 4.6.2 with its default reference BLAS/LAPACK; R2 v0.4.2
release build, no-LTO profile (the shipped fat-LTO binary is the same code
with more inlining, so R2's figures here are if anything conservative).

**One script, both engines.** [`benchmarks/v042/suite.R`](benchmarks/v042/suite.R)
runs unchanged in R and in R2, on deterministic inputs (no RNG), so both
engines compute on identical data. Each row is the median of 5 timed
blocks, each block repeated until it lasts at least 250 ms (R's clock on
Windows ticks in 10 ms steps); milliseconds per call. Three passes, R and
R2 interleaved; ranges are the three passes; **R/R2 > 1 means R2 is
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

Every one of the 56 suite rows gives R's answer: 42 bit-identical digests,
the other 14 within 2e-14 relative except `aov` (1e-13). Those gaps are
summation order (R's `sum` accumulates in 80-bit long double, R2's in
double-double; R2's compiled loops reassociate) and, for `sin`, `dnorm`,
`qt` and `dbinom` (1e-16 to 1e-15), R2's own maths kernels, which are
within 1 ulp of the exact value rather than copies of R's libm.

- **Built-ins, element-wise maths, distributions:** R2 ahead on 29 of 30
  rows, 1.0–28×; the exception is `qt` (R 5×).
- **Data handling:** R2 ahead on 7 of 10 (`merge` 13×, `aggregate` 5×);
  R ahead on `by` (1.7×), `unique` (1.5×) and `match` (1.7×).
- **Models:** `glm` 3.7× and `aov` 1.6× R2; `lm` R 2.2×.
- **Optimisers and root finders on small problems:** R 5–7× — see §3.
- **Linear algebra at n = 1000:** R2 2.6–34× (against R's reference
  BLAS; see the MKL comparison below).
- **User code:** compiled formulas and loops R2 6–29,000×; a loop that
  writes one element per step, R 20× — see §5.

## 1. Built-in operations

Both engines run native code here (R's C, R2's Rust).

| Row | R ms | R2 ms | R/R2 | Agree |
|---|---:|---:|---:|---|
| `x + y` (1e7) | 23.1–27.5 | 18.8–23.4 | **1.09×** | identical |
| `sum` (1e7) | 13.0–13.5 | 4.30–4.76 | **3.12×** | identical |
| `mean` (1e7) | 26.2 | 10.0–10.7 | **2.60×** | identical |
| `cumsum` (1e6) | 6.25–7.00 | 2.76–3.63 | **2.26×** | identical |
| `var` (1e6) | 4.75–4.88 | 2.43–2.53 | **1.99×** | identical |
| `sd` (1e6) | 4.88 | 2.43–2.57 | **1.99×** | identical |
| `cor` (1e6) | 10.8–11.0 | 3.62–3.91 | **3.03×** | 1e-16 |
| `sort` (1e6) | 70.0–72.5 | 56.7–57.1 | **1.27×** | identical |
| `order` (1e6) | 45.0 | 44.1–46.1 | **1.02×** | identical |
| `colSums` (1000²) | 1.25–1.30 | 0.86–0.90 | **1.44×** | identical |
| `rowSums` (1000²) | 2.35–2.40 | 1.20–1.22 | **1.94×** | identical |
| `mean(x, na.rm = TRUE)` (1e6) | 9.75–10.2 | 3.40–3.42 | **2.86×** | identical |
| `sum(x, na.rm = TRUE)` (1e6) | 1.30–1.40 | 0.54–0.55 | **2.57×** | identical |
| `A %*% B` (500²) | 48.8–52.5 | 2.90–3.68 | **16.5×** | identical |

### Element-wise maths and distributions (1e6 values; `qgamma`, `qt` 1e5)

| Row | R ms | R2 ms | R/R2 | Agree |
|---|---:|---:|---:|---|
| `exp` | 18.5–19.0 | 2.44–2.52 | **7.6×** | identical |
| `log` | 26.2–27.0 | 2.44–2.55 | **10.5×** | identical |
| `sqrt` | 6.50–7.00 | 2.48–2.56 | **2.6×** | identical |
| `sin` | 35.0 | 2.59–2.65 | **13.4×** | 2e-16 |
| `x^2.5` | 108–112 | 3.90–4.05 | **27.9×** | identical |
| `dnorm` | 52.5 | 2.62–2.64 | **20.0×** | 1e-16 |
| `pnorm` | 90.0 | 4.87–5.49 | **18.3×** | identical |
| `qnorm` | 32.5–33.8 | 3.04–3.10 | **10.5×** | identical |
| `dgamma` | 165 | 9.16–9.26 | **18.0×** | identical |
| `pgamma` | 175–180 | 21.8–22.4 | **8.2×** | identical |
| `qgamma` | 102 | 43.4–44.4 | **2.3×** | identical |
| `pbeta` | 280–300 | 37.0–39.7 | **8.1×** | identical |
| `pt` | 310–320 | 71.8–78.8 | **4.4×** | identical |
| `qt` | **112–115** | 592–601 | 0.19× | 5e-16 |
| `pchisq` | 180 | 21.6–24.6 | **8.2×** | identical |
| `dbinom` | 290–300 | 32.2–34.7 | **9.1×** | 1e-15 |

R2's maths functions are its own (no libm), within 1 ulp and parallel over
the cores; R's are serial. **`qt` is the open loss**: R2 brackets, bisects
and polishes with Newton (~40 `pt` evaluations a value), where R starts from
Hill's approximation and corrects once or twice; same answer, 5× slower.

## 2. Data handling

| Row | R ms | R2 ms | R/R2 | Agree |
|---|---:|---:|---:|---|
| `tapply(x, g, mean)` (1e6, 1000 groups) | 70.0–77.5 | 39.4–41.6 | **1.87×** | identical |
| `aggregate(x ~ g, df, mean)` (1e6) | 280 | 52.1–53.4 | **5.26×** | identical |
| `by(df, g, f)` (1e5, 100 groups) | **10.5–11.0** | 18.1–18.4 | 0.58× | identical |
| `table` (1e6) | 27.0–28.1 | 6.01–6.11 | **4.59×** | identical |
| `factor` (1e6) | 13.0–14.5 | 5.21–5.30 | **2.66×** | identical |
| `unique` (1e6 integers) | **9.75** | 14.1–15.0 | 0.66× | identical |
| `match` (1e6 in 1000) | **3.62–3.75** | 6.01–7.11 | 0.60× | identical |
| `%in%` (1e6 in 334) | 14.0–15.0 | 6.15–6.51 | **2.31×** | identical |
| `merge` (1e5 × 1000 keys) | 118–125 | 8.83–9.93 | **13.5×** | identical |
| `split` (1e6, 1000 groups) | 60.0–62.5 | 25.1–25.6 | **2.49×** | identical |

`match` and `%in%` were 80 and 39 ms before this release (CHANGELOG,
2026-12-04); `match` still trails R's integer hash.

## 3. Models and optimisers

| Row | R ms | R2 ms | R/R2 | Agree |
|---|---:|---:|---:|---|
| `lm(y ~ a + b + c)` (1e5) | **9.75–10.2** | 20.8–21.8 | 0.46× | 1e-14 |
| `glm(binomial)` (1e5) | 180–185 | 48.8–52.2 | **3.67×** | 8e-15 |
| `aov(y ~ f)` + `summary` (1e5) | 32.5–34.0 | 20.8–20.9 | **1.61×** | 1e-13 |
| `optim` Nelder–Mead (Rosenbrock) | **0.18** | 1.10–1.11 | 0.16× | identical |
| `optim` BFGS | **0.16–0.17** | 1.03–1.04 | 0.16× | identical |
| `nlm` | **0.09–0.10** | 0.53 | 0.17× | identical |
| `nlminb` | **0.10** | 0.60–0.61 | 0.16× | identical |
| `integrate(dnorm, -Inf, Inf)` | 0.04 | 0.02 | **1.95×** | identical |
| `uniroot` (tol 1e-12) | **0.04** | 0.29–0.30 | 0.14× | identical |

Every optimiser lands on R's answer to the last digit, with R's iteration
and evaluation counts. **The gap is the cost of calling an R function**:
these fits are a few hundred calls of a tiny objective, and R2's closure
call costs 1.74 µs where R's bytecode call costs 0.28 µs (a million calls
of `function(v) v + 1`, measured in both). `integrate` (vectorised: few
calls) is R2's. The same overhead shows in
`by` (one call per group) and §5's element loop. Making a closure call
cheap is the next interpreter task; it would move all of these at once.

## 4. Linear algebra at n = 1000

The same user-level calls on deterministic, full-rank 1000×1000 matrices
(condition number ~1e4), median of 5, ms, interleaved with the suite
([`benchmarks/linalg_vs_r.R`](benchmarks/linalg_vs_r.R)).

| Call | R | R2 | R/R2 |
|---|---:|---:|---:|
| `A %*% A` | 500–510 | 14.0–15.1 | **33.6×** |
| `solve(S)` (inverse) | 690–710 | 110–115 | **6.1×** |
| `chol(S)` | 130 | 27.7–28.6 | **4.7×** |
| `qr(A)` | 440 | 69.8–84.3 | **6.3×** |
| `eigen(S, symmetric = TRUE)` | 1,000 | 289–297 | **3.4×** |
| `svd(A, nu = 0, nv = 0)` | 830–840 | 317–326 | **2.6×** |
| `svd(A)` | 2,400–2,410 | 540–563 | **4.3×** |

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

| Row | R ms | R2 ms | R/R2 | Agree |
|---|---:|---:|---:|---|
| Variance formula `sum((x-mean(x))^2)/(n-1)` (1e6) | 6.25–6.38 | 1.02–1.03 | **6.1×** | 2e-14 |
| Correlation one-liner (1e6) | 23.5–24.4 | 1.69–1.78 | **14.3×** | 1e-14 |
| Variance loop, `mean(x)` inside (1e4) | 300 | 0.01 | **≈ 29,000×** | 1e-15 |
| Dot-product loop (1e6) | 48.8–51.2 | 0.75 | **68×** | 2e-14 |
| Gradient descent, 500 iterations (1e6) | 2,270–2,440 | 249–254 | **9.1×** | 3e-15 |
| Fill loop `out[j] <- j^2` (1e6) | **45.0–47.5** | 959–971 | 0.05× | identical |
| Standardize via composed helpers (1e6) | 9.50–10.2 | 8.40–9.36 | **1.10×** | 1e-14 |

The variance loop recomputes `mean(x)` every step: R does the O(n²) work,
R2 hoists the reduction. Loops that reduce compile to native code; **a loop
that writes an element per step is interpreted**, at about 1 µs a step
(the copy on every write is gone since 2026-12-04; what is left is the
per-step interpreter cost, the same cost as §3's function calls).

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
**81/81 cases pass against R 4.6.2, 2026-12-14** (matrix arithmetic, indexing,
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

Against R 4.6.2, Ardon-R2 v0.4.2 is **ahead on 29 of 30 built-in,
maths and distribution rows** (1.0–28×), **2.6–34× on linear algebra**
against R's reference BLAS/LAPACK, **2–14× on most data handling**
(`merge`, `aggregate`, `table`), **3.7× on `glm`**, and **6–29,000× on
compiled user formulas and loops** — while giving R's answer on every row
(42 of 56 bit-identical, the rest within summation-order rounding; 81/81
differential cases).

**R is ahead where R functions are called many times**: the optimisers
and `uniroot` on small problems (5–7×), `by` (1.7×), and loops that write
an element per step (20×) — one cause, R2's 1.74 µs closure call against
R's 0.28 µs. Also `lm` (2.2×), `qt` (5×), `unique` and `match` (1.5–1.7×).
Those are the next performance tasks, in that order of reach.

*One machine, three interleaved passes; reproduce with
`benchmarks/v042/run.sh`.*
