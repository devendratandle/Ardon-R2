# Benchmarks — Ardon-R2 vs R

Reproducible head-to-head of the same operations in R and Ardon-R2.

```sh
R2_BIN=target/release/r2.exe bash benchmarks/v042/run.sh 3   # both, interleaved
```

## Results

**Two reports, two different comparisons.** Keeping them apart matters:
they measure different precisions, different kernels, and different
opponents. Neither one's numbers belong in the other.

| Report | Compares | Status |
|---|---|---|
| [`../PERFORMANCE.md`](../PERFORMANCE.md) | **R2 vs CRAN R** — f64 statistics, `%*%`, JIT-compiled user code, plus CPU-vs-GPU and digit-level accuracy | Re-timed 2026-12-30 (v0.4.4) against R 4.6.2, 63 rows, on one core and on all cores (GPU table from v0.3.8); 124/124 differential cases |
| [`llm/REPORT.md`](llm/REPORT.md) | **R2 vs PyTorch and JAX** — f32 LLM training, `sgemm`, attention, tokenizer | Current. Also lists what measured *worse*, so it isn't retried |

The R comparison is one script, [`v042/suite.R`](v042/suite.R), run unchanged
in both engines on deterministic inputs; each row also prints a digest of
its result, so the table says whether R2 gave R's answer.
[`linalg_vs_r.R`](linalg_vs_r.R) does the same for the linear-algebra table,
and [`v042/run.sh`](v042/run.sh) runs both, interleaved, into
`v042/out/table.md`. The v0.3.8 scripts in [`v038/`](v038/) are kept for
history; per-release snapshots are in [`history/`](history/). Kernel-to-kernel against Intel MKL:
`python benchmarks/dgemm_cases.py` and `python benchmarks/lapack_cases.py`. For the LLM
comparison see section 7 of `llm/REPORT.md` — every figure there names the
command that reproduces it.

## Honest notes

- The big matmul gap is because **stock R ships a single-threaded
  reference BLAS with no AVX**. Against R built with OpenBLAS/MKL,
  `%*%` would be far closer — that comparison is worth running on a
  machine where R has an optimized BLAS.
- `crossprod` / `sum` are **memory-bandwidth-bound**, so the wins are
  modest regardless of SIMD — expected, not a shortfall.
- R2's edge comes from runtime **AVX2/AVX-512 multiversioning** +
  **Oracle-gated multicore** in one portable binary. Results give R's
  answer: 41 of 56 suite digests bit-identical, the rest within 1e-12
  (summation order, R2's own <1-ulp maths kernels).
- **Where R wins** (v0.4.4): many calls of small R functions (optimisers,
  `uniroot`, `by`, element-by-element loops), `lm`, `unique`, `match`, and
  `sqrt` on one core. See PERFORMANCE.md §3.
