# R2 Vision — The Path to Green AI

## What R2 Is

R2 is a statistical computing and AI model training language inspired by R, built from scratch in Rust.
It is NOT an R package, NOT a wrapper, NOT a binding. It is a new language that
speaks R's syntax but runs at Rust's speed.

## The Problem

Modern data science wastes enormous computational resources:

- Python calls C calls Fortran calls CUDA — 4 language boundaries, each with overhead
- R's interpreter executes 50-100x more instructions than necessary
- Installing a typical ML stack: 2-8 GB of dependencies
- Cloud computing burns electricity on interpreter overhead

## R2's Answer

**One language. Minimal glue. Direct to hardware.**

### V0.4.4 — Current Release (2026-12)
- **649 built-in functions and operators** across 30 crates — no packages
  to install; every one has `?help`, enforced by a test
- Accuracy **matches R 4.6.2 on 124/124 differential cases**, now including a
  555-value grid of distribution functions (far tails, `log.p`), SVD
  accuracy, R's printing, sorting, factors and element assignment; R2's
  LLM gradients match an independent float64 implementation to f32
  rounding across all 21 parameter blocks
- **Its own maths**: `exp`, `log`, trig, `x^y` and the rest are R2's code,
  under 1 unit in the last place, the same bits on Windows, Linux and
  macOS on any CPU with fused multiply-add; no system maths library
- **Linear algebra rebuilt on the packed kernel**: `%*%` at Intel MKL's
  speed and 20–25x R's reference BLAS; `solve`, `chol`, `eigen`, `svd`
  2–6x R (and four wrong-result bugs fixed on the way)
- **GPU training step** on any wgpu device, 1.3–2.0x PyTorch-DirectML on
  an integrated GPU with identical losses; on an Intel CPU, where MKL is
  at home, LLM training is still 1.34–1.37x PyTorch
- **LLM training faster than PyTorch**: a 7.24M-parameter model on
  TinyStories trains **1.45-1.90x faster than PyTorch 2.13+MKL** and learns
  *identically* — same loss to four decimals at every checkpoint over 500
  steps from shared initial weights. See `benchmarks/llm/REPORT.md`
- **BPE tokenizer ~11x faster than HuggingFace `tokenizers`** — which is
  itself Rust, so that is an algorithmic win, not a language one
- Pure-Rust `sgemm`: blocked/packed Goto-BLIS with a hand-written AVX2
  micro-kernel selected at *runtime*, so one binary ships everywhere
- 12 ML algorithms built in; `lm`/`glm`/`aov`, MANOVA, Hotelling's T²
- Full thin SVD with U and Vᵀ; Householder + Wilkinson-shift QR eigendecomp
- Cranelift JIT with branchy multi-block IR + 3-arg ternary ABI
- RFC 4180 CSV parser; `regex-lite` regex engine; NA-aware `&`/`|`
- Columnar memory layer with mmap-backed reader
- Native desktop GUI (`R2Gui`), graphics to SVG/PNG/PDF
- Runs on x86_64 and ARM (Windows, Linux, macOS)
- **1,077 tests passing**, clean build
- Rust-only dependencies, no C/C++/Fortran anywhere
- AGPL v3

### V1.0 — Stability Release
- Bug fixes from community feedback
- More statistical tests and distributions
- Expanded help system and documentation
- Smart auto-parallelism based on data size

### V1.5 — Performance Release
- Rayon parallelism expanded to gbm, cv, kmeans
- Memory-mapped CSV for large file reading
- Expected 4-8x speedup on multi-core workloads

### V2.0 — Bytecode VM (Game-Changer)
- R2 bytecode compiler for user-written functions
- User functions run 10-20x faster than R
- Write in R2 syntax, execute at compiled speed
- .Internal() calls Rust for heavy math — zero overhead
- Community can build statistical packages in R2 — no Rust needed
- This is the release that makes R2 a true language, not just a tool

### V2.5 — Big Data
- Columnar storage engine (inspired by Arrow, built in Rust)
- Process datasets larger than RAM
- Chunked filter/select/aggregate on disk
- Memory-efficient data pipelines

### V3.0 — Universal Compute
- Hardware-accelerated compute for supported platforms
- Distributed computing for cluster deployments
- R2 as a complete data science runtime

## Green AI Impact

| Metric | Traditional Stack | R2 Target |
|---|---|---|
| Install size | 2-8 GB | ~9 MB |
| Language boundaries | 3-5 | 1 |
| Interpreter overhead | 50-100x | 0x (compiled) |
| User function speed | baseline (R) | 10-20x faster (bytecode VM) |
| Dependency downloads | hundreds of packages | Rust-only |
| Energy per computation | baseline | 50-70% less |

## Technical Principles

1. **Rust-only dependencies** — no C, C++, or Fortran libraries
2. **No glue code** — one language from script to hardware
3. **Correct first, fast second** — numerical accuracy is non-negotiable
4. **Open source (AGPL v3)** — community-driven development
5. **Green by design** — less overhead = less energy = less carbon

## R2 Roadmap Summary

```
DONE       V0.1-0.3 →  Full SVD, branchy JIT, RFC 4180 CSV, regex, columnar
                       storage, graphics backends, native GUI, self-check.
DONE       V0.4.0  →  LLM training faster than PyTorch on CPU: packed
                       AVX2 sgemm, fused attention, vectorised exp.
                       438 builtins, 638 tests.
DONE       V0.4.1  →  R semantics made exact (printing, NA, assignment,
                       sorting, factors, distributions, SVD), linear
                       algebra on the GEMM kernel, GPU training step,
                       fine-tuning and LoRA, runs that resume exactly.
                       536 builtins, 809 tests, 44/44 differential.
DONE       V0.4.2  →  Building blocks ported from R: least-squares QR,
                       QUADPACK, optim, nlm, R's accumulations to the bit, the
                       RNG; group-wise statistics and pooled strings faster
                       than R; all 108 R datasets. 564 builtins, 917 tests,
                       73/73 differential.
DONE       V0.4.3  →  R2's own maths (no system maths library; the same
                       bits on every OS with FMA), one NA module, lazy evaluation,
                       nlminb, R 4.6.2 as the reference, Linux downloads on
                       glibc 2.35. 578 builtins, 951 tests, 85/85
                       differential.
NOW        V0.4.4  →  R's classical and post-hoc tests, contrasts, clustering,
                       ROC and data-mining models from shared blocks; one set
                       of NA rules; JIT on 64-bit ARM; package namespaces.
                       649 builtins, 1,077 tests, 124/124 differential.
Next       V0.5.0  →  Out-of-core training data (Arrow/Parquet + memmap),
                       so a corpus larger than RAM trains without a
                       preprocessing step. Closing the remaining sgemm
                       parallel efficiency (2.7-3.8x against a measured
                       5.53x machine ceiling) and the memory-traffic tail.
Later      V1.0    →  Stability release. Community feedback baked in.
           V2.0    →  Hardware awareness (cores/ISA/cache), Oracle
                       calibration, GPU dispatcher (WGPU).
           V2.5    →  Bytecode VM. User functions JITed at built-in speed.
           V3.0    →  Universal compute. Distributed processing.
```

Dated milestones ("Month 1", "Month 3") were removed rather than
recalculated: they were written against a 2026-05 start and every one of
them had passed while the file still called V0.1.0 the current release.

## Created By

Devendra Tandale
An AI assisted project
License: AGPL v3
