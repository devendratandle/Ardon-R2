# Ardon-R2 — an assessor's guide (the 10-minute audit)

You are being asked to evaluate a claim that sounds improbable: one
statistician, working alone, produced a statistical runtime that speaks
R's syntax and an LLM training stack, in one Rust binary, with results
that agree with R to 15–16 significant figures and training that matches
PyTorch's losses. This guide asks you to believe none of it on anyone's
word. Every claim has a command you can run.

## What Ardon-R2 is

A ground-up runtime for statistics and small-language-model training:

- R's syntax in, JIT-compiled native code out; a Cranelift JIT compiles
  eligible user functions, with the tree-walking interpreter as fallback.
- Its own maths: scalar functions, packed GEMM, LU/Cholesky/QR/SVD/eigen.
- Columnar, mmap-backed data, so analyses larger than RAM run in a window
  of memory. All cores used automatically (an Oracle picks serial vs
  parallel per operation).
- The whole LLM path — BPE tokenizer, transformer, AdamW, LoRA
  fine-tuning, bit-exact checkpoint resume — in the same language and the
  same binary (~9 MB installed; the typical Python stack is 2–8 GB).
- 31 crates, ~115,000 lines of Rust. No C, C++, Fortran or Python
  anywhere in the stack; `unsafe` is confined to small, documented seams
  (the runtime-loaded CUDA loader, the JIT's function-pointer bridge).

## What Ardon-R2 is not

- **Not a drop-in R.** No CRAN packages (`ggplot2`, `dplyr`, `shiny` do
  not run). Arguments are evaluated eagerly, not lazily. Some printing
  layouts differ. The full list: `docs/KNOWN_LIMITATIONS.md`.
- **Not a frontier-scale trainer.** It targets SLMs (7M–40M parameters)
  on student laptops and CPUs. The GPU tier is a narrow f32 accelerator
  for the ML path, by design: `docs/GPU_SCOPE.md`.
- **Not faster than everything everywhere.** Losses are published next
  to wins: small function calls are 5–20× slower than R's, `lm` is 2.2×
  slower than R's, and R2's decompositions run at 0.21×–0.73× of Intel
  MKL (`PERFORMANCE.md` §4). The wins: built-ins 1–3× R, user loops
  6–29,000× R (JIT-compiled), GEMM near MKL, CPU LLM training 1.45–1.9×
  PyTorch+MKL at 7M parameters with losses matching to four decimals
  (`benchmarks/llm/REPORT.md`).

## How it was built (declared openly)

Ardon-R2 is an AI-assisted project — this is stated on the README's front
page, not hidden. One human statistician directed AI pair-programmers to
write code against standards the human set. The division of labor is
visible in the repository:

- The human authored the correctness standard itself: which R behaviours
  must match to the digit, which edge cases count (NA vs NaN, `0/0`,
  printing, sorting, factors), what the differential harness must pin,
  and what the benchmarks must measure. That is statistical judgement;
  it is not something the code generator supplied.
- The machine wrote most of the code under that direction, and the
  direction is recorded: a phase-by-phase architecture doc with locked
  design decisions (`docs/ARCHITECTURE.md`), a public commit history,
  and session notes under `code-history/`.
- Nothing here asks for trust in the process. The artifact is checkable,
  which is what the next section is for.

If "AI-assisted" changes your evaluation, apply the same standard to the
claim that matters: not *who typed it*, but *whether it is true*. Run the
commands.

## The 10-minute audit

```bash
git clone https://github.com/devendratandle/Ardon-r2.git
cd Ardon-r2
cargo build            # ~1–2 min, debug profile, 4 cores
./target/debug/r2 --self-check        # the engine checks itself
./target/debug/r2 samples/smoke.r     # then run the SAME script in R 4.x
# diff the two outputs — this is the differential test, by hand
```

Windows users: prebuilt installer on the releases page; Linux:
`INSTALL_LINUX.md`.

Then read, in this order:

1. `PERFORMANCE.md` — every number above, with method and hardware.
2. `samples/smoke.r` output vs your R's output, side by side.
3. `benchmarks/llm/REPORT.md` — the PyTorch comparison protocol.

Optional, if you have PyTorch: rerun the benchmark scripts yourself and
compare against the report. Optional, if you are suspicious of the JIT:
`R2_JIT=0 ./target/debug/r2 yourscript.r` runs any script with the JIT
off — the two paths must agree.

## Known open seams (an example of the class)

Differential harnesses also catch this project's own bugs, and one is
open as of writing: a JIT-compiled `function(a,b) a/b` maps the IEEE
`NaN` of `0/0` to `NA` where R (and R2's interpreter) keep `NaN`:

```r
f <- function(a, b) a / b
print(f(c(0, 1), c(0, 2)))    # JIT: NA 0.5 — interpreter and R: NaN 0.5
```

Reproduce both ways with `R2_JIT=0`. The fix lives in the NA-bitmap
combiners that restore NA structure after JIT kernels run
(`crates/r2-engine/src/na_bitmap.rs`). Translation zones — NA↔NaN,
f64↔f32, interpreter↔JIT, CPU↔GPU — are this codebase's known risk
class, and the standing policy is that every zone gets a differential
test before it is trusted.

## The road to assess

- CUDA backend: kernels and PTX committed, driver-loaded at run time so
  the binary builds and runs on machines with no GPU
  (`crates/r2-gpu/src/cuda/`). Bring-up and benchmarking on discrete
  GPUs is the active front.
- Multi-GPU/server orchestration: the topology, collectives and
  sharding layers exist in reference form and are proven in-process —
  data-parallel equals single-device to 1e-4
  (`docs/LLM_TRILLION_ARCHITECTURE.md`, July 2026). Hardware bring-up of
  the same traits (NCCL-class transports) is the remaining work.
- Target: a CUDA training stack the world can assess, May 2027.

## How to contribute

Run your own scripts and report what breaks — every report helps, and a
clean failing repro is the strongest contribution you can make. AGPL v3.

---

*Everything in this guide is checkable from the repository. If any
sentence fails your audit, that sentence is a bug in this guide — please
report it like any other.*
