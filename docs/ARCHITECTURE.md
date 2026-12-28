# R2 Architecture — Compiler & Runtime Roadmap

> **Read this first** at the start of every session that touches R2's
> compiler, runtime, IR, JIT, scheduler, or memory layout. It exists so
> we never re-derive context from scratch. If you change a locked design
> decision, update this file in the same commit.

---

## 1. Purpose of this document

R2 v0.4.0 ships a working tree-walking interpreter (~48K lines, 400+ builtins)
with a Cranelift JIT for eligible user functions.
The next several versions transform R2 into a **compiled, scheduled, columnar
runtime** without rewriting the working interpreter. This file is the
single source of truth for that transformation — its layers, their status,
and the rules we have agreed on.

Anything not in this file is open to debate. Anything in this file is
locked unless this file is changed.

---

## 2. Target architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    R2 LANGUAGE (Frontend)                   │
│   Parser │ AST │ Type Inferencer │ REPL │ Notebook │ Script │
└──────────────────────────┬──────────────────────────────────┘
                           ▼
┌─────────────────────────────────────────────────────────────┐
│                  R2-IR (Typed SSA, columnar)                │
│        Effects · Shapes · Cost annotations · Origins        │
└──────────────────────────┬──────────────────────────────────┘
                           ▼
┌─────────────────────────────────────────────────────────────┐
│              ⚡ ORACLE — The Auto-Scheduler ⚡              │
│   Cost Model · Accuracy Model · Placement · Precision       │
│   Decides: serial │ Rayon │ GPU │ Cloud-RAM │ mixed         │
└──┬───────────┬──────────┬──────────┬───────────┬────────────┘
   ▼           ▼          ▼          ▼           ▼
┌──────┐  ┌────────┐  ┌──────┐  ┌────────┐  ┌─────────┐
│ JIT  │  │ Rayon  │  │ GPU  │  │ Cloud  │  │ FFI Hub │
│Crane │  │work-   │  │disp- │  │ RAM    │  │ 200–500 │
│lift  │  │stealing│  │atcher│  │ shards │  │ syscalls│
└──┬───┘  └───┬────┘  └──┬───┘  └───┬────┘  └────┬────┘
   └──────────┴──────────┴──────────┴────────────┘
                           ▼
┌─────────────────────────────────────────────────────────────┐
│                R2-ARROW — Memory Substrate                  │
│  Columnar buffers · Zero-copy views · Arena+RC hybrid       │
│  NUMA-aware · RDMA-ready · GPU-mappable · mmap-capable      │
└──────────────────────────┬──────────────────────────────────┘
                           ▼
┌─────────────────────────────────────────────────────────────┐
│              MICROKERNELS (3–4× hand-tuned)                 │
│   ① Math kernel (built)   ② BLAS/LAPACK   ③ Stats   ④ Tensor│
└──────────────────────────┬──────────────────────────────────┘
                           ▼
┌─────────────────────────────────────────────────────────────┐
│      Hardware: CPU(SIMD) │ GPU │ NIC(RDMA) │ Disk           │
└─────────────────────────────────────────────────────────────┘
```

---

## 3. Layer status (as of v0.4.0)

| Layer | Component | Status | Where it lives |
|---|---|---|---|
| Frontend | Lexer | ✅ built | `crates/r2-parser/src/lexer.rs` (152 LoC) |
| Frontend | Parser → AST | ✅ built | `crates/r2-parser/src/parser.rs` (333 LoC) |
| Frontend | REPL | ✅ built | `crates/r2-repl/src/main.rs` |
| Frontend | Type Inferencer | ✅ built | `crates/r2-types/src/infer.rs` (typed annotation pass) |
| Frontend | GUI / panels / machine protocol | ✅ built | `crates/r2-gui` (desktop console), `crates/r2-panel` (declarative button apps from a manifest), `r2 --json` / `r2 --ide` / `r2 --serve` (NDJSON; the separate IDE's engine protocol in `IDE_PROTOCOL.md`; HTTP eval server with the security model in `FRONTEND_IO_CONTRACT.md`) |
| IR | Typed SSA | ✅ built | `crates/r2-ir/src/lib.rs` (SSA-with-phi) |
| Oracle | Auto-scheduler | ✅ V1 built | `crates/r2-oracle/`. `dispatch(Op, Shape) → Backend{Serial\|Rayon}`, hardware-scaled thresholds. V2 adds GPU/Cloud tiers. |
| JIT | Cranelift backend | ◐ numeric + iterative algorithms → native | `crates/r2-jit/`. Compiles counted loops, imperative indexed element loops (`x[i]`, `y[i]<-…`), whole-vector/-matrix reductions & maps, and the statistics primitive set to native **checked** code — fused, CSE'd, F64X2-SIMD; guards deopt to the interpreter, NA propagates. Capability detail in §5. |
| Rayon | Work-stealing | ✅ Oracle-dispatched | Parallelism owned by `r2-kernel` (never imported in builtins). Parallel: the numeric reductions, the apply family (`lapply`/`sapply`/`apply`/`tapply`/`aggregate`) over a pure-builtin allowlist, and the ML builtins (`rf`/`gbm`/`kmeans`/`cv`) via `par_for`. Closures & non-pure builtins fall back to serial. |
| GPU | Training step | ✅ built | `crates/r2-gpu/` (feature `gpu`, wgpu 30): device/queue once per process, resident `Tensor` buffers; deterministic kernels for `sgemm` (NN/NT/TN, 128x128 tile, split-K through ordered partials, 330-425 GFLOP/s here), causal GQA attention forward/backward (flash form), rmsnorm/silu/mul/add/RoPE/softmax-CE/embedding forward and backward, and Adam — every one checked against the tape. `crates/r2-train/src/gpu_llm.rs` runs the whole step on the device (`R2_GPU=1`; activation checkpointing `R2_GPU_CKPT=1`), matches the CPU trainer's losses exactly, and is 1.34-1.37x faster than PyTorch-DirectML at 7M / 1.5-2.0x at 40M on the same integrated GPU (REPORT.md §4b). Not yet: Oracle-routed use of these kernels by the tape, mixed precision, the register-tiled attention backward (§5). |
| Mesh | Topology / collectives / sharding | ✅ reference built | `crates/r2-mesh/`: `DeviceId` topology with bandwidth tiers, the `Collective` trait with `ThreadCollective` (multi-worker in-process reference), `Shard` descriptors; `r2-train::distributed::sync_grads` proves data-parallel == single-device to 1e-4. Hardware transports (NCCL/RCCL/MPI) are bring-ups behind the same trait (§5). `docs/LLM_TRILLION_ARCHITECTURE.md`. |
| FFI Hub | — | ✗ dropped by decision | Reach is protocols over processes (`r2 --json` / `--serve`), never an unsafe boundary (`FRONTEND_IO_CONTRACT.md` §4). No C, no `cdylib`, no `libloading` anywhere. |
| Memory | R2-ARROW columnar | ✅ default storage | `crates/r2-arrow/` + `r2-types::Reals`/`Ints`/`Logicals`/`Singles`: columnar is the canonical form with the boxed `Vec<Option<_>>` view materialised on demand; null bitmaps authoritative; `i32`/`i64`/`bool`/`f32` dtypes; mmap-backed out-of-core columns; `read.parquet`. `crates/r2-memory/` tracks heap use for the Oracle. Remaining: `Utf8` columnar dtype, Arrow-IPC reader (§5). |
| Microkernel ① | Math kernel | ✅ built | `crates/r2-linalg/` (1,278 LoC, BLAS L1-L3, decompositions) |
| Microkernel ② | BLAS/LAPACK | ◐ partial | LU, Cholesky, QR, SVD, symmetric eigen (`dsyev`), non-symmetric eigen (`dgeev`), triangular solve (`backsolve`/`forwardsolve`), condition number (`rcond`/`kappa`) — done. Pivoting QR, Lanczos, complex type — todo |
| Microkernel ③ | Reduction/Map/Binary/ParFor kernels | ✅ complete | `crates/r2-kernel/`. Four op families (reduce/map/binary + generic `par_for`), each Oracle-dispatched to a Serial or Rayon backend — lets domain crates use parallelism without importing Rayon. |
| Microkernel ③' | Stats domain crate | ✅ complete | `crates/r2-stats/`. Math + builtin layers; the `register_builtins() -> Vec<(name, fn)>` pattern; engine `bi_*` are 1-line adapters. |
| Microkernel ③'' | ML domain crate | ✅ complete | `crates/r2-ml/`. All 8 ML builtins (`rpart`/`rf`/`gbm`/`kmeans`/`cv`/`knn`/`naive.bayes`/`prcomp`); engine `bi_*` delegate; parallelism via `kernel::par_for`. |
| Microkernel ④ | Tensor / LLM stack | ✅ built | `crates/r2-tensor` (f32 ops, bf16/f16/Q8/Q4 dtypes, BPE tokenizer, safetensors, KV-cached inference), `r2-autograd` (reverse-mode tape, pooled buffers, fused attention), `r2-train` (Adam, sharded training, checkpoints; `llm.*` builtins). 1.5–1.66× PyTorch+MKL on CPU training, `benchmarks/llm/REPORT.md`. |

---

## 4. Locked design decisions

These have been agreed; do not relitigate without updating this section.

1. **No restart.** The interpreter stays. New layers are added *alongside*,
   not in place of, the existing tree-walker. The REPL always has a fallback
   tree-walk path.
2. **IR is column-shaped SSA**, not scalar SSA. Values carry shape + element
   type (e.g., `Numeric[150]`, `Matrix[150, 4]`). Scalars are length-1.
3. **`.Internal()` becomes IR intrinsics.** User-defined functions and
   `.Internal()` calls meet at the IR level — no string dispatch at runtime
   for compiled paths.
4. **Compilation is per-Closure, lazily.** A user function compiles on first
   call. The compiled native code is cached on the `Closure` object alongside
   its AST body, which stays for fallback.
5. **AGPL v3 stays.** External dependencies stay Rust-only (no C/C++/Fortran).
   Cranelift, Rayon, `arrow-rs`/`arrow2`, `wgpu` are all permissible — they
   are pure Rust.
6. **Oracle V1 is a threshold dispatcher**, not a calibrated cost model.
   Real cost models, GPU placement, and Cloud sharding are V2+ work.
7. **Backwards compatibility:** existing user scripts must keep working
   through every phase. New features are opt-in or transparent acceleration.
8. **No separate bytecode layer.** R2-IR fills the bytecode role. Cranelift
   consumes R2-IR directly to produce native code (Phase C). If a portable
   fallback interpreter is ever needed, it's a small (~200 LoC) walker over
   `IrInst` — added then, not pre-emptively.
9. **Rayon lives BELOW the kernel layer, never inside builtins.** Phase D
   sprinkled `par_iter` directly into `bi_*` function bodies as an
   expedient; this is architecturally wrong. The correction (Phase K) moves
   parallelism into kernels: `bi_sum` calls `kernel::reduce(buf, Op::Sum)`,
   the kernel's backend dispatcher (Serial / Rayon / future GPU / Cloud)
   chooses how to execute. Builtins must not see Rayon, atomics, or chunking.
   This matches PyTorch ATen, JAX XLA, NumPy/BLAS layering.
10. **Engine restructure (Phase R) is a prerequisite for sustained
    development**, not a polish task. The 8 KLoC `r2-engine/src/lib.rs`
    monolith makes every session token-expensive. Splitting it into per-domain
    crates (`r2-stats`, `r2-ml`, `r2-data`, `r2-graphics`) is now in the
    critical path before Phase F.3 storage migration.
11. **Statistics is built from blocks, bottom-up, as R's C layers are**
    (maintainer, 2026-11-29). Each mathematical routine is written once,
    in-house (no external maths crates), and every function that needs it
    calls it; a statistical routine is a composition of blocks, never a
    private re-implementation. Layers, lowest first (R's headers named):
    - L0 values: NA/NaN/Inf, constants (`Arith.h`) — `r2-types`.
    - L1 elementary maths (`Rmath.h`): gamma family, log-space helpers
      (`log1pmx`, `logspace_add`, `lgamma1p`, ...), Loader's binomial,
      rounding, vector kernels — `r2-kernel` (`vmath`, `dd`, `scalar_math`).
    - L1b distributions d/p/q/r and R's RNG — `r2-stats` (`dist`, `mt`).
    - L2 utilities (`Utils.h`): sorting, partial sort, `findInterval`,
      `pretty`.
    - L3 linear algebra (BLAS/LINPACK/LAPACK) — `r2-linalg`.
    - L4 numerical algorithms (`Applic.h`): QR least squares (`dqrls` and
      its coef/qty/qy/residual/fitted helpers), root finding (Brent),
      one-dimensional minimisation (Brent), adaptive integration
      (QUADPACK), `optim`'s methods, numerical Hessian — `r2-numerics`.
    - L5 iteration: one recycling loop over 1-5 arguments
      (`Itermacros.h`), as macros where that keeps call sites short.
    - L6 objects and printing: argument matching, NA policy, model objects
      with a class vector, print/summary methods apart from computation.
    - L7 the stats routines: compositions of L0-L6 (`lm` = model frame +
      model matrix + QR least squares + printer).

    **How a block lands:** (1) the block, with unit tests against the true
    value where one exists (double-double reference, as `vmath_ref.rs`) and
    edge cases (as `vmath_edge.rs`); (2) a differential case against R; (3)
    the routines that re-implemented it move onto it one at a time, each
    behind the differential suite, so R2 keeps working through the
    restructure; (4) the old copy is deleted in the same commit.

---

## 5. Build order — current state & roadmap

The full phase-by-phase build history (Phase A→F→K→R, completed) used to
live here. It duplicated `CHANGELOG.md` (the authoritative release log),
so it has been archived to `code-history/` (and remains in git history).
This section now carries only the **current state** and the
**not-yet-built phases** (kept until we reach them).

### Current state (v0.4.0)

Shipped layers:

- **Frontend / IR / JIT** — type inferencer, R2-IR (typed SSA), Cranelift
  JIT for user functions (scalar + vector reductions + fused composed
  arithmetic bodies). Covers x86-64 and 64-bit ARM (Apple Silicon, ARM Linux).
- **Oracle V1** — hardware-scaled serial/Rayon dispatcher
  (`dispatch(Op, Shape) → Backend`); `R2_FORCE_SERIAL` knob for A/B.
- **Kernel layer** (`r2-kernel`) — `reduce`/`map`/`binary`/`par_for`,
  Oracle-dispatched; Rayon lives here, never in builtins.
- **Arrow bridge** (`r2-arrow`) — `ColumnarF64` + null bitmap + dense
  reductions; **memory-mapped out-of-core** (`mmap.col` → streaming
  `sum`/`mean`/`min`/`max`, larger-than-RAM); vector⊗scalar chain fusion.
- **Columnar numeric storage — available** — `RVal::Numeric`
  holds `Reals`, a lazy dual representation (boxed `Vec<Option<f64>>`
  ⇄ `Arc<ColumnarF64>`, either canonical, the other materialised on
  demand). Dense producers (`rnorm`/`seq`/…) and the fusion fast path use
  `from_dense_f64`/`from_columnar` to stay zero-repack end-to-end. Same
  dual-storage pattern exists for `Singles`/F32, `Ints`/I32,
  `Logicals`/Bool.
- **Domain crates** — `r2-stats`, `r2-ml`, `r2-data`, `r2-linalg`,
  `r2-graphics`, each exposing `register_builtins()`.
- **LLM stack** (`r2-tensor`, `r2-autograd`, `r2-train`) — byte-level BPE
  tokenizer, reverse-mode autograd tape, fused batched attention, RMSNorm /
  RoPE / SwiGLU, log-sum-exp cross-entropy, Adam, checkpointing, and KV-cached
  inference. Pure Rust, no C: it trains a transformer **1.45–1.9× faster than
  PyTorch+MKL** and learns identically. The matrix path underneath it is
  `r2_linalg::gemm::sgemm` — blocked/packed Goto-BLIS with a hand-written
  AVX2 micro-kernel selected by `is_x86_feature_detected!` at **runtime**,
  which beat `-C target-cpu=native` and keeps one shippable binary.
  Measurements and the list of approaches that measured *worse* live in
  `benchmarks/llm/REPORT.md`.
- **Console** — one unified sink (the **r2dterminal**, `r2_types::out`),
  mirroring R's `R_WriteConsole`; the frontend installs the target
  (CLI → stdout, GUI → `ConsoleBuffer`). Graphics is a separate
  lazy device (GUI window / CLI browser / script SVG).

Numerics: exact p-values (Lentz incomplete beta + AS241 `qnorm`); `lm` via
Householder QR; `solve`/`det`; **`na.rm=` honored** across all reductions.
**Level-3 BLAS is Oracle-gated multi-core *and* runtime SIMD-
multiversioned** — the `dgemm` kernel is compiled at three tiers
(AVX-512 → AVX2 → SSE2) and dispatched on `hw()` at runtime: ~2.9×/core
from AVX2+FMA, **~7× combined** with cores (6-core AVX2 box), one binary
running on any x86-64 CPU (`R2_SIMD`/`R2_NO_SIMD` knobs). The FMA half
of that tier only became real on 2026-09-20: Rust never contracts
`a*b + c`, so the kernel now uses `mul_add` on the FMA tiers (500×500
dgemm 16–20 → 19–27 GFLOP/s); the tiers agree to f64 rounding, not bit
for bit. The f32 `sgemm` beside it is the better-structured kernel (two
partitions chosen by shape, private packing) and `dgemm` is next in line
for that structure. `crossprod` is
multi-core too but memory-bandwidth-bound (small SIMD gain). Reaches users
via `%*%`. GUI caches + pre-warms the SVG font DB (fast first plot).

### Out-of-core ops beyond reductions — available now

`MmapWriter` (chunked >RAM file builder), `MmapColumnar::map_to`
(out-of-core scalar map), streaming `sd`/`var`/`prod`/`range`/`length`
wired into the `bi_*` mmap interception. Surfaced as `mmap.map`.

### Not yet built — the one list

Everything below is unbuilt. There is no other plan document: when an
item ships it moves up into "Current state" in the same change, and an
item nobody intends to build is deleted, not kept.

**LLM training on the GPU — what is left.** The step runs on the device
end to end and beats PyTorch-DirectML on the same integrated GPU (above).
Left: mixed precision (f16 activations and weight copies, f32 master and
accumulation, loss scaling — the adapter here offers `shader-f16`; the
speed it buys is only measurable on a discrete GPU); the register-tiled
attention backward (attention is 14% of the small step at 20-30
GFLOP/s, one thread per row; `attn_tiled` holds the FlashAttention-2
shape, which measured slower than the reference on THIS device);
Oracle V2 routing the tape's ops to the kernels so `Trainer` itself
runs on a GPU without `GpuTrainer`; cooperative-matrix WGSL once a
device with matrix cores is available to run it (Vega has none).

**LLM capability around the trainer.** A GGUF reader (mmap the tensor
table; `safetensors` exists), and the R2-script NN tier: expose the
tensor/autograd primitives as builtins and write layers, losses and
optimizers as script recipes (`LLM_TRILLION_ARCHITECTURE.md`). LoRA adapters
over frozen projections, the one-machine fine-tune path, have shipped
(`r2_train::lora`, `llm.lora`).

**Mesh at hardware scale.** `NcclCollective` / `RcclCollective` /
`MpiCollective` behind the `Collective` trait; a 1F1B pipeline-parallel
scheduler; elastic fault tolerance (node death mid-run); distributed
checkpointing. Each is a bring-up against the proven reference, not a
redesign.

**CPU training, remaining named items** (`benchmarks/llm/REPORT.md` §5):
the dim-256 GEMM shapes with M or N = 256 (~0.7× MKL, 2% of a step); the
bandwidth tail (rmsnorm/mul/add/RoPE moving bytes twice); `level3::dgemm`
getting `sgemm`'s structure (blocking, packing, the two partitions) so
`%*%` and blocked LAPACK lift with it.

**Out-of-core compute.** `mmap.csv` (A1) shipped. A2: out-of-core `lm` /
`cov` by streaming normal equations (XᵀX + Xᵀy in one pass through the
parallel `crossprod`, then the small p×p solve). A3: `quantile` /
`median` (external sort or t-digest), element-wise and filter/subset over
mmap columns. Parquet is read but not yet wired into the training path.

**Storage.** `Utf8` columnar dtype (native string columns); an
Arrow-IPC / Feather zero-copy reader.

**Linear algebra.** Pivoting QR, Lanczos, a complex type.

**JIT.** Counted-loop lowering for `for (v in a:b)` bodies so they JIT
instead of falling back (`r2-ir` has no `Expr::For` arm; the
`body_is_jit_lowerable` gate keeps them correct today).

**Machine interface breadth** (`r2 --serve`): model registry save/load, a
dataset catalog, an OpenAPI-style protocol document with client snippets,
a fuzzed parser, load tests.

**Graphics** — the gaps are user-facing and listed in
`KNOWN_LIMITATIONS.md` (Graphics).

**Designs awaiting a build-or-drop decision** (ratified, unbuilt, kept
as design records until decided): the `db.*` datastore with nodal sync
(`DATASTORE_DESIGN.md`), the `app.*` script-built app framework
(`APP_FRAMEWORK_DESIGN.md`), and the two standalone MIT-licensed Rust
libraries carved from R2's kernels (`rustR2_ai_library.md`,
`rustR2_stats_library.md`).

### JIT compiler — capabilities available now

R forces a choice — fast (unsafe C extensions) *or* safe (slow pure-R). R2's
JIT compiles R2's **checked** semantics to native via Cranelift, so speed and
safety are not traded off. Hard invariant: **anything outside the compiled
subset falls back to the interpreter — the JIT never emits unsafe code and
never guesses** (mis-typed calls, read-before-define, unsupported shapes all
decline). Write plain R2 source; `explain(f)` reports whether it compiled and
why not.

**Where `unsafe` lives, and why it cannot be zero.** `unsafe` marks a claim
the compiler cannot check, so the goal is few and concentrated, each with
its proof written beside it. As of v0.4.0 the workspace has 54 sites in
non-test code, in three families:

- **The JIT boundary** (`r2-jit/src/handle.rs`, 13). Compiled code did
  not exist when R2 was built, so calling it is one `transmute` per ABI
  shape — irreducible for any JIT in any language. Every entry point
  takes slices and checks lengths and kind BEFORE the call, so the engine
  has **zero** `unsafe`: the promise is made once, in the handle. The
  externs the compiled code calls back into turn its (pointer, length)
  pairs into slices through two helpers, not one `from_raw_parts` per
  function.
- **SIMD gates** (`r2-linalg`, `r2-tensor`, `r2-autograd`, `r2-train`).
  Calling an AVX2/AVX-512 function is the one step the compiler cannot
  tie to the `is_x86_feature_detected!` branch above it. Wrapper kernels
  whose bodies are ordinary Rust are safe functions; only the hand-written
  intrinsic kernels (raw vector loads and stores) remain `unsafe fn`.
- **Memory-mapped I/O** (`r2-arrow/src/mmap_impl.rs`, 6) — the file
  behind a mapping can change under it, which no type system can rule out.

There is no FFI: no `libloading`, no `cdylib`, no `extern` block binding
a foreign library. R2 ships as single executables (`r2.exe`, `R2Gui.exe`);
nothing is loaded at run time.

**What compiles to native today** (all verified bit-close to the interpreter):

- **Counted loops** `for (v in a:b)` — scalar arithmetic, math intrinsics,
  nested loops; R-faithful in both directions (`1:0` iterates 1, 0).
- **Imperative element loops** — `for (i in 1:length(x)) s <- s + x[i]*w[i]`,
  indexed stores `y[i] <- f(x[i], w[i])`, scalar recurrences (Horner),
  multi-statement folds and maps.
- **The statistics primitive set as formulas** — `var`, `cov`, `cor`, `sd`,
  z-score, RMSE, R², normalise written *once* as R2 one-liners reach or
  **beat** the hand-written native builtins (`cor` in R2 source outruns the
  C-style native `cor`). Shared sub-expressions compute once (CSE);
  independent reductions run in a single SIMD pass; user helpers inline.
- **Whole iterative algorithms** — functions carrying **scalar, vector, and
  matrix state** across `for (1:K)` / `while (cond)` loops compile as one
  native unit: gradient descent, Newton, EM, fixed-point, shrinkage, and
  multi-parameter GD/IRLS with `X %*% b` / `t(X) %*% r` statements. Vector
  state lives in scratch buffers allocated once per call; matrix products
  call the one shared matvec kernel. Measured vs interpreted (release):
  scalar-state training loops ~3×, matrix-state GD **32×**, vector-state
  iteration up to ~64× — the interpreter allocates several vectors per
  iteration, the compiled kernel allocates none.
- **Matrix unboxing** — whole-matrix element-wise ops and reductions
  (`sum(m*m)`, `sqrt(m)`, `A+B`, `sum(A*B)`) run on the matrix buffer
  directly, dims preserved.

Why native builtins still exist: the standard dynamic-language pattern is
*interpreter/JIT for breadth + native kernels for the hot 5%*. First-party
hot kernels (`lm`, `plssem`, …) stay native builtins; the JIT is what lets
*third-party source* libraries reach the same class without engine edits.

**Queued (JIT roadmap):** general dynamic bodies (lists, `cbind`,
`cor(matrix)` inside compiled functions); profile-driven tiered dispatch +
on-stack replacement (groundwork shipped: `explain(f)`); optional trace JIT
across call boundaries. Niche gaps: 2-D `m[i,j]` element loops, offset
indices (`x[i-1]`), list `x[[i]]`.

### Parallel apply — available now

`mclapply(x, FUN)` / `par.lapply` / `par.sapply` run an R2 closure over the
elements of `x` across cores — the *other* speed lever (the JIT attacks
per-fit compute; this attacks embarrassingly-parallel repetition: bootstrap,
permutation tests, cross-validation, Monte-Carlo). Each element evaluates in
an isolated worker sharing the registry + global env read-only via `Arc`, so
there is no shared mutation and no data-race / silent-wrong-math class; scope
is **pure** map closures (no `<<-` to shared state), matching R's
`parallel::` isolation. **~4.5× on a 6-core interpreted workload**; composes
with the JIT — a `par.sapply` of a JIT-compiled closure runs parallel *and*
native. Per-worker RNG streams keep resampling reproducible.
*Queued:* chunking, and an opt-in guard against `<<-` in the mapped closure.

### Mutable environments — available now

`Env` carries interior-mutable bindings (`RwLock<HashMap>`); every
`EnvRef` is a live reference, so a closure that captured its defining
frame sees and mutates the ORIGINAL frame — R's environment model.
Function calls push a real child env (frame stack); `<<-` walks the
lexical chain; `local()` evaluates in a fresh child frame. This replaced
the copy-on-write snapshot model and its per-statement global re-snapshot
workarounds — deleting them made top-level loops ~31× and calls ~18×
faster in release. Unblocks lazy promises (queued) — same plumbing.

### JIT loop-to-vector normalization (J.5) — available now

Indexed accumulation loops (`for (i in 1:n) s <- s + f(x[i], w[i])`)
normalize to `s <- s + sum(f(x, w))` before kernel routing, so loop
spellings, one-liners, and helper-composed formulas all compile into the
SAME shared SIMD waves — including loops nested inside J.4 iterative
kernels and loops mixing whole-vector reductions (`mean(x)`). Guards:
`1:length(v)` iterator (or alias), single additive accumulation, index
used only as `vec[i]`, no accumulator recurrence; anything else falls
back to the interpreter. One formula, one implementation: the
centring/SS/correlation primitives are shared by `var`/`sd`/`cov`/`cor`/
`cor.test`/`density`/`lm` (all two-pass), and user helpers are inlined and
CSE'd into the same waves, so an addon author writes clear formulas, not
hand-optimised ones; `explain(f)` reports what the engine did.

### Differential-vs-R correctness harness — available now

`tests/differential/run.sh` runs each script in `tests/differential/cases/`
under **both** r2 and GNU R (local `Rscript`) and compares their
`key=value` outputs numerically (1e-9 relative tolerance; strings exact).
This is the guard rail for the project's core promise — R-faithful
semantics: a divergence R would answer differently fails a case before it
ships, the class of bug unit tests miss because code and test share the
same wrong assumption. Cases are plain R scripts valid in both engines;
RNG draws are excluded by rule (streams differ by design — cases assert
structure, not random values). Runs locally where R is installed; CI
stays R-free.
*Queued:* generated/fuzzed cases; a coverage map of FUNCTIONS.md entries.

> Release history → `CHANGELOG.md`. Archived phase narrative →
> `code-history/`.

---

## 6. File map for fast orientation

| Need to find… | Look here |
|---|---|
| A builtin function | `crates/r2-engine/src/lib.rs` (search `bi_<name>`) |
| Builtin registration | Same file, search `("name",bi_name)` (two registry blocks ~lines 270-300 and ~2000-2160) |
| RVal type | `crates/r2-types/src/lib.rs` (top of file) |
| Closure / user function shape | `crates/r2-types/src/lib.rs` ~line 122 |
| AST node types (`Expr`) | `crates/r2-types/src/lib.rs` |
| Tree-walk evaluator | `crates/r2-engine/src/lib.rs` `fn eval_in` and `fn call_fn` |
| Formula NSE preprocessing | `crates/r2-engine/src/lib.rs` ~line 451 (`if matches!(fname, "lm" \| "rpart" \| ...)`) |
| `.Internal()` intrinsics | `crates/r2-engine/src/lib.rs` `bi_internal` ~line 6247 |
| Math kernel (BLAS-style) | `crates/r2-linalg/src/{level1,level2,level3,decomp,solve}.rs` |
| Matrix struct | `crates/r2-types/src/lib.rs` ~line 173 (column-major, `Vec<f64>`, `col_names`/`row_names`) |
| Embedded datasets | `crates/r2-base/src/lib.rs` (iris, mtcars, airquality, ToothGrowth, faithful) |

---

## 7. Token-efficiency working agreement

To keep design conversations short:

1. **Reference this file by section number** — "see §4.3" beats re-explaining.
2. **Excerpt, don't dump.** Long REPL output → 5 lines + `(rest as before)`.
3. **One layer per session.** No layer-hopping mid-conversation.
4. **Subagents for code surveys.** "Find every place X is used" goes to
   the `Explore` subagent — its summary returns, not raw greps.
5. **Commit after each working feature.** Sessions starting from a clean
   git state need less context to bootstrap.
6. **Update this file when decisions change.** Stale design docs are worse
   than missing ones.

---

## 8. Out-of-scope reminders

These are tempting but explicitly **not** part of the architecture push:

- Rich rpart summary (CP table, surrogate splits) — deferred indefinitely.
- True categorical splits in tree models — deferred.
- Notebook frontend — not planned; the GUI, panels and the machine protocol are the faces.
- Distributed cluster execution — the mesh interfaces exist (`r2-mesh`); the hardware transports are in the §5 list, the datacenter run is not on any schedule.
- Replacing the parser — it works, leave it.

---

## 9. Open questions (not yet decided)

- Should `RVal::Bytecode` be a new variant or live as an `Option` field on
  `Closure`? (Leaning: field on Closure, keeps `RVal` enum smaller.)
- ~~Should the IR be SSA-with-phi or direct-style with mutable locals?~~
  **Resolved (Phase B):** SSA-with-phi. See `crates/r2-ir/src/lib.rs`.
- ~~ARROW: roll our own buffers or depend on `arrow2`?~~
  **Resolved (Phase F.1-F.2):** rolled our own (`crates/r2-arrow/`) — zero
  deps, columnar-Arrow-shaped, ready for arrow2 interop later if needed.
- **Kernel API granularity (Phase K)**: should kernels operate on
  `&ColumnarF64` directly, or on a more abstract `Buffer<T>` trait that
  could later wrap GPU/Cloud-resident data? Leaning toward `Buffer<T>` so
  GPU backend is an addition, not a rewrite. Resolve when Phase K starts.
- **Phase R crate boundaries**: where do borderline functions live?
  e.g., `summary()` on a data.frame fans out per-column stats — does it
  live in `r2-stats` (it computes statistics) or `r2-data` (it's a frame
  operation)? Likely `r2-data` calling into `r2-stats` kernels. Resolve
  when Phase R starts.

Resolve these in the relevant phase, then move them to §4 (locked decisions).

---

