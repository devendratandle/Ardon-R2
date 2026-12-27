# Ardon-R2 — Decisions & Backlog (recorded 2026-12-27)

## Verified in this review (code read, built, and run)
- Built from source (debug profile, ~1 min on 4 cores); ran a JIT-on/JIT-off A/B repro.
- CONFIRMED DIVERGENCE: a JIT-compiled `function(a,b) a/b` maps the IEEE NaN of
  0/0 to NA; the interpreter and R keep NaN. JIT: `NA 0.5`, interpreter: `NaN 0.5`.
  Fix location: crates/r2-engine/src/na_bitmap.rs — a NaN output at a valid input
  position must stay Some(NaN), only bitmap-invalid positions become None.
- Strengths verified: honest benchmark tables (0.21–0.73x vs MKL published),
  dlopen CUDA (builds on machines with no GPU), r2 --serve security design
  (token, default-deny caps, watchdog, audit log), mesh reference proof
  (data-parallel == single-device to 1e-4), caret-underlined parse errors.

## Strategic decisions recorded
1. Positioning: the BRIDGE, not the battle. Statistical rigor applied to AI,
   one language. Education and single-binary/offline niches. Do not fight CRAN;
   do not chase frontier CUDA.
2. Audience: students without sunk costs (Studio/Sakha) and reproducibility
   users. R power users switch portions of work, never wholesale — so interop
   (Arrow IPC + Utf8 columnar) beats conversion.
3. Studio design: Wizard's UX face + Rattle's pipeline pedagogy + the
   menu→script bridge (generated code runs natively in the same engine).
   Pro face to carry a mining section (CRISP-DM flow).
4. Funding: laptop + VPS only. JOSS paper for legitimacy; institutional
   teaching licenses later; per-user fees only after mass adoption.
5. Licensing: decide CLA / dual-license BEFORE the first external
   contribution, or the right to sell commercial exceptions is lost.
   AGPL protects code, not ideas.
6. Distribution: website aimed at real search queries, two funnels
   (r2 for power users, Studio for non-coders), free demo page on
   r2 --serve (needs parallel sessions first). GitHub Pages or
   Cloudflare Pages both fine — SEO is content and backlinks, not the host.
7. May 2027: CUDA training stack ready for world assessment.
   Pre-register benchmark criteria before publishing results.

## Architecture backlog — software-only, no hardware needed
P0  CI matrix: x86 Linux, ARM Linux, M-series macOS, Windows — free for
    public repos; the hardware excuse dies for verification.
P0  Translation-zone differential harness (JIT-on / JIT-off / builtin,
    NA≠NaN invariant) + fix the na_bitmap conflation above.
P0  Registry introspection builtins (R2_REQUESTS item 26) — unblocks
    Studio autocomplete, help search, website function index.
P1  Source-located runtime errors (line/col threaded through eval).
P1  Cooperative cancellation in kernels + GUI worker-thread eval.
P1  llm.eval() → per-example losses as a data frame → t.test in the same
    session: the dual-field feature no ML framework has.
P1  Property-based tests + cargo-fuzz on the parser and JSON protocols
    (surrogate-pair gap in both hand-rolled decoders).
P2  Memory governor: auto-spill near the budget (membudget.rs exists).
P2  Oracle V2: calibrated cost model, battery/thermal awareness, P/E-cores.
P2  Lazy promises: adopt or renounce, in writing.
P2  lmer-class mixed models; session pinning (renv-like).

## Hardware-gated backlog
- DeviceTensor residency first (GPU_SCOPE.md's own finding: 2.3x at 2048³
  but 1.1x at training shapes), then the ~10 remaining kernels.
- Tensor-core kernel class decision: FMA keeps CPU bits; TC claims
  loss-parity-with-tolerance. Policy-selectable, decided before the RTX.
- NCCL bring-up behind the Collective trait; sharded bit-exact resume
  (the headline PyTorch cannot match).
- aarch64 JIT (Cranelift upgrade) or bytecode VM (preferred: unifies
  execution tiers, fixes Apple Silicon + ARM laptops, enables WASM later).
- Metal benchmark pass.

## Known platform state (as of this date)
macOS: builds by design (cross-platform substrates, explicit macOS config).
Apple Silicon: interpreter-only closures (JIT is x86_64-gated), SIMD kernel
layer x86-shaped — measure on M-series before making Mac performance claims.
Metal: untested. CUDA on Mac: impossible, graceful "no device".

---

*This document records decisions and findings from an external expert review
session. Items are recorded, not all implemented; the P0 rows are the
recommended next work.*
