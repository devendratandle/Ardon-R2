# Known Limitations

What R2 does **not** do yet (or does differently from R), and **when we plan
to address each**. This lists *open* gaps only — resolved items move to
`CHANGELOG.md`. If something here blocks you, an issue helps us prioritise.

> Recently resolved (see CHANGELOG): full `sprintf` specs, `svd()`/`eigen()`
> eigenvectors, exact t/F/ANOVA/MANOVA p-values, memory-mapped out-of-core
> columns, zero-copy element-wise arithmetic, `factor(levels=)`, positional
> `rnorm`/`runif`/… parameters, **`format()`/`strftime` on `Date`/`POSIXct`**,
> **closure-state `<<-`** (the counter-factory idiom), **the full `merge()`
> join** (composite keys, `all`/`all.x`/`all.y`, `by.x`/`by.y`, `.x`/`.y`
> suffixes, key ordering, type preservation), and **`data.frame()` no longer
> turning `stringsAsFactors` into a column** or leaving a short column
> un-recycled — all verified against this build at v0.4.0 and covered by
> `tests/differential/cases/merge_joins.R`.

## Resolution schedule (priority)

Every row below was re-tested against the v0.4.0 binary before this table
was written. Three entries carrying stale targets turned out to be already
fixed, and one — `merge()` silently ignoring `all.x`/`all.y` — turned out
to be worse than documented and was fixed here rather than scheduled.

| Limitation | Impact | Target |
|---|---|---|
| `ecdf(x)` is not implemented (the last item of the old `MISSING_FUNCTIONS.md` roadmap; the other 15 shipped) | Low | **next release** |
| Mixed-effects models — `lmer` fits one random intercept, `(1\|group)`; random slopes and crossed or nested terms stop with an error | Medium | **v0.5.0** |
| Addon package system (load R2-script packages; optional-domain feature flags) | Medium — ecosystem | **v0.5.0** |
| `sample(replace = TRUE, prob =)` with more than 200 non-negligible probabilities draws the right distribution but not R's numbers after `set.seed` (R switches to Walker's alias). Every other generator gives R's numbers | Medium — reproducibility against R | **v0.5.0** |
| `hist(breaks = "Scott" / "FD" / a function)` is not supported (Sturges, a number of cells or a vector of breaks are); `hist(x, plot = FALSE)` typed at the console does not print the object (assign it); `freq =` / `right =` / `include.lowest =` are not read | Low | **next release** |
| Parquet corpora must be converted first (`r2-arrow/parquet_io.rs` is unwired from training) | Low — memmap path now ships | **v0.5.0** |
| LLM tokens have no end-of-text marker, so `llm.generate` runs on past a learned answer for the `n` it was asked for | Medium — fine-tuned answers need trimming | **next release** |
| On the GPU (`device = "gpu"`), frozen blocks, LoRA adapters and `accum` stop with an error (CPU only); AdamW, clipping, the schedule, ignored targets and padded batches run there | Medium | **v0.5.0** |
| `device = "gpu"` needs a build with `--features gpu`; the shipped `r2` is CPU only, and nothing picks the device for you | Low | **v0.5.0** |
| `llm.train` holds the tokens of its text in RAM (4 bytes each); only `tinystories_train` streams a corpus to a memory-mapped token file. `Model::load_dir` copies all weights to the heap: a model larger than RAM cannot be served yet, though the file is memory-mapped | Medium — sets the largest model and corpus | **v0.5.0** |
| Checkpoints stall the training thread while they write (124 ms at 7.24M, disk included); no background writer | Low | **v0.5.0** |
| `read.parquet` cannot read zstd-compressed files — the only zstd implementation is C, and R2 ships none. snappy/gzip/lz4/brotli read fine; recompress zstd files with snappy | Low — a `pyarrow` one-liner | by design — needs a pure-Rust zstd in the `parquet` crate |
| `confint(glm)` is the Wald interval (R's `confint.default`), not the profile-likelihood interval R's `confint.glm` computes | Low — they agree away from the boundary | **v0.5.0** |
| `format(Sys.time())` prints UTC where R prints local time; `Sys.time() - t` is numeric, not `difftime` | Low | **next release** |
| Oracle parallelism-threshold auto-calibration (hardware awareness) | Low — perf tuning | **v1.0+** |
| On ARM a function that is only `x * y` runs about 3-4x slower compiled than the built-in multiply; the `exp`, `log` and matrix kernels there are plain Rust, not hand-written | Low — correct, slower than it could be | **next release** |

---

## Datasets

All 108 of R's datasets are built in with R's values, but some print or
answer `class()` more simply than in R:

- **Time series** (`AirPassengers`, `Nile`, …) and **3- and 4-way tables**
  (`Titanic`, `UCBAdmissions`, `HairEyeColor`) print as plain vectors. Their
  `tsp`, `dim` and `dimnames` are kept (`attr(AirPassengers, "tsp")` is R's),
  but R2 has no `print.ts` / `print.table` layout yet.
- **Multivariate time series** (`EuStockMarkets`, `Seatbelts`) and integer
  matrices load as R2's numeric matrix, which has no NA and no `tsp`.
- `class(CO2)` is `"data.frame"`: the `groupedData` classes and their
  formula attributes from `nlme` are not kept (`Orange`, `ChickWeight`,
  `Loblolly`, …).

## Language / evaluation

- **Deliberate difference (Windows only):** a string literal that starts
  like a pasted path — `"C:\Users\..."` or `"\\server\share"`, single
  backslashes — is read literally, where R treats `\U`, `\n` as escapes.
  A *relative* path with single backslashes (`"data\new.csv"`) is still
  read the R way (`\n` = newline): write `"data/new.csv"` or
  `"data\\new.csv"`. R2 also keeps unknown escapes such as `"\d"` as
  written where R reports an error. A network path is recognised only when R would
  reject the string: write `"\\\\nas\\backup"`, as in R.

- **A hypothesis test's report is laid out differently from R's
  `print.htest`**: R2 prints the method, then the statistic line; R adds
  the `data:` line, tab-indents the title, and prints the alternative,
  interval and estimates in a fixed order. The values are the same.
  (When the report appears is now R's: on printing the result, never while
  the test runs.)
- **The printed layout of `summary(fit)` and ANOVA tables differs from
  R's** (column widths, digits, the Residuals block); their values and
  the `coefficients` matrix match. `class()` gives one class where R
  gives two (`summaryDefault` without `table`, `anova` without
  `data.frame`); `inherits()` works.
- **A data frame or matrix prints at most 20 rows** (then `... (n more
  rows)`); R prints them all (up to `max.print`). Values and layout of
  the printed rows match R.
- **Where R2's distributions differ from R, on purpose.** In extreme cases R is
  wrong and R2 is not, checked against a 340-digit reference or exact fractions:
  `pbeta(0.75, 1e4, 25, log.p = TRUE)` is -Inf in R and -2743.79 here;
  `qbeta(1e-300, 10, 1e5, lower.tail = FALSE)` is 1 in R and 0.00735 here;
  `qbeta(1e-300, 1e4, 25)` is 1.1e-308 in R and 0.92354 here;
  `qf(1e-20, 3, 12)` is 1.9% off in R, and `qf(1e-20, 1, 1)` is 0 in R and
  2.47e-40 here; `qhyper(1e-20, 100, 900, 50, lower.tail = FALSE)` is 24 in R and
  30 here. A quantile below the smallest double is 0 here, where R can return a
  nonzero value that misses its target (`qbeta(0.01, 0.001, 0.01)`, truly about
  e^-4500). In the other direction, `qt` at very large `df` is good to about 1e-12
  here, where R reaches 1e-16.
- **Missing distributions**: the non-central densities, quantiles and generators
  (`ncp != 0` stops with an error; `pt`, `pf`, `pchisq` and `pbeta` have it), the Wilcoxon and signed-rank families, and `rmultinom`.
  R's generators draw different streams from R2's by design, so a seeded script
  gets the right distribution but not R's numbers.
- **`rf` is two functions.** `rf(n, df1, df2)` with single numbers is R's F
  generator; with a formula or vectors it is `randomForest` by its older name. A forest needs
  more than one row, so the two never collide.
- **`qr()` differs from R in three places.** R2 chooses its own routine, so
  `LAPACK = TRUE` is accepted and changes nothing; R's LAPACK object (full column
  pivoting, `$rank` always `min(dim)`) is never returned. `qr()` of a model fit stops
  with an error, where R returns the fit's `$qr`. At rank 0,
  `qr.fitted` returns 0, where R returns `y` as the fitted values and also as the
  residuals. On an ill-conditioned matrix the last `qraux` is a repeatedly downdated
  norm and differs from R's: for the Hilbert matrix of order 6 the truth is
  3.98624e-07, R has 3.98600e-07 and this has 3.98607e-07. Below the rank, the
  columns moved aside hold rounding noise, in R as here, and the two differ there.
- **S3 dispatch covers the common forms.** `UseMethod`, `NextMethod`, `g.default`,
  methods for builtins (`print.foo`, `format.foo`, `summary.foo`, `length.foo`) and
  for operators (`+.foo`, `Ops.foo` with `.Generic`) work, and auto-print uses
  `print.foo`. Not covered: methods for `[`, `[[` and `$`, the `Math` and `Summary`
  groups, `.Class`, and S4. `NextMethod()` passes the arguments the method was called
  with, not values the method changed. A builtin dispatches only on a class the
  object was given, not on an implicit one (`print.numeric` is not called by
  `print(1)`; `UseMethod` does use implicit classes).
- **Classed results are lists with differences.** `names(fit)` is sorted and lists the
  fields R2 keeps, which are not R's for `lm` or `htest`; `length` counts the same
  fields. `qr` is the exception and has R's four fields in R's order. `class(x) <-`
  stops with an error for a matrix, a data frame or a factor, and for the values
  "matrix", "array", "function", "data.frame" and "factor".
- **Several attributes print sorted by name**, where R prints them in the order they
  were set.
- **A missing name is the text `<NA>`.** `x[5]` and `x["z"]` print as in R, but
  `names(x["z"])` is the string "<NA>" where R has `NA`.
- **A matrix holds doubles.** `is.integer(matrix(1:4, 2))` is FALSE and `m[0]` is
  `numeric(0)`, where R says TRUE and `integer(0)`. Logical and text matrices keep
  their type. A matrix of list elements is not supported, and `unique(m)` works on
  the cells where R works on the rows.
- **`cbind(...)` inside a function** names a column only from an explicit name
  (`f(k = x)`); R also takes the variable's name through the dots.
- **Dates print with R's layout but not its locale.** Date-times are UTC unless `tz`
  says otherwise, and `weekdays`/`months` are in English.
- **`density()`'s `y` is the exact kernel sum**, where R bins the data and uses the
  FFT; the two differ in the third or fourth digit. `bw`, `n` and the grid `x` are R's.
  `d$call` is text, where R keeps a language object; it prints the same inside quotes.
- **`anova()` prints in R2's own layout**; its values are R's.
- **A formula does not remember where it was made.** `lm(f(), data = d)`, where `f`
  returns a formula, reads columns of `d` only; any other name is an error.
  `update` and `terms` are not there yet.
- **Points outside `xlim`/`ylim` are drawn outside the frame**, where R clips them.
- `sprintf`: no `*` widths, `%o`, or `%5$s` argument positions.
- **String collation follows R on Windows / English locales** (letters
  case- and accent-blind first, then accents, then lowercase first;
  punctuation before digits before letters), for Latin letters. Scripts
  outside Latin-1 sort by code point. R2 gives this order on every system;
  R on Linux orders punctuation differently, and R in the C locale (byte order)
  will differ.
- **Arguments are evaluated lazily only where it changes the result.**
  As in R: a default is evaluated when the function first uses it, in the
  function's own environment (`function(x, n = length(y)) { y <- x*2; n }`);
  an argument the function hands, by name, to `system.time`, `tryCatch`,
  `try`, `suppressWarnings`, `suppressMessages`, `capture.output`, `with`,
  `invisible` or `local` (directly, or through another user function
  that does) runs inside that call, in the caller's
  environment; and an argument whose evaluation fails raises its error
  where the function first uses it. Every other argument is evaluated at
  the call (faster calls, and the JIT): its side effects (`cat()`,
  assignments) happen even when the function never uses it, and in the
  order of the arguments, not of their use.
- **Warnings as conditions.** `tryCatch(expr, warning = function(w) ...)`
  stops `expr` at the first warning a function raises (`warning()`,
  `log(-1)`, `as.numeric("x")`, ...) and calls the handler, as R does.
  Not yet: `withCallingHandlers` (not available at all), and R's top-level
  layout (`Warning message:` /
  `In log(-1) :`); R2 prints one line, `Warning: In log() : ...`.

## Statistics

- **The models leave out rows with a missing value**, where R's `rpart`
  keeps them through surrogate splits and `randomForest` stops with an error.
- **Contrasts**: `options()` knows only `contrasts`; `summary(aov, split = )` is not
  there for a fit with an `Error()` term, and `contrast()` not for `glm` and `lmer`.
  `model.matrix()` has no `assign` attribute. In `contrast()` a covariate written as an
  expression, such as `log(x)`, is held at the mean of the expression.
- **Not in the tree models yet**: surrogate splits, `$variable.importance` and the
  cross-validated columns of `rpart`'s `$cptable`, `prune`; proximity and forests without a
  response in `randomForest`.
- **Not in `svm` yet**: `probability = TRUE`, the `nu` types and one-class machines.
  `nnet` does not print its progress.
- **`apriori` returns a data frame**, not arules' own object: use `sort(r, by = "lift")`,
  `head`, `subset` and `order` on it.
- **`qtukey` is exact to about 12 digits**, where R gives 4 or 5, so the last digit
  printed by `TukeyHSD` can differ.
- **Options the tests refuse**, with an error: `simulate.p.value` (`fisher.test`,
  `chisq.test`, `ks.test`), `hybrid`, the Edgeworth corrections of `wilcox.test`,
  and `ansari.test(conf.int = TRUE)`.
- **Tests that differ from R on purpose.** The odds ratio and its interval in
  `fisher.test` and `mantelhaen.test(exact = TRUE)` are solved to full precision;
  R stops after four or five digits (an upper limit of 621.9 in R is 626.2 here).
  `quade.test` leaves blocks with a missing value out of the count as well.
  `pt`, `pf` and `pchisq` with `ncp` keep 12 digits where R keeps about 9.
- **`rbinom` at very large sizes differs from R on purpose.** When a value lies
  more than 46,340 from the mode, R 4.6.2 squares that distance in a 32-bit
  integer; it overflows and R accepts every candidate. With `size = 1e9`,
  `prob = 0.4`, R puts 0.0084 of its values out there; the exact share
  (`pbinom`) is 0.0028 and R2 gives 0.0028. The numbers match R's while
  `size * prob * (1 - prob)` is below about 3e7.

- **`lmer` fits one random intercept only.** `lmer(y ~ x + (1|g))` gives the
  REML fit of R's `nlme::lme` to every digit printed. Random slopes
  `(x|g)` and several random terms are not supported. v0.5.0.
- **Paired Hotelling T².** R's `Hotelling` package and standard textbooks
  disagree on the paired convention; R2 follows the textbook definition.
  Documented difference, not a bug.

## Linear algebra


## Graphics

Shipped: `plot`/`hist`/`boxplot`/`barplot`/`pairs`/`pie`/`matplot`,
`lines`/`points`/`abline`/`rect`/`text`/`legend`/`title`/`axis`,
`xlim`/`ylim`, the `cex.*`/`font.*`/`col.*`/`las`/`sub` chrome on every
plot type, `rgb`/`hsv`/`adjustcolor`, SVG/PDF devices, the CLI browser
viewer and the GUI window. Not yet:

- `mtext()`; `image()`, `contour()`, `persp()`; `col2rgb()`.
- Log-scale axes (`log = "x"/"y"/"xy"`), `xaxt`/`yaxt = "n"`, `tck`/`tcl`,
  `mgp`.
- R's default axis labels come from `deparse(substitute(x))`; R2's
  builtins do not receive the unevaluated argument, so `plot(x, y)` labels
  the axes `"x"`/`"y"` by convention rather than by deparsing the
  expression passed.
- Per-bar `col=` vectors on `boxplot`/`barplot` fill uniformly.

## Packages / extensibility

- **Addon packages — script packages work (functions, types & methods);
  online registry pending.** `install.packages(name, path=…)` installs
  pure-R2-script packages from a local dir, a `.zip`, or a GitHub
  `user/repo`; `library()`/`require()`/`detach()`/`uninstall()` work; and a
  package may export **functions, constants, types, and methods**. Each package
  runs in its own namespace; `pkg::name` and `pkg:::name` work. A type's name is
  shared by the whole session, so two packages should not define the same one.
  **Open:** (1) `install.packages(name)` with no `path` — the online package
  registry isn't live; (2) optional-domain Cargo feature flags for a smaller
  minimal build. v0.5.0. Packages are R2 script, JIT-compiled at load; there
  is no compiled-binary package form and none is planned.

## Platform

- **ARM speed.** The JIT covers Apple Silicon and ARM Linux. The hand-written
  vector and matrix kernels are for x86-64; ARM runs the plain Rust form of
  each. Results are the same.

## Performance tuning

- **Oracle thresholds are fixed, not auto-calibrated.** The serial-vs-
  parallel cut-overs in `r2_oracle` are hand-tuned constants rather than
  measured per-machine. A calibration pass (with CPU-feature/cache
  detection) is bundled with the broader hardware-awareness work. v1.0+.
