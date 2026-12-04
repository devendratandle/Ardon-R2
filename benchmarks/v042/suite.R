# v0.4.2 benchmark suite: the same script runs in R and in R2.
#   Rscript benchmarks/v042/suite.R      r2 benchmarks/v042/suite.R
# (benchmarks/v042/run.sh runs both, interleaved, and writes the table.)
#
# Inputs are deterministic (no RNG), so both engines compute on identical
# data. Every row prints
#   <row>.ms=<median of 5 warm runs, milliseconds per call>
#   <row>.chk=<digest of the result, 17 digits>
# R's clock on Windows ticks in 10 ms steps, so each row first finds how many
# calls make one timed block last at least 250 ms, then times 5 such blocks
# (the same rule in both engines).
# The digest is the sum of the absolute values of the result's numbers
# (coefficients for a model), so the runner can say whether the two engines
# agree, and by how much.
# A call an engine lacks prints NA instead of stopping the run.

row <- function(name, f, reps = 1) {
  r <- tryCatch(f(), error = function(e) NULL)            # warm-up, and the result
  if (is.null(r)) { cat(name, ".ms=NA\n", sep = ""); return(invisible()) }
  repeat {
    el <- system.time(for (k in 1:reps) f())[["elapsed"]]
    if (el >= 0.25 || reps >= 1e5) break
    reps <- reps * (if (el < 0.025) 10 else 2)
  }
  t <- numeric(5)
  for (i in 1:5) t[i] <- system.time(for (k in 1:reps) f())[["elapsed"]] * 1000 / reps
  if (is.list(r)) r <- unlist(r, use.names = FALSE)
  if (is.factor(r)) r <- as.integer(r)
  d <- tryCatch(if (is.character(r)) length(r) else sum(abs(as.numeric(r)), na.rm = TRUE), error = function(e) NA)
  cat(name, ".ms=", sprintf("%.4g", median(t)), "\n", sep = "")
  cat(name, ".chk=", sprintf("%.17g", d), "\n", sep = "")
}

n <- 1e6
i <- 1:n
x <- (sqrt(i) * 1000) %% 1                    # in [0, 1), full of digits
y <- (sqrt(i + 0.5) * 777) %% 1
z <- x * 8 - 4                                 # in [-4, 4)
p <- x * 0.998 + 0.001                         # probabilities
pos <- x * 20 + 0.01                           # positive
k <- as.integer((i * 7919) %% 1000)            # 1000 groups
g <- factor(k)
xna <- x; xna[seq(1, n, 100)] <- NA
xm <- rep(x, 10); ym <- rep(y, 10)             # 1e7
M <- matrix(x, 1000, 1000)
A <- matrix(x[1:250000], 500, 500); B <- matrix(y[1:250000], 500, 500)

# ── 1. Built-in operations ───────────────────────────────────────────
row("vec_add_1e7",   function() xm + ym)
row("sum_1e7",       function() sum(xm))
row("mean_1e7",      function() mean(xm))
row("cumsum_1e6",    function() cumsum(x))
row("var_1e6",       function() var(x))
row("sd_1e6",        function() sd(x))
row("cor_1e6",       function() cor(x, y))
row("sort_1e6",      function() sort(x))
row("order_1e6",     function() order(x))
row("colSums_1e3",   function() colSums(M))
row("rowSums_1e3",   function() rowSums(M))
row("mean_narm_1e6", function() mean(xna, na.rm = TRUE))
row("sum_narm_1e6",  function() sum(xna, na.rm = TRUE))
row("matmul_500",    function() A %*% B)

# ── 2. Element-wise maths and distributions (1e6) ────────────────────
row("exp_1e6",       function() exp(z))
row("log_1e6",       function() log(pos))
row("sqrt_1e6",      function() sqrt(pos))
row("sin_1e6",       function() sin(z))
row("pow_1e6",       function() pos^2.5)
row("dnorm_1e6",     function() dnorm(z))
row("pnorm_1e6",     function() pnorm(z))
row("qnorm_1e6",     function() qnorm(p))
row("dgamma_1e6",    function() dgamma(pos, 2, 1))
row("pgamma_1e6",    function() pgamma(pos, 2, 1))
row("qgamma_1e5",    function() qgamma(p[1:1e5], 2, 1))
row("pbeta_1e6",     function() pbeta(p, 2, 3))
row("pt_1e6",        function() pt(z, 5))
row("qt_1e5",        function() qt(p[1:1e5], 5))
row("pchisq_1e6",    function() pchisq(pos, 4))
row("dbinom_1e6",    function() dbinom(k %% 30, 30, 0.4))

# ── 3. Data handling ─────────────────────────────────────────────────
df <- data.frame(g = g, k = k, x = x, y = y)
m1 <- 1e5
dsmall <- data.frame(g = factor(k[1:m1] %% 100), x = x[1:m1], y = y[1:m1])
keys <- data.frame(k = 0:999, w = sqrt(0:999))
row("tapply_1e6",    function() tapply(x, g, mean))
row("aggregate_1e6", function() aggregate(x ~ g, data = df, FUN = mean))
row("by_1e5",        function() { r <- by(dsmall, dsmall$g, function(d) mean(d$x)); sapply(seq_along(r), function(j) r[[j]]) })
row("table_1e6",     function() table(k))
row("factor_1e6",    function() factor(k))
row("unique_1e6",    function() unique(k))
row("match_1e6",     function() match(k, 999:0))
row("in_1e6",        function() k %in% seq(0, 999, 3))
row("merge_1e5",     function() merge(df[1:m1, c("k", "x")], keys, by = "k")$w)
row("split_1e6",     function() lengths(split(x, g)))

# ── 4. Models and optimisers ─────────────────────────────────────────
dm <- data.frame(y = x[1:m1] + 2 * y[1:m1] + z[1:m1] / 10, a = x[1:m1], b = y[1:m1],
                 c = z[1:m1], f = factor(k[1:m1] %% 10))
w <- (sqrt(i[1:m1] + 0.25) * 313) %% 1          # a second, independent stream
dm$hit <- as.numeric(w < 1 / (1 + exp(-(2 * dm$a - dm$b))))
rosen <- function(v) 100 * (v[2] - v[1]^2)^2 + (1 - v[1])^2
rosg <- function(v) c(-400 * v[1] * (v[2] - v[1]^2) - 2 * (1 - v[1]), 200 * (v[2] - v[1]^2))
row("lm_1e5",        function() coef(lm(y ~ a + b + c, data = dm)))
row("glm_logit_1e5", function() coef(glm(hit ~ a + b, family = binomial, data = dm)))
# R2's summary(aov) is a record (f.statistic); R's a list of ANOVA tables
fstat <- function(s) if (is.null(s$f.statistic)) s[[1]][["F value"]][1] else s$f.statistic
row("aov_1e5",       function() fstat(summary(aov(y ~ f, data = dm))))
row("optim_nm",      function() optim(c(-1.2, 1), rosen)$par)
row("optim_bfgs",    function() optim(c(-1.2, 1), rosen, rosg, method = "BFGS")$par)
row("nlm",           function() nlm(rosen, c(-1.2, 1))$estimate)
row("nlminb",        function() nlminb(c(-1.2, 1), rosen, rosg)$par)
row("integrate",     function() integrate(dnorm, -Inf, Inf)$value)
row("uniroot",       function() uniroot(function(t) t^3 - 2 * t - 5, c(2, 3), tol = 1e-12)$root)

# ── 5. User code: formulas, loops, composed helpers ──────────────────
va <- function(v) sum((v - mean(v))^2) / (length(v) - 1)
cr <- function(a, b) sum((a - mean(a)) * (b - mean(b))) /
  sqrt(sum((a - mean(a))^2) * sum((b - mean(b))^2))
valoop <- function(v) { s <- 0; for (j in 1:length(v)) s <- s + (v[j] - mean(v))^2; s / (length(v) - 1) }
dotloop <- function(a, b) { s <- 0; for (j in 1:length(a)) s <- s + a[j] * b[j]; s }
gd <- function(v) { b <- 0; for (it in 1:500) b <- b + 0.5 * mean(v - b); b }
fill <- function(m) { out <- numeric(m); for (j in 1:m) out[j] <- j^2; out }
vmean <- function(v) sum(v) / length(v)
vsd <- function(v) { m <- vmean(v); s <- sqrt(sum((v - m)^2) / length(v)); if (s < 1e-12) 1 else s }
std <- function(v) { m <- vmean(v); (v - m) / vsd(v) }
xs <- x[1:1e4]
row("formula_var_1e6", function() va(x))
row("formula_cor_1e6", function() cr(x, y))
row("loop_var_1e4",    function() valoop(xs))
row("loop_dot_1e6",    function() dotloop(x, y))
row("loop_gd_1e6",     function() gd(x))
row("loop_fill_1e6",   function() fill(1e6))
row("standardize_1e6", function() std(x))
