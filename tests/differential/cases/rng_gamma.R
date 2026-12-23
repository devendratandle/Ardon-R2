# rgamma, rbeta, rhyper and the generators built on them give R's numbers
# after set.seed: every branch of each algorithm, the edge parameters, and the
# stream position left behind (the runif after each draw).
kv <- function(k, v) for (i in seq_along(v)) cat(gsub("[+-]", "_", k), ".", i, "=", sprintf("%.15g", as.numeric(v[i])), "\n", sep = "")
draws <- function(k, f) {
  set.seed(42); kv(k, f(6))
  v <- as.numeric(f(5000)); kv(paste0(k, ".sum"), c(sum(v), sum(v * seq_along(v)), runif(1)))
}
for (a in c(1e-3, 0.1, 0.9, 1, 1.5, 3.686, 5, 13, 14, 200, 1e6)) draws(paste0("rgamma.", a), function(n) rgamma(n, a, 2))
shapes <- list(c(.3, .3), c(.5, 3), c(3, .5), c(1, 1), c(1, 4), c(2, 3), c(3, 2), c(30, 4), c(1e-3, 1e-3), c(500, 700))
for (s in shapes) draws(paste0("rbeta.", s[1], ".", s[2]), function(n) rbeta(n, s[1], s[2]))
for (df in c(.5, 1, 4, 60)) { draws(paste0("rchisq.", df), function(n) rchisq(n, df)); draws(paste0("rt.", df), function(n) rt(n, df)) }
draws("rt.Inf", function(n) rt(n, Inf))
draws("rf", function(n) rf(n, 5, 12)); draws("rf.small", function(n) rf(n, 1, 2))
draws("rf.Inf", function(n) rf(n, 3, Inf)); draws("rf.Inf1", function(n) rf(n, Inf, 3))
for (p in c(1e-12, .01, .3, .9, 1)) draws(paste0("rgeom.", p), function(n) rgeom(n, p))
draws("rnbinom", function(n) rnbinom(n, 3, .4)); draws("rnbinom.small", function(n) rnbinom(n, .2, .01))
draws("rnbinom.mu", function(n) rnbinom(n, 2.5, mu = 40)); draws("rnbinom.mu.Inf", function(n) rnbinom(n, Inf, mu = 3))
# inversion, H2PE with explicit products, H2PE with the squeeze, each colour the rarer one, more and less than half drawn
urns <- list(c(10, 7, 8), c(7, 10, 8), c(7, 10, 12), c(10, 7, 12), c(60, 80, 50), c(80, 60, 100), c(500, 700, 300),
             c(700, 500, 900), c(5000, 9000, 4000), c(9000, 5000, 11000), c(1e6, 2e6, 1e5), c(3, 1e9, 1e6), c(1e9, 1e9, 1e6), c(5, 5, 0), c(0, 5, 3))
for (u in urns) draws(paste0("rhyper.", u[1], ".", u[2], ".", u[3]), function(n) rhyper(n, u[1], u[2], u[3]))
draws1 <- function(k, f) { set.seed(1); kv(k, c(f(4), runif(1))) }
draws1("rhyper.big", function(n) rhyper(n, 3e9, 3e9, 100)); draws1("rhyper.big.one", function(n) rhyper(n, 3e9, 3e9, 1))
draws1("rhyper.frac", function(n) rhyper(n, 5.4, 5, 3)); draws1("rhyper.bad", function(n) rhyper(n, c(5, -1), 5, c(11, 1)))
draws1("rgamma.recycled", function(n) rgamma(n, c(.5, 0, 5, -1), c(1, 2)))
draws1("rgamma.edge", function(n) c(rgamma(2, Inf), rgamma(2, 2, scale = 0), rgamma(1, 2, scale = Inf), rgamma(1, 2, 0)))
draws1("rbeta.edge", function(n) rbeta(7, c(0, 0, 1, Inf, Inf, 1, -1), c(0, 1, 0, Inf, 1, Inf, 1)))
draws1("rchisq.edge", function(n) rchisq(n, c(0, Inf, -1, 3))); draws1("rt.edge", function(n) rt(n, c(0, 3, NA, 2)))
draws1("rnbinom.edge", function(n) rnbinom(n, c(0, 3, 3, 3), c(.5, 1, 0, .5)))
draws1("rnbinom.mu.edge", function(n) rnbinom(n, c(0, 3, 3, 3), mu = c(3, 0, -1, 2)))
cat("types=", paste(typeof(rgeom(2, .5)), typeof(rnbinom(2, 3, .5)), typeof(rnbinom(2, 3, mu = 2)), typeof(rhyper(2, 5, 5, 3))), "\n", sep = "")
