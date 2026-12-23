# Vectorised stats calls on 1M doubles, best of 3. Runs in R and in r2:
# `Rscript benchmarks/stats_bench.R` / `r2 benchmarks/stats_bench.R`.
# R runs these on one core. For a core-to-core comparison run r2 with the
# environment variable RAYON_NUM_THREADS=1, and quote both r2 figures.
set.seed(1)
n <- 1e6
x <- runif(n, -4, 4)
p <- runif(n, 0.001, 0.999)
z <- runif(n, 0.01, 20)
k <- floor(runif(n, 0, 30))
best <- function(f) { b <- Inf; for (r in 1:3) { e <- system.time(f())[["elapsed"]]; if (e < b) b <- e }; b }
tm <- function(name, f) if (exists(name)) cat(sprintf("%-10s %8.4f\n", name, best(f))) else cat(sprintf("%-10s  missing\n", name))
tm("dnorm",   function() dnorm(x))
tm("pnorm",   function() pnorm(x))
tm("qnorm",   function() qnorm(p))
tm("dexp",    function() dexp(z))
tm("pexp",    function() pexp(z))
tm("dpois",   function() dpois(k, 5))
tm("dbinom",  function() dbinom(k, 30, 0.4))
tm("dgamma",  function() dgamma(z, 2, 1))
tm("pgamma",  function() pgamma(z, 2, 1))
tm("dbeta",   function() dbeta(p, 2, 3))
tm("pbeta",   function() pbeta(p, 2, 3))
tm("pt",      function() pt(x, 5))
tm("pchisq",  function() pchisq(z, 4))
tm("plogis",  function() plogis(x))
tm("rnorm",   function() rnorm(n))
tm("rexp",    function() rexp(n))
tm("rpois",   function() rpois(n, 4))
