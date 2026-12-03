# integrate() on QUADPACK: dqags (finite), dqagi (infinite), with the
# epsilon extrapolation on singular integrands. Value, error estimate and
# subdivisions must be R's.
show <- function(key, r) {
  cat(key, ".value=", r$value, "\n", sep = "")
  cat(key, ".err=", r$abs.error, "\n", sep = "")
  cat(key, ".sub=", r$subdivisions, "\n", sep = "")
}
show("sq", integrate(function(x) x^2, 0, 1))
show("sin", integrate(sin, 0, pi))
show("rev", integrate(exp, 1, 0))
show("rsqrt", integrate(function(x) 1/sqrt(x), 0, 1))
show("log", integrate(log, 0, 1))
show("pow", integrate(function(x) x^-0.9, 0, 1, rel.tol = 1e-10))
show("dnorm", integrate(dnorm, -Inf, Inf))
show("exp_up", integrate(function(x) exp(-x), 0, Inf))
show("exp_lo", integrate(exp, -Inf, 0))
show("cauchy", integrate(function(x) 1/(1 + x^2), -Inf, Inf, rel.tol = 1e-12))
show("dots", integrate(dnorm, -1.96, 1.96, mean = 0, sd = 1))
show("gamma", integrate(function(x, a) x^(a - 1) * exp(-x), 0, Inf, a = 3.5))
show("osc", integrate(function(x) sin(50 * x)^2, 0, 2))
show("revinf", integrate(dnorm, Inf, 0))
r <- integrate(function(x) 1/x, 0, 1, stop.on.error = FALSE)
cat("div.msg=", gsub(" ", "_", r$message), "\n", sep = "")
e <- tryCatch(integrate(function(x) 1/x, 0, 1), error = function(e) conditionMessage(e))
cat("div.err=", gsub(" ", "_", e), "\n", sep = "")
e2 <- tryCatch(integrate(function(x) 1, 0, 1), error = function(e) conditionMessage(e))
cat("len.err=", gsub(" ", "_", e2), "\n", sep = "")
