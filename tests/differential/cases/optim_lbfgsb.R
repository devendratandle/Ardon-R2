# optim(method = "L-BFGS-B") on the r2-numerics block (R's lbfgsb.c):
# par, value, counts, convergence and message must be R's.
fr <- function(x) 100 * (x[2] - x[1] * x[1])^2 + (1 - x[1])^2
grr <- function(x) c(-400 * x[1] * (x[2] - x[1] * x[1]) - 2 * (1 - x[1]),
                     200 * (x[2] - x[1] * x[1]))
show <- function(key, r) {
  for (j in seq_along(r$par)) cat(key, ".par", j, "=", r$par[[j]], "\n", sep = "")
  cat(key, ".value=", r$value, "\n", sep = "")
  cat(key, ".fn=", r$counts[[1]], "\n", sep = "")
  cat(key, ".gr=", r$counts[[2]], "\n", sep = "")
  cat(key, ".conv=", r$convergence, "\n", sep = "")
  cat(key, ".msg=", gsub("[^A-Za-z0-9]", "_", r$message), "\n", sep = "")
}
show("rosen", optim(c(-1.2, 1), fr, grr, method = "L-BFGS-B"))
show("rosen_fd", optim(c(-1.2, 1), fr, method = "L-BFGS-B"))
show("rosen_box", optim(c(-1.2, 1), fr, grr, method = "L-BFGS-B", lower = c(-2, -2), upper = c(0.5, 2)))
# R's ?optim example: 25-dimensional, box constrained, par[24] not at a bound
flb <- function(x) { p <- length(x); sum(c(1, rep(4, p - 1)) * (x - c(1, x[-p])^2)^2) }
show("flb", optim(rep(3, 25), flb, NULL, method = "L-BFGS-B", lower = rep(2, 25), upper = rep(4, 25)))
# bounds with BFGS: R warns and switches to L-BFGS-B
show("switch", suppressWarnings(optim(c(-1.2, 1), fr, grr, method = "BFGS", lower = -0.5)))
show("maxit", optim(c(-1.2, 1), fr, grr, method = "L-BFGS-B", control = list(maxit = 5)))
show("pscale", optim(c(0, 0), function(p) (p[1] - 2)^2 + (p[2] - 500)^2 / 1e4, method = "L-BFGS-B",
                     lower = c(-10, 0), upper = c(1.5, 1000), control = list(parscale = c(1, 100))))
show("lmm", optim(c(-1.2, 1), fr, grr, method = "L-BFGS-B", control = list(lmm = 2, factr = 1e3, pgtol = 1e-8)))
# a likelihood with sd bounded away from 0
set.seed(11)
y <- rnorm(30, 1.5, 0.7)
nll <- function(th) -sum(dnorm(y, th[1], th[2], log = TRUE))
show("mle", optim(c(0, 1), nll, method = "L-BFGS-B", lower = c(-Inf, 1e-3)))
# start outside the box is projected in
show("proj", optim(c(5, -5), function(p) sum((p - c(0.3, -0.2))^2), method = "L-BFGS-B", lower = -1, upper = 1))
