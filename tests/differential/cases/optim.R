# optim() on the r2-numerics block: R's own ?optim Rosenbrock examples and
# the controls. Iterates follow R's C, so par, value AND counts must match.
fr <- function(x) 100 * (x[2] - x[1] * x[1])^2 + (1 - x[1])^2
grr <- function(x) c(-400 * x[1] * (x[2] - x[1] * x[1]) - 2 * (1 - x[1]),
                     200 * (x[2] - x[1] * x[1]))
show <- function(key, r) {
  for (j in seq_along(r$par)) cat(key, ".par", j, "=", r$par[[j]], "\n", sep = "")
  cat(key, ".value=", r$value, "\n", sep = "")
  cat(key, ".fn=", r$counts[[1]], "\n", sep = "")
  cat(key, ".gr=", r$counts[[2]], "\n", sep = "")
  cat(key, ".conv=", r$convergence, "\n", sep = "")
}
show("nm", optim(c(-1.2, 1), fr))
show("bfgs_gr", optim(c(-1.2, 1), fr, grr, method = "BFGS"))
show("bfgs_fd", optim(c(-1.2, 1), fr, NULL, method = "BFGS"))
r <- optim(c(-1.2, 1), fr, grr, method = "BFGS", hessian = TRUE)
h <- r$hessian
cat("hess.11=", h[1, 1], "\n", sep = "")
cat("hess.12=", h[1, 2], "\n", sep = "")
cat("hess.22=", h[2, 2], "\n", sep = "")
oh <- optimHess(r$par, fr, grr)
cat("ohess.11=", oh[1, 1], "\n", sep = "")
cat("ohess.21=", oh[2, 1], "\n", sep = "")
ohf <- optimHess(c(1.1, 0.9), fr)
cat("ohess_fd.11=", ohf[1, 1], "\n", sep = "")
cat("ohess_fd.12=", ohf[1, 2], "\n", sep = "")
# extra arguments through ..., named parameters
fq <- function(p, a, b) (p[["m"]] - a)^2 + 3 * (p[["s"]] - b)^2 + p[["m"]] * p[["s"]] / 10
rq <- optim(c(m = 0, s = 0), fq, a = 2, b = -1)
show("dots", rq)
cat("dots.names=", paste(names(rq$par), collapse = "_"), "\n", sep = "")
# maximise with fnscale = -1, rescale with parscale
fm <- function(p) -(p[1] - 2)^2 - (p[2] - 500)^2 / 1e4
show("max", optim(c(0, 0), fm, method = "BFGS", control = list(fnscale = -1, parscale = c(1, 100))))
show("nm_ctl", optim(c(-1.2, 1), fr, control = list(maxit = 50, reltol = 1e-12)))
# a normal likelihood: the textbook use
set.seed(7)
z <- rnorm(40, mean = 3, sd = 2)
nll <- function(th) -sum(dnorm(z, th[1], exp(th[2]), log = TRUE))
# par and value match R; the count is not compared: R2 keeps its fast exp
# kernel (IEEE, <1 ulp, by decision) and exp(1.2293138705342277) is one
# ulp off R's libm, which moves one backtracking step (47 vs 46 evaluations).
r <- optim(c(0, 0), nll, method = "BFGS")
for (j in 1:2) cat("mle.par", j, "=", r$par[[j]], "\n", sep = "")
cat("mle.value=", r$value, "\n", sep = "")
# one parameter: Brent
show("brent", optim(1, function(x) (x - 0.7)^2 + sin(3 * x), method = "Brent", lower = -2, upper = 2))
# conjugate gradients: Fletcher-Reeves (default), Polak-Ribiere, Beale-Sorenson
show("cg_fr", optim(c(-1.2, 1), fr, grr, method = "CG"))
show("cg_pr", optim(c(-1.2, 1), fr, grr, method = "CG", control = list(type = 2)))
show("cg_bs", optim(c(-1.2, 1), fr, grr, method = "CG", control = list(type = 3, maxit = 500)))
show("cg_fd", optim(c(2, -1), function(p) sum((p - c(1, 3))^2) + p[1] * p[2] / 4, method = "CG"))
