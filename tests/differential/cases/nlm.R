# nlm() on the r2-numerics UNCMIN block: R's ?nlm examples and more.
# estimate, minimum, gradient, code and iterations must be R's.
show <- function(key, r) {
  cat(key, ".min=", r$minimum, "\n", sep = "")
  for (j in seq_along(r$estimate)) cat(key, ".est", j, "=", r$estimate[j], "\n", sep = "")
  for (j in seq_along(r$gradient)) cat(key, ".grad", j, "=", r$gradient[j], "\n", sep = "")
  cat(key, ".code=", r$code, "\n", sep = "")
  cat(key, ".iter=", r$iterations, "\n", sep = "")
}
f <- function(x) sum((x - 1:length(x))^2)
show("ex1", nlm(f, c(10, 10)))
h <- nlm(f, c(5), hessian = TRUE)
show("ex2", h)
cat("ex2.hess=", h$hessian[1, 1], "\n", sep = "")
fa <- function(x, a) sum((x - a)^2)
show("dots", nlm(fa, c(10, 10), a = c(3, 5)))
fg <- function(x, a) { res <- sum((x - a)^2); attr(res, "gradient") <- 2 * (x - a); res }
show("grad", nlm(fg, c(10, 10), a = c(3, 5)))
fr <- function(x) 100 * (x[2] - x[1] * x[1])^2 + (1 - x[1])^2
show("rosen", nlm(fr, c(-1.2, 1)))
frg <- function(x) {
  v <- fr(x)
  attr(v, "gradient") <- c(-400 * x[1] * (x[2] - x[1] * x[1]) - 2 * (1 - x[1]), 200 * (x[2] - x[1] * x[1]))
  v
}
show("rosen_g", nlm(frg, c(-1.2, 1)))
show("iterlim", nlm(fr, c(-1.2, 1), iterlim = 5))
show("scaled", nlm(function(p) (p[1] - 2)^2 + (p[2] - 500)^2 / 1e4, c(0, 0), typsize = c(1, 100), fscale = 0.5))
r <- nlm(fr, c(-1.2, 1), hessian = TRUE)
cat("rosen.h11=", r$hessian[1, 1], "\n", sep = "")
cat("rosen.h12=", r$hessian[1, 2], "\n", sep = "")
set.seed(5)
z <- rnorm(50, 2, 1.5)
show("mle", nlm(function(th) -sum(dnorm(z, th[1], exp(th[2]), log = TRUE)), c(0, 0)))
show("na", suppressWarnings(nlm(function(x) if (x > 3) NA else (x - 1)^2, 0)))
