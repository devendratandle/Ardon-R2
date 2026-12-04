# Layer-4 blocks: Brent's zeroin (uniroot) and fmin (optimize), with R's
# argument matching. R2 once read uniroot's `interval` as its lower bound
# and searched [0, 1] (uniroot(x^3 - 2, c(0, 2)) returned 1).
kv <- function(k, v) for (i in seq_along(v)) cat(k, ".", i, "=", format(v[i], digits = 15), "\n", sep = "")
u <- function(k, r) kv(k, c(r$root, r$f.root, r$iter, r$estim.prec))
u("cube", uniroot(function(x) x^3 - 2, c(0, 2)))
u("cube.tol", uniroot(function(x) x^3 - 2, lower = 0, upper = 2, tol = 1e-12))
u("dots", uniroot(function(x, a) cos(x) - a, c(0, 3), a = 0.3))
u("exp", uniroot(function(x) exp(x) - 5, interval = c(-1, 4), maxiter = 50))
u("pnorm", uniroot(function(x) pnorm(x) - 0.975, c(0, 5), tol = 1e-10))
o <- function(k, r) kv(k, c(r[[1]], r[[2]]))
o("quad", optimize(function(x) (x - 1/3)^2, c(0, 1)))
o("sinmax", optimize(function(x) sin(x), c(0, 5), maximum = TRUE))
o("odots", optimize(function(x, k) ((x - k)^2)^2 + x, c(-3, 3), k = 1, tol = 1e-10))
o("odnorm", optimize(dnorm, c(-2, 3), maximum = TRUE))
msg <- tryCatch(uniroot(function(x) x^2 + 1, c(0, 1)), error = function(e) conditionMessage(e))
cat("nosign=", msg, "\n", sep = "")
r <- uniroot(function(x) x^3 - 2, c(0, 2))
kv("sel", unlist(r[c("root", "iter")]))
