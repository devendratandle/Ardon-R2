# Math functions added 2026-11-28 and the gaps found with them: inverse
# hyperbolics, cospi/sinpi/tanpi, digamma/trigamma, lbeta/lchoose/
# lfactorial, lgamma of negative arguments, suppressWarnings, and
# scientific output with mixed 2- and 3-digit exponents.
kv <- function(k, v) for (i in seq_along(v)) cat(k, ".", i, "=", format(v[i], digits = 15), "\n", sep = "")
x <- c(-3.7, -0.4, 0, 1e-9, 0.3, 0.99, 1, 2.5, 40, 1e10)
kv("asinh", asinh(x))
kv("acosh", acosh(c(1, 1.0000001, 1.5, 2, 3, 1e6, 1e10)))
kv("atanh", atanh(c(-0.999, -0.5, -1e-9, 0, 0.25, 0.7, 0.9999)))
kv("cospi", cospi(c(-2, -1.5, -0.25, 0, 0.5, 1, 1.25, 3.5, 7.1)))
kv("sinpi", sinpi(c(-2.5, -1, -0.5, 0, 0.25, 1, 1.5, 2.5, 7.1)))
kv("tanpi", tanpi(c(-0.25, 0, 0.1, 0.25, 0.4, 1, 1.25, -2.75)))
kv("digamma", digamma(c(-2.5, -0.3, 1e-3, 0.5, 1, 1.4616321449683623, 2, 7.5, 100, 1e6)))
kv("trigamma", trigamma(c(-2.5, -0.3, 1e-3, 0.5, 1, 2, 7.5, 100, 1e6)))
kv("lbeta", lbeta(c(0.5, 1, 2, 10, 300, 1e5), c(0.5, 3, 2, 20, 0.7, 1e5)))
kv("lchoose", lchoose(c(5, 10, 50, 1000, 2.5, -3, 7), c(2, 3, 25, 400, 4, 2, 0)))
kv("lfactorial", lfactorial(c(0, 1, 5, 20, 170, 1000, 0.5)))
kv("lgamma.neg", lgamma(c(-0.5, -1.5, -2.25, -10.1, 0.5, 3)))
kv("is.nan.digamma0", is.nan(suppressWarnings(digamma(0))))
kv("trigamma0", trigamma(0))
kv("sqrt.neg", is.nan(suppressWarnings(sqrt(-1))))
kv("suppress.value", suppressWarnings(log(-1) + 1))
print(c(0, 1e-300, 2.5e5))
print(c(1e100, -3))
