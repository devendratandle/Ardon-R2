# Numeric comparison is exact IEEE equality, as in R; NaN compares as NA.
# R2 once compared with |a - b| < 2.2e-16, which made Inf == Inf FALSE,
# 1e-20 == 2e-20 TRUE and 0.1 + 0.2 == 0.3 TRUE.
kv <- function(k, v) cat(k, "=", paste(v, collapse = ","), "\n", sep = "")
kv("inf", c(Inf == Inf, -Inf == -Inf, Inf != Inf, Inf > 1e308, -Inf < -1e308))
kv("tiny", c(1e-20 == 2e-20, 1e-300 < 2e-300, 5e-324 == 0, -0 == 0))
kv("rounding", c(0.1 + 0.2 == 0.3, 0.1 + 0.2 != 0.3, isTRUE(all.equal(0.1 + 0.2, 0.3))))
kv("nan", c(NaN == NaN, NaN < 1, NaN != 1, NaN >= NaN))
kv("na", c(NA == 1, NA_real_ < 2))
kv("vec", c(1, Inf, NaN, -Inf) == c(1, Inf, 3, -Inf))
kv("qnorm.inf", c(qnorm(1) == Inf, qnorm(0) == -Inf))
