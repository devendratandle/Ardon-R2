# One model matrix for every model function: interactions, removal and
# the intercept switches, through lm and glm alike. R2 once fitted
# `y ~ wt + hp - 1` as one arithmetic column, rejected `0 + wt`, and glm
# failed on `a * b`.
kv <- function(k, v) for (i in seq_along(v)) cat(k, ".", i, "=", format(v[i], digits = 10), "\n", sep = "")
kv("lm.minus1", coef(lm(mpg ~ wt + hp - 1, data = mtcars)))
kv("lm.zero", coef(lm(mpg ~ 0 + wt, data = mtcars)))
kv("lm.negone", coef(lm(mpg ~ -1 + wt, data = mtcars)))
kv("lm.one", coef(lm(mpg ~ 1, data = mtcars)))
kv("lm.drop", coef(lm(mpg ~ wt * hp - hp, data = mtcars)))
kv("lm.r2.noint", c(summary(lm(mpg ~ 0 + wt + hp, data = mtcars))$r.squared,
                    summary(lm(mpg ~ 0 + wt + hp, data = mtcars))$adj.r.squared))
kv("lm.r2.one", summary(lm(mpg ~ 1, data = mtcars))$r.squared)
kv("glm.star", coef(glm(am ~ wt * hp, family = binomial, data = mtcars)))
kv("glm.minus1", coef(glm(am ~ wt + hp - 1, family = binomial, data = mtcars)))
kv("glm.pois", coef(glm(carb ~ factor(cyl) * wt, family = poisson, data = mtcars)))
kv("glm.pow", coef(glm(mpg ~ (wt + hp + qsec)^2, data = mtcars)))
