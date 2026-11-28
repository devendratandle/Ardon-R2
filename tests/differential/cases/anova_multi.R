# Interactions in formulas and the sequential (Type I) ANOVA. R2 once read
# `a * b` as the product column (R's a:b model) and gave anova(lm) one
# "Model" row; multi-factor aov stopped with an error.
kv <- function(k, v) for (i in seq_along(v)) cat(k, ".", i, "=", format(v[i], digits = 12), "\n", sep = "")
kv("coef.star", coef(lm(mpg ~ wt * hp, data = mtcars)))
kv("coef.colon", coef(lm(mpg ~ wt:hp, data = mtcars)))
kv("coef.fxn", coef(lm(mpg ~ factor(cyl) * wt, data = mtcars)))
kv("coef.pow", coef(lm(mpg ~ (wt + hp + qsec)^2, data = mtcars)))
a <- anova(lm(mpg ~ wt + hp, data = mtcars))
kv("a1.df", a$Df); kv("a1.ss", a$"Sum Sq"); kv("a1.f", a$"F value"[1:2]); kv("a1.p", a$"Pr(>F)"[1:2])
b <- anova(lm(mpg ~ factor(cyl) * factor(am), data = mtcars))
kv("a2.df", b$Df); kv("a2.ss", b$"Sum Sq"); kv("a2.f", b$"F value"[1:3]); kv("a2.p", b$"Pr(>F)"[1:3])
d <- anova(lm(mpg ~ factor(gear) + wt + factor(gear):wt, data = mtcars))
kv("a3.df", d$Df); kv("a3.ss", d$"Sum Sq")
