# What a binomial glm takes as its outcome. A factor: the first level is 0,
# every other level 1. A number must lie in [0, 1]; a count must not be negative.
p <- function(k, v) cat(k, "=", sprintf("%.15g", v), "\n", sep = "")
d <- mtcars
d$t <- factor(ifelse(d$am == 1, "man", "auto"))
f <- glm(t ~ wt, data = d, family = binomial)
p("factor_b0", coef(f)[[1]])
p("factor_b1", coef(f)[[2]])
p("factor_deviance", deviance(f))
p("factor_aic", AIC(f))
# three levels: "3" against "4" and "5" together
g <- glm(factor(gear) ~ mpg, data = d, family = binomial)
p("levels3_b1", coef(g)[[2]])
p("levels3_null", g$null.deviance)
# a factor with a missing value: that row is left out
d$t[3] <- NA
h <- glm(t ~ wt, data = d, family = binomial)
p("factor_na_b1", coef(h)[[2]])
p("factor_na_df", h$df.residual)
# logical outcome
k <- glm(am == 1 ~ wt, data = mtcars, family = binomial)
p("logical_b1", coef(k)[[2]])
# out of range: an error, not a fit
e1 <- tryCatch({ glm(event ~ mag, data = attenu, family = binomial); "fit" }, error = function(e) "error")
cat("range_binomial=", e1, "\n", sep = "")
e2 <- tryCatch({ glm(c(-1, 2, 3, 4) ~ c(1, 2, 3, 4), family = poisson); "fit" }, error = function(e) "error")
cat("negative_poisson=", e2, "\n", sep = "")
