# glm against R at 1e-9: ordinary, near-separated and completely separated
# logistic fits (where |eta| passes 30 and R's link clamps take over),
# Poisson, and the likelihood accessors logLik / AIC / BIC / nobs.
show <- function(key, g) {
  co <- coef(g)
  for (j in seq_along(co)) cat(key, ".b", j, "=", co[[j]], "\n", sep = "")
  cat(key, ".dev=", deviance(g), "\n", sep = "")
  cat(key, ".aic=", AIC(g), "\n", sep = "")
  cat(key, ".bic=", BIC(g), "\n", sep = "")
  cat(key, ".ll=", c(logLik(g)), "\n", sep = "")
  cat(key, ".nobs=", nobs(g), "\n", sep = "")
}
x <- c(1.2, 2.3, 3.1, 4.8, 5.0, 6.7, 7.1, 8.9, 9.4, 10.2, 11.8, 12.5, 13.1, 14.6)
u <- c(0.3, -1.1, 0.7, 2.2, -0.4, 1.9, -2.0, 0.5, 1.4, -0.9, 0.2, 1.1, -1.6, 0.8)
yb <- c(0, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 1, 1, 1)
show("logit", glm(yb ~ x + u, family = binomial))
# near separation: one overlap only
yn <- c(0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1)
show("near", suppressWarnings(glm(yn ~ x, family = binomial)))
# complete separation: R warns, stops at its own iteration
ys <- c(0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1)
show("sep", suppressWarnings(glm(ys ~ x, family = binomial)))
yc <- c(2, 0, 3, 1, 4, 5, 2, 7, 6, 9, 8, 12, 10, 15)
show("pois", glm(yc ~ x + u, family = poisson))
show("gauss", glm(yc ~ x + u, family = gaussian))
show("lm", lm(yc ~ x + u))
