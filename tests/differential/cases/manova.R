# MANOVA's four statistics with their F approximations and p-values.
# Two bugs once moved them off R's: a wrong iris value (row 105) and Wilks'
# F with m = df.res - 1 - (p - q + 1)/2 instead of R's df.res - (p - q + 1)/2.
kv <- function(k, v) for (i in seq_along(v)) cat(k, ".", i, "=", format(v[i], digits = 12), "\n", sep = "")
fits <- list(
  m3 = manova(cbind(mpg, hp, wt) ~ factor(cyl), data = mtcars),
  iris = manova(cbind(Sepal.Length, Sepal.Width, Petal.Length, Petal.Width) ~ Species, data = iris),
  m2 = manova(cbind(mpg, qsec) ~ factor(gear), data = mtcars))
for (nm in names(fits)) {
  f <- fits[[nm]]
  s <- function(t) summary(f, test = t)$stats[1, c(2, 3, 6)]
  kv(paste0(nm, ".pillai"), s("Pillai"))
  kv(paste0(nm, ".wilks"), s("Wilks"))
  kv(paste0(nm, ".hl"), s("Hotelling-Lawley"))
  kv(paste0(nm, ".roy"), s("Roy"))
}
kv("iris.sw.sum", sum(iris$Sepal.Width))
kv("airquality.dim", dim(airquality))
kv("faithful.sum", colSums(faithful))
