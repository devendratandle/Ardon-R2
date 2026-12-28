# Contrasts: the coding matrices, the models that use them, planned comparisons.
show <- function(name, v) cat(name, "=", paste(format(v, digits = 10), collapse = ","), "\n", sep = "")
named <- function(name, v) cat(name, "=", paste(names(v), format(as.numeric(v), digits = 10), collapse = ","), "\n", sep = "")
r2 <- exists("apriori")
for (k in c(2, 3, 5)) {
  show(paste0("treatment", k), as.numeric(contr.treatment(k))); show(paste0("sum", k), as.numeric(contr.sum(k)))
  show(paste0("helmert", k), as.numeric(contr.helmert(k))); show(paste0("sas", k), as.numeric(contr.SAS(k))); show(paste0("poly", k), round(as.numeric(contr.poly(k)), 12))
}
show("poly12", round(as.numeric(contr.poly(12)[, c(1, 5, 11)]), 10))
show("scores", as.numeric(contr.poly(4, scores = c(1, 2, 4, 8)))); show("base", as.numeric(contr.treatment(c("a", "b", "c"), base = 2)))
show("full", as.numeric(contr.sum(3, contrasts = FALSE)))
cat(colnames(contr.poly(6)), colnames(contr.treatment(c("a", "b", "c"))), rownames(contr.sum(c("a", "b"))), "\n")

# a factor that carries its contrasts
w <- warpbreaks
f <- w$tension; contrasts(f) <- "contr.sum"; show("own", as.numeric(contrasts(f))); w$f <- f
named("lm.own", coef(lm(breaks ~ f, data = w)))
contrasts(f) <- c(2, -1, -1); show("completed", as.numeric(contrasts(f))); w$f <- f
named("lm.completed", coef(lm(breaks ~ f * wool, data = w)))
m <- cbind(low = c(-1, 0.5, 0.5), mh = c(0, -1, 1)); contrasts(f) <- m; w$f <- f
named("lm.matrix", coef(lm(breaks ~ wool + f, data = w)))
contrasts(f, 1) <- m; w$f <- f; named("lm.one", coef(lm(breaks ~ f, data = w)))
named("subset", coef(lm(breaks ~ f, data = w[1:40, ])))

# asked for in the call
named("lm.arg", coef(lm(breaks ~ tension * wool, data = w, contrasts = list(tension = "contr.sum", wool = contr.helmert))))
named("lm.fun", coef(lm(breaks ~ tension, data = w, contrasts = list(tension = m))))
named("C", coef(lm(breaks ~ C(tension, sum) + C(wool, helmert), data = w)))
named("C1", coef(lm(breaks ~ C(tension, poly, 1), data = w)))
named("C.base", coef(lm(breaks ~ C(tension, contr.treatment, base = 3), data = w)))
mine <- function(n, ...) { k <- length(n); x <- contr.sum(n); x[k, ] <- -2; x }
if (r2) mine <- function(n, ...) { m <- contr.sum(n); m[length(n), ] <- -2; m }
named("user", coef(lm(breaks ~ tension, data = w, contrasts = list(tension = "mine"))))
named("text", coef(lm(count ~ spray, data = data.frame(count = InsectSprays$count, spray = as.character(InsectSprays$spray)), contrasts = list(spray = "contr.sum"))))
named("glm", coef(glm(am ~ g, data = data.frame(am = mtcars$am, g = factor(mtcars$carb > 2)), family = binomial, contrasts = list(g = "contr.sum"))))

# ordered factors are polynomials
w$o <- factor(w$tension, ordered = TRUE)
fit <- lm(breaks ~ o, data = w); named("ordered", coef(fit))
named("ordered.x", coef(lm(breaks ~ o * wool, data = w)))
show("predict", as.numeric(predict(fit, data.frame(o = c("H", "L")))))
show("predict.sum", as.numeric(predict(lm(breaks ~ tension + wool, data = w, contrasts = list(tension = "contr.sum")), data.frame(tension = c("H", "L"), wool = "B"))))
old <- options(contrasts = c("contr.sum", "contr.helmert"))
named("option", coef(lm(breaks ~ tension + o:wool, data = w))); named("option.C", coef(lm(breaks ~ C(tension), data = w)))
options(old); named("option.back", coef(lm(breaks ~ tension, data = w)))

# levels
named("unused", coef(lm(Sepal.Length ~ Species, data = iris[iris$Species != "setosa", ])))
named("relevel", coef(lm(breaks ~ relevel(tension, ref = "M"), data = w))); cat(levels(relevel(w$tension, "H")), levels(relevel(w$tension, 2)), "\n")
x <- model.matrix(~ tension * wool, data = w); cat(dim(x), colnames(x), "\n"); show("mm", as.numeric(x[c(1, 30, 54), ]))
x <- model.matrix(~ tension - 1, data = w, contrasts.arg = list(tension = "contr.sum")); cat(colnames(x), rownames(x)[1:3], "\n")
x <- model.matrix(~ wool + tension, w, contrasts.arg = list(tension = "contr.sum")); cat(colnames(x), "\n"); show("mm.arg", as.numeric(x[54, ]))
x <- model.matrix(fit); cat(colnames(x), sum(x), "\n")

# the parts of an analysis of variance
part <- function(name, s) { t <- if (r2) s else s[[1]]; for (k in c("Df", "Sum Sq", "Pr(>F)")) show(paste0(name, k), as.numeric(t[[k]])) }
a <- aov(yield ~ block + N * P * K, npk); named("aov", coef(a))
b <- aov(breaks ~ wool * o, data = w)
part("split", summary(b, split = list(o = list(L = 1, Q = 2))))
part("noexpand", summary(b, split = list(o = list(L = 1, Q = 2)), expand.split = FALSE))
w$g <- factor(rep(1:3, 18)); contrasts(w$g) <- contr.helmert(3); w2 <- w[-c(2, 9, 33), ]
part("two", summary(aov(breaks ~ g * o, data = w2), split = list(o = list(L = 1, Q = 2), g = list(a = 1, b = 2))))
part("group", summary(aov(count ~ spray, data = InsectSprays), split = list(spray = list(first = 1:2, rest = 3:5))))
s <- summary.lm(aov(breaks ~ f, data = w)); show("summary.lm", as.numeric(s$coefficients))

# planned comparisons: l'b and its standard error from the fit
by_hand <- function(fit, L, k) {
  if (r2) return(NULL)
  b <- coef(fit); V <- vcov(fit); df <- df.residual(fit)
  e <- as.numeric(L %*% b); s <- sqrt(diag(L %*% V %*% t(L)))
  c(e, s, rep(df, length(e)), e - k(df) * s, e + k(df) * s, e / s, 2 * pt(-abs(e / s), df))
}
t95 <- function(df) qt(0.975, df)
co <- cbind(a = c(1, -0.5, -0.5), b = c(0, 1, -1)); w3 <- w[-c(1:4, 20, 21, 50), ]; w3$x <- cos(1:47)
fit <- lm(breaks ~ tension * wool + x, data = w3)
if (r2) v <- as.numeric(contrast(fit, "tension", co)$table) else {
  g <- expand.grid(tension = levels(w3$tension), wool = levels(w3$wool)); g$x <- mean(w3$x)
  X <- model.matrix(~ tension * wool + x, g); M <- rbind(colMeans(X[c(1, 4), ]), colMeans(X[c(2, 5), ]), colMeans(X[c(3, 6), ])); v <- by_hand(fit, t(co) %*% M, t95) }
show("contrast", v)
fit <- aov(breaks ~ tension * wool, data = w3)
if (r2) v <- as.numeric(contrast(fit, "tension:wool", list(d = c(1, 0, 0, -1, 0, 0), e = c(1, -1, 0, -1, 1, 0)))$table) else
  v <- by_hand(fit, rbind(c(1, 0, 0, -1, 0, 0), c(1, -1, 0, -1, 1, 0)) %*% model.matrix(~ tension * wool, expand.grid(tension = levels(w3$tension), wool = levels(w3$wool))), t95)
show("cells", v)
# a pair in one factor is the t test of two samples
y <- iris[51:150, ]; y$Species <- factor(y$Species); p <- t.test(Sepal.Length ~ Species, data = y, var.equal = TRUE)
if (r2) { z <- contrast(aov(Sepal.Length ~ Species, data = y))$table; v <- c(-z[1, 6], z[1, 7], -z[1, 5], -z[1, 4]) } else v <- c(p$statistic, p$p.value, p$conf.int)
show("ttest", as.numeric(v))
fit <- aov(breaks ~ tension, data = w3)
if (r2) v <- as.numeric(ScheffeTest(fit, contrasts = co)$tension) else {
  n <- as.numeric(table(w3$tension)); mu <- as.numeric(tapply(w3$breaks, w3$tension, mean)); ms <- deviance(fit) / 44
  e <- colSums(co * mu); s <- sqrt(ms * colSums(co^2 / n)); h <- sqrt(2 * qf(0.95, 2, 44)) * s; v <- c(e, e - h, e + h, pf(e^2 / s^2 / 2, 2, 44, lower.tail = FALSE)) }
show("scheffe", as.numeric(v))
# Error() counts wherever the data frame stands, and without one
e <- function(s) { x <- if (r2) s[["Error: Within"]][[1]] else s[["Error: Within"]][[1]]; as.numeric(x[["Pr(>F)"]][1:3]) }
show("error", e(summary(aov(yield ~ N * P + Error(block), npk))))
yield <- npk$yield; N <- npk$N; P <- npk$P; block <- npk$block
show("error.free", e(summary(aov(yield ~ N * P + Error(block)))))
