# Formula terms, model comparison and operator precedence, against R.
# y ~ . took factors as numbers, b %in% a was dropped, anova(m1, m2) ignored
# the second model, anova(glm) gave an F table, and 2 * 5 %% 3 was (2 * 5) %% 3.
d <- data.frame(
  y = c(5.1,4.8,6.2,5.5,4.9,5.7,6.3,5.9,7.4,6.1,6.0,6.6,7.9,7.1,8.8,7.0,7.7,8.1,5.6,5.0,6.9,5.4,5.3,6.1),
  a = factor(rep(1:3, 8)), b = factor(rep(1:2, each = 12)),
  x = c(1.5,7.5,2.5,8.5,3.5,9.5,4.5,10.5,5.5,0.5,6.5,1,8,3,9,4,10,5,11,6,1.2,7,2,8.1),
  k = c(2,1,4,3,0,2,5,1,3,2,2,6,1,0,4,2,3,1,7,2,0,3,1,2), s = rep(1:8, each = 3))
d$z <- as.integer(d$k > 2)
show <- function(tag, v) { v <- unlist(v); for (i in seq_along(v)) cat(tag, ".", i, "=", if (is.na(v[i])) "NA" else format(signif(v[i], 9), digits = 15), "\n", sep = "") }
fit <- function(tag, m) { show(tag, coef(m)); cat(tag, ".names=", paste(names(coef(m)), collapse = "|"), "\n", sep = "") }
tab <- function(tag, t, cols) for (n in cols) show(paste0(tag, ".", gsub("[^A-Za-z]", "", n)), t[[n]])

# the dot
v <- d[, c("y", "a", "b", "x")]
fit("dot", lm(y ~ ., data = v))
fit("dotminus", lm(y ~ . - b, data = v))
fit("dotplus", lm(y ~ . + I(x^2), data = v))
fit("dotsq", lm(y ~ .^2, data = v))
fit("dotlog", lm(log(y) ~ ., data = v))
fit("dotglm", glm(k ~ ., data = d[, c("k", "a", "x")], family = poisson))
show("dotpred", predict(lm(y ~ ., data = v), v[1:3, ]))
g <- aggregate(. ~ a, data = d[, c("a", "y", "x")], FUN = mean)
show("dotagg", c(g$y, g$x)); cat("dotagg.names=", paste(names(g), collapse = "|"), "\n", sep = "")

# nesting, and the order of names in an interaction
fit("within", lm(y ~ a + b %in% a, data = d))
fit("order", lm(y ~ x + b + b:x, data = d))

# one model's table, and models compared
lt <- c("Res.Df", "RSS", "Df", "Sum of Sq", "F", "Pr(>F)")
m1 <- lm(y ~ a, data = d); m2 <- lm(y ~ a + b, data = d); m3 <- lm(y ~ a * b + x, data = d)
tab("lm2", anova(m1, m2), lt); tab("lm3", anova(m1, m2, m3), lt); tab("lmrev", anova(m3, m1), lt)
tab("lmchi", anova(m1, m2, test = "Chisq"), c("RSS", "Pr(>Chi)"))
gt <- c("Df", "Deviance", "Resid. Df", "Resid. Dev")
p1 <- glm(k ~ a, family = poisson, data = d); p2 <- glm(k ~ a + x + b, family = poisson, data = d)
tab("pois", anova(p2), c(gt, "Pr(>Chi)")); tab("pois2", anova(p1, p2), c(gt, "Pr(>Chi)"))
tab("poisF", suppressWarnings(anova(p1, p2, test = "F")), c("F", "Pr(>F)"))
tab("binom", anova(glm(z ~ x + a, family = binomial, data = d)), c(gt, "Pr(>Chi)"))
tab("gauss", anova(glm(y ~ x + a, data = d)), c(gt, "F", "Pr(>F)"))
tab("gauss2", anova(glm(y ~ x, data = d), glm(y ~ x + a, data = d)), c(gt, "F", "Pr(>F)"))
n0 <- glm(k ~ 0 + x, family = poisson, data = d); show("noint", c(n0$null.deviance, n0$df.null))

# aov: a numeric term is a slope; Error() forms
one <- function(tag, t) { show(paste0(tag, ".df"), t$Df); show(paste0(tag, ".ss"), t$"Sum Sq"); show(paste0(tag, ".p"), t$"Pr(>F)"[1]) }
one("slope", anova(lm(y ~ x, data = d)))
w <- capture.output(summary(aov(y ~ x, data = d)))[2]
cat("oneway.df=", substr(gsub(" +", " ", w), 3, 3), "\n", sep = "")
r <- summary(aov(y ~ a + Error(factor(s)), data = d)); one("rm", r$"Error: Within"[[1]])
r <- summary(aov(y ~ a + Error(factor(s):b), data = d)); one("rmcolon", r$"Error: factor(s):b"[[1]])

# formulas as values
f <- as.formula(paste("y ~", paste(c("a", "b"), collapse = " + ")))
fit("asf", lm(f, data = d)); fit("inline", lm(as.formula("y ~ x"), data = d))
fit("reform", lm(reformulate(c("a", "x"), response = "y"), data = d))
mk <- function() { p <- 2; y ~ a + x }; fit("made", lm(mk(), data = d))
cat("text=", deparse(y ~ (a + b) * x), "|", deparse(~ a + b), "|", deparse(reformulate("a", "y", intercept = FALSE)), "\n", sep = "")

# precedence: %any% binds tighter than * and /
show("prec", c(2 * 5 %% 3, 7 * 5 %/% 2, 6 / 5 %% 3, -5 %% 3, 2 * 3 %in% c(3, 6), 10 - 7 %% 4 * 2, 2 * 1:3 %% 2))
m <- matrix(c(1, 2, 3, 4), 2); show("matprec", c(2 * m %*% m, m %*% m / 2))
# deparse keeps the brackets the value depends on
q <- list(quote((a + b) * c), quote(-(a + b)), quote((-a)^2), quote(-a^2), quote(a - (b - c)), quote((a - b) - c),
          quote(a / (b * c)), quote((a^b)^c), quote(a^b^c), quote(!(a & b)), quote((a + b)[1]), quote((a:b) + 1), quote(a:(b + 1)), quote((a %% b) * c), quote((a * b) %% c), quote(a^-b))
for (i in 1:16) { e <- q[[i]]; a <- 7; b <- 3; c <- 2; cat("back.", i, "=", identical(eval(parse(text = deparse(e))), eval(e)), "\n", sep = "") }
