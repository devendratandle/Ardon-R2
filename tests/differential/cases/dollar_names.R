# `$` finds a name by its start when only one fits, and gives NULL when none does.
show <- function(tag, v) cat(tag, "=", if (is.null(v)) "NULL" else format(v), "\n", sep = "")
l <- list(abc = 1, abd = 2, xyz = 3)
show("exact", l$abc); show("start", l$x); show("two_fit", l$ab); show("none", l$nothing); show("double", l[["x"]])
show("is_null", is.null(l$nothing)); show("null", NULL$a)
d <- data.frame(value = 1:2, b = 3:4)
show("column", d$val); show("no_column", d$nothing); show("double_column", d[["nothing"]])
l$new$inner <- 5
show("nested", l$new$inner)
z <- c(1, 3, 2, 5, 4, 7); f <- factor(c("u", "v", "w", "u", "v", "w"))
a <- anova(lm(z ~ f)); show("anova_F", round(a$F, 6)); show("anova_P", round(a$Pr, 6))
fit <- lm(z ~ f); show("coef", round(unname(fit$coef), 6)); show("t", round(unname(t.test(z)$stat), 6))
show("aggregate", aggregate(z ~ f, FUN = mean)$z)
show("mean_text", suppressWarnings(mean("a")))
