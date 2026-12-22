# Missing values in robust and weighted summaries, set operations, grouped
# and paired computations, models and matrix algebra.
s <- function(tag, v) cat(tag, "=", paste(format(v, digits = 12), collapse = ","), "\n", sep = "")
bad <- function(tag, expr) cat(tag, "=", tryCatch({ expr; "no error" }, error = function(e) "error"), "\n", sep = "")
x <- c(4, NA, 1, 7.5, NaN, 2, 9)
z <- c(4, 1, 7.5, 2, 9, 3.25)

# mad, IQR, fivenum, weighted.mean, trimmed mean
s("mad", mad(z)); s("mad.na", mad(x)); s("mad.rm", mad(x, na.rm = TRUE))
s("mad.center", mad(z, center = 3)); s("mad.const", mad(z, constant = 1))
s("iqr", IQR(z)); s("iqr4", IQR(c(1, 2, 3, 9))); s("iqr.rm", IQR(x, na.rm = TRUE))
s("iqr.t6", IQR(z, type = 6)); bad("iqr.na", IQR(x))
s("five", fivenum(z)); s("five.na", fivenum(x)); s("five.keep", fivenum(x, na.rm = FALSE))
w <- c(1, 2, 3, 4, 5, 6, 7)
s("wm", weighted.mean(z, 1:6)); s("wm.na", weighted.mean(x, w)); s("wm.rm", weighted.mean(x, w, na.rm = TRUE))
s("wm.naw", weighted.mean(z, c(1, 2, NA, 1, 1, 1))); s("wm.zero", weighted.mean(c(1, NA, 3), c(1, 0, 1)))
s("wm.now", weighted.mean(z)); bad("wm.len", weighted.mean(1:3, 1:2))
s("trim", mean(c(1, 2, 3, 100), trim = 0.25)); s("trim2", mean(z, 0.2)); s("trim.half", mean(z, trim = 0.5))
s("trim.na", mean(x, trim = 0.1)); s("trim.rm", mean(x, trim = 0.2, na.rm = TRUE))

# sets: NA is an ordinary value and the type is kept
a <- c(1, NA, 2, NaN, 2); b <- c(NA, 2, 5)
s("union", union(a, b)); s("inter", intersect(a, b)); s("diff", setdiff(a, b)); s("diff2", setdiff(b, a))
s("union.chr", union(c("a", NA), c("b", NA, "a"))); s("inter.chr", intersect(c("a", NA), c(NA, "b")))
s("diff.chr", setdiff(c("a", NA, "b", "b"), "a"))
s("classes", c(class(union(1:3, 2:5)), class(setdiff(1:3, 2)), class(intersect(1:3, 2:3)), class(union(TRUE, NA))))
s("union.int", union(c(1L, NA), 3L))

# ave
g <- c("a", "b", "a", "b", "a", "b"); h <- c(1, 1, 2, 2, 1, 1)
y <- c(1, 2, NA, 4, 5, 6)
s("ave", ave(z, g)); s("ave.na", ave(y, g)); s("ave.two", ave(z, g, h)); s("ave.cumsum", ave(z, g, FUN = cumsum))
s("ave.fun", ave(y, g, FUN = function(v) mean(v, na.rm = TRUE))); s("ave.none", ave(z))
s("ave.nag", ave(z, c("a", NA, "a", "b", "b", NA)))

# positions are kept
s("outer", is.na(c(outer(c(1, NA, 3), 1:2)))); s("outer.dim", dim(outer(c(1, NA, 3), 1:2)))
s("combn", dim(combn(c(1, NA, 3), 2)))
s("substring", substring("abcdef", 1:3, c(2, NA, 6))); s("substring2", substring("abcdef", 1:6, 1:6))
s("substring3", substring(c("abc", NA), 2))
m <- matrix(c(2, 1, 1, 3), 2)
s("matvec", is.na(c(m %*% c(1, NA)))); s("solve.na", is.na(solve(m, c(1, NA))))
s("crossprod", c(crossprod(1:3))); s("crossprod2", c(crossprod(m, c(1, 2))))
s("cut", as.integer(cut(c(1, NA, 3, 5), c(0, 2, NA, 6))))

# tests: a pair leaves whole
p <- c(1.1, 2.3, NA, 4.8, 5.2, 6.9, 7.7); q <- c(0.4, NA, 3.1, 3.9, 5.9, 5.1, 6.2)
wt <- wilcox.test(p, q, paired = TRUE); s("wilcox.pair", c(wt$statistic, wt$p.value))
wt <- wilcox.test(p, q); s("wilcox", c(wt$statistic, wt$p.value))
wt <- wilcox.test(c(1, NaN, 3, 5, 8), c(2, 4, 6.5)); s("wilcox.nan", c(wt$statistic, wt$p.value))
wt <- wilcox.test(c(1, 2, 2, 4), c(1, 2, 2, 4), exact = FALSE); s("wilcox.zero", wt$p.value)

# refused
bad("acf", acf(x, plot = FALSE)); bad("density", density(x)); bad("eigen", eigen(matrix(c(1, NaN, NaN, 2), 2)))
bad("svd", svd(matrix(c(1, NA, 3, 2), 2))); bad("prcomp", prcomp(data.frame(a = c(1, NA, 3), b = 3:1)))
bad("kmeans", kmeans(data.frame(a = c(1, NA, 3), b = 3:1), 2))
s("acf.lag", acf(z, 2, plot = FALSE)$acf); s("density.rm", density(x, na.rm = TRUE)$bw)

# models leave out incomplete rows
d <- data.frame(y = c(5, 6, NA, 8, 9, 11, 10, 14), g = c("a", "a", "a", "b", "b", "b", "c", "c"),
                v = c(1, 2, 3, NA, 5, 6, 7, 8))
s("lm.dot", coef(lm(y ~ ., data = d[, c("y", "v")])))
s("lm", coef(lm(y ~ v + g, data = d)))
