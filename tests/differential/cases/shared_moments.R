# Means, variances and cross-products come from one set of blocks, so every
# function that needs one agrees with mean(), var(), sd() and cov(), also when
# the values are large beside their spread.
yes <- function(key, ok) cat(key, "=", isTRUE(ok), "\n", sep = "")
num <- function(key, v) cat(key, "=", format(v, digits = 15), "\n", sep = "")
near <- function(a, b) max(abs(a - b)) <= 1e-11 * max(abs(b))

x <- 1e8 + (1:20000 %% 7) / 10
y <- 1e8 + (1:20000 %% 11) / 10
m <- cbind(x, y)
by_hand <- (x - mean(x)) / sd(x)

yes("cov_is_var", cov(x, x) == var(x))
yes("sd_is_root_var", sd(x) == sqrt(var(x)))
yes("cor_is_cov_over_sds", near(cor(x, y), cov(x, y) / (sd(x) * sd(y))))
yes("cov_matrix", cov(m)[1, 2] == cov(x, y))
yes("cor_matrix", near(cor(m)[1, 2], cor(x, y)))
yes("summary_mean", summary(x)[[4]] == mean(x))
yes("colMeans", colMeans(m)[[1]] == mean(x))
s <- scale(m)
yes("scale", near(s[1:50, 1], by_hand[1:50]))
yes("scale_center_only", near(scale(m, scale = FALSE)[1:50, 1], (x - mean(x))[1:50]))
num("scale_first", s[1, 1])
num("scale_last", s[20000, 2])
d <- x - mean(x)
a <- acf(x, lag.max = 3, plot = FALSE)$acf
yes("acf", abs(a[2] - sum(d[-1] * d[-20000]) / sum(d * d)) < 1e-12)
yes("prcomp", abs(sum(prcomp(m)$sdev^2) - var(x) - var(y)) < 1e-10)
z <- scale(cbind(c(1, NA, 3, 8), c(2, 2, 5, 9)))
num("scale_na", z[4, 1])
yes("scale_keeps_na", is.na(z[2, 1]))
