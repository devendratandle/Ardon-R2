# The Student-t quantile across df and p, and sums and means with NA removed.
# Far in the tail (p below about 1e-20, or an upper tail at df < 1) R's own qt
# loses digits against the closed form, so those points are left to the unit tests.
p <- c(1e-20, 1e-12, 1e-6, .001, .025, .2, .4, .4999, .5, .5001, .7, .9, .99, 1 - 1e-9)
for (d in c(1, 1.5, 2, 3, 7.5, 30, 1e4, 1e10, Inf)) {
  q <- qt(p, d)
  for (i in seq_along(p)) cat("qt.", d * 10, ".", i, "=", sprintf("%.16g", q[i]), "\n", sep = "")
}
cat("qt.log=", sprintf("%.16g", qt(-50, 5, log.p = TRUE)), "\n", sep = "")
cat("qt.upper=", sprintf("%.16g", qt(1e-20, 5, lower.tail = FALSE)), "\n", sep = "")
cat("qt.ends=", paste(qt(c(0, 1), 3), collapse = " "), "\n", sep = "")
for (n in c(5, 9, 100, 5000)) for (g in c(2, 7, 100)) {
  x <- sqrt(1:n) * 1e5 - 1e6 / (1:n); x[seq(3, n, g)] <- NA
  cat("sum.", n, ".", g, "=", sprintf("%.17g", sum(x, na.rm = TRUE)), "\n", sep = "")
  cat("mean.", n, ".", g, "=", sprintf("%.17g", mean(x, na.rm = TRUE)), "\n", sep = "")
  x[2] <- NaN
  cat("nan.", n, ".", g, "=", sprintf("%.17g", mean(x, na.rm = TRUE)), "\n", sep = "")
}
cat("none=", paste(sum(NA_real_, na.rm = TRUE), mean(NA_real_, na.rm = TRUE), sum(c(NA, Inf, 1), na.rm = TRUE)), "\n", sep = "")
