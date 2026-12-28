# Shapiro-Wilk by AS R94 at every branch of its size, and Reduce's options.
x <- c(21, 21, 22.8, 21.4, 18.7, 18.1, 14.3, 24.4, 22.8, 19.2, 17.8, 16.4, 17.3, 15.2, 10.4, 10.4, 14.7, 32.4, 30.4, 33.9)
for (n in c(3, 4, 5, 6, 7, 10, 11, 12, 13, 20)) {
  s <- shapiro.test(x[1:n] + (1:n) / 7)
  cat("W", n, "=", signif(unname(s$statistic), 10), "\n", sep = "")
  cat("p", n, "=", signif(s$p.value, 8), "\n", sep = "")
}
set.seed(4); s <- shapiro.test(exp(x / 5)); cat("skewed=", signif(s$p.value, 6), "\n")
s <- shapiro.test((1:400)^1.5); cat("long=", signif(unname(s$statistic), 8), signif(s$p.value, 6), "\n")
cat("sum=", Reduce(`+`, 1:4, accumulate = TRUE), "\n")
cat("text=", Reduce(function(a, b) paste0(a, b), c("a", "b", "c"), accumulate = TRUE), "\n")
cat("init=", Reduce(`+`, 1:3, 10), Reduce(`+`, 1:3, 10, accumulate = TRUE), "\n")
cat("right=", Reduce(`-`, 1:4, right = TRUE), Reduce(`-`, 1:4, accumulate = TRUE, right = TRUE), "\n")
cat("empty=", is.null(Reduce(`+`, list())), Reduce(`+`, list(), 0), "\n")
v <- Reduce(function(a, b) c(a, b), 1:3, accumulate = TRUE); cat("growing=", lengths(v), "\n")
