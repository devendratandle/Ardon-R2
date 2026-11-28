# merge() timing: numeric key, 1,000 distinct keys on the right, n rows on
# the left. Best of 3, operation only (data built in-script).
set.seed(1)
for (n in c(1e6, 1e7)) {
  x <- data.frame(k = floor(runif(n) * 1000), v = runif(n))
  y <- data.frame(k = 0:999 + 0, w = runif(1000))
  best <- Inf
  for (r in 1:3) {
    t <- system.time(m <- merge(x, y, by = "k"))[["elapsed"]]
    if (t < best) best <- t
  }
  cat("n=", n, " rows=", nrow(m), " sumw=", sum(m$w), " best=", best, "\n", sep = "")
}
