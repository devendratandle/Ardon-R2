# Multi-stratum ANOVA from Error() terms: R2 once collapsed
# Error(subject/B) to Error(subject) and stopped with a second treatment.
kv <- function(k, v) for (i in seq_along(v)) cat(k, ".", i, "=", format(v[i], digits = 10), "\n", sep = "")
show <- function(tag, s, strata) for (st in strata) {
  t <- s[[st]][[1]]
  k <- paste0(tag, ".", gsub("[^A-Za-z]", "_", st))
  kv(paste0(k, ".df"), t$Df); kv(paste0(k, ".ss"), t$`Sum Sq`)
  f <- t$`F value`; kv(paste0(k, ".f"), f[!is.na(f)])
}
set.seed(7)
subject <- factor(rep(1:6, each = 6))
W <- factor(rep(c("a", "b"), each = 18))
B <- factor(rep(rep(c("x", "y", "z"), each = 2), 6))
y <- rnorm(36) + as.numeric(W) + 0.5 * as.numeric(B)
d <- data.frame(y = y, subject = subject, W = W, B = B)
show("splitplot", summary(aov(y ~ W * B + Error(subject/B), data = d)),
     c("Error: subject", "Error: subject:B", "Error: Within"))
set.seed(11)
s2 <- factor(rep(1:5, each = 6))
A <- factor(rep(rep(c("p", "q"), each = 3), 5))
C <- factor(rep(c("u", "v", "w"), 10))
y2 <- rnorm(30) + 0.8 * as.numeric(A) + as.numeric(s2) / 3
d2 <- data.frame(y = y2, s = s2, A = A, C = C)
show("withinAC", summary(aov(y ~ A * C + Error(s/(A * C)), data = d2)),
     c("Error: s", "Error: s:A", "Error: s:C", "Error: s:A:C"))
