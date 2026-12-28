# ROC curves against their definitions written out in R (pROC's DeLong
# variance is the variance of these two sets of shares).
y <- infert$case; x <- infert$age * 0.05 + infert$spontaneous + infert$induced * 0.4
z <- infert$spontaneous - infert$parity * 0.3
areas <- function(x) {
  a <- outer(x[y == 1], x[y == 0], ">") + 0.5 * outer(x[y == 1], x[y == 0], "==")
  list(auc = mean(a), v = var(rowMeans(a)) / nrow(a) + var(colMeans(a)) / ncol(a), r = rowMeans(a), c = colMeans(a))
}
show <- function(name, v) cat(name, "=", paste(format(v, digits = 12), collapse = ","), "\n", sep = "")
if (exists("ci.auc")) {
  r <- roc(y, x); s <- roc(y, z)
  a <- auc(r); ci <- ci.auc(r); b <- auc(y, z)
  t <- roc.test(r, s); stat <- t$statistic; p <- t$p.value
  u <- roc.test(r, s, paired = FALSE); us <- u$statistic; up <- u$p.value; ud <- u$parameter
  best <- as.numeric(unlist(coords(r, "best")[1, ])); at <- as.numeric(unlist(coords(r, 2)))
  low <- auc(y, -x)
} else {
  f <- areas(x); g <- areas(z)
  a <- f$auc; b <- g$auc; ci <- a + c(-1, 0, 1) * qnorm(0.975) * sqrt(f$v)
  v <- f$v + g$v - 2 * (cov(f$r, g$r) / length(f$r) + cov(f$c, g$c) / length(f$c))
  stat <- (a - b) / sqrt(v); p <- 2 * pnorm(-abs(stat))
  us <- (a - b) / sqrt(f$v + g$v); ud <- (f$v + g$v)^2 / ((f$v^2 + g$v^2) / (length(y) - 1)); up <- 2 * pt(-abs(us), ud)
  h <- sort(unique(x)); h <- c(-Inf, h[-length(h)] + diff(h) / 2, Inf)
  se <- sapply(h, function(t) mean(x[y == 1] >= t)); sp <- sapply(h, function(t) mean(x[y == 0] < t))
  i <- which.max(round(se + sp, 12)); best <- c(h[i], sp[i], se[i])
  at <- c(2, mean(x[y == 0] < 2), mean(x[y == 1] >= 2)); low <- a
}
show("auc", a); show("auc2", b); show("ci", as.numeric(ci)); show("z", as.numeric(stat)); show("p", p)
show("unpaired", as.numeric(us)); show("unpaired_df", as.numeric(ud)); show("unpaired_p", up)
show("best", best); show("at", at); show("reversed", low)
