# TukeyHSD and the post-hoc tests R itself does not have, against their
# definitions written out in R. R's qtukey stops at about the 5th digit, so
# limits that use it are compared to 4.
w <- warpbreaks[-c(1, 2, 3, 20, 21, 40), ]
fit <- aov(breaks ~ wool * tension, data = w)
t1 <- TukeyHSD(fit)
for (n in c("wool", "tension", "wool:tension")) {
  m <- t1[[n]]
  cat(paste0("diff_", n, "=", paste(format(m[, "diff"], digits = 12), collapse = ",")), "\n")
  cat(paste0("p_", n, "=", paste(signif(m[, "p adj"], 6), collapse = ",")), "\n")
  cat(paste0("lwr_", n, "=", paste(signif(m[, "lwr"], 4), collapse = ",")), "\n")
}
show <- function(name, v) cat(paste0(name, "=", paste(format(v, digits = 12), collapse = ",")), "\n")
y <- PlantGrowth$weight; g <- PlantGrowth$group
y <- c(y, 6.1, 5.9); g <- factor(c(as.character(g), "trt2", "trt2"))
n <- as.vector(tapply(y, g, length)); m <- as.vector(tapply(y, g, mean)); v <- as.vector(tapply(y, g, var))
N <- sum(n); k <- 3; df <- N - k; ms <- sum((n - 1) * v) / df
i <- c(2, 3, 3); j <- c(1, 1, 2)
d <- m[i] - m[j]; se <- sqrt(ms * (1 / n[i] + 1 / n[j]))
if (exists("PostHocTest")) {
  f <- aov(y ~ g)
  p <- function(method) PostHocTest(f, method = method)$g[, "pval"]
  lo <- function(method) PostHocTest(f, method = method)$g[, "lwr.ci"]
  gh <- GamesHowellTest(y ~ g)
  gh <- gh[["y by g"]][, "pval"]
  du <- DunnTest(y, g, method = "none")[["y and g"]][, "pval"]
  dn <- DunnettTest(y, g)[["ctrl"]][, "pval"]
  dl <- DunnettTest(y, g, alternative = "greater")[["ctrl"]][, "pval"]
  sch <- p("scheffe"); lsd <- p("lsd"); bon <- p("bonferroni"); snk <- p("newmankeuls"); dun <- p("duncan")
  slo <- lo("scheffe"); llo <- lo("lsd"); blo <- lo("bonferroni")
} else {
  sch <- pf(d^2 / se^2 / 2, 2, df, lower.tail = FALSE); slo <- d - sqrt(2 * qf(0.95, 2, df)) * se
  lsd <- 2 * pt(-abs(d / se), df); llo <- d - qt(0.975, df) * se
  bon <- pmin(1, 3 * lsd); blo <- d - qt(1 - 0.025 / 3, df) * se
  # the means in order are trt1, ctrl, trt2: the pair trt2-trt1 spans 3
  q <- abs(d / se) * sqrt(2); span <- c(2, 2, 3)
  one <- ptukey(q, span, df, lower.tail = FALSE); snk <- pmax(one, one[3])
  one <- 1 - ptukey(q, span, df)^(1 / (span - 1)); dun <- pmax(one, one[3])
  u <- v / n; s2 <- u[i] + u[j]
  gh <- ptukey(abs(d) / sqrt(s2) * sqrt(2), 3, s2^2 / (u[i]^2 / (n[i] - 1) + u[j]^2 / (n[j] - 1)), lower.tail = FALSE)
  r <- rank(y); rm <- as.vector(tapply(r, g, mean)); ties <- table(y)
  s <- N * (N + 1) / 12 - sum(ties^3 - ties) / (12 * (N - 1))
  du <- 2 * pnorm(-abs(rm[i] - rm[j]) / sqrt(s * (1 / n[i] + 1 / n[j])))
  dunnett <- function(t, two) {
    l <- sqrt(n[2:3] / (n[2:3] + n[1])); r <- sqrt(1 - l^2)
    inner <- function(s) sapply(s, function(s) integrate(function(z) {
      a <- 1
      for (h in 1:2) a <- a * (pnorm((t * s - l[h] * z) / r[h]) - if (two) pnorm((-t * s - l[h] * z) / r[h]) else 0)
      dnorm(z) * a }, -9, 9, rel.tol = 1e-11)$value)
    1 - integrate(function(s) inner(s) * 2 * s * df * dchisq(s^2 * df, df), 0.2, 2.5, rel.tol = 1e-10)$value
  }
  t <- (d / se)[1:2]
  dn <- sapply(abs(t), dunnett, two = TRUE); dl <- sapply(t, dunnett, two = FALSE)
}
show("scheffe", sch); show("scheffe_lo", slo); show("lsd", lsd); show("lsd_lo", llo); show("bonferroni", bon); show("bonferroni_lo", blo)
cat("newmankeuls=", paste(signif(snk, 7), collapse = ","), "\n", sep = "")
cat("duncan=", paste(signif(dun, 7), collapse = ","), "\n", sep = "")
cat("games_howell=", paste(signif(gh, 7), collapse = ","), "\n", sep = "")
show("dunn", du)
cat("dunnett=", paste(signif(dn, 7), collapse = ","), "\n", sep = "")
cat("dunnett_greater=", paste(signif(dl, 7), collapse = ","), "\n", sep = "")
