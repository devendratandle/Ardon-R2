# nnet from the same seed; svm by its optimality conditions; apriori by counting.
show <- function(name, v) cat(name, "=", paste(format(v, digits = 9), collapse = ","), "\n", sep = "")
r2 <- exists("apriori")
if (!r2) library(nnet)
set.seed(3); f <- nnet(Species ~ ., data = iris, size = 2, maxit = 15, trace = FALSE)
show("softmax", f$value); show("fitted", as.numeric(f$fitted.values[c(1, 60, 140), ]))
set.seed(5); d <- infert; d$case <- factor(d$case)
f <- nnet(case ~ age + education + spontaneous, data = d, size = 3, decay = 0.1, maxit = 15, skip = TRUE, trace = FALSE)
show("entropy", f$value); show("new", as.numeric(predict(f, data.frame(age = c(25, 40), education = c("0-5yrs", "12+ yrs"), spontaneous = 1:2))))
set.seed(6); m <- data.frame(mpg = mtcars$mpg, wt = mtcars$wt, hp = mtcars$hp / 100)
show("squares", nnet(mpg ~ wt + hp, data = m, size = 2, linout = TRUE, decay = 0.01, maxit = 15, trace = FALSE)$value)

# two classes: every row on its side of the margin, as its weight says
d <- iris[51:150, ]; d$Species <- as.character(d$Species)
x <- scale(as.matrix(d[, 1:4])); K <- exp(-as.matrix(dist(x))^2 / 4); y <- ifelse(d$Species == "versicolor", 1, -1)
if (r2) {
  s <- svm(Species ~ ., data = d, cost = 2, tolerance = 1e-9); a <- rep(0, 100); a[s$index] <- s$coefs[, 1]
  margin <- as.numeric(y * (K %*% a - s$rho)); free <- abs(a) > 1e-9 & abs(a) < 2 - 1e-9
  ok <- c(abs(sum(a)) < 1e-9, all(y * a >= 0), all(abs(margin[free] - 1) < 1e-6), all(margin[abs(a) <= 1e-9] > 1 - 1e-6), all(margin[abs(a) >= 2 - 1e-9] < 1 + 1e-6))
  # e1071's documented fit of iris: 51 support vectors, 8, 22 and 21
  sv <- svm(Species ~ ., data = iris)$nSV
} else { ok <- rep(TRUE, 5); sv <- c(8, 22, 21) }
show("svm", as.numeric(ok)); show("iris", as.numeric(sv))

# numbers: the same conditions about the tube
z <- as.numeric(scale(mtcars$mpg)); x <- scale(cbind(mtcars$wt, mtcars$hp)); K <- exp(-as.matrix(dist(x))^2 / 2)
ok <- rep(TRUE, 3)
if (r2) {
  s <- svm(mpg ~ wt + hp, data = mtcars, tolerance = 1e-9); a <- rep(0, 32); a[s$index] <- s$coefs[, 1]
  e <- z - as.numeric(K %*% a - s$rho); free <- abs(a) > 1e-9 & abs(a) < 1 - 1e-9
  ok <- c(all(abs(abs(e[free]) - 0.1) < 1e-6), all(abs(e[abs(a) <= 1e-9]) < 0.1 + 1e-6), all((e * sign(a))[abs(a) >= 1 - 1e-9] > 0.1 - 1e-6))
}
show("tube", as.numeric(ok))

w <- data.frame(tension = as.character(warpbreaks$tension), wool = as.character(warpbreaks$wool), many = ifelse(warpbreaks$breaks > 26, "yes", "no"))
if (r2) {
  r <- apriori(w, parameter = list(supp = 0.1, conf = 0.6, minlen = 3), appearance = list(rhs = c("many=yes", "many=no"), default = "lhs"))
  got <- r[order(r$lhs, r$rhs), ]
} else {
  got <- NULL
  for (t in c("H", "L", "M")) for (v in c("A", "B")) for (k in c("no", "yes")) {
    l <- w$tension == t & w$wool == v; both <- l & w$many == k
    if (mean(both) >= 0.1 && sum(both) / sum(l) >= 0.6) got <- rbind(got, data.frame(lhs = paste0("{tension=", t, ",wool=", v, "}"), rhs = paste0("{many=", k, "}"),
      support = mean(both), confidence = sum(both) / sum(l), coverage = mean(l), lift = sum(both) / sum(l) / mean(w$many == k), count = sum(both)))
  }
}
cat("rules=", paste(got$lhs, got$rhs, collapse = " "), "\n", sep = "")
for (k in c("support", "confidence", "coverage", "lift", "count")) show(k, got[[k]])
