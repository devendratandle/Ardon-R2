# Elementwise transcendental math on 10M doubles. Best of 3, op only.
set.seed(1)
n <- 1e7
x <- runif(n, -5, 5)
p <- runif(n, 0.001, 100)
u <- runif(n, -1, 1)
y <- runif(n, -5, 5)
best <- function(f) { b <- Inf; for (r in 1:3) { t <- system.time(f())[["elapsed"]]; if (t < b) b <- t }; b }
cat("exp=", best(function() exp(x)), " sum=", sum(exp(x)), "\n", sep = "")
cat("log=", best(function() log(p)), " sum=", sum(log(p)), "\n", sep = "")
cat("sin=", best(function() sin(x)), " sum=", sum(sin(x)), "\n", sep = "")
cat("cos=", best(function() cos(x)), " sum=", sum(cos(x)), "\n", sep = "")
cat("acos=", best(function() acos(u)), " sum=", sum(acos(u)), "\n", sep = "")
cat("atan2=", best(function() atan2(y, x)), " sum=", sum(atan2(y, x)), "\n", sep = "")
cat("sqrt=", best(function() sqrt(p)), " sum=", sum(sqrt(p)), "\n", sep = "")
