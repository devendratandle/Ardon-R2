# sinh/cosh/tanh/atan2/asinh: 10M doubles (parallel) and 2,000 x 5,000 (serial). Best of 3.
set.seed(1)
n <- 1e7
x <- runif(n, -5, 5); y <- runif(n, -5, 5)
s <- runif(5000, -5, 5); t <- runif(5000, -5, 5)
best <- function(f) { b <- Inf; for (r in 1:3) { e <- system.time(f())[["elapsed"]]; if (e < b) b <- e }; b }
bs <- function(f) best(function() for (i in 1:2000) f())
cat("sinh: 10M=", best(function() sinh(x)), " small=", bs(function() sinh(s)), " sum=", sum(sinh(x)), "\n", sep = "")
cat("cosh: 10M=", best(function() cosh(x)), " small=", bs(function() cosh(s)), " sum=", sum(cosh(x)), "\n", sep = "")
cat("tanh: 10M=", best(function() tanh(x)), " small=", bs(function() tanh(s)), " sum=", sum(tanh(x)), "\n", sep = "")
cat("asinh: 10M=", best(function() asinh(x)), " small=", bs(function() asinh(s)), " sum=", sum(asinh(x)), "\n", sep = "")
cat("atan2: 10M=", best(function() atan2(y, x)), " small=", bs(function() atan2(t, s)), " sum=", sum(atan2(y, x)), "\n", sep = "")
