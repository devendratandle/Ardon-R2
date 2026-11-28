# Short-vector timings for atan, asin, tan, expm1, log1p (serial path).
set.seed(1)
x <- runif(5000, -5, 5)
u <- runif(5000, -1, 1)
s <- runif(5000, -0.5, 0.5)
best <- function(f) { b <- Inf; for (r in 1:3) { t <- system.time(for (i in 1:2000) f())[["elapsed"]]; if (t < b) b <- t }; b }
cat("small.atan=", best(function() atan(x)), " sum=", sum(atan(x)), "\n", sep = "")
cat("small.asin=", best(function() asin(u)), " sum=", sum(asin(u)), "\n", sep = "")
cat("small.tan=", best(function() tan(x)), " sum=", sum(tan(x)), "\n", sep = "")
cat("small.expm1=", best(function() expm1(s)), " sum=", sum(expm1(s)), "\n", sep = "")
cat("small.log1p=", best(function() log1p(s)), " sum=", sum(log1p(s)), "\n", sep = "")
