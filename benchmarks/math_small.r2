# Elementwise math on short vectors (serial path): 2,000 calls on 5,000
# doubles each. Best of 3.
set.seed(1)
x <- runif(5000, -5, 5)
p <- runif(5000, 0.001, 100)
best <- function(f) { b <- Inf; for (r in 1:3) { t <- system.time(for (i in 1:2000) f())[["elapsed"]]; if (t < b) b <- t }; b }
cat("small.exp=", best(function() exp(x)), "\n", sep = "")
cat("small.log=", best(function() log(p)), "\n", sep = "")
cat("small.sqrt=", best(function() sqrt(p)), "\n", sep = "")
u <- runif(5000, -1, 1)
y <- runif(5000, -5, 5)
cat("small.sin=", best(function() sin(x)), "\n", sep = "")
cat("small.cos=", best(function() cos(x)), "\n", sep = "")
cat("small.acos=", best(function() acos(u)), "\n", sep = "")
cat("small.atan2=", best(function() atan2(y, x)), "\n", sep = "")
