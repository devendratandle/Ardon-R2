tm <- function(l, f, k) { best <- Inf; for (r in 1:4) { s <- as.numeric(system.time(for (i in 1:k) f())[3]); best <- min(best, s) }; cat(sprintf("%-10s %9.4f\n", l, best/k*1000)) }
x <- (1:1000000)/7; y <- x + 1; w <- x[1:1000]
f1 <- function(x) x * x + 2 * x - 1; f2 <- function(x) exp(-x * x / 1e12) * sin(x); f3 <- function(x, y) sum((x - y)^2); f4 <- function(x) sqrt(x); f5 <- function(x, y) x * y; f6 <- function(x) max(x * 2)
f7 <- function(n) { s <- 0; for (i in 1:n) s <- s + i * 0.5; s }
f8 <- function(a) { z <- a; for (i in 1:20000) z <- 0.5 * (z + a / z); z }
tm("poly", function() f1(x), 30); tm("expsin", function() f2(x), 10); tm("sumsq", function() f3(x, y), 30); tm("sqrt", function() f4(x), 30); tm("xy", function() f5(x, y), 30); tm("max2", function() f6(x), 30); tm("loop", function() f7(100000), 5); tm("newton", function() f8(2), 10); tm("small", function() f1(w), 20000)
mk <- function(j) eval(parse(text = paste0("(function(x) x * ", j, " + x)(1:3 + 0.5)")))
s <- as.numeric(system.time(for (j in 1:300) mk(j))[3]); cat(sprintf("%-10s %9.4f\n", "compile", s / 300 * 1000))
