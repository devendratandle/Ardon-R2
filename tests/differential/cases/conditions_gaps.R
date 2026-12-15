# Conditions and values that used to differ from R: tryCatch(warning = ),
# min/max/range of text, formulas held in variables, an argument's error
# raised where the function uses it, and as.numeric's coercion warning.
s <- function(tag, v) cat(tag, "=", paste(format(v), collapse = ","), "\n", sep = "")
s("w1", tryCatch(min(numeric(0)), warning = function(w) conditionMessage(w)))
s("w2", tryCatch(warning("custom"), warning = function(w) paste("got", conditionMessage(w))))
s("w3", tryCatch({ x <- log(-1); "not reached" }, warning = function(w) "stopped"))
s("w4", tryCatch(log(-1), error = function(e) "err"))
s("w5", tryCatch(suppressWarnings(log(-1)), warning = function(w) "caught"))
s("w6", tryCatch(as.numeric("a"), warning = function(w) class(w)))
s("w7", tryCatch(stop("e1"), warning = function(w) "w", error = function(e) "e"))
f <- function() { warning("inner"); "done" }
s("w8", tryCatch(f(), warning = function(w) conditionMessage(w)))
s("w9", tryCatch(tryCatch(warning("deep"), error = function(e) "wrong"), warning = function(w) "outer"))
s("w10", tryCatch(sqrt(4), warning = function(w) "no"))
s("c1", max(c("banana", "apple", "Cherry"))); s("c2", min(c("b", NA, "a"), na.rm = TRUE))
s("c3", max(c("b", NA, "a"))); s("c4", range(c("pear", "Apple", "fig"))); s("c5", min("10", "9", "100"))
s("c6", max(c("a", "b"), "c"))
s("n1", suppressWarnings(as.numeric(c("1.5", "x", "NA", "0x1A", "-0x10", " 7 ", "Inf", "-inf", "NaN", "1e3"))))
s("n2", tryCatch(as.numeric("NA"), warning = function(w) "warned"))
s("n3", tryCatch(as.integer("q"), warning = function(w) conditionMessage(w)))
f <- x ~ g
s("f1", class(f)); s("f2", deparse(f))
d <- data.frame(x = c(1, 2, 3, 4), g = c(1, 1, 2, 2), z = c(2, 4, 5, 9))
s("f3", aggregate(f, d, sum)$x)
h <- z ~ x
s("f4", coef(lm(h, data = d)))
x <- 1:4; y <- c(2, 4, 6, 9); k <- y ~ x
s("f5", class(k)); s("f6", coef(lm(k)))
p <- function(expr) tryCatch(expr, error = function(e) paste("caught:", conditionMessage(e)))
s("l1", p(stop("boom"))); s("l2", p(1 + 1))
unused <- function(a, b) a * 2
s("l3", unused(3, stop("never forced")))
q <- function(v) { w <- tryCatch(v, error = function(e) -1); w + 1 }
s("l4", q(undefined_name)); s("l5", q(10))
