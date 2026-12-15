# Lazy evaluation where it changes results: default arguments evaluated at
# first use, arguments a function hands to system.time/tryCatch/try/
# suppressWarnings/capture.output/with, capture.output itself, and a
# function printed as its code (R's deparse layout).
s <- function(tag, v) cat(tag, "=", paste(format(v), collapse = ","), "\n", sep = "")
f <- function(x, n = length(y)) { y <- x * 2; n }
s("d1", f(1:5)); s("d2", f(1:5, 9))
g <- function(x, y = x * 2) { x <- x + 1; y }
s("d3", g(1))
h <- function(x, n = stop("n is required")) if (x > 0) x else n
s("d4", h(3)); s("d5", tryCatch(h(-1), error = function(e) conditionMessage(e)))
k <- function(x, mean = median) mean(x)
s("d6", k(c(1, 2, 10)))
m <- function(type = c("linear", "quad")) { type <- match.arg(type); type }
s("d7", m()); s("d8", m("quad"))
r <- function(a = b, b = 2) a + b
s("d9", r())
rec <- function(x = x) x
s("d10", tryCatch(rec(), error = function(e) "recursive"))
mi <- function(a, b = 1) c(missing(a), missing(b))
s("d11", mi(1))
cnt <- 0; inc <- function() { cnt <<- cnt + 1; cnt }
once <- function(v = inc()) c(v, v, v)
s("d12", once()); s("d13", cnt)
unused <- function(z = inc()) "fine"
s("d14", unused()); s("d15", cnt)
w <- function(n = 3, rep_fun = function(i) i^2) sapply(seq_len(n), rep_fun)
s("d16", w())
gg <- function(x, nm = deparse(substitute(x))) nm
s("d17", gg(my_var + 1))
s("d18", sapply(1:3, function(i, p = i * 10) p))
slow <- function() { Sys.sleep(0.05); 1 }
timeit <- function(expr) system.time(expr)[["elapsed"]]
s("p1", timeit(slow()) > 0.001)
quiet <- function(expr) suppressWarnings(expr)
s("p2", quiet(as.numeric("x")))
safe <- function(expr, fallback = NA) tryCatch(expr, error = function(e) fallback)
s("p3", safe(stop("boom"), -1)); s("p4", safe(log(100), -1))
cap <- function(expr) capture.output(expr)
out <- cap(print(1:3)); s("p5", out)
s("p6", capture.output(cat("a\nb\n"), print("z")))
s("p7", length(capture.output(x <- 5)))
outer <- function(e) timeit(e)
s("p8", outer(slow()) > 0.001)
cnt <- 0
tw <- function(expr) { r <- try(expr, silent = TRUE); inherits(r, "try-error") }
s("p9", tw(stop("x"))); s("p10", tw(cnt <- cnt + 1)); s("p11", cnt)
with_df <- function(d, expr) with(d, expr)
s("p12", with_df(data.frame(a = 1:3), sum(1:3)))
sq <- function(x) x^2
s("p13", sq(4))
f2 <- function(n, expr) { v <- numeric(n); for (i in 1:n) v[i] <- n; suppressMessages(expr) }
s("p14", f2(3, 10 + 1))
f <- function(x, n = length(y), ...) { y <- x*2; if (n > 3) { z <- -y[1] } else z <- 0; for (i in 1:3) { while (i < 2) break }; g <- function(a) a^2 + 1; s <- sapply(y, function(v) { v + 1 }); h <- \(k) k; repeat { next }; lst$a[[2]] <- "q\"t"; x %in% y && !TRUE || stats::sd(x) >= 1; z <<- NULL; NA; 5L; 1e-10; 2.5; return(invisible(n)) }
print(f)
g <- function(a) a + 1
print(g)
h <- function() NULL
h
print(deparse(quote(if (a) b else c)))
f <- function(x, n = length(y)) { y <- x*2; n }; print(f(1:5)); f
type <- "l"; method <- function(type = "a") type; print(c(type, method()))
