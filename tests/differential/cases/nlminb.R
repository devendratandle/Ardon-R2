# nlminb: R's PORT routines (drmnf/drmng/drmnh and the bounded drmn*b),
# expected bit for bit. Objectives use explicit sums and ^2 only (R's sum()
# accumulates in long double).
show <- function(tag, r) {
  cat(tag, ".par=", paste(sprintf("%.17g", r$par), collapse = ","), "\n", sep = "")
  cat(tag, ".obj=", sprintf("%.17g", r$objective), "\n", sep = "")
  cat(tag, ".conv=", r$convergence, "\n", sep = "")
  cat(tag, ".iter=", r$iterations, "\n", sep = "")
  cat(tag, ".evals=", r$evaluations[["function"]], ",", r$evaluations[["gradient"]], "\n", sep = "")
  cat(tag, ".msg=", r$message, "\n", sep = "")
}
rosen <- function(x) 100 * (x[2] - x[1]^2)^2 + (1 - x[1])^2
rosg <- function(x) c(-400 * x[1] * (x[2] - x[1]^2) - 2 * (1 - x[1]), 200 * (x[2] - x[1]^2))
rosh <- function(x) matrix(c(1200 * x[1]^2 - 400 * x[2] + 2, -400 * x[1], -400 * x[1], 200), 2, 2)
show("fd", nlminb(c(-1.2, 1), rosen))
show("gr", nlminb(c(-1.2, 1), rosen, rosg))
show("hs", nlminb(c(-1.2, 1), rosen, rosg, rosh))
show("bact", nlminb(c(-1.2, 1), rosen, lower = c(-2, 1.5), upper = c(2, 3)))
show("binf", nlminb(c(-1.2, 1), rosen, lower = -5, upper = 5))
show("bing", nlminb(c(-1.2, 1), rosen, rosg, lower = -5, upper = 5))
show("binh", nlminb(c(-1.2, 1), rosen, rosg, rosh, lower = -5, upper = 5))

# three parameters, a scale, dots and names
q3 <- function(x, a) (x[1] - a)^2 + 2 * (x[2] + 1)^2 + 5 * (x[3] - 2)^2
r <- nlminb(c(p = 0, q = 0, r = 0), q3, a = 3, scale = c(1, 2, 3))
show("q3", r)
cat("q3.names=", paste(names(r$par), collapse = ","), "\n", sep = "")
show("q3b", nlminb(c(0, 0, 0), q3, a = 3, lower = c(-Inf, 0, 0), upper = c(2, Inf, 1)))

# controls: limits, a partial name, an out-of-range value
show("itlim", nlminb(c(-1.2, 1), rosen, control = list(iter.max = 5)))
show("evlim", nlminb(c(-1.2, 1), rosen, control = list(eval = 10)))
show("rtol", nlminb(c(-1.2, 1), rosen, control = list(rel.tol = 1e-4)))
show("bad", nlminb(c(-1.2, 1), rosen, control = list(rel.tol = -1)))
show("viol", nlminb(c(0, 0, 0), q3, a = 3, lower = c(1, 0, 0), upper = c(0, 1, 1)))

# R's ?nlminb examples (data fixed; R2's sum() can differ from R's 80-bit
# sum in the last bit when terms span more than ~11 binary orders, so the
# sum-of-squares fits from a random start are left out)
y <- c(0, 2, 0, -2, 0)
x0 <- c(-0.36540179688389024, 0.81655644874812539, -0.060634778120552485, -0.50137831779508935, 0.92606272533301981)
sumsq <- function(x, y) sum((x - y)^2)
sumsq.g <- function(x, y) 2 * (x - y)
sumsq.h <- function(x, y) diag(2, nrow = length(x))
show("exg", nlminb(start = x0, sumsq, sumsq.g, lower = -1, upper = 1, y = y))
show("exh", nlminb(start = x0, sumsq, sumsq.g, sumsq.h, lower = -1, upper = 1, y = y))
flb <- function(x) { p <- length(x); sum(c(1, rep(4, p - 1)) * (x - c(1, x[-p])^2)^2) }
show("flb", nlminb(rep(3, 25), flb, lower = rep(2, 25), upper = rep(4, 25)))
show("tiny", nlminb(rep(3, 25), flb, control = list(rel.tol = 1e-16)))
