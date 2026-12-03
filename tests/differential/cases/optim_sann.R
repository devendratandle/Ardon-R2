# optim(method = "SANN") on R's RNG stream: under set.seed the annealing
# path, and so par and value, must be R's exactly.
fr <- function(x) 100 * (x[2] - x[1] * x[1])^2 + (1 - x[1])^2
show <- function(key, r) {
  for (j in seq_along(r$par)) cat(key, ".par", j, "=", r$par[[j]], "\n", sep = "")
  cat(key, ".value=", r$value, "\n", sep = "")
  cat(key, ".fn=", r$counts[[1]], "\n", sep = "")
  cat(key, ".gr_na=", is.na(r$counts[[2]]), "\n", sep = "")
  cat(key, ".conv=", r$convergence, "\n", sep = "")
}
set.seed(123)
show("rosen", optim(c(-1.2, 1), fr, method = "SANN"))
set.seed(7)
show("short", optim(c(-1.2, 1), fr, method = "SANN", control = list(maxit = 500, temp = 2, tmax = 5)))
set.seed(1)
show("scaled", optim(c(0, 0), function(p) (p[1] - 2)^2 + (p[2] - 50)^2 / 100, method = "SANN",
                     control = list(maxit = 2000, parscale = c(1, 10), fnscale = 1)))
# a user candidate generator that itself draws from the stream
gen <- function(p) p + rnorm(2, sd = 0.3)
set.seed(99)
show("gen", optim(c(-1.2, 1), fr, gen, method = "SANN", control = list(maxit = 1000)))
cat("after=", runif(1), "\n", sep = "")
