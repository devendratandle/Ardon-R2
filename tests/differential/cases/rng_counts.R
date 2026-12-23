# rpois and rbinom give R's numbers after set.seed: every branch of both
# algorithms, recycled and invalid parameters, and the stream position left
# behind (the runif after each draw).
kv <- function(k, v) cat(gsub("+", "", k, fixed = TRUE), "=", paste(sprintf("%.15g", as.numeric(v)), collapse = ","), "\n", sep = "")
digest <- function(k, v) { v <- as.numeric(v); kv(paste0(k, ".sum"), sum(v)); kv(paste0(k, ".order"), sum(v * seq_along(v))); kv(paste0(k, ".next"), runif(1)) }
for (mu in c(0, 0.01, 0.7, 3, 9.99, 10, 12.5, 40, 1000, 1e6, 1e10)) {
  set.seed(42); kv(paste0("rpois.", mu), rpois(12, mu))
  digest(paste0("rpois.sum.", mu), rpois(20000, mu))
}
for (size in c(0, 1, 10, 74, 75, 500, 1e5, 1e8)) for (p in c(0, 1e-3, 0.3, 0.4, 0.5, 0.6, 0.97, 1)) {
  set.seed(42); kv(paste0("rbinom.", size, ".", p), rbinom(8, size, p))
  digest(paste0("rbinom.sum.", size, ".", p), rbinom(5000, size, p))
}
# (no middling prob at size 1e9: R squares a 32-bit integer there, see KNOWN_LIMITATIONS)
set.seed(8); kv("rbinom.1e9", rbinom(6, 1e9, 1e-3))
set.seed(8); kv("rbinom.huge", rbinom(4, 3e9, 0.5))
set.seed(8); kv("rpois.recycled", c(rpois(9, c(2, 20, 0)), runif(1)))
set.seed(8); kv("rbinom.recycled", c(rbinom(9, c(5, 300), c(.2, .5, .9)), runif(1)))
set.seed(8); kv("rbinom.invalid", suppressWarnings(c(rbinom(3, c(10.5, -1, 4), .5), runif(1))))
set.seed(8); kv("rpois.invalid", suppressWarnings(c(rpois(3, c(-1, NA, 4)), runif(1))))
# long vectors take the parallel path: the same numbers, the same position
set.seed(1); digest("rnorm.long", rnorm(50000, 1, 2))
set.seed(1); digest("rlnorm.long", rlnorm(50000, 0, 0.5))
set.seed(1); digest("rweibull.long", rweibull(50000, 2, 1))
set.seed(1); digest("rlogis.long", rlogis(50000))
set.seed(1); digest("rnorm.recycled.long", rnorm(50000, c(0, 5), c(1, 0, 2)))
set.seed(1); digest("rnorm.varying.long", rnorm(50000, seq(1, 9, length.out = 50000), 2))
set.seed(1); digest("rcauchy.varying", rcauchy(5000, c(1, NA, 3), c(0, 1))[-seq(2, 5000, 3)])
set.seed(1); digest("sample.long", sample(50000))
