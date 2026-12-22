# The shared NA module (r2_types::na): NA vs NaN, na.rm drops both,
# empty and all-NA results, as R 4.6.2. sum/prod of c(NaN, NA) is left out:
# R documents that NA or NaN there is not guaranteed (R2 gives NA).
s <- function(tag, v) cat(tag, "=", paste(format(v, digits = 17), collapse = ","), "\n", sep = "")
q <- function(expr) suppressWarnings(expr)
for (f in c("sum", "prod", "mean", "min", "max", "var", "sd", "median", "range")) {
  g <- get(f)
  s(paste0(f, ".na_nan"), g(c(1, NA, NaN)))
  s(paste0(f, ".nan"), g(c(1, NaN)))
  s(paste0(f, ".rm"), g(c(4, NA, NaN, 1, 3), na.rm = TRUE))
  s(paste0(f, ".empty"), q(g(numeric(0))))
  s(paste0(f, ".allna"), q(g(c(NA_real_, NaN), na.rm = TRUE)))
  s(paste0(f, ".one"), g(5))
  s(paste0(f, ".int"), q(g(c(3L, NA, 1L), na.rm = TRUE)))
}
for (f in c("mean", "min", "max", "var", "sd", "median")) s(paste0(f, ".nan_na"), get(f)(c(1, NaN, NA)))
s("sum.multi", sum(1, c(2, NA), 3, na.rm = TRUE))
s("max.multi", max(c(1, NaN), 7))
s("max.multi_na", max(c(1, NaN), c(NA, 7)))
s("sapply.mean", sapply(list(c(1, NaN), c(NA, 2), 3), mean))
s("sapply.max", sapply(list(c(1, NaN), c(2, 9)), max))
