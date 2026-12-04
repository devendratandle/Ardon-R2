# seq() as R's seq.default (values and integer/double type), match/%in%
# on the dense fast path and the general one, lengths(), is.list(df)
s <- function(tag, v) {
  cat(tag, ".type=", typeof(v), "\n", sep = "")
  cat(tag, ".val=", paste(format(v, digits = 17), collapse = ","), "\n", sep = "")
}
s("a", seq(5)); s("b", seq(0)); s("c", seq(-2)); s("d", seq(2.7)); s("e", seq(c(5, 6, 7)))
s("f", seq(2, 9)); s("g", seq(2.5, 6)); s("h", seq(9, 2)); s("i", seq(1, 3.5))
s("j", seq(1, 6, 3)); s("k", seq(1L, 10L, 3L)); s("l", seq(1, 10, 3L)); s("m", seq(0, 1, 0.1))
s("n", seq(10, 1, -3)); s("o", seq(1, 2, by = 0.3)); s("p", seq(to = 5)); s("q", seq(to = 10, by = 2))
s("r", seq(1, 10, length.out = 4)); s("t", seq(length.out = 4))
s("u", seq(5, by = 2, length.out = 3)); s("v", seq(5L, by = 2L, length.out = 3))
s("w", seq(to = 5, by = 2, length.out = 3)); s("x", seq(0, 1, length = 3))
s("y", seq(along.with = c("a", "b", "c"))); s("z", seq(0, 0)); s("ab", seq(5, length.out = 3))
s("ad", seq(0.1, 0.9, 0.2)); s("ae", seq(to = 3, length.out = 3)); s("ag", seq(1, 10, 2.5))
x <- (1:20) / 4
x[seq(1, 20, 5)] <- NA
cat("na.count=", sum(is.na(x)), "\n", sep = "")
cat("na.mean=", mean(x, na.rm = TRUE), "\n", sep = "")

s("m1", match(c(1.5, 2, 3), c(1, 2, 2, 3)))
s("m2", match(c(2L, 9L, 1L), 1:5, nomatch = 0))
s("m3", match(-0, c(5, 0)))
s("m4", match(c(NaN, 1), c(1, NaN)))
s("m5", match(c(1, NA), c(NA, 1)))
s("m6", match(1e10, c(3, 1e10)))
s("m7", c(1L, 5L, 7L) %in% c(5, 7.5))
s("m8", match(c(3, 1), numeric(0)))
s("m9", match(c(4L, 4L), c(4L, 4L, 1L)))
s("m10", match(c("b", "z"), c("a", "b")))
k <- as.integer(((1:5000) * 7919) %% 1000)
s("m11", sum(match(k, 999:0)))
s("m12", sum(k %in% seq(0, 999, 3)))

s("len", lengths(list(a = 1:3, b = NULL, c = list(1, 2))))
cat("islist.df=", is.list(data.frame(a = 1)), "\n", sep = "")
s("sum1", sum(1:10)); s("sum2", sum(c(TRUE, NA, TRUE), na.rm = TRUE)); s("sum3", sum(c(1L, NA)))
s("sum4", sum(1:10, 2.5)); s("sum5", sum(integer(0))); s("sum6", sum(.Machine$integer.max, 1L))
cat("eps=", sprintf("%.17g", .Machine$double.eps), "\n", sep = "")
