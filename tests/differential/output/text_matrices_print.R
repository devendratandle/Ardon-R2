# How matrices of text and logical cells print.
m <- matrix(c("a", "bb", "c", NA), 2)
m
matrix(c("a", "b"), 1, dimnames = list(NULL, c("p", "long name")))
matrix(c(TRUE, FALSE, NA, TRUE), 2)
matrix(NA, 2, 2)
matrix("", 2, 2)
matrix(character(0), 0, 2)
matrix(numeric(0), 0, 3)
matrix(c("a\"b", "c\\d"), 1)
matrix(rep(c("abcdefghijkl", "b"), 12), 2)
print(m, quote = FALSE)
print(c("a", "b"), quote = FALSE)
noquote(m)
noquote(c("a", "bb"))
m[, 1, drop = FALSE]
x <- c("a", "b")
y <- 1:2
cbind(x, y)
rbind(y, 3:4)
cbind(y, z = y^2, 7)
d <- data.frame(n = c(1.5, 10), s = c("p", "q"))
as.matrix(d)
t(d)
d[1, "s"]
d[2, ]
d[1, "s", drop = FALSE]
sapply(c("a", "b"), function(z) c(z, toupper(z)))
sapply(list(a = 1:3, b = 4:9), range)
str(m)
