# How the results of data frame operators print.
d <- data.frame(a = 1:3, b = c(4.5, NA, 6))
r <- data.frame(a = 1:2, b = 3:4, row.names = c("x", "yy"))
d * 2
2 - r
-d
d > 2
r > 1
!r
is.na(d)
t(r > 1)
(r > 1)["yy", ]
(r > 1)[, "b"]
data.frame(name = c(1.5, 2), long_column_name = c(TRUE, FALSE)) > 0
w <- as.data.frame(matrix(1:26, 2)); names(w) <- paste0("column_", 1:13)
w > 3
round(r / 3, 2)
data.frame() > 1
matrix(1:4, 2) > 2
r[r > 1]
