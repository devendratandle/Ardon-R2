# lapply and sapply over a maths function keep each element's shape and names.
m <- matrix(c(1, 4, 9, 16), 2, dimnames = list(c("r1", "r2"), c("a", "b")))
r <- lapply(list(m), sqrt)[[1]]
cat("matrix_dim=", dim(r), "\n")
cat("matrix_names=", rownames(r), colnames(r), "\n")
cat("matrix_values=", r, "\n")
v <- lapply(list(c(a = 1, b = 4)), sqrt)[[1]]
cat("vector_names=", names(v), "\n")
s <- sapply(list(x = c(a = 1, b = 4), y = c(a = 9, b = 16)), sqrt)
cat("sapply_dim=", dim(s), "\n")
cat("sapply_names=", rownames(s), colnames(s), "\n")
cat("sapply_values=", s, "\n")
