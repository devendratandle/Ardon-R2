# Matrices of text and logical cells: building, binding, reading, writing.
kv <- function(k, v) cat(k, "=[", paste(v, collapse = "|"), "]\n", sep = "")
mx <- function(k, m) { kv(k, as.vector(m)); kv(paste0(k, ".dim"), dim(m)); kv(paste0(k, ".rows"), rownames(m)); kv(paste0(k, ".cols"), colnames(m)); kv(paste0(k, ".kind"), c(is.character(m), is.logical(m), is.matrix(m))) }
q <- function(k, e) { v <- tryCatch(e, warning = function(z) paste("warning:", conditionMessage(z)), error = function(z) paste("error:", conditionMessage(z))); kv(k, v) }
m <- matrix(c("a", "bb", "c", "d"), 2); n <- matrix(1:4, 2, dimnames = list(c("x", "y"), c("p", "q"))); l <- matrix(c(TRUE, FALSE, NA, TRUE), 2)

mx("text", m); mx("byrow", matrix(letters[1:6], 2, byrow = TRUE)); mx("named", matrix(c("a", NA), 1, dimnames = list("r", c("p", "q")))); mx("fill", matrix("z", 2, 3)); mx("lgl", l); mx("na", matrix(NA, 2, 2)); mx("bare", matrix(nrow = 1, ncol = 2)); mx("partial", matrix(letters[1:4], nc = 2)); mx("fac", matrix(factor(c("u", "v")), 1)); mx("none", matrix(character(0), 0, 2)); mx("numnames", matrix(1:4, 2, dimnames = list(1:2, NULL)))
q("odd", matrix(1:5, 2)); q("odd_text", matrix(letters[1:5], 2)); q("long", matrix(1:6, 2, 2)); q("odd_cols", matrix(1:4, 2, 3)); q("badnames", matrix(1:4, 2, dimnames = list(c("a", "b", "c"), NULL)))
kv("row", m[1, ]); kv("col", m[, 2]); kv("cell", m[2, 1]); kv("linear", m[3]); kv("mask", m[m == "a"]); kv("neg", m[-1, ]); kv("rows", m[m[, 1] == "a", ])
mx("keep_col", m[, 2, drop = FALSE]); mx("keep_row", n["y", , drop = FALSE]); mx("keep_num", n[, "q", drop = FALSE]); mx("keep_none", n[n[, 1] > 9, , drop = FALSE]); drop <- 5; x <- n[1, , drop = FALSE]; kv("drop_var", drop)

w <- function(k, f) { x <- m; x <- f(x); mx(k, x) }
w("set_cell", function(x) { x[1, 2] <- "Z"; x }); w("set_row", function(x) { x[1, ] <- c("u", "v"); x }); w("set_mask", function(x) { x[x == "a"] <- "Q"; x }); w("set_col", function(x) { x[, 1] <- "k"; x }); w("set_linear", function(x) { x[3] <- "w"; x }); w("set_num", function(x) { x[2, 2] <- 5; x })
x <- n; x["x", "q"] <- 9; mx("set_named", x); x[1, 1] <- "a"; mx("num_to_text", x); x <- matrix(NA, 2, 2); x[1, ] <- 1:2; x[2, 2] <- 7.5; mx("na_to_num", x); x <- matrix(FALSE, 2, 2); x[1, 2] <- TRUE; mx("lgl_set", x); x[1, 2] <- 3; mx("lgl_to_num", x)
x <- matrix("", 2, 2); for (i in 1:2) for (j in 1:2) x[i, j] <- paste0(i, j); mx("loop", x); y <- x; y[1, 1] <- "new"; kv("copy", x[1, 1]); q("outside", { x[3, 1] <- "a"; 1 }); q("uneven", { x[1, ] <- letters[1:3]; 1 })

x <- m; colnames(x) <- c("A", "B"); rownames(x) <- c("r1", "r2"); mx("names", x); kv("by_name", x["r1", "B"]); colnames(x) <- NULL; mx("unnamed", x); x <- n; rownames(x) <- NULL; mx("num_unnamed", x); dimnames(x) <- list(c("a", "b"), NULL); mx("dimnames", x); dimnames(x) <- NULL; mx("dimnames_null", x)
x <- letters[1:4]; dim(x) <- c(2, 2); mx("dim_set", x); dim(x) <- NULL; kv("dim_null", is.matrix(x)); q("dim_bad", { dim(x) <- c(2, 3); 1 }); q("names_bad", { y <- n; colnames(y) <- "a"; 1 }); v <- c(a = 1, b = 2); names(v) <- NULL; kv("names_null", is.null(names(v)))
mx("t", t(m)); mx("t_named", t(matrix(c("a", "b"), 1, dimnames = list("r", c("p", "q"))))); mx("eq", m == "a"); mx("upper", toupper(m)); mx("chars", nchar(m)); mx("isna", is.na(l)); mx("ifelse", ifelse(m == "a", "yes", m)); kv("in", m %in% "a"); kv("accent", nchar("h\u00e9")); mx("head", head(m, 1)); mx("tail", tail(m, 1))
mx("mult", l[, 1, drop = FALSE] %*% matrix(1:2, 1)); kv("det", det(matrix(c(TRUE, FALSE, FALSE, TRUE), 2)))

u <- c("a", "b"); v <- 1:2
mx("cbind", cbind(u, c("c", "d"))); mx("cbind_mix", cbind(u, v)); mx("cbind_named", cbind(k = u, v, 3)); mx("cbind_m", cbind(m, "e")); mx("cbind_lgl", cbind(c(TRUE, FALSE), NA)); mx("cbind_num", cbind(TRUE, 2)); mx("cbind_vars", cbind(v, 2:3)); mx("cbind_rows", cbind(c(a = 1, b = 2), 5)); mx("cbind_null", cbind(NULL, v)); mx("cbind_f", cbind(factor(c("z", "y")), 1)); q("cbind_odd", cbind(letters[1:3], letters[1:2])); q("cbind_rows_bad", cbind(m, matrix(1:3, 3)))
mx("rbind", rbind(u, c("c", "d"))); mx("rbind_names", rbind(x = c(p = "a", q = "b"), y = c("c", "d"))); mx("rbind_m", rbind(m, c("e", "f"), m)); mx("rbind_num", rbind(n, z = 9)); mx("rbind_vars", rbind(v, 2:3)); mx("rbind_split", do.call(rbind, strsplit(c("a-b", "c-d"), "-"))); g <- function(...) cbind(...); mx("cbind_dots", g(k = v, w = u)); acc <- NULL; for (i in 1:3) acc <- rbind(acc, c(i, i^2)); mx("rbind_grow", acc)

d <- data.frame(n = c(1.5, 10), s = c("p", NA), g = factor(c("u", "v")), l = c(TRUE, FALSE))
mx("as_mixed", as.matrix(d)); mx("as_text", as.matrix(d["s"])); mx("as_lgl", as.matrix(d["l"])); mx("as_num", as.matrix(d["n"])); mx("as_vec", as.matrix(c("a", "b"))); mx("as_named", as.matrix(c(a = 1, b = 2))); mx("as_rows", as.matrix(data.frame(s = "a", row.names = "x"))); mx("t_frame", t(d))
kv("df_cell", d[1, "s"]); kv("df_col", d[2:1, "n"]); kv("df_col_class", class(d[2, "g"])); kv("df_keep", dim(d[1, "s", drop = FALSE])); kv("df_keep_all", class(d[, 1, drop = FALSE])); kv("df_two", dim(d[1, c("n", "s")])); kv("as_frame", names(as.data.frame(m))); kv("date_row", class(data.frame(t = as.Date("2024-01-05") + 0:1)[2, "t"]))

kv("apply_text", apply(m, 1, paste, collapse = "-")); mx("apply_cells", apply(m, c(1, 2), toupper)); kv("apply_names", names(apply(n, 1, sum))); kv("apply_cols", names(apply(n, 2, sum))); mx("apply_matrix", apply(n, 1, function(r) r * 2)); kv("apply_by_name", apply(n, 1, function(r) r["q"])); kv("apply_extra", apply(n, 2, function(r, k) sum(r) + k, k = 10)); kv("apply_lgl", apply(n > 1, 1, any)); kv("apply_frame", apply(data.frame(a = 1:2, b = c("x", "y")), 1, paste, collapse = "")); kv("apply_list", class(apply(n, 1, function(r) r[r > 1])))
mx("sapply_text", sapply(c("a", "b"), function(z) c(z, toupper(z)))); mx("sapply_num", sapply(1:3, function(z) c(lo = z, hi = z^2))); mx("sapply_range", sapply(list(a = 1:3, b = 4:9), range)); kv("sapply_list", class(sapply(1:2, function(z) c(z, z), simplify = FALSE))); kv("sapply_uneven", class(sapply(1:3, seq_len))); mx("vapply", vapply(1:2, function(z) c(z, z + 0.5), numeric(2)))
mx("outer_text", outer(c("a", "b"), 1:2, paste0)); mx("outer_names", outer(c(a = 1, b = 2), c(x = 3, y = 4))); mx("outer_fun", outer(1:2, 1:3, function(x, y) x + 10 * y)); mx("outer_op", outer(1:2, 1:2, "+")); mx("outer_cmp", outer(1:2, 1:2, "<")); mx("outer_extra", outer(1:2, 1:2, paste, sep = "."))
kv("anyna", c(anyNA(m), anyNA(l), anyNA(d), anyNA(c(1, NA)), anyNA(1))); kv("table", as.vector(table(m)))
