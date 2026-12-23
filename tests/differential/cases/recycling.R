# Operands of different lengths: the values, the warning, and the shapes that
# are errors instead.
kv <- function(k, v) cat(k, "=[", paste(v, collapse = "|"), "]\n", sep = "")
q <- function(k, e) kv(k, tryCatch(suppressWarnings(e), error = function(z) paste("error:", conditionMessage(z))))
w <- function(k, e) { v <- tryCatch(e, warning = function(z) conditionMessage(z), error = function(z) "error"); kv(k, v) }

q("add", (1:15) + 1:4); q("mul", (1:15) * c(.1, .2)); q("sub", (1:7) - 1:3); q("div", (1:7) / 1:2)
q("pow", (1:7)^(1:2)); q("mod", (1:7) %% 2:3); q("idiv", (1:7) %/% 2:3); q("short_first", 1:3 + 1:7)
q("eq", (1:5) == (1:2)); q("lt_na", (1:5) < c(3, NA)); q("ge", 1:2 >= 1:5)
q("str_eq", c("a", "b", "c") == c("a", "b")); q("str_lt", c("a", "b", "c") < c("b", "a"))
q("fac_eq", factor(c("a", "b", "c")) == c("a", "b"))
q("and", c(TRUE, FALSE, TRUE) & c(TRUE, FALSE)); q("or", c(TRUE, FALSE, TRUE) | c(FALSE, NA))
q("and_even", c(TRUE, FALSE, TRUE, FALSE) & c(TRUE, FALSE)); q("int_and", 0:2 & TRUE); q("nan_and", NaN & TRUE)
s <- c(a = 1, b = 2, c = 3) + 1:2; q("names", names(s)); q("named", s)

w("w_add", 1:5 + 1:2); w("w_fits", 1:4 + 1:2); w("w_eq", 1:5 == 1:2); w("w_and", c(TRUE, TRUE, NA) & c(TRUE, FALSE))
w("w_str", c("a", "b", "c") == c("a", "b")); w("w_empty", 1:3 + numeric(0))
add <- function(x, y) x + y; w("w_closure", add(c(1, 2, 3), c(1, 2))); q("closure", add(c(1, 2, 3), c(1, 2)))
dist2 <- function(x, y) sum((x - y)^2); q("reduce", dist2(c(1, 2, 3, 4, 5), c(1, 2))); w("w_reduce", dist2(c(1, 2, 3), c(1, 2)))
q("in_sapply", sapply(1:3, function(i) sum((1:5) * (i:(i + 1))))); w("w_sapply", sapply(1:3, function(i) sum(1:5 + 1:2)))
q("quiet", suppressWarnings(1:5 + 1:2))
x <- (1:200) + 0.5; q("long", sum(x * c(1, 2, 3))); q("long_na", sum(is.na(x + c(1, NA, 3))))

m <- matrix(1:6, 2); b <- m > 2
q("m_add", m + 1:4); q("m_dim", dim(m + 1:4)); q("m_rev", 1:4 * m); q("m_mod", m %% 1:4); q("m_eq", m == 1:4)
q("m_eq_dim", dim(m == 1:4)); q("m_and", m & c(TRUE, FALSE, TRUE, TRUE)); q("m_lgl", b + 1:4); q("m_or", b | c(FALSE, TRUE, FALSE, FALSE))
w("w_m", m + 1:4); w("w_m_eq", m == 1:4)
q("m_long", m + 1:7); q("m_long12", m + 1:12); q("m_eq_long", m == 1:7); q("b_long", b + 1:7); q("b_or_long", b | rep(TRUE, 7))
q("m_shape", m + t(m)); q("m_shape_eq", m == t(m)); q("m_shape_and", m & t(m)); q("m_shape_mod", m %% t(m)); q("b_shape", b == matrix(b, 3))
q("m_none", length(m + numeric(0))); q("m_eq_none", length(m == numeric(0)))
o <- matrix(5, 1, 1); q("one", o + 1:3); q("one_dim", is.null(dim(o + 1:3))); w("w_one", o * 1:3); q("one_eq", o == 1:3); q("one_scalar", dim(o + 1))
q("null_add", length(NULL + 1:3)); q("null_eq", length(NULL == 1)); q("null_and", length(NULL & TRUE))

d <- as.Date("2024-01-01") + 0:4
q("date_add", format(d + 1:2)); w("w_date", d + 1:2); q("date_eq", d == d[1:2]); q("date_sub", as.numeric(d - d[1:2]))

q("pmax", pmax(1:5, 1:2)); q("pmin", pmin(1:5, c(3, 2))); w("w_pmax", pmax(1:5, 1:2)); q("pmax_none", length(pmax(1:3, numeric(0))))

q("set", { x <- 1:5; x[1:5] <- 1:2; x }); q("set_all", { x <- 1:5; x[] <- 1:2; x }); w("w_set", { x <- 1:3; x[1:3] <- 1:2 })
w("w_set_mask", { x <- 1:3; x[c(TRUE, FALSE, TRUE)] <- 1:3 }); w("w_set_fits", { x <- 1:4; x[1:4] <- 1:2 }); w("w_set_list", { x <- list(1, 2, 3); x[1:3] <- list(1, 2) })
q("set_m", { z <- m; z[1:3] <- 1:2; z }); q("set_row", { z <- m; z[1, ] <- 1:2; z }); q("set_col", { z <- m; z[, 1] <- 9:8; z })
kv("kept", { x <- 1:3; tryCatch(x[1:3] <- 7:8, warning = function(z) NULL); x })

q("df_even", data.frame(a = 1:4, b = 1:2)$b); q("df_odd", data.frame(a = 1:3, b = 1:2)); q("df_three", data.frame(a = 1:6, b = 1:3, c = 1:4)); q("df_none", data.frame(a = 1:3, b = numeric(0)))
q("col_even", { d <- data.frame(a = 1:4); d$b <- 1:2; d$b }); q("col_odd", { d <- data.frame(a = 1:3); d$b <- 1:2; d$b })
q("col_long", { d <- data.frame(a = 1:3); d[["b"]] <- 1:4; d$b }); q("col_none", { d <- data.frame(a = 1:3); d$b <- numeric(0); d$b })
q("col_index", { d <- data.frame(a = 1:4); d["b"] <- 1:3; d$b }); q("col_date", { d <- data.frame(a = 1:4); d$t <- as.Date("2024-01-01") + 0:1; format(d$t) })
q("cols_share", { d <- data.frame(a = 1:4, b = 1:4); d[c("a", "b")] <- 1:8; c(d$a, d$b) }); q("cols_short", { d <- data.frame(a = 1:4, b = 1:4); d[c("a", "b")] <- 0:1; c(d$a, d$b) })
q("rows_odd", { d <- data.frame(a = 1:4, b = 0); d[1:3, "b"] <- 1:2; d$b }); q("rows_even", { d <- data.frame(a = 1:4, b = 0); d[1:2, "b"] <- 5; d$b })
q("cells_odd", { d <- data.frame(a = 1:3, b = 1:3); d[, 1:2] <- 1:4; d$b }); q("cells_even", { d <- data.frame(a = 1:3, b = 1:3); d[, 1:2] <- 1:2; c(d$a, d$b) })
