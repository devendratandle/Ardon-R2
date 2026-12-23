# Operators and arithmetic functions on data frames, logical matrices with
# names, and factors in operators.
kv <- function(k, v) cat(k, "=[", paste(v, collapse = "|"), "]\n", sep = "")
fr <- function(k, d) { kv(k, unlist(lapply(d, function(z) format(as.numeric(z), digits = 12)))); kv(paste0(k, ".names"), names(d)); kv(paste0(k, ".rows"), rownames(d)); kv(paste0(k, ".class"), class(d)) }
lm2 <- function(k, m) { kv(k, as.vector(m)); kv(paste0(k, ".dim"), dim(m)); kv(paste0(k, ".cols"), colnames(m)); kv(paste0(k, ".rows"), length(rownames(m))) }
q <- function(k, e) { v <- tryCatch(e, warning = function(z) paste("warning:", conditionMessage(z)), error = function(z) paste("error:", conditionMessage(z))); kv(k, v) }
d <- data.frame(a = 1:3, b = c(4.5, NA, 6)); r <- data.frame(a = 1:2, b = 3:4, row.names = c("x", "y"))
s <- data.frame(n = 1:2, c = c("p", "q"), g = factor(c("u", "v")))

fr("mul", d * 2); fr("rsub", 2 - d); fr("rows", d + 1:3); fr("frames", d + d); fr("pow", d^2); fr("div", d / d); fr("mod", d %% 2); fr("idiv", d %/% 2)
fr("named", r * 2); fr("cols", d * c(1, 10)); fr("cells", d + 1:6); fr("short", d + 1:4); fr("matrix", d + matrix(1:6, 3)); fr("matrix_first", matrix(1:6, 3) - d)
fr("list", d + list(1, 10)); fr("list_cols", r * list(2, c(1, 10))); fr("row_share", r / rowSums(r)); fr("centre", r - r$a); fr("names_dropped", r * c(k = 2))
fr("neg", -d); fr("pos", +d); fr("one_col", r[1] * r[2]); fr("subset", d[2:3, ] * 2); fr("one_row", data.frame(z = 1, y = 2) + 1); fr("scale", (r - 1) / 2)
kv("no_rows", dim(data.frame(a = numeric(0)) * 2)); kv("no_cols", dim(data.frame() * 2)); kv("with_null", dim(d + NULL))
kv("dates", format((data.frame(t = as.Date("2024-01-05")) - 1)$t))
q("unequal", d + r); q("text", d + "a"); q("text_col", s["c"] * 2); q("factor_col", s["g"] * 2)

lm2("gt", d > 2); lm2("gt_named", r > 1); kv("gt_rows", rownames(r > 1)); lm2("eq", d == d); lm2("eq_text", s == "u"); lm2("lt_text", s["c"] < "q"); lm2("and", d & TRUE); lm2("or", r | 0)
lm2("not", !d); lm2("both", (r > 1) & (r < 4)); lm2("neither", !(r > 1)); lm2("eq_na", r == NA); lm2("eq_list", r == list(1, 4)); lm2("none", r > numeric(0)); lm2("sub_gt", d[2:3, ] > 1)
lm2("is_na", is.na(d)); lm2("is_na_mixed", is.na(s)); lm2("is_na_named", is.na(r)); kv("count_na", colSums(is.na(d))); kv("rows_na", rowSums(is.na(d))); kv("mean_na", colMeans(is.na(d))); kv("total_na", sum(is.na(d)))
kv("cs", colSums(r > 1)); kv("cs_names", names(colSums(r > 1))); kv("rs", rowSums(r > 1)); kv("which", which(r > 1)); kv("nrow", nrow(r > 1)); kv("ncol", ncol(r > 1))
kv("pick_row", (r > 1)["y", ]); kv("pick_row_names", names((r > 1)["y", ])); kv("pick_col", (r > 1)[, "b"]); lm2("pick_both", (r > 1)[, 1:2]); lm2("t", t(r > 1)); kv("t_frame", t(r)); kv("t_frame_cols", colnames(t(r)))
kv("as_df", sapply(as.data.frame(r > 1), class)); kv("ifelse", ifelse(is.na(d), 0, 1)); kv("ifelse_cols", colnames(ifelse(is.na(d), 0, 1))); fr("keep_rows", r[rowSums(r > 1) == 2, ])
print(r > 1); m <- matrix(1:4, 2, dimnames = list(c("x", "y"), c("a", "b"))); lm2("m_gt", m > 1); lm2("m_mul", (m > 1) * 1); kv("v_na_names", names(is.na(c(k = 1, j = NA))))

kv("mask", d[d > 2]); kv("mask_text", s[s == "q"]); kv("mask_num", r[r > 1])
fr("set", { e <- r; e[e > 2] <- 0; e }); fr("set_na", { e <- d; e[is.na(e)] <- 0; e }); fr("set_each", { e <- r; e[e > 1] <- c(9, 8, 7); e }); q("set_wrong", { e <- r; e[e > 1] <- c(9, 8); 1 })
kv("set_text", { e <- s[1:2]; e[e == "q"] <- "z"; e$c })

fr("sqrt", sqrt(d)); fr("round", round(r / 3, 2)); fr("signif", signif(r / 3, 2)); fr("abs", abs(-d)); fr("exp", exp(r)); fr("log", log(r)); fr("log_base", log(r, 2)); fr("cumsum", cumsum(r))
kv("sum", sum(r)); kv("sum_more", sum(r, 1)); kv("sum_na", sum(d, na.rm = TRUE)); kv("max", max(r)); kv("max_na", max(d)); kv("range", range(r)); kv("prod", prod(r)); kv("all", all(r > 0)); kv("any", any(d > 5, na.rm = TRUE))
q("sqrt_text", sqrt(s["c"])); q("sum_text", sum(s["c"]))
kv("log2", log(8, 2)); kv("log10", log(1000, 10)); kv("log3", log(c(1, 9, 27), 3)); kv("log_named", log(base = 2, 8)); kv("log_bases", log(4:5, 2:3)); kv("log_sapply", sapply(list(8, 16), log, 2)); lg <- function(x) log(x, 2); kv("log_closure", lg(c(8, 32)))

f <- factor(c("u", "v", "u")); o <- factor(c("lo", "hi", "mid"), levels = c("lo", "mid", "hi"), ordered = TRUE)
q("f_mul", f * 2); kv("f_mul_na", suppressWarnings(f * 2)); q("f_lt", f < "v"); q("f_and", f & TRUE); q("f_neg", -f); q("f_not", !f); kv("f_eq", f == "u")
kv("o_lt", o < "hi"); kv("o_ge", o >= "mid"); kv("o_rev", "mid" > o); kv("o_eq", o == "mid"); kv("o_unknown", o < "zz"); q("o_add", o + 1); kv("o_o", o <= o[c(2, 3, 1)])

fr("cbind", cbind(d * 2, z = 1)); fr("cbind_even", cbind(data.frame(a = 1:4), z = 1:2)); fr("cbind_rows", cbind(r, z = 5:6)); fr("cbind_m", cbind(r, matrix(1:4, 2))); q("cbind_odd", cbind(d, z = 1:2))
