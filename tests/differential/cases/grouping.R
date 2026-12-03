# The grouping block: tapply / aggregate / by / rowsum / factor on every
# kind of group, NA rows, empty levels, integer sums; values as R's.
p <- function(key, x) cat(key, "=", paste(format(x, digits = 15), collapse = "_"), "\n", sep = "")
set.seed(4)
x <- rnorm(300, 5); gi <- sample(7, 300, TRUE); gc <- paste0("k", gi); gf <- factor(gc, levels = c(paste0("k", 1:7), "empty"))
gn <- gi / 2
p("t_int", tapply(x, gi, mean)); p("t_chr", tapply(x, gc, sum)); p("t_num", tapply(x, gn, sd))
p("t_fac_empty", tapply(x, gf, max)); p("t_len", tapply(x, gc, length))
p("t_intsum", tapply(gi, gc, sum)); cat("t_intsum_type=", typeof(tapply(gi, gc, sum)), "\n", sep = "")
p("t_names", names(tapply(x, gn, mean)))
xn <- x; xn[c(3, 50)] <- NA; gna <- gc; gna[c(7, 80)] <- NA
p("t_na", tapply(xn, gc, mean)); p("t_narm", tapply(xn, gc, mean, na.rm = TRUE)); p("t_gna", tapply(x, gna, sum))
p("t_user", tapply(x, gc, function(z) z[1] * 2))
m2 <- tapply(x, list(gi, gc == "k1"), sum); p("t2_dim", dim(m2)); p("t2_vals", m2[!is.na(m2)])
df <- data.frame(v = xn, w = gi * 1.5, g = gna, h = gi %% 2)
a <- aggregate(v ~ g, data = df, FUN = mean); p("agg_g", a$g); p("agg_v", a$v)
a2 <- aggregate(cbind(v, w) ~ g + h, data = df, FUN = sum); p("agg2_g", a2$g); p("agg2_h", a2$h); p("agg2_v", a2$v)
a3 <- aggregate(df$w, by = list(df$h, df$g), FUN = median); p("agg3_1", a3$Group.1); p("agg3_x", a3$x)
r <- rowsum(x, gi); p("rowsum", c(r)); p("rowsum_names", rownames(r))
r2 <- rowsum(cbind(x, x * 2), gc); p("rowsum2", c(r2))
f <- factor(gn); p("fac_levels", levels(f)); p("fac_codes", as.integer(f)[1:20])
p("fac_chr", levels(factor(c("b", "a", "B", "A", "a"))))
p("by_vals", unlist(lapply(split(x, gc), mean)))
