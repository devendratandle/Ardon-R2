# Comparisons, & and |, any and all, and choosing by a logical mask: every
# storage a vector can have, missing values, recycling, short and long.
kv <- function(k, v) cat(k, "=[", paste(v, collapse = "|"), "]\n", sep = "")
q <- function(k, e) { v <- tryCatch(e, warning = function(z) paste("warning:", conditionMessage(z)), error = function(z) paste("error:", conditionMessage(z))); kv(k, v) }
six <- function(k, a, b) { kv(paste0(k, ".eq"), a == b); kv(paste0(k, ".ne"), a != b); kv(paste0(k, ".lt"), a < b); kv(paste0(k, ".gt"), a > b); kv(paste0(k, ".le"), a <= b); kv(paste0(k, ".ge"), a >= b) }
count <- function(k, v) kv(k, c(length(v), sum(v, na.rm = TRUE), sum(is.na(v))))

d <- c(1.5, NA, NaN, Inf, -Inf, 0, 2); i <- c(1L, NA, 3L, 0L, -2L, 0L, 2L); l <- c(TRUE, NA, FALSE, TRUE, FALSE, FALSE, TRUE)
six("dd", d, rev(d)); six("di", d, i); six("ii", i, rev(i)); six("il", i, l); six("dl", d, l); six("ds", d, 1.5); six("sd", 0, d); six("is", i, 0L); six("si", 1, i); six("ls", l, TRUE); six("dna", d, NA); six("inan", i, NaN)
six("calc", d * 2, i + 1L); six("rec", 1:6, c(2, 5)); six("rec2", c(NA, 3), 1:6); six("range", 1:5, 5:1); six("zero", c(-0, 0), 0)
q("odd", 1:5 > 1:2); q("none", length(1:3 > numeric(0))); q("null", length(NULL == 1))
kv("text", c("a", NA, "b") == c("a", "a", "c")); kv("textne", c("a", NA, "b") != c("a", "a", "c")); kv("textrec", c("a", "b", "a", "b") == c("a", "c"))

x <- (1:200000) / 7; y <- rev(x); w <- x; w[c(3, 70000, 200000)] <- NA; n <- 1:200000
count("long.xy", x > y); count("long.x", x <= 9000); count("long.w", w > 100); count("long.ww", w == w); count("long.calc", w * 2 > x); count("long.i", n >= 77777L); count("long.ii", n == rev(n)); count("long.ix", n < x * 7 + 1)
count("long.and", x > 5 & w > 100); count("long.or", x > 20000 | w < 3); count("long.rec", x > c(1, 1e9))
kv("long.pick", sum(x[x > 28000])); kv("long.which", tail(which(w > 28571), 3)); kv("long.pickna", length(w[w > 28571])); kv("long.int", n[n > 199998L])

kv("and", c(TRUE, TRUE, TRUE, FALSE, FALSE, FALSE, NA, NA, NA) & c(TRUE, FALSE, NA)); kv("or", c(TRUE, TRUE, TRUE, FALSE, FALSE, FALSE, NA, NA, NA) | c(TRUE, FALSE, NA)); kv("andnum", 1:3 & c(0, 1, NA)); q("andodd", c(TRUE, TRUE, FALSE) & c(TRUE, FALSE))
kv("any", c(any(NA), any(FALSE, TRUE), any(c(FALSE, NA)), any(c(FALSE, NA), na.rm = TRUE), any(c(NA, TRUE)), any(), any(logical(0)), any(1:2 > 1, NA)))
kv("all", c(all(NA), all(TRUE, FALSE), all(c(TRUE, NA)), all(c(TRUE, NA), na.rm = TRUE), all(c(NA, FALSE)), all(), all(logical(0)), all(1:2 > 0, 5 > 6)))
kv("pow", c(NA, 2, 3)^0); kv("pow1", 1^c(NA, 2)); kv("pown", NA^2); kv("powlong", (c(NA, 1:100)^0)[1:3]); kv("powlong2", (c(NA, 1:100)^2)[1:3])

m <- matrix(c(1, NA, 3, 4, 5, 6), 3, dimnames = list(c("r", "s", "t"), c("p", "q")))
kv("m.dim", dim(m > 2)); kv("m.names", unlist(dimnames(m > 2))); kv("m.which", which(m > 2)); kv("m.arr", as.vector(which(m > 2, arr.ind = TRUE))); kv("m.pick", m[m > 2]); kv("m.pick2", m[!is.na(m) & m > 2])
kv("m.rows", m[c(TRUE, FALSE), ]); kv("m.rowsna", m[c(TRUE, NA, FALSE), ]); kv("m.cols", m[, c(FALSE, TRUE)]); q("m.long", m[c(TRUE, FALSE, TRUE, TRUE), ])
z <- matrix(letters[1:6], 3); kv("z.rows", z[c(TRUE, FALSE), ]); kv("z.rowsna", z[c(NA, TRUE, FALSE), ])

df <- data.frame(a = c(1, 2, NA, 4, 5), b = c("p", "q", "r", "s", "t"), g = factor(c("u", "v", "u", "v", "u")))
fr <- function(k, d) { kv(paste0(k, ".rows"), rownames(d)); for (n in names(d)) kv(paste0(k, ".", n), as.character(d[[n]])) }
fr("rec", df[c(TRUE, FALSE), ]); fr("narow", df[df$a > 1, ]); fr("nas", df[c(NA, TRUE, NA, FALSE, NA), ]); fr("cols", df[, c(FALSE, TRUE, TRUE)]); fr("subset", subset(df, a > 1)); fr("known", df[which(df$a > 1), ])
kv("one", df[df$a > 1, "a"]); kv("oneb", df[c(FALSE, NA), "b"]); kv("one2", df[, c(FALSE, TRUE, FALSE)])
e <- data.frame(a = c(1, 5, 3), b = c(4, 2, 6)); kv("cells", e[e > 2]); kv("cellsdim", dim(e > 2)); kv("cellsna", data.frame(a = c(1, NA), b = 3:4)[data.frame(a = c(1, NA), b = 3:4) > 2])
