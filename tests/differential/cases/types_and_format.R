# typeof() is the storage type; class() is R's implicit class; sprintf's %a;
# cat()'s separators around empty arguments; summary()'s NA label (R >= 4.6)
n <- matrix(c(1.5, 2), 1)
cat("typeof=", paste(typeof(1), typeof(1L), typeof(n), typeof("a"), typeof(TRUE), typeof(list()),
    typeof(NULL), typeof(sum), typeof(function(x) x), typeof(quote(x)), typeof(quote(f(x))),
    typeof(factor("a")), typeof(data.frame(a = 1)), sep = ","), "\n", sep = "")
cat("class.matrix=", paste(class(n), collapse = ","), "\n", sep = "")
cat("class.builtin=", class(sum), "\n", sep = "")
cat("inherits.array=", inherits(n, "array"), "\n", sep = "")
cat("hex=", paste(sprintf("%a", c(1, 0.1, -2.5, 0, 1e-300, 5e-324, 1e-310, -3e-320, 2^-1022, 1.5, 255, 1e300, 0.75)), collapse = ","), "\n", sep = "")
cat("hex.prec=", sprintf("%.3a|%.0a|%A|%#.0a|%10a|%-12a|%.1a", 1/3, 1.5, 0.1, 1, 1, 2.5, 1.96875), "\n", sep = "")
cat("cat.empty=[", "a", character(0), "b", "]\n", sep = "")
cat("cat.spaces=", "a", character(0), numeric(0), "b", "|", NULL, "c", "\n")
s <- summary(c(1, NA, 3))
cat("summary.names=", paste(names(s), collapse = ","), "\n", sep = "")
