contr.sum(3); contr.poly(4); contr.treatment(c("lo", "mid", "hi")); contr.helmert(3)
w <- warpbreaks
contrasts(w$tension)
contrasts(w$tension) <- cbind(c(1, -0.5, -0.5), c(0, 1, -1)); contrasts(w$tension)
f <- factor(c("a", "b", "c")); contrasts(f) <- "contr.sum"; g <- f[2:3]; contrasts(g)
relevel(f, ref = "c")
options("contrasts")
str(relevel(warpbreaks$tension, "M"))
