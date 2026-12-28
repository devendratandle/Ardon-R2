# A table of any number of dimensions as a data frame.
T <- as.data.frame(Titanic); dim(T); head(T, 5); tail(T, 2); str(T)
sum(T$Freq); class(T$Class); levels(T$Age)
as.data.frame(HairEyeColor)[c(1, 17, 32), ]
as.data.frame(UCBAdmissions, responseName = "n")[1:3, ]
data.frame(UCBAdmissions)[24, ]
as.data.frame(table(mtcars$cyl))
as.data.frame(table(mtcars$cyl, mtcars$gear))
as.data.frame(table(cyl = mtcars$cyl, gear = mtcars$gear), responseName = "cars")[1:2, ]
as.data.frame(table(g = c("b", "a", "b")), stringsAsFactors = FALSE)$g
data.frame(table(x = c(1, 1, 2)))
data.frame(id = 1:32, Titanic)[c(1, 32), ]
aggregate(Freq ~ Survived, data = as.data.frame(Titanic), FUN = sum)
tapply(T$Freq, T$Sex, sum)
a <- array(1:8, c(2, 2, 2)); as.data.frame(a)
as.data.frame(table(g = c("b", "a", "b")) / 4)
as.data.frame(table(g = c("b", "a", "b"), h = c(1, 1, 2)) / 4)
b <- array(1:12, c(2, 3, 2), dimnames = list(NULL, c("x", "y", "z"), c("p", "q"))); as.data.frame(b); data.frame(b); data.frame(k = 1:2, a)
str(data.frame(f = factor(c("lo", "mid", "high"), levels = c("lo", "mid", "high"), ordered = TRUE), g = factor(c("a", "b", "c")), h = factor(1:3)))
str(iris); str(mtcars[1:2]); str(warpbreaks); str(infert$education)
