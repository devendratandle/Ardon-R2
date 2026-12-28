if (file.exists("C:/R/R-4.6.2/library/rpart/DESCRIPTION") && !exists("randomForest")) library(rpart)
rpart(Species ~ ., data = iris)
rpart(mpg ~ ., data = mtcars)
rpart(mpg ~ ., data = mtcars)$cptable[, 1:3]
rpart(case ~ ., data = infert, method = "class", cp = 0.005)
rpart(education ~ age + parity + spontaneous, data = infert, minsplit = 10)
d <- warpbreaks
rpart(breaks ~ wool + tension, data = d, control = rpart.control(minsplit = 6, cp = 0.001))
e <- esoph; e$agegp <- as.character(e$agegp); e$tobgp <- as.character(e$tobgp)
rpart(ncases ~ agegp + alcgp + tobgp, data = e, cp = 0.001)
g <- rpart(weight ~ feed, data = chickwts, cp = 0.0001, minbucket = 3); g
as.numeric(predict(g, chickwts[c(1, 15, 30, 60), ]))
i <- InsectSprays; i$spray <- as.character(i$spray); i$n <- factor(i$count %% 3)
rpart(n ~ spray + count, i, cp = 0.001, minsplit = 5)
a <- airquality; a$Month <- factor(a$Month)
j <- rpart(Temp ~ Month + Day, a, cp = 0.002); j; j$cptable[, 1:3]
k <- rpart(feed ~ weight, data = chickwts)
k$cptable[, 1:3]
k$frame[, 1:5]
