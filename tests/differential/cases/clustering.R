# dist, hclust and cutree: every measure and linkage, with ties and missing values
b <- function(k, v) cat(k, "=", paste(sprintf("%.10g", as.vector(v)), collapse = ","), "\n", sep = "")
m <- as.matrix(iris[, 1:4]); m[3, 2] <- NA; m[7, ] <- 0; m[8, ] <- 0
for (me in c("euclidean", "maximum", "manhattan", "canberra", "binary", "minkowski")) b(me, sum(dist(m, me, p = 3)))
for (me in c("euclidean", "maximum", "manhattan", "canberra", "binary", "minkowski")) b(paste0("full_", me), dist(m[1:10, ], me, p = 3))
for (me in c("ward.D", "ward.D2", "single", "complete", "average", "mcquitty", "median", "centroid")) {
  h <- hclust(dist(iris[, 1:4]), me)
  b(paste0("merge_", me), h$merge); b(paste0("height_", me), h$height); b(paste0("order_", me), h$order)
  b(paste0("cut_", me), cutree(h, 5)); b(paste0("coph_", me), sum(cophenetic(h)))
}
z <- matrix(rep(1:6, 6), 36); z <- cbind(z, rep(1:6, each = 6))
for (me in c("single", "complete", "average", "ward.D2", "centroid")) { h <- hclust(dist(z), me); b(paste0("tie_", me), h$merge); b(paste0("tieo_", me), h$order) }
b("cor", as.dist(1 - cor(mtcars))); b("arith", dist(m[1:4, ])^2)
b("mem", hclust(dist(m[4:9, ]), "centroid", members = 1:6)$height)
