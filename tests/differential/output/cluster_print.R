x <- USArrests[1:12, ]
d <- dist(x)
print(d)
print(dist(x[1:4,], method="manhattan", diag=TRUE))
print(dist(matrix(c(1,2,3,4,5,NA),3), upper=TRUE))
hc <- hclust(d, "average")
print(hc)
hc2 <- hclust(dist(USArrests)); hc2
print(hc$merge); print(hc$height); print(hc$order); print(hc$labels); print(hc$method)
print(cutree(hc2, 4)); print(cutree(hc, h = 50)); print(cutree(hc, k = 2:4))
print(cophenetic(hc))
print(table(cutree(hc2, 3)))
