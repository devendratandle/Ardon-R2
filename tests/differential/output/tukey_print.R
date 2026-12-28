w <- warpbreaks
fm1 <- aov(breaks ~ wool + tension, data = w)
print(TukeyHSD(fm1, "tension", ordered = TRUE))
fm2 <- aov(breaks ~ wool * tension, data = w)
print(TukeyHSD(fm2))
u <- w[-c(1,2,3,20,21,40), ]
fm4 <- aov(breaks ~ wool * tension, data = u)
t4 <- TukeyHSD(fm4)
print(round(t4$tension, 3)); print(round(t4$wool, 3))
fm5 <- aov(weight ~ group, data = PlantGrowth)
print(TukeyHSD(fm5, conf.level = 0.9))
print(TukeyHSD(fm5)$group[, "p adj"])
