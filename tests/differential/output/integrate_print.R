integrate(dnorm, -Inf, Inf)
integrate(function(x) 1/sqrt(x), 0, 1)
r <- integrate(sin, 0, pi)
r
print(r)
integrate(function(x) exp(-x^2/2), 0, Inf, rel.tol = 1e-10)
