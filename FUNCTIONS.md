# Ardon-R2 Function Reference — 649 Built-in Functions and Operators

## Core (113)

Replacement forms, `f(x) <- value`: `names<-` `colnames<-` `rownames<-` `dimnames<-` `dim<-` `attr<-` `class<-` `diag<-` `contrasts<-`.
```
seq(from,to,by=)   Regular sequence; also seq(along=x), seq_len(n)
rep(x,times=,each=)   Repeat a vector
rev(x)             Reverse a vector
sort(x,decreasing=)   Sort a vector
unique(x)          Distinct values, first occurrence order
which(x)           Indices where a logical vector is TRUE
which.max(x) / which.min(x)   Index of the first maximum / minimum
all(x) / any(x)    TRUE if all / any elements are TRUE (na.rm= honoured)
isTRUE(x) / isFALSE(x)   TRUE only for a length-1, non-NA logical of that value
nrow(x) / ncol(x)  Row / column count of a matrix or data frame
dimnames(x)        Row and column names of a matrix, data frame or anova table, as a list
row(x)              Matrix of row indices, the shape of x
col(x)              Matrix of column indices, the shape of x
rowSums(x) / colSums(x)     Row / column totals of a matrix
rowMeans(x) / colMeans(x)   Row / column means
t(x)               Matrix transpose
exists(name)       TRUE if a variable of that name is defined
assign(name, v)    Set the variable called name to v (envir = to set elsewhere)
get(name)          The value of that name: a variable, a builtin or an operator (get("+"))
I(x)               x as it is; in a model formula, I(wt^2) is arithmetic
ls()               Names of objects in the current environment
rm(x)              Remove objects from the environment
stop(msg)          Raise an error (caught by tryCatch)
warning(msg)       Raise a warning
message(msg)       Print a message to the console (stderr in R)
as.data.frame(x)   Coerce a matrix or list to a data frame
as.single(x) / is.single(x)   Single-precision marker (R compatibility; values stay double)
c(...)              Create vector: c(1,2,3)
isTRUE(x)/isFALSE(x) Test for a length-1 logical TRUE/FALSE
identical(a,b)      Exact (type-strict) equality
all.equal(a,b)      Near-equality (numeric tolerance) — TRUE or a diff message
diag(x)             Matrix diagonal / diagonal matrix / k×k identity
diag(x) <- value    Replace a matrix's main diagonal (length 1 or min(nrow, ncol))
length(x)           Length of vector
print(x)            Print value
cat(...)            Print without newline
clear() / cls()     Clear the console (GUI buffer / terminal)
View(x, title)      Open a data frame, matrix or vector in the GUI's data viewer (prints x in the CLI)
typeof(x)           Type name: "numeric", "character", etc.
class(x)            Class of object
class(x) <- value   Set the class vector; NULL removes it
oldClass(x)         The class attribute only, NULL for an implicit class
unclass(x)          x without its class; a classed result becomes a list
list(...)           Create named list
data.frame(...)     Create data frame: data.frame(x=1:3, y=c("a","b","c"))
matrix(data,nrow,ncol) Create matrix
array(data,dim,dimnames) Array: two dims give a matrix, others a vector with dim (data recycled)
as.numeric(x)       Convert to numeric
as.character(x)     Convert to character
as.integer(x)       Convert to integer
as.logical(x)       Convert to logical
as.factor(x)        Convert to factor
is.na(x)            Test for NA (TRUE for NaN too, as in R)
is.nan(x)           Test for NaN (FALSE for NA)
is.infinite(x)      Test for Inf/-Inf
is.finite(x)        Test for finite values (NA/NaN/Inf are FALSE)
is.numeric(x)       Test if numeric
is.integer(x)       Test if integer (a matrix stores doubles, so FALSE for one)
is.character(x)     Test if character
is.logical(x)       Test if logical
is.null(x)          Test if NULL
is.data.frame(x)    Test if data.frame
is.factor(x)        Test if factor
is.ordered(x)       Test if ordered factor
is.matrix(x)        Test if matrix
TRUE/FALSE/T/F      Logical constants
NA                  Missing value
NULL                Null value
seq_len(n)          1:n (length-safe; empty when n=0)
seq_along(x)        1:length(x)
unlist(x,recursive=TRUE,use.names=TRUE) Flatten a list: highest leaf type, factors combine, names as R (a.b, a1 a2)
setNames(x,nm)      Return x with names set
unname(x)           Return x without names and dimnames
append(x,vals,after) Insert values into a vector
invisible(x)        Return x without auto-printing
local(expr)         Evaluate expr in a fresh local environment
missing(arg)        TRUE if the parameter was not supplied in the call
switch(expr,...)    Select a branch by name or position
with(data,expr)     Evaluate expr in data's column/element scope
stopifnot(...)      Error unless all arguments are TRUE
attr(x,which)       Get one attribute (names/class/dim/custom)
attr(x,which) <- value  Set one attribute; NULL removes it
attributes(x)       Get all attributes as a named list
structure(x,...)    Return x with attributes set (class=, names=, dim=, …)
inherits(x,what)    TRUE if `what` is in class(x)
format(x,nsmall=)   Format values as character
numeric(n)          Zero numeric vector of length n
integer(n)          Zero integer vector
character(n)        Empty-string vector
logical(n)          FALSE vector
as.matrix(x)        Coerce data.frame/vector to a matrix (text if any column is text)
dim(x) <- c(r,c)    Lay a vector out as a matrix; NULL undoes it
dimnames(x) <- list(r,c)  Name the rows and columns of a matrix
noquote(x)          Text that prints without quotes
anyNA(x)            TRUE if x holds a missing value
as.vector(x)        Strip attributes to a plain vector
as.list(x)          Coerce to a list (df → list of columns)
is.function(x)      Test if a function (closure)
is.list(x)          Test if a list
is.vector(x)        Test if an atomic vector
is.element(el,set)  el %in% set
match(x,table,nomatch=NA) First positions of x in table (hashed; NA matches NA), as R
tryCatch(expr,error=,finally=)  Function-form error handling
tryCatch(expr,error=,finally=)  Function-form error handling; the handler gets a condition (e$message)
try(expr, silent=FALSE)
                    R's try: the value, or on an error an invisible "try-error" string with attr "condition"; try { } catch (e) { } is R2's own syntax
conditionMessage(c) The message of a condition from tryCatch or try
conditionCall(c)    The call of a condition: NULL, as R2 records none
match.arg(arg,choices)  Match arg against choices (exact / unique prefix)
nargs()             Number of arguments the enclosing call received
```

## Math (59)
```
abs(x)      Absolute value          sqrt(x)     Square root
round(x,n)  Round to n digits       log(x)      Natural log
exp(x)      Exponential             ceiling(x)  Round up
floor(x)    Round down              cumsum(x)   Cumulative sum
cumprod(x)  Cumulative product      cummax(x)   Cumulative max
cummin(x)   Cumulative min          diff(x)     Differences
prod(x)     Product of all          range(x)    Min and max
max(x)      Maximum                 min(x)      Minimum
sum(x)      Sum of all              sign(x)     Sign (-1,0,1)
signif(x,d) Round to d significant figures
pmin(...)   Parallel (element-wise) minimum of several vectors
pmax(...)   Parallel (element-wise) maximum
factorial(x) x!  (via gamma)        gamma(x)    Γ(x)
lgamma(x)   log Γ(x)                beta(a,b)   Beta function
choose(n,k) Binomial coefficient    combn(x,m)  m-combinations → matrix
trunc(x)    Truncate toward zero    log2(x)     Base-2 log
log10(x)    Base-10 log             log1p(x)    log(1+x), accurate near 0
expm1(x)    exp(x)-1, accurate near 0
sin(x)      Sine (radians)          cos(x)      Cosine
tan(x)      Tangent                 asin(x)     Arcsine
acos(x)     Arccosine               atan(x)     Arctangent
atan2(y,x)  Two-argument arctangent, quadrant-aware
sinh(x)     Hyperbolic sine         cosh(x)     Hyperbolic cosine
tanh(x)     Hyperbolic tangent
asinh(x)    Inverse hyperbolic sine
acosh(x)    Inverse hyperbolic cosine
atanh(x)    Inverse hyperbolic tangent
cospi(x)    cos(pi*x), exact at halves
sinpi(x)    sin(pi*x), exact at halves
tanpi(x)    tan(pi*x), exact at quarters
digamma(x)  psi(x) = d/dx lgamma(x)
trigamma(x) psi'(x), the derivative of digamma
lbeta(a,b)  log Beta(a,b)
lchoose(n,k) log |choose(n,k)|
lfactorial(x) log(x!) = lgamma(x+1)
suppressWarnings(expr)  Evaluate expr, dropping the warnings it raises
suppressMessages(expr)  Evaluate expr with message() silenced
crossprod(x,y)  t(x) %*% y without forming the transpose (y defaults to x)
outer(x,y,FUN)  Outer product matrix; FUN defaults to "*", any binary function works
tensor(data,shape=)  n-dimensional array constructor
uniroot(f,interval,...)  Root of f by Brent's method, as R (→ $root, $f.root, $iter, $estim.prec)
integrate(f,lower,upper,...) Adaptive QUADPACK integral (dqags/dqagi, infinite limits) as R (→ $value, $abs.error)
optimize(f,interval,...) Minimum (maximum = TRUE: maximum) of f by Brent's method, as R (→ $minimum, $objective)
optim(par,fn,gr,...)     General optimiser as R: Nelder-Mead (default), BFGS, CG, L-BFGS-B (lower=, upper=), SANN, Brent; control list, hessian=TRUE (→ $par, $value, $counts, $convergence)
optimHess(par,fn,gr,...) Numerical Hessian as R's optimHess (central differences of the gradient)
nlm(f,p,...)             Newton-type minimiser as R (UNCMIN line search, BFGS factor updates; gradient attr used) (→ $minimum, $estimate, $gradient, $code, $iterations)
nlminb(start,objective,...) PORT minimiser as R (D. Gay; gradient=, hessian=, lower=, upper=, scale=, control=list(eval.max, iter.max, trace, abs.tol, rel.tol, x.tol, ...)) (→ $par, $objective, $convergence, $iterations, $evaluations, $message)
```

## Statistics (148)
```
cov(x,y)    Sample covariance (errors on unequal lengths, as R)
dbinom(x,size,prob) / pbinom(q,size,prob)   Binomial density / CDF
dpois(x,lambda) / ppois(q,lambda)           Poisson density / CDF
dexp(x,rate) / pexp(q,rate) / qexp(p,rate)  Exponential density / CDF / quantile
dchisq(x,df) / pchisq(q,df) / qchisq(p,df)  Chi-squared density / CDF / quantile
dgamma(x,shape,rate,scale) / pgamma(q,shape,rate,scale) / qgamma(p,shape,rate,scale)  Gamma density / CDF / quantile
rgamma(n,shape,rate,scale)   Random gamma variates
dbeta(x,shape1,shape2) / pbeta(q,shape1,shape2) / qbeta(p,shape1,shape2)  Beta density / CDF / quantile
rbeta(n,shape1,shape2)       Random beta variates
df(x,df1,df2)                 F density
rchisq(n,df) / rt(n,df)       Random chi-squared / Student-t variates
dunif(x,min,max) / punif(q,min,max) / qunif(p,min,max)  Uniform density / CDF / quantile
dweibull(x,shape,scale) / pweibull(q,shape,scale) / qweibull(p,shape,scale)  Weibull density / CDF / quantile
rweibull(n,shape,scale)       Random Weibull variates
dlnorm(x,meanlog,sdlog) / plnorm(q,meanlog,sdlog) / qlnorm(p,meanlog,sdlog)  Lognormal density / CDF / quantile
rlnorm(n,meanlog,sdlog)       Random lognormal variates
dcauchy(x,location,scale) / pcauchy(q,location,scale) / qcauchy(p,location,scale)  Cauchy density / CDF / quantile
rcauchy(n,location,scale)     Random Cauchy variates
dlogis(x,location,scale) / plogis(q,location,scale) / qlogis(p,location,scale)  Logistic density / CDF / quantile
rlogis(n,location,scale)      Random logistic variates
dgeom(x,prob) / pgeom(q,prob) / qgeom(p,prob)  Geometric density / CDF / quantile
rgeom(n,prob)                 Random geometric variates
dnbinom(x,size,prob,mu) / pnbinom(q,size,prob,mu) / qnbinom(p,size,prob,mu)  Negative binomial density / CDF / quantile
rnbinom(n,size,prob,mu)       Random negative binomial variates
dhyper(x,m,n,k) / phyper(q,m,n,k) / qhyper(p,m,n,k)  Hypergeometric density / CDF / quantile
rhyper(nn,m,n,k)              Random hypergeometric variates
dt(x,df) / pt(q,df) / qt(p,df)              Student-t density / CDF / quantile
binomial() / poisson() / gaussian()         glm family objects (family= argument)
mean(x, trim=0)  Arithmetic mean, trimmed at each end
weighted.mean(x, w)   Weighted arithmetic mean
IQR(x)             Interquartile range, Q3 - Q1
sd(x)           Standard deviation
var(x)          Variance
cor(x,y)        Correlation
median(x)       Median
quantile(x, probs, na.rm=, names=TRUE, type=7)  Quantiles, named by probability
lm(y~x,data)    Linear regression
glm(y~x,data,family) Generalized linear model. binomial: y in [0, 1], or a factor (first level 0, the rest 1)
aov(y~x,data)   Analysis of variance; Error(subject) for repeated measures
                Repeated measures:
                  aov(y ~ x + Error(subject), data=df)
                  aov(y ~ x + Error(subject/treatment), data=df)
                Multi-stratum output matching R's summary(aov).
                Bit-identical to R's output when R uses factor(subject).
anova(model,...) ANOVA or deviance table of a model, or a comparison of several
t.test(x, y=NULL, alternative="two.sided", mu=0, paired=FALSE, var.equal=FALSE, conf.level=0.95)  T-test, paired and unpaired forms
                One-sample:    t.test(x, mu=0)
                Two-sample:    t.test(x, y)
                Welch:         t.test(x, y) [default for unpooled]
                Paired:        t.test(x, y, paired=TRUE)
                Formula:       t.test(y ~ group, data=df)
                Paired w/ id:  t.test(y ~ group, id=subj, paired=TRUE)
                R2 extensions (not supported by R itself):
                  t.test(y ~ group + Error(subject), paired=TRUE, data=df)
                  t.test(y ~ Error(subject), paired=TRUE, data=df)
                    (pairs each subject's 2 obs by row order)
chisq.test(x, y=NULL, correct=TRUE, p, rescale.p=FALSE)  Chi-squared test of a table or of given probabilities; $expected, $residuals, $stdres
fisher.test(x, y=NULL, or=1, alternative="two.sided", conf.int=TRUE, conf.level=0.95)  Fisher's exact test of a table of any size; the odds ratio of a 2 x 2 one
mcnemar.test(x, y=NULL, correct=TRUE)  McNemar's test of a paired table
mantelhaen.test(x, y=NULL, z=NULL, alternative="two.sided", correct=TRUE, exact=FALSE, conf.level=0.95)  Cochran-Mantel-Haenszel test of two factors within strata
binom.test(x, n, p=0.5, alternative="two.sided", conf.level=0.95)  Exact test of a proportion
prop.test(x, n, p=NULL, alternative="two.sided", conf.level=0.95, correct=TRUE)  Test of one or more proportions
prop.trend.test(x, n, score)  Test for a trend in proportions
poisson.test(x, T=1, r=1, alternative="two.sided", conf.level=0.95)  Exact test of a rate, or of the ratio of two
wilcox.test(x, y=NULL, alternative="two.sided", mu=0, paired=FALSE, exact=NULL, correct=TRUE, conf.int=FALSE, conf.level=0.95)  Wilcoxon rank sum and signed rank tests; also wilcox.test(y ~ g, data=df)
kruskal.test(x, g)  Kruskal-Wallis rank sum test of k groups; also kruskal.test(y ~ g, data=df)
friedman.test(y, groups, blocks)  Friedman rank sum test; also friedman.test(y ~ g | block, data=df)
quade.test(y, groups, blocks)  Quade test for unreplicated blocks; also quade.test(y ~ g | block, data=df)
var.test(x, y, ratio=1, alternative="two.sided", conf.level=0.95)  F test of two variances; also var.test(y ~ g, data=df)
bartlett.test(x, g)  Bartlett's test of equal variances; also bartlett.test(y ~ g, data=df)
fligner.test(x, g)  Fligner-Killeen test of equal variances; also fligner.test(y ~ g, data=df)
mood.test(x, y, alternative="two.sided")  Mood's test of scale; also mood.test(y ~ g, data=df)
ansari.test(x, y, alternative="two.sided", exact=NULL)  Ansari-Bradley test of scale; also ansari.test(y ~ g, data=df)
oneway.test(formula, data, var.equal=FALSE)  Welch's test of equal means of k groups
ks.test(x, y, alternative="two.sided", exact=NULL)  Kolmogorov-Smirnov test of two samples, or of one against a distribution: ks.test(x, "pnorm", 3, 2)
shapiro.test(x)  Shapiro-Wilk test of normality
cor.test(x, y, alternative="two.sided", method="pearson", exact=NULL, conf.level=0.95, continuity=FALSE)  Test of a correlation (pearson, kendall, spearman); also cor.test(~ x + y, data=df)
Box.test(x, lag=1, type="Box-Pierce", fitdf=0)  Box-Pierce or Ljung-Box test of autocorrelation
PP.test(x, lshort=TRUE)  Phillips-Perron unit root test
p.adjust(p, method="holm", n=length(p))  p-values adjusted for several comparisons: holm, hochberg, hommel, bonferroni, BH, BY, fdr, none
pairwise.t.test(x, g, p.adjust.method="holm", pool.sd=!paired, paired=FALSE, alternative="two.sided")  t tests of every pair of groups, adjusted
pairwise.wilcox.test(x, g, p.adjust.method="holm", paired=FALSE)  Wilcoxon tests of every pair of groups, adjusted
pairwise.prop.test(x, n, p.adjust.method="holm")  Tests of every pair of proportions, adjusted
roc(response, predictor, levels, direction="auto")  ROC curve and the area under it; also roc(y ~ score, data=df); plot() draws it
auc(response, predictor)  Area under the ROC curve; also auc(roc)
ci.auc(response, conf.level=0.95)  DeLong's confidence interval of the area; takes roc() or response, predictor
coords(roc, x="best")  Threshold, specificity and sensitivity: the best (Youden), all, or at given thresholds
roc.test(roc1, roc2, paired, alternative="two.sided")  DeLong's test of two areas
dist(x, method="euclidean", diag=FALSE, upper=FALSE, p=2)  Distances between rows: euclidean, maximum, manhattan, canberra, binary, minkowski
as.dist(m, diag=FALSE, upper=FALSE)  Distances from a square matrix, e.g. as.dist(1 - cor(x))
hclust(d, method="complete", members=NULL)  Hierarchical clustering: ward.D, ward.D2, single, complete, average, mcquitty, median, centroid; plot() draws the dendrogram
cutree(tree, k=NULL, h=NULL)  Clusters of an hclust() tree, by number or by height
cophenetic(x)  The height at which each pair joins in an hclust() tree
rect.hclust(tree, k, border="red")  Boxes round k clusters of a drawn dendrogram
TukeyHSD(x, which, ordered=FALSE, conf.level=0.95)  Tukey's honest significant differences between the means of each factor of an aov() fit
PostHocTest(x, which, method="hsd", conf.level=0.95)  Every pair of means of an aov() fit: hsd, bonferroni, lsd, scheffe, newmankeuls or duncan
ScheffeTest(x, which, contrasts, conf.level=0.95)  Scheffe's test of every pair of means of an aov() fit, or of the contrasts in the columns of a matrix
DunnettTest(x, g, control, conf.level=0.95, alternative="two.sided")  Each group against a control; also DunnettTest(y ~ g, data=df, control="A")
DunnTest(x, g, method="holm", alternative="two.sided")  Pairs of mean ranks after kruskal.test; also DunnTest(y ~ g, data=df)
GamesHowellTest(x, g, conf.level=0.95)  Pairs of means when the variances differ; also GamesHowellTest(y ~ g, data=df)
cld(object, level=0.05, decreasing=FALSE)  Letters for the groups of a post-hoc test: groups that share one do not differ
ptukey(q, nmeans, df, nranges=1, lower.tail=TRUE, log.p=FALSE)  Distribution of the studentized range
qtukey(p, nmeans, df, nranges=1, lower.tail=TRUE, log.p=FALSE)  Quantiles of the studentized range
power.t.test(n=NULL, delta=NULL, sd=1, sig.level=0.05, power=NULL, type="two.sample", alternative="two.sided", strict=FALSE)  Power or sample size of a t test: leave out the one to find
power.prop.test(n=NULL, p1=NULL, p2=NULL, sig.level=0.05, power=NULL, alternative="two.sided", strict=FALSE)  Power or sample size of a test of two proportions
power.anova.test(groups=NULL, n=NULL, between.var=NULL, within.var=NULL, sig.level=0.05, power=NULL)  Power or sample size of a one-way analysis of variance
hotelling.test  Multivariate Hotelling's T²
                One-sample:    hotelling.test(X)
                With null mu:  hotelling.test(X, mu=c(0,0,0))
                Two-sample:    hotelling.test(X, Y)
                Paired/RM:     hotelling.test(X, Y, paired=TRUE)
                X and Y are n×p matrices of multivariate observations.
                Returns T², F, df, p-value.
manova(formula,data) Multivariate ANOVA
                LHS is a multivariate response (use cbind):
                  manova(cbind(y1, y2, y3) ~ group, data=df)
                Reports four classical statistics:
                  Wilks' Lambda (with Rao F-approximation + p-value)
                  Pillai's trace
                  Hotelling-Lawley trace
                  Roy's largest root
                Returns TypeInstance with all four + eigenvalues vector.
confint(model, level=0.95)  Coefficient confidence intervals as a p x 2 matrix (t quantile for lm, normal for glm)
rnorm(n)        Random normal
runif(n)        Random uniform
rbinom(n,size,prob) Random binomial (R's numbers after set.seed)
rpois(n,lambda) Random Poisson (R's numbers after set.seed)
dnorm(x)        Normal density
pnorm(x)        Normal CDF
qnorm(p)        Normal quantile
set.seed(n)     Set random seed
sample(x,n)     Random sample
mad(x, center, constant=1.4826, na.rm=)  Median absolute deviation
fivenum(x, na.rm=TRUE)  Tukey's five-number summary
dexp/pexp/qexp(x, rate=)         Exponential density / CDF / quantile
dbinom/pbinom(x, size, prob)     Binomial pmf / CDF
dpois/ppois(x, lambda)           Poisson pmf / CDF
dt/pt(x, df)                     Student-t density / CDF; pt takes ncp=
dchisq/pchisq(x, df)             Chi-squared density / CDF; pchisq takes ncp=
pf(q, df1, df2)                  F-distribution CDF; pf takes ncp=
qt/qchisq(p, df)                 t / chi-squared quantiles
qf(p, df1, df2)                  F quantile
qbinom(p, size, prob)            Binomial quantile
qpois(p, lambda)                 Poisson quantile
rexp(n, rate)                    Exponential random variates
density(x)                       Gaussian kernel density estimate (list $x/$y)
```

## Dates & Time Series (56)
```
as.Date(s)         Parse a date string → Date (days since 1970-01-01)
as.POSIXct(s)      Parse a date-time string → POSIXct (seconds since epoch)
format(d, fmt)     Render a Date/POSIXct, e.g. format(d,"%Y/%m/%d"); strftime alias
strftime(d, fmt)   Same as format() for dates
Sys.Date()         Current date (class Date)
Sys.time()         Current date-time (class POSIXct; seconds since 1970-01-01 UTC)
format.Date(d,fmt) / format.POSIXct(d,fmt)   Method form of format() for dates
difftime(a,b)      Difference between two dates (Date − Date also works)
as.difftime(tim,units) A time difference of numbers in secs, mins, hours, days or weeks
weekdays(x)         Day of the week of a date or date-time (abbreviate = TRUE: "Sat")
months(x)           Month name of a date or date-time (abbreviate = TRUE: "Mar")
ts(x, start=, frequency=)  Build a regular time series
frequency(x)       Observations per cycle of a ts
start(x)           First time point of a ts, as c(cycle, position)
end(x)             Last time point of a ts
cycle(x)           Position within the cycle for every observation
time(x)            Time of every observation as a numeric vector
tsp(x)             The (start, end, frequency) triple
deltat(x)          Time step between observations (1/frequency)
window(x,start=,end=)   Sub-series between two time points
acf(x, lag.max) / pacf(x, lag.max)   Auto- / partial-autocorrelation
diff(x, lag=, differences=)          Lagged differences
decompose(x)       Classical additive/multiplicative decomposition
lag(x, k)          Shift a series by k observations
is.ts(x)           TRUE for a ts object
is.regular(x)      TRUE when an xts index is evenly spaced
periodicity(x)     Detected spacing of an xts index (daily, weekly, ...)
diff_ts(x,lag=)    Differences of a ts, keeping the ts attributes
xts(x, order.by=)  Irregular time series indexed by Date/POSIXct
index(x)           The time index of an xts
coredata(x)        The values of an xts, index stripped
is.xts(x)          TRUE for an xts object
xts.subset(x,"2024-03")   Rows whose index falls in an ISO date/month/year string
merge.xts(a,b)     Join two xts on their index (outer; NA where absent)
first(x) / last(x)         First / last observation of an xts
na.locf(x)         Forward-fill NAs with the last observation carried forward
to.daily(x)        Aggregate an xts to one row per day (open/high/low/close)
to.weekly(x)       Aggregate to one row per week
to.monthly(x)      Aggregate to one row per month
to.quarterly(x)    Aggregate to one row per quarter
to.yearly(x)       Aggregate to one row per year
apply.daily(x,FUN)     Apply FUN to each day's observations of an xts
apply.weekly(x,FUN)    Apply FUN to each week
apply.monthly(x,FUN)   Apply FUN to each month
apply.quarterly(x,FUN) Apply FUN to each quarter
apply.yearly(x,FUN)    Apply FUN to each year
rollmean(x,k)      Rolling mean over a window of k observations
rollsum(x,k)       Rolling sum
rollsd(x,k)        Rolling standard deviation
rollmax(x,k)       Rolling maximum
rollmin(x,k)       Rolling minimum
tithi(date)        Hindu lunar day: list(tithi 1..30, name, paksha, masa) for a Date
hindu.date(date)   Hindu calendar breakdown of a Date (lunar month, paksha, tithi)
hnc.date(date)     Hindu National Calendar form SSSS-MM-P-TT (Saka year, month, paksha, tithi; "A" marks Adhik Maas)
```

## Machine Learning (55)
```
rpart(y~.,data)         Decision tree (CART)
rpart.control(minsplit=20, minbucket, cp=0.01, maxdepth=30)  When rpart() stops splitting
randomForest(y~., data, ntree=500, mtry, nodesize, importance=FALSE)  Random forest with out-of-bag error; predict(fit, newdata, type="prob")
contr.treatment(n, base=1) / contr.sum(n) / contr.helmert(n) / contr.poly(n, scores) / contr.SAS(n)  Coding matrix of a factor with n levels
contrasts(f)            A factor's coding matrix; contrasts(f) <- "contr.sum", a function or a matrix sets it
C(f, sum)               A factor with its contrasts, inside a formula: lm(y ~ C(g, sum)), C(g, poly, 1)
relevel(f, ref)         The same factor with another first (reference) level
options(contrasts=c("contr.sum","contr.poly"))  Contrasts for unordered and ordered factors from here on; gives the old ones
model.matrix(~a*b, data, contrasts.arg)  The columns of a model, or of a fit
contrast(fit, which, coef, adjust="none", conf.level=0.95)  Planned comparisons of a factor's means after lm() or aov(): coef is weights, a matrix with a column for each contrast or a named list; adjust "bonferroni" or "scheffe"
summary.lm(fit)         The coefficient table of an aov() fit: a t test of each contrast
importance(forest, scale=TRUE)  What shuffling each predictor costs, and what its splits gain
rf(y~.,data,ntrees)     randomForest by its older name (rf(n,df1,df2) with single numbers draws F variates, as in R)
gbm(y~.,data,ntrees)    Gradient boosted trees; predict(fit, newdata, type="prob")
nnet(y~., data, size, decay=0, maxit=100, linout=FALSE, skip=FALSE)  Neural network with one hidden layer; predict(fit, newdata, type="class")
svm(y~., data, kernel="radial", cost=1, gamma, epsilon=0.1)  Support vector machine, for classes or numbers
apriori(data, parameter=list(supp=0.1, conf=0.8, minlen=1, maxlen=10, target="rules"), appearance)  Association rules or frequent item sets, as a data frame
inspect(rules)          Show the rules; sort(rules, by="lift") orders them
kmeans(x,centers)       K-means clustering
knn(train,test,labels,k) K-nearest neighbors
naive.bayes(x,y)        Gaussian naive Bayes
prcomp(x, center=TRUE, scale.=FALSE)
                    Principal component analysis from the SVD of the centred data, as R: sdev, rotation, x (scores), center, scale
svd(x)                  Singular value decomposition (nu = 0, nv = 0: values only)
chol(x)                 Upper Cholesky factor R, t(R) %*% R == x
qr(x, tol)              QR decomposition, R's compact form: $qr, $rank, $qraux, $pivot (R2 picks the routine; LAPACK= is accepted)
is.qr(x)                TRUE for the result of qr()
qr.Q(qr, complete, Dvec) The orthogonal factor Q
qr.R(qr, complete)      The upper-triangular factor R
qr.X(qr, complete, ncol) The original matrix back from a decomposition
qr.coef(qr, y)          Least-squares coefficients, NA for columns left out
qr.qy(qr, y)            Q %*% y
qr.qty(qr, y)           t(Q) %*% y
qr.resid(qr, y)         Residuals of y on the columns
qr.fitted(qr, y, k)     Fitted values of y on the first k columns
qr.solve(a, b, tol)     Solve or least squares by QR; the inverse without b
eigen(x)                Eigenvalue decomposition (symmetric -> dsyev with
                        vectors; non-symmetric -> dgeev; complex spectra
                        expose $imaginary, $vectors = NULL)
solve(a[, b])           Matrix inverse, or solve a x = b
det(a)                  Determinant (LU)
backsolve(r, x, k, upper.tri=TRUE, transpose=FALSE)   Upper-triangular solve
forwardsolve(l, x, k, upper.tri=FALSE, transpose=FALSE) Lower-triangular solve
rcond(a)                Reciprocal 1-norm condition number (exact, via inverse)
kappa(z)                2-norm condition number sigma_max/sigma_min (exact SVD)
mmap.write(x, path)     Write a numeric vector as a packed-f64 file
mmap.col(path)          Open a memory-mapped column (out-of-core, larger
                        than RAM); sum/mean/sd/var/prod/min/max/range/length
                        stream over the mmap with bounded memory.
                        median/quantile use a streaming two-pass histogram
                        (approximate, bounded memory)
mmap.map(path,FUN,out)  Out-of-core scalar map: stream a transform
                        (log/log2/log10/exp/sqrt/abs/square/neg) over an mmap
                        column to a new file (>RAM in → >RAM out)
mmap.csv(file, sep=",") Out-of-core CSV import: stream the file row-by-row
                        and write each NUMERIC column to its own packed-f64
                        sidecar; returns a named list of mmap.col handles
                        (run sum/mean/sd/... on each, larger than RAM)
mmap.lm(data,response,predictors)
                        Out-of-core least squares: accumulate XᵀX and Xᵀy in
                        one streaming pass over the mmap columns, then solve
                        the normal equations. data = mmap.csv list; response
                        and predictors name its columns. Returns named
                        coefficients ((Intercept), predictors…)
scale(x)                Center and scale
cv(x,y,model,k)         K-fold cross-validation
confusion.matrix(pred,actual) Confusion matrix + F1
```

## Data Handling (29)
```
subset(df, cond)   Rows where cond is TRUE; cond may name columns directly (NSE)
transform(df, z = x + y)   Add or overwrite columns from expressions over the frame
list.meta(x)       Shape summary of a list: $lens, $total_work, $homogeneous (for choosing parallel strategy)
head(x,n)           First n rows
tail(x,n)           Last n rows
str(x)              Structure of object
summary(x)          Summary statistics
names(x)            Column names
dim(x)              Dimensions
nrow(x)/ncol(x)     Row/column count
filter(df,mask)     Keep rows where TRUE
select(df,cols)     Keep specified columns
arrange(df,col)     Sort by column
mutate(df,col=val)  Add/modify column
merge(x,y,by)       Join data frames
rbind(x,y)          Stack rows
cbind(x,y)          Stack columns
order(x)            Sorting indices
rank(x)             Ranks
duplicated(x)       Find duplicates
na.omit(x)          Remove NAs
complete.cases(x)   Rows without NAs
ifelse(test,yes,no) Vectorized if
table(x)            Frequency table
factor(x)           Create factor
levels(f)           Factor levels
nlevels(f)          Number of levels
colnames(x)         Column names
rownames(x)         Row names
data(name)          Load built-in dataset
cut(x,breaks)       Bin a numeric into interval factors
split(x,f)          Split a vector into a list grouped by factor f
setdiff(x,y)        Set difference
union(x,y)          Set union
intersect(x,y)      Set intersection
ave(x,g1,g2,...,FUN=) Group-wise statistic broadcast back over x
```

## String Functions (20)
```
gregexpr(pattern,x)   All match positions of a regex in each string
regmatches(x,m)    The matched substrings for positions from regexpr/gregexpr
paste(...,sep)      Concatenate with separator
paste0(...)         Concatenate without separator
toString(x,sep)     Collapse x to one comma-separated string
grep(pat,x)         Find pattern (indices; value=TRUE for the text)
grepl(pat,x)        Find pattern (logical)
gsub(pat,rep,x)     Replace all matches
sub(pat,rep,x)      Replace first match
substr(x,start,end) Substring
strsplit(x,split)   Split strings at a pattern; fixed=TRUE for plain text
nchar(x)            String length
toupper(x)          To uppercase
tolower(x)          To lowercase
trimws(x)           Trim whitespace
startsWith(x,pre)   Starts with prefix
endsWith(x,suf)     Ends with suffix
sprintf(fmt,...)    Formatted string
regexpr(pat,x)      Find match position
substring(x,first,last) Substring (vectorized first/last)
```

## Apply Family (22)
```
mapply(FUN, ...)   Apply FUN element-wise over several vectors in parallel
vapply(x,FUN,FUN.VALUE)   sapply with a declared result type and length
sapply(x,fun)       Apply and simplify
lapply(x,fun)       Apply and return list
apply(x,margin,fun) Apply over matrix margins
tapply(x,idx,fun,...) Apply by groups as R: one factor (vector) or two (matrix); built-in reducers run on the accumulation block
aggregate(x,by,fun) Aggregate by groups; formula form: aggregate(cbind(y1,y2) ~ g1+g2, data=df, FUN)
by(data,INDICES,FUN,...) FUN per group (data rows for a data frame), printed as R prints a "by" object
rowsum(x,group)     Column sums per group as R (rows named by the sorted groups)
do.call(fun,args)   Call function with arg list
Reduce(f,x,init)    Left-fold a binary function over x
Filter(f,x)         Keep elements where f(x) is TRUE
Map(f,...)          Apply f element-wise across vectors → list
Find(f,x,right=FALSE,nomatch=NULL) First (last) element of x where f is TRUE
lengths(x,use.names=TRUE) Length of each element of a list (names kept)
Position(f,x,right=FALSE,nomatch=NA) Index of that element
rapply(object,f,classes="ANY",deflt=NULL,how="unlist") Apply f recursively to the leaves of a list
Vectorize(FUN,vectorize.args,SIMPLIFY=TRUE,USE.NAMES=TRUE) A version of FUN that loops over its arguments, as mapply
.vectorize_call(...) Internal body of a Vectorize()d function
sweep(x,MARGIN,STATS,FUN="-") FUN(x, STATS spread over rows (1) or columns (2)) for a matrix
```

## I/O (21)
```
read.csv(file, header=TRUE, sep=",", check.names=TRUE)   Read a CSV; header names go through make.names (a b -> a.b, 1x -> X1x, duplicates .1/.2) unless check.names=FALSE
make.names(x, unique=FALSE)   R's valid-name rule: X prefix for a bad start, invalid characters to ".", reserved words get "."; unique=TRUE appends .1, .2 to duplicates
read.parquet(file)  Read a Parquet file as a data.frame (pure-Rust via the
                    parquet/arrow crates; reads row-group by row-group so
                    large files import with bounded memory. Numeric types →
                    numeric, boolean → logical, strings → character)
write.csv(x,file)   Write CSV file
read.table(file)    Read delimited file
write.table(x,file) Write delimited file
read.delim(file)    Read tab-delimited
source(file)        Run R2 script
save(..., list=, file=) Save objects under their names (save(file) alone: the session)
load(file)          Restore saved objects under their names, where load is called
file.exists(path)   Check if file exists
tempfile(pattern, fileext=) A file name in the session's temporary folder
tempdir()           The session's temporary folder
list.files(path, pattern, full.names, recursive, ignore.case)   Files in a folder (pattern: regex on the name)
dir(path, ...)      Same as list.files
file.path(...)      Join path parts with "/"
basename(path)      Last part of a path ("DASS.csv")
dirname(path)       Folder part of a path
readLines(path,n=)  Read text file lines into a character vector
writeLines(text,con=) Write a character vector as lines (file or console)
```

## Graphics (42)
```
plot.new()         Start a new, empty plot frame
plot.window(xlim,ylim)   Set the coordinate system of the current frame
dev.new()          Open a new graphics device
dev.cur()          Number of the current device
dev.set(n)         Make device n current
dev.list()         Open device numbers
save.plot(file)    Save the current plot to file (.svg/.png/.pdf by extension)
rgb(r,g,b)         Colour from components in 0..1 → "#RRGGBB"
hsv(h,s,v)         Colour from hue, saturation, value in 0..1
gray(level) / grey(level)   Grey level 0 (black) .. 1 (white)
adjustcolor(col,alpha=)     Add transparency to a colour
rainbow(n)         n evenly spaced hues
heat.colors(n) / terrain.colors(n) / topo.colors(n) / cm.colors(n)   R's standard palettes
plot(x,y)         Scatter/line plot; inline params col=/cex=/pch=/type=/lwd=/las=
hist(x, breaks=, plot=)   Histogram with R's breaks (Sturges + pretty) and counts; returns the "histogram" object ($breaks/$counts/$density/$mids); plot=FALSE draws nothing
pretty(x, n=5)    R's "pretty" breakpoints: about n+1 round values covering range(x)
nclass.Sturges(x) Sturges' number of histogram classes, ceiling(log2(length(x)) + 1)
boxplot(x)        Box-and-whisker
barplot(x)        Bar chart
pairs(df, labels=, cex.labels=)  Scatterplot matrix of a data.frame / matrix; names fit their panels
matplot(x,y)      Plot each matrix column as its own series
pie(x)            Pie chart
curve(expr,from,to) Plot a function/expression in x (add=TRUE to overlay)
lines(x,y)        Add a line (data coords; errors if no plot is open)
points(x,y)       Add points (data coords; col/pch/cex)
abline(a,b)       Add reference line: intercept/slope, abline(h=)/abline(v=),
                  or abline(lm(y~x)) to draw a fitted regression line
text(x,y,labels)  Add text labels at data coordinates (pos=)
title(main=,...)  Add main/sub/xlab/ylab to the current plot
axis(side,at=)    Draw an axis (side 1=bottom,2=left,3=top,4=right)
rect(x1,y1,x2,y2) Draw rectangle(s) in data coordinates
legend(...)       Add legend
pdf(file,w,h)     Open a vector-PDF file device (dev.off() writes it)
png(file,w,h)     Open a raster-PNG file device
svg(file,w,h)     Open a vector-SVG file device
par(...)          Get or set graphical parameters. Supported:
                  col, bg, fg (colours); cex (scale); lwd, lty (lines);
                  pch (point symbol); las (axis-label rotation: 0/1/2/3);
                  mar, oma (margins); mfrow/mfcol (multi-panel grid); new.
                  par() — return all current params as a named list
                  par("col") — return single param
                  par(col="red", lwd=2, las=2) — set; returns previous values
                  par(mfrow=c(2,2)) — enable 2x2 multi-panel layout
                  par(mfcol=c(2,3)) — column-major multi-panel layout
                  oldpar <- par(cex=1.5); par(oldpar)  # save/restore
dev.off()         Close current graphics device (reset to defaults)
dev.view()        Start the built-in HTTP plot viewer and open browser
                  at http://127.0.0.1:8765/ . Two-pane layout: live
                  current plot at top, session gallery below. Click any
                  gallery thumbnail to pin the top pane to that file.
save_plot(path)   Explicitly flush the current device's SVG to a file
```

Supported `par()` parameters: `mfrow`, `mfcol`, `mar`, `oma`, `cex`,
`cex.axis`, `cex.lab`, `cex.main`, `col`, `bg`, `fg`, `lty`, `lwd`,
`pch`, `las`, `new`. Defaults match CRAN R 4.5.x.

## Model Functions (10)
```
lmer(y ~ x + (1|g), data=)   Random-intercept mixed model by profiled REML
plssem(model, data=, seed=) / csem(model, data=)   PLS path model (PLS-SEM, cSEM defaults) with bootstrap
mmap.lm(y, x, ...)  lm over memory-mapped columns (out-of-core; normal equations)
predict(model,newdata)  Predict from model
residuals(model)        Residuals
fitted(model)           Fitted values
coef(model)             Coefficients
nobs(model)             Number of observations the model was fitted to
deviance(model)         Residual deviance (lm/glm)
logLik(model)           Log-likelihood of an lm/glm, with its df (R's logLik)
AIC(model, k=2)         Akaike information criterion: -2 logLik + k df
BIC(model)              Bayesian information criterion: -2 logLik + log(n) df
nobs(model)             Number of observations used in the fit
summary(model)          Model summary (auto-dispatch)
plot(model)             Model diagnostic plot (auto-dispatch)
```

## Performance & Parallelism (11)
```
explain(f)          Report whether closure f JIT-compiles (and to what), or
                    exactly which construct keeps it on the interpreter
explain(x)          For data: size, architecture (SIMD/cores), and whether
                    operations on x will run serial or parallel
mclapply(x, FUN)    Run FUN over x across CPU cores (isolated workers,
                    per-worker reproducible RNG); par.lapply is an alias
par.lapply(x, FUN)  Alias of mclapply
par.sapply(x, FUN)  Parallel sapply — simplifies to vector/matrix
mem.budget("8G")    Set (or with no argument, read) the memory budget in bytes; "512M", "8G" or a number
mem.status()        list(live.bytes, budget.bytes, spills, over.budget)
mem.spill(x, dir=)  Write a numeric vector to a memory-mapped file and return the mapped column
mem.restore(m)      Bring a spilled column back into RAM
gpu.enable(TRUE)    Turn the GPU path on or off; returns the current state
gpu.status()        Adapter name, whether enabled, whether available
gpu.map("relu", x)  Run an elementwise op on the GPU: identity, relu, sigmoid, tanh, exp, scale
```

## System (24)
```
library(pkg)        Load package
detach(pkg)         Unload package
require(pkg)        Try to load package
search()            Search path
help(topic)         Help on topic (also ?topic, ??topic)
version()           Ardon-R2 version info
getwd()             Working directory (forward slashes)
setwd(path)         Change directory; returns the old one invisibly
Sys.time()          Current time
Sys.getenv(var)     Environment variable
Sys.sleep(n)        Pause n seconds
system.time(expr)   Time an expression
proc.time()         The clock, in seconds: subtract two readings for a time
force(x)            Evaluate an argument now
capture.output(...)  Run expressions; return what they print as a character vector
strict() / lenient()   strict: an operator stops when operand lengths do not fit; lenient (default): it recycles and warns, as R
clear() / cls() / clr()   Clear the console
.libPaths()         Package library search directories
.Internal(name, ...)   Call an engine primitive directly (crossprod, matmul, solve, ...)
install.packages(name)   Install an R2 package by name
install.from.github("user/repo")   Install a package from a GitHub repository
install.from.zip(path)   Install from a .zip archive
install.from.dir(path)   Install from a directory of .r2 source
installed.packages()   Data frame of installed packages
uninstall(name)     Remove an installed package
readline(prompt)    Block until stdin line is entered; returns character.
                    Used for interactive prompts in scripts:
                      name <- readline("Your name: ")
                      ans  <- readline("Save as [default.svg]: ")
                      invisible(readline("Press Enter to continue..."))
```

## LLM training & serving (14)
```
llm.new(preset=NULL, dim=128, layers=4, heads=4, kv.heads=heads, ffn=3*dim, vocab=8000, ctx=64, lr=0.003, seed=42)
                    Create a transformer model; returns an integer handle. preset= names a shape R2 was benchmarked at, shape only, no weights: "tiny" 1.3M, "small" 7.2M, "medium" 40M, "large" 125M parameters; a named argument overrides it
llm.train(m, text, steps=50, batch=8, seq=16, report=0, shuffle=FALSE, lr=, wd=, clip=, schedule="constant", warmup=0, min.lr=lr/10, accum=1, device="cpu", checkpoint=NULL, every=steps/10, keep=3, callback=NULL)
                    Train handle m on a text (string or file path), walking through all of it; report= prints every n steps
                    callback= is function(step, loss), called instead of that print on the first and every n-th step; needs report=. It may read the model (llm.inspect, llm.generate, llm.save), not change it; stop() in it ends the run and keeps the weights. On device="gpu" each call first reads the weights back to the CPU
llm.finetune(m, prompts, completions, steps=100, batch=4, seq=64, shuffle=TRUE, ...)
                    Teach what follows each prompt: only completion tokens count in the loss, batches pad to their longest example; takes llm.train's settings, callback= among them
llm.freeze(m, blocks)
                    Stop training every block whose name starts with one of blocks ("tok_embed", "layer.0.", "layer.1.wq"); returns how many are frozen
llm.lora(m, rank=8, alpha=2*rank, targets=c("wq","wk","wv","wo"), seed=42)
                    Freeze the model and add low-rank adapters (LoRA) on those projections; returns how many values now train
llm.save.adapter(m, dir)
                    Write only the adapters: a small file that applies to the model they were trained on
llm.load.adapter(base, adapter, lr=3e-4)
                    The model saved in base with the adapters saved in adapter, as a handle to generate from or keep training; refuses another base
llm.generate(m, prompt, n=32, temperature=0, top.k=0, seed=1)
                    Generate n tokens from a prompt (temperature 0 = greedy)
llm.save(m, dir)    Write weights + tokenizer (safetensors + HuggingFace tokenizer.json)
llm.load(dir, train=FALSE, lr=3e-4)
                    Load a saved model; returns a handle. train=TRUE starts a new run from its weights (fine-tuning), else serving only
llm.resume(dir, base=NULL)
                    Continue a run from the newest checkpoint in dir, exactly; base= is the model it was fine-tuned from, when blocks are frozen; returns a handle
llm.info(m)         Configuration and parameter count of a handle
llm.inspect(m, text, seq=16, batch=8)
                    Gradient and activation summaries on one batch: list(loss, blocks, activations). blocks: block, params, trainable, weight.norm, grad.norm, grad.max, grad.ratio (NA for a frozen block). activations: stage, mean, sd, max.abs, nonfinite
                    Costs one forward and backward pass and that pass's memory per call, nothing otherwise; changes no weight. completions= with prompts as text looks at fine-tuning examples (seq=64, batch=4). Needs a training handle
llm.free(m)         Release a handle's memory
```

## Language / Metaprogramming (11)
```
quote(expr)        Capture an expression unevaluated (a language object)
eval(expr)         Evaluate a language object (e.g. eval(parse(text=...)))
parse(text=)       Parse source text into language object(s)
deparse(expr)      Turn a language object back into source text
as.formula(x)      The formula in a text ("y ~ a + b") or a fitted model; formula(x) is the same
formula(x)         The formula in a text or a fitted model
reformulate(termlabels,response)  A formula from its term names
call(name, ...)    Build an unevaluated call: call("sum",1,2) → sum(1, 2)
as.call(list)      Turn a list (function + args) into a call
body(f)            Body of a user-defined function (a language object)
formals(f)         Formal arguments as a named list (defaults or NULL)
args(f)            Function signature (same formals, NULL body); a builtin shows its arguments and what it does
substitute(expr)   Replace a function's params with the caller's expressions
match.call()       Current call with args matched to formal names
sys.call()         Current call exactly as written
bquote(expr)       Quote expr, splicing in any .(x) evaluated inline
UseMethod("g")     In a generic: call g.<class> of the first argument (S3), else g.default
NextMethod()       In a method: call the next class's method, the default, or the builtin
```
Note: arguments are evaluated eagerly (no lazy promises), so `substitute`
captures the caller's expression for labeling/deparse but the argument must
still be evaluable. See docs/PHASE_L_LANGUAGE_OBJECTS.md.

## Operators (14)
```
<-  =           Assignment
+  -  *  /      Arithmetic
^  %%  %/%      Power, modulo, integer division
%*%             Matrix multiply
%in%            Membership test (x %in% y → logical); any %name% infix works
~               Formula
|>              Pipe
::              Package access
$               Column/field access
==  !=          Equality
<  >  <=  >=    Comparison
&  |  &&  ||    Logical
!               Negation
(               Grouping; "(" is a function too, as in R
```
