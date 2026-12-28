//! The usage lines args() and printing show for a builtin.



/// The help's usage line and description of a builtin, for one with no
/// signature written below. r2-engine sets it: the help index lives there.
pub(crate) static SIGNATURE_LOOKUP: std::sync::OnceLock<fn(&str) -> Option<(String, String)>> = std::sync::OnceLock::new();

/// Give `args()` and printing the help's usage lines, so a builtin reads
/// `function(name)`, not `function(...)`, in an editor's call hint.
pub fn set_signature_lookup(f: fn(&str) -> Option<(String, String)>) { let _ = SIGNATURE_LOOKUP.set(f); }

/// Return R2-style function signature for built-in functions
pub fn builtin_signature(name: &str) -> String {
    let sig = match name {
        // Statistics
        "lm" => "function(formula, data, subset, weights, na.action,\n    method = \"qr\", model = TRUE, x = FALSE, y = FALSE)\n{\n    # Linear regression via normal equations: beta = (X'X)^-1 X'y\n    # Returns: coefficients, residuals, fitted.values, r.squared,\n    #          adj.r.squared, sigma, std.errors, t.values, p.values\n    .Built-in\n}",
        "glm" => "function(formula, data, family = \"gaussian\", subset, weights)\n{\n    # Generalized linear model (binomial, poisson, gaussian)\n    # Uses IRLS (Iteratively Reweighted Least Squares)\n    # Returns: coefficients, deviance, fitted.values\n    .Built-in\n}",
        "t.test" => "function(x, y = NULL, mu = 0, alternative = \"two.sided\",\n    conf.level = 0.95, paired = FALSE)\n{\n    # Student's t-test (one-sample, two-sample, paired)\n    # Returns: statistic, p.value, conf.int, estimate\n    .Built-in\n}",
        "chisq.test" => "function(x, p = NULL, correct = TRUE)\n{\n    # Chi-squared test\n    # x = vector: goodness-of-fit test\n    # x = matrix: test of independence\n    # correct: Yates' continuity correction for 2x2 tables\n    # Returns: statistic, p.value, parameter (df)\n    .Built-in\n}",
        "aov" => "function(formula, data)\n{\n    # One-way Analysis of Variance\n    # Tests if group means differ significantly\n    # Returns: f.statistic, p.value, ss.between, ss.within\n    .Built-in\n}",
        "anova" => "function(model)\n{\n    # ANOVA table for lm/glm model\n    # Shows: Df, Sum Sq, Mean Sq, F value, Pr(>F)\n    .Built-in\n}",
        "cor.test" => "function(x, y, method = \"pearson\")\n{\n    # Test if correlation is significantly different from zero\n    # Returns: estimate (r), statistic (t), p.value, df\n    .Built-in\n}",
        "shapiro.test" => "function(x)\n{\n    # Shapiro-Wilk test for normality\n    # H0: data is normally distributed\n    # Returns: statistic (W), p.value\n    .Built-in\n}",
        "wilcox.test" => "function(x, y = NULL, mu = 0, alternative = \"two.sided\")\n{\n    # Wilcoxon rank-sum (2-sample) or signed-rank (1-sample) test\n    # Non-parametric alternative to t.test\n    # Returns: statistic, p.value\n    .Built-in\n}",
        "fisher.test" => "function(x)\n{\n    # Fisher's exact test for 2x2 contingency tables\n    # Returns: p.value, estimate (odds ratio)\n    .Built-in\n}",
        // ML
        "rpart" => "function(formula, data, max_depth = 5, min_samples = 5,\n    type = \"auto\")\n{\n    # Decision tree (CART)\n    # Auto-detects classification vs regression\n    # Returns: predictions, tree structure\n    .Built-in\n}",
        "rf" => "function(formula, data, ntrees = 100, max_depth = 10,\n    type = \"classification\")\n{\n    # Random forest (bootstrap aggregation of decision trees)\n    # Returns: predictions, feature importance\n    .Built-in\n}",
        "gbm" => "function(formula, data, ntrees = 100, learning_rate = 0.1,\n    max_depth = 3, subsample = 0.8, loss = \"squared\")\n{\n    # Gradient boosted trees (XGBoost-style)\n    # loss: \"squared\", \"logistic\", \"huber\"\n    # Returns: predictions, importance, train.loss\n    .Built-in\n}",
        "kmeans" => "function(x, centers, iter.max = 100)\n{\n    # K-means clustering\n    # Returns: cluster, centers, withinss, totss, size\n    .Built-in\n}",
        "knn" => "function(train, test, labels, k = 3)\n{\n    # K-nearest neighbors classification\n    # Returns: predicted class labels\n    .Built-in\n}",
        "prcomp" => "function(x, center = TRUE, scale. = FALSE)\n{\n    # Principal Component Analysis\n    # Returns: sdev, eigenvalues, prop.variance\n    .Built-in\n}",
        "naive.bayes" => "function(x, y)\n{\n    # Gaussian Naive Bayes classifier\n    # Returns: classes, priors, means, vars\n    .Built-in\n}",
        // Data
        "read.csv" => "function(file, header = TRUE, sep = \",\")\n{\n    # Read CSV file into data.frame\n    # Handles: quoted fields, NA values, type inference\n    .Built-in\n}",
        "write.csv" => "function(x, file)\n{\n    # Write data.frame to CSV file\n    .Built-in\n}",
        "filter" => "function(df, mask)\n{\n    # Keep rows where mask is TRUE\n    .Built-in\n}",
        "select" => "function(df, ...)\n{\n    # Keep only named columns\n    .Built-in\n}",
        "mutate" => "function(df, ...)\n{\n    # Add or modify columns (named arguments)\n    .Built-in\n}",
        "summary" => "function(object, ...)\n{\n    # Summary statistics — auto-dispatches by class:\n    # numeric:    Min, 1Q, Median, Mean, 3Q, Max\n    # data.frame: per-column summary\n    # lm/glm:     coefficients, std.errors, t, p, R2, F\n    # rpart/rf/gbm: model-specific summary\n    # kmeans:     cluster sizes, within-SS\n    .Built-in\n}",
        "plot" => "function(x, y = NULL, main = \"\", xlab = \"\", ylab = \"\",\n    col = \"steelblue\")\n{\n    # Scatter plot (SVG output)\n    # Auto-dispatches: lm->residuals, gbm->loss curve\n    .Built-in\n}",
        // Core
        "mean" => "function(x, na.rm = FALSE)\n{\n    # Arithmetic mean\n    .Built-in\n}",
        "sd" => "function(x, na.rm = FALSE)\n{\n    # Standard deviation (n-1 denominator)\n    .Built-in\n}",
        "var" => "function(x, na.rm = FALSE)\n{\n    # Variance (n-1 denominator)\n    .Built-in\n}",
        "cor" => "function(x, y)\n{\n    # Pearson correlation coefficient\n    .Built-in\n}",
        "c" => "function(...)\n{\n    # Combine values into a vector\n    .Built-in\n}",
        "print" => "function(x, ...)\n{\n    # Print value to console\n    .Built-in\n}",
        "cat" => "function(..., sep = \" \")\n{\n    # Concatenate and print\n    .Built-in\n}",
        "paste" => "function(..., sep = \" \")\n{\n    # Concatenate strings with separator\n    .Built-in\n}",
        "length" => "function(x)\n{\n    # Length of vector/list\n    .Built-in\n}",
        "head" => "function(x, n = 6)\n{\n    # First n elements/rows\n    .Built-in\n}",
        "tail" => "function(x, n = 6)\n{\n    # Last n elements/rows\n    .Built-in\n}",
        "data.frame" => "function(...)\n{\n    # Create data frame from named vectors\n    .Built-in\n}",
        "matrix" => "function(data, nrow, ncol, byrow = FALSE)\n{\n    # Create matrix (column-major by default)\n    .Built-in\n}",
        _ => return match SIGNATURE_LOOKUP.get().and_then(|f| f(name)).filter(|(s, _)| s.starts_with('(') && s.ends_with(')')) {
            Some((args, about)) => format!("function{args}\n{{\n    # {about}\n    .Built-in(\"{name}\")\n}}"),
            None => format!("function(...)\n{{\n    .Built-in(\"{}\")\n}}", name),
        },
    };
    sig.to_string()
}
