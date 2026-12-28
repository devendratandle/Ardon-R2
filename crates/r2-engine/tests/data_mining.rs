//! Tree models use text columns, predict by column name, and repeat with
//! the seed.

use r2_engine::Engine;
use r2_parser::Parser;
use r2_types::{R2Err, RVal};

/// The random numbers have one state for the whole program, as in R, and
/// tests run side by side: each script has it to itself.
static SEED: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn eval(src: &str) -> Result<RVal, R2Err> {
    let _turn = SEED.lock().unwrap_or_else(|e| e.into_inner());
    let mut e = Engine::new();
    let mut last = RVal::Null;
    for ex in Parser::parse(src).expect("parse") { last = e.eval(&ex)?; }
    Ok(last)
}

fn number(src: &str) -> f64 { eval(src).unwrap_or_else(|e| panic!("{src}: {}", e.msg)).scalar_f64().unwrap().unwrap() }

/// `y` depends on the text column alone, in no alphabetical order.
const DATA: &str = "set.seed(2); g <- rep(c('a', 'b', 'c', 'd'), 30); d <- data.frame(g = g, x = rnorm(120), y = ifelse(g %in% c('a', 'c'), 10, 0));\n";

#[test]
fn a_text_column_is_a_predictor() {
    for fit in ["rpart(y ~ g + x, data = d)", "rpart(y ~ ., data = d)", "randomForest(y ~ ., data = d, ntree = 50, mtry = 2)", "gbm(y ~ ., data = d)"] {
        assert!(number(&format!("{DATA} f <- {fit}; max(abs(predict(f, d) - d$y))")) < 0.1, "{fit}");
    }
    // one split says it all
    assert_eq!(number(&format!("{DATA} nrow(rpart(y ~ ., data = d)$frame)")), 3.0);
}

#[test]
fn newdata_is_read_by_name_and_level() {
    for fit in ["rpart(y ~ g + x, data = d)", "randomForest(y ~ g + x, data = d, ntree = 20)", "gbm(y ~ g + x, data = d, ntrees = 20)", "nnet(y ~ g + x, data = d, size = 2, linout = TRUE, maxit = 20)", "svm(y ~ g + x, data = d)"] {
        let gap = number(&format!("{DATA} f <- {fit}; a <- predict(f, d[5:6, ]); b <- predict(f, data.frame(z = 1:2, x = d$x[5:6], g = d$g[5:6])); max(abs(a - b))"));
        assert_eq!(gap, 0.0, "{fit}");
        assert!(eval(&format!("{DATA} f <- {fit}; predict(f, data.frame(g = 'e', x = 1))")).is_err(), "{fit}: a level it did not see");
        assert!(eval(&format!("{DATA} f <- {fit}; predict(f, data.frame(g = 'a'))")).is_err(), "{fit}: a missing column");
        assert_eq!(number(&format!("{DATA} f <- {fit}; sum(is.na(predict(f, data.frame(g = c('a', NA), x = c(NA, 1)))))")), 2.0, "{fit}: a missing value");
    }
}

#[test]
fn the_seed_decides_the_forest_and_unseen_rows_judge_it() {
    let f = "randomForest(Species ~ ., data = iris, ntree = 100)";
    assert_eq!(number(&format!("set.seed(1); a <- {f}; set.seed(1); b <- {f}; sum(a$votes != b$votes)")), 0.0);
    // Breiman's forest errs on 4 to 6 % of iris; on rows it was grown on, hardly at all
    let error = number(&format!("set.seed(1); f <- {f}; mean(predict(f) != iris$Species)"));
    assert!((0.03..0.07).contains(&error), "{error}");
    assert!(number(&format!("set.seed(1); f <- {f}; mean(predict(f, iris) != iris$Species)")) < 0.02);
    // chance classes: about half the rows are wrong
    let noise = number("set.seed(1); d <- data.frame(y = factor(rep(1:2, 200)), a = rnorm(400), b = rnorm(400)); mean(predict(randomForest(y ~ ., data = d, ntree = 100)) != d$y)");
    assert!((0.4..0.6).contains(&noise), "{noise}");
}

#[test]
fn shuffling_costs_only_what_the_forest_used() {
    let imp = |k: &str| number(&format!("{DATA} set.seed(1); importance(randomForest(y ~ ., data = d, ntree = 50, mtry = 2, importance = TRUE), scale = FALSE)['{k}', 1]"));
    assert!(imp("g") > 20.0 && imp("x").abs() < 1.0, "{} {}", imp("g"), imp("x"));
}
