//! Engine-side shims for ML builtins. Each delegates one-line to
//! `r2_ml`.

use r2_types::{EnvRef, EvalArg, R2Err, RVal};

use crate::Engine;

macro_rules! from {
    ($module:path: $($name:ident)*) => { $(pub(crate) fn $name(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> { use $module as m; m::$name(a) })* };
}
pub(crate) use from;
from! { r2_ml::cluster: bi_dist bi_as_dist bi_hclust bi_cutree bi_cophenetic }
from! { r2_ml::trees::single: bi_rpart bi_rpart_control }
from! { r2_ml::trees::forest: bi_random_forest bi_importance }
from! { r2_ml::trees::boost: bi_gbm }
from! { r2_ml::crossval: bi_cv }
from! { r2_ml::model: bi_confusion_matrix }
from! { r2_ml::network: bi_nnet }
from! { r2_ml::svm: bi_svm }
from! { r2_ml::rules: bi_apriori bi_inspect }

pub(crate) fn bi_prcomp(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_ml::dispatch::bi_prcomp(a)
}
pub(crate) fn bi_kmeans(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_ml::dispatch::bi_kmeans(a)
}
pub(crate) fn bi_knn(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_ml::dispatch::bi_knn(a)
}
pub(crate) fn bi_naive_bayes(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_ml::dispatch::bi_naive_bayes(a)
}

pub(crate) fn bi_rf(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    // `rf(n, df1, df2)` is R's F generator; `rf(y ~ x, data)` is the forest
    if r2_stats::rfamilies::rf_is_f_generator(a) { return r2_stats::rfamilies::bi_rf_dist(a); }
    r2_ml::trees::forest::bi_random_forest(a)
}
