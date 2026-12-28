//! Numeric matrices for the methods that take only those (`kmeans`, `knn`,
//! `prcomp`, `naive.bayes`); models read their data with `features`.

use r2_types::*;

/// Values with every element in its place, a missing one as NaN.
pub(crate) fn aligned(v: &RVal) -> Result<Vec<f64>, R2Err> {
    Ok(v.as_reals()?.into_iter().map(|x| x.unwrap_or(r2_types::na::NA_CELL)).collect())
}

/// `na.action = na.omit`: the rows where the response and every predictor
/// are present. A response of another length is left for the caller's error.
pub(crate) fn complete_rows(y: Vec<f64>, x: Matrix) -> (Vec<f64>, Matrix) {
    if y.len() != x.nrow { return (y, x); }
    let keep: Vec<usize> = (0..x.nrow).filter(|&i| !y[i].is_nan() && (0..x.ncol).all(|j| !x.data[j * x.nrow + i].is_nan())).collect();
    if keep.len() == x.nrow { return (y, x); }
    (keep.iter().map(|&i| y[i]).collect(), na::matrix_rows(&x, &keep))
}

/// The numeric columns of a data frame as a matrix, missing values as NaN.
pub(crate) fn frame_matrix(df: &DataFrame) -> Matrix {
    let nrow = df.nrow();
    let (mut data, mut names) = (Vec::new(), Vec::new());
    for (name, col) in &df.columns {
        if let Ok(v) = aligned(col) {
            if v.len() == nrow { data.extend(v); names.push(name.clone()); }
        }
    }
    let mut m = Matrix::new(data, nrow, names.len());
    m.col_names = Some(names);
    m
}

