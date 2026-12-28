//! Engine-side shims for graphics builtins. Every function here is
//! a thin delegator into `r2_graphics::{plots, overlays, params,
//! colors}` — keeping the Engine free of plot logic but preserving
//! the (`&mut Engine, &[EvalArg], &EnvRef`) signature the function
//! registry expects.
//!
//! `bi_plot` is the only function with non-trivial body: it carries
//! the split-handler dispatch for model-aware plotting
//! (`plot(lm)`, `plot(gbm)`, `plot(kmeans)`) before delegating to
//! `r2_graphics::plots::bi_plot` for the data-path case.

use std::sync::Arc;

use r2_types::{Attrs, EnvRef, ErrKind, EvalArg, R2Err, RVal, TypeInstance};

use crate::err;
use crate::Engine;

#[inline] fn rstr(s: &str) -> RVal {
    RVal::Character(vec![Some(Arc::from(s))].into(), Attrs::default())
}
#[inline] fn rnums(v: &[f64]) -> RVal {
    RVal::Numeric(v.iter().map(|x| Some(*x)).collect::<Vec<_>>().into(), Attrs::default())
}
#[inline] fn gv(a: &[EvalArg], i: usize) -> RVal {
    a.iter().filter(|x| x.name.is_none()).nth(i).map(|x| x.value.clone()).unwrap_or(RVal::Null)
}

// ─── Plot / hist / boxplot / barplot ───────────────────────────────

/// `plot(x, y, ...)` with model-aware dispatch for `lm`, `glm`,
/// `gbm`, `kmeans`. Falls through to the data-path implementation
/// in `r2_graphics::plots::bi_plot` for plain numeric vectors.
pub(crate) fn bi_plot(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    if let RVal::TypeInstance(inst) = &gv(a, 0) {
        match inst.type_name.as_ref() {
            "gbm" => {
                if let Some(tl) = inst.fields.get("train.loss") {
                    let losses: Vec<f64> = e.as_reals(tl)?.into_iter().filter_map(|x| x).collect();
                    let iters:  Vec<f64> = (1..=losses.len()).map(|i| i as f64).collect();
                    let fake_args = vec![
                        EvalArg { name: None, value: rnums(&iters) },
                        EvalArg { name: None, value: rnums(&losses) },
                        EvalArg { name: Some(Arc::from("main")), value: rstr("GBM Training Loss") },
                        EvalArg { name: Some(Arc::from("xlab")), value: rstr("Iteration") },
                        EvalArg { name: Some(Arc::from("ylab")), value: rstr("Loss") },
                    ];
                    let env = e.global_env.clone();
                    return bi_plot(e, &fake_args, &env);
                }
            }
            "hclust" => return plot_dendrogram(inst, a),
            "roc" => return plot_roc(inst, a),
            "lm" | "glm" => {
                if let (Some(fitted), Some(resid)) =
                    (inst.fields.get("fitted.values"), inst.fields.get("residuals"))
                {
                    let fake_args = vec![
                        EvalArg { name: None, value: fitted.clone() },
                        EvalArg { name: None, value: resid.clone() },
                        EvalArg { name: Some(Arc::from("main")), value: rstr("Residuals vs Fitted") },
                        EvalArg { name: Some(Arc::from("xlab")), value: rstr("Fitted values") },
                        EvalArg { name: Some(Arc::from("ylab")), value: rstr("Residuals") },
                    ];
                    let env = e.global_env.clone();
                    return bi_plot(e, &fake_args, &env);
                }
            }
            "kmeans" => {
                if let Some(ws) = inst.fields.get("withinss") {
                    let wss: Vec<f64> = e.as_reals(ws)?.into_iter().filter_map(|x| x).collect();
                    let clusters: Vec<f64> = (1..=wss.len()).map(|i| i as f64).collect();
                    let fake_args = vec![
                        EvalArg { name: None, value: rnums(&clusters) },
                        EvalArg { name: None, value: rnums(&wss) },
                        EvalArg { name: Some(Arc::from("main")), value: rstr("K-means Within-SS") },
                        EvalArg { name: Some(Arc::from("xlab")), value: rstr("Cluster") },
                        EvalArg { name: Some(Arc::from("ylab")), value: rstr("Within SS") },
                    ];
                    let env = e.global_env.clone();
                    return bi_plot(e, &fake_args, &env);
                }
            }
            _ => {}
        }
    }
    let _ = e;
    r2_graphics::plots::bi_plot(a)
}

/// `plot(hclust(d), labels =, hang = 0.1, main =, ...)`.
fn plot_dendrogram(tree: &TypeInstance, a: &[EvalArg]) -> Result<RVal, R2Err> {
    let given = |k: &str| a.iter().find(|x| x.name.as_deref() == Some(k)).map(|x| x.value.clone());
    let hang = given("hang").and_then(|v| v.scalar_f64().ok().flatten()).unwrap_or(0.1);
    let mut d = r2_ml::cluster::dendrogram(tree, hang)?;
    let n = d.leaves.len() as f64;
    match given("labels") {
        Some(RVal::Logical(v, _)) if v.first() == Some(&Some(false)) => d.leaves.clear(),
        Some(RVal::Character(l, _)) => {
            // labels are given by observation, leaves are kept by place
            let order = tree.fields.get("order").and_then(|o| o.as_reals().ok()).unwrap_or_default();
            for leaf in &mut d.leaves {
                let i = order.get(leaf.0 as usize - 1).copied().flatten().unwrap_or(1.0) as usize - 1;
                leaf.2 = l.get(i).cloned().flatten().map(|s| s.to_string()).unwrap_or_default();
            }
        }
        _ => {}
    }
    let named = |k: &str, v: RVal| EvalArg { name: Some(Arc::from(k)), value: v };
    let word = |k: &str| match tree.fields.get(k) { Some(RVal::Character(s, _)) => s.first().cloned().flatten().map(|s| s.to_string()), _ => None }.unwrap_or_default();
    let (low, top) = (d.y.iter().copied().fold(f64::INFINITY, f64::min), d.y.iter().copied().fold(0.0, f64::max));
    let mut args = vec![EvalArg { name: None, value: rnums(&d.x) }, EvalArg { name: None, value: rnums(&d.y) }];
    args.extend(a.iter().skip(1).filter(|x| x.name.is_some() && !matches!(x.name.as_deref(), Some("hang" | "labels" | "cex"))).cloned());
    // room under the leaves for their labels
    let deepest = d.leaves.iter().map(|l| l.2.chars().count()).max().unwrap_or(0) as f64;
    for (k, v) in [("type", rstr("l")), ("main", rstr("Cluster Dendrogram")), ("xlab", rstr("")), ("sub", rstr(&format!("hclust (*, \"{}\")", word("method")))),
        ("ylab", rstr("Height")), ("xaxt", rstr("n")), ("xlim", rnums(&[0.5, n + 0.5])), ("ylim", rnums(&[low - (top - low) * 0.02 * deepest.min(15.0), top]))] {
        if given(k).is_none() { args.push(named(k, v)); }
    }
    let out = r2_graphics::plots::bi_plot(&args)?;
    if !d.leaves.is_empty() {
        let cex = given("cex").and_then(|v| v.scalar_f64().ok().flatten()).unwrap_or((40.0 / n).clamp(0.3, 1.0));
        r2_graphics::overlays::bi_text(&[
            EvalArg { name: None, value: rnums(&d.leaves.iter().map(|l| l.0).collect::<Vec<_>>()) },
            EvalArg { name: None, value: rnums(&d.leaves.iter().map(|l| l.1).collect::<Vec<_>>()) },
            named("labels", RVal::Character(d.leaves.iter().map(|l| Some(Arc::from(l.2.as_str()))).collect(), Attrs::default())),
            named("srt", rnums(&[90.0])), named("adj", rnums(&[1.0])), named("cex", rnums(&[cex]))])?;
    }
    Ok(out)
}

/// `plot(roc(y, score))`: sensitivity against 1 - specificity, with the
/// diagonal a score without information follows.
fn plot_roc(r: &TypeInstance, a: &[EvalArg]) -> Result<RVal, R2Err> {
    let field = |k: &str| r.fields.get(k).unwrap_or(&RVal::Null).as_reals().map(|v| v.into_iter().map(r2_types::na::to_cell).collect::<Vec<f64>>());
    let (sens, spec) = (field("sensitivities")?, field("specificities")?);
    let named = |k: &str, v: RVal| EvalArg { name: Some(Arc::from(k)), value: v };
    let mut args = vec![EvalArg { name: None, value: rnums(&spec.iter().map(|s| 1.0 - s).collect::<Vec<_>>()) }, EvalArg { name: None, value: rnums(&sens) }];
    args.extend(a.iter().skip(1).filter(|x| x.name.is_some()).cloned());
    for (k, v) in [("type", rstr("l")), ("xlab", rstr("1 - Specificity")), ("ylab", rstr("Sensitivity")), ("xlim", rnums(&[0.0, 1.0])), ("ylim", rnums(&[0.0, 1.0])), ("lwd", rnums(&[2.0]))] {
        if !args.iter().any(|x| x.name.as_deref() == Some(k)) { args.push(named(k, v)); }
    }
    let out = r2_graphics::plots::bi_plot(&args)?;
    r2_graphics::overlays::bi_abline(&[named("a", rnums(&[0.0])), named("b", rnums(&[1.0])), named("col", rstr("gray"))])?;
    Ok(out)
}

/// `rect.hclust(tree, k, border = 2)`: boxes round the clusters of a drawn tree.
pub(crate) fn bi_rect_hclust(_: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let given = |k: &str, pos: usize| a.iter().find(|x| x.name.as_deref() == Some(k)).or_else(|| a.iter().filter(|x| x.name.is_none()).nth(pos)).map(|x| x.value.clone());
    let Some(k) = given("k", 1).and_then(|v| v.scalar_f64().ok().flatten()) else { return err!(Runtime, "rect.hclust: specify the number of clusters, k") };
    let b = r2_ml::cluster::boxes(&given("tree", 0).unwrap_or(RVal::Null), k as usize)?;
    let side = |f: fn(&(f64, f64, f64)) -> f64| EvalArg { name: None, value: rnums(&b.iter().map(f).collect::<Vec<_>>()) };
    r2_graphics::overlays::bi_rect(&[side(|b| b.0), side(|_| 0.0), side(|b| b.1), side(|b| b.2),
        EvalArg { name: Some(Arc::from("border")), value: given("border", 4).unwrap_or_else(|| rstr("red")) }])
}

pub(crate) fn bi_hist(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_graphics::plots::bi_hist(a)
}
/// `pretty()` and `nclass.Sturges()` live with `hist()`'s computation (R's
/// algorithms, in `r2_graphics::histogram`); neither draws.
pub(crate) fn bi_pretty(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_graphics::histogram::bi_pretty(a)
}
pub(crate) fn bi_nclass_sturges(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_graphics::histogram::bi_nclass_sturges(a)
}
pub(crate) fn bi_boxplot(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_graphics::plots::bi_boxplot(a)
}
pub(crate) fn bi_barplot(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_graphics::plots::bi_barplot(a)
}
pub(crate) fn bi_pairs(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_graphics::plots::bi_pairs(a)
}
pub(crate) fn bi_pie(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_graphics::plots::bi_pie(a)
}
pub(crate) fn bi_matplot(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_graphics::plots::bi_matplot(a)
}
pub(crate) fn bi_plot_new(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_graphics::plots::bi_plot_new(a)
}
pub(crate) fn bi_plot_window(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_graphics::plots::bi_plot_window(a)
}

// ─── Overlays ──────────────────────────────────────────────────────

pub(crate) fn bi_lines(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_graphics::overlays::bi_lines(a)
}
pub(crate) fn bi_points(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_graphics::overlays::bi_points(a)
}
pub(crate) fn bi_abline(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_graphics::overlays::bi_abline(a)
}
pub(crate) fn bi_legend(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_graphics::overlays::bi_legend(a)
}
pub(crate) fn bi_text(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_graphics::overlays::bi_text(a)
}
pub(crate) fn bi_title(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_graphics::overlays::bi_title(a)
}
pub(crate) fn bi_axis(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_graphics::overlays::bi_axis(a)
}
pub(crate) fn bi_rect(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_graphics::overlays::bi_rect(a)
}

// ─── par() + dev.*  ────────────────────────────────────────────────

pub(crate) fn bi_par(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_graphics::params::bi_par(a)
}
pub(crate) fn bi_pdf(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_graphics::params::bi_pdf(a)
}
pub(crate) fn bi_png(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_graphics::params::bi_png(a)
}
pub(crate) fn bi_svg(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_graphics::params::bi_svg(a)
}
pub(crate) fn bi_dev_off(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_graphics::params::bi_dev_off(a)
}
pub(crate) fn bi_dev_new(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_graphics::params::bi_dev_new(a)
}
pub(crate) fn bi_dev_set(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_graphics::params::bi_dev_set(a)
}
pub(crate) fn bi_dev_list(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_graphics::params::bi_dev_list(a)
}
pub(crate) fn bi_dev_cur(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_graphics::params::bi_dev_cur(a)
}
pub(crate) fn bi_save_plot(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_graphics::params::bi_save_plot(a)
}
pub(crate) fn bi_dev_view(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_graphics::params::bi_dev_view(a)
}

// ─── Color helpers (R-style) ───────────────────────────────────────

pub(crate) fn bi_rgb(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_graphics::colors::bi_rgb(a)
}
pub(crate) fn bi_gray(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_graphics::colors::bi_gray(a)
}
pub(crate) fn bi_hsv(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_graphics::colors::bi_hsv(a)
}
pub(crate) fn bi_rainbow(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_graphics::colors::bi_rainbow(a)
}
pub(crate) fn bi_heat_colors(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_graphics::colors::bi_heat_colors(a)
}
pub(crate) fn bi_terrain_colors(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_graphics::colors::bi_terrain_colors(a)
}
pub(crate) fn bi_topo_colors(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_graphics::colors::bi_topo_colors(a)
}
pub(crate) fn bi_cm_colors(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_graphics::colors::bi_cm_colors(a)
}
pub(crate) fn bi_adjustcolor(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    r2_graphics::colors::bi_adjustcolor(a)
}
