//! Primary data-shape plot builtins — Phase R.3 / Phase R.G.
//!
//! `plot`, `hist`, `boxplot`, `barplot` — each draws into the
//! thread-local `PlotDevice` defined in `device.rs`. They no longer
//! write a file directly; the device exposes `save_to_file()` for
//! explicit flushes via `dev.off()` / `save_plot()`. To preserve the
//! historical UX where `plot()` produced `plot.svg` on disk, each
//! function also calls `save_to_file()` with its default path at the
//! end. The in-memory state is the source of truth for the
//! "is a plot open" predicate that overlays consult.
//!
//! Multi-panel `par(mfrow=...)` / `par(mfcol=...)` is honored: the
//! `begin_plot()` call returns the rectangle to draw into, which
//! shifts and scales the SVG coordinates without changing the rest
//! of the drawing code.

use r2_kernel::smath;
use crate::device::{begin_plot, with_device};
use crate::{gn, gv, val_to_str};
use crate::overlays::{path_data, positions};
use r2_types::{Attrs, EvalArg, R2Err, RVal};

pub use crate::bars::*;
pub use crate::pairs::*;
pub(crate) use crate::chrome::*;

#[inline]
pub(crate) fn rstr(s: &str) -> RVal {
    RVal::Character(vec![Some(std::sync::Arc::from(s))].into(), Attrs::default())
}

/// `plot(x [, y], main=, xlab=, ylab=)` — scatter into the device.
///
/// Model-aware dispatch (`plot(lm)`, `plot(gbm)`, `plot(kmeans)`)
/// lives in r2-engine via the split-handler pattern.
/// A list with `x` and `y` (a `density`, an `xy.coords`-like result) as the
/// two coordinate arguments, the other arguments after them.
pub(crate) fn xy_args(a: &[EvalArg]) -> Option<Vec<EvalArg>> {
    let RVal::List(items, _) = &a.first()?.value else { return None };
    let get = |k: &str| items.iter().find(|(n, _)| n.as_deref() == Some(k)).map(|(_, v)| v.clone());
    let (x, y) = (get("x")?, get("y")?);
    let mut out = vec![EvalArg { name: None, value: x }, EvalArg { name: None, value: y }];
    out.extend(a[1..].iter().cloned());
    Some(out)
}

/// `plot(density(x))`: R's plot.density, a line with the call as its title
/// and the sample size and bandwidth under the axis.
fn plot_density(a: &[EvalArg], d: &[(Option<std::sync::Arc<str>>, RVal)]) -> Result<RVal, R2Err> {
    let get = |k: &str| d.iter().find(|(n, _)| n.as_deref() == Some(k)).map(|(_, v)| v.clone());
    let mut args = xy_args(a).unwrap_or_default();
    let has = |k: &str| a.iter().any(|e| e.name.as_deref() == Some(k));
    let text = |s: String| RVal::Character(vec![Some(std::sync::Arc::from(s.as_str()))].into(), Attrs::default());
    if !has("type") { args.push(EvalArg { name: Some("type".into()), value: text("l".into()) }); }
    if !has("main") { args.push(EvalArg { name: Some("main".into()), value: get("call").unwrap_or(RVal::Null) }); }
    if !has("ylab") { args.push(EvalArg { name: Some("ylab".into()), value: text("Density".into()) }); }
    if !has("xlab") {
        let n = get("n").and_then(|v| v.scalar_f64().ok().flatten()).unwrap_or(0.0);
        let bw = get("bw").and_then(|v| v.scalar_f64().ok().flatten()).unwrap_or(0.0);
        let digits = (4 - 1 - smath::log10(bw.abs()).floor() as i32).max(0) as usize;
        let bw_text = format!("{:.*}", digits, bw);
        args.push(EvalArg { name: Some("xlab".into()), value: text(format!("N = {}   Bandwidth = {}", n, bw_text)) });
    }
    bi_plot(&args)
}

pub fn bi_plot(a: &[EvalArg]) -> Result<RVal, R2Err> {
    if let Some(RVal::List(items, at)) = a.first().map(|e| &e.value) {
        if at.class.as_deref() == Some("density") { return plot_density(a, items); }
        if let Some(args) = xy_args(a) { return bi_plot(&args); }
    }
    let x = positions(&gv(a, 0))?;
    let y: Vec<f64> = if a.len() > 1 && a[1].name.is_none() {
        positions(&gv(a, 1))?
    } else {
        (1..=x.len()).map(|i| i as f64).collect()
    };
    // R-faithful default labels: empty when not supplied. The engine
    // will eventually pass the symbol names of the input args via a
    // deparse hook; for now empty defaults match R when those names
    // are not deducible.
    let title = gn(a, "main").map(|v| val_to_str(&v)).unwrap_or_default();
    let sub   = gn(a, "sub" ).map(|v| val_to_str(&v)).unwrap_or_default();
    let xlab  = gn(a, "xlab").map(|v| val_to_str(&v)).unwrap_or_else(|| "x".into());
    let ylab  = gn(a, "ylab").map(|v| val_to_str(&v)).unwrap_or_else(|| "y".into());

    // Per-element scale, color, font overrides — any of these can
    // arrive as a named arg to plot(...) and shadow the par() default
    // for THIS plot only.
    let opts = LabelOpts::from_args(a);

    // Per-plot params: inline args (col=, cex=, pch=, lwd=, type=) shadow
    // the par() device defaults for THIS call only — R semantics.
    let (dev_col, dev_cex, dev_pch, dev_lwd) =
        with_device(|d| (d.params.col.clone(), d.params.cex, d.params.pch, d.params.lwd));
    let cex_pt = gn(a, "cex").and_then(num).unwrap_or(dev_cex);
    let pch    = gn(a, "pch").and_then(int).unwrap_or(dev_pch);
    let lwd    = gn(a, "lwd").and_then(num).unwrap_or(dev_lwd);
    let cols   = color_vec(gn(a, "col"), &dev_col);
    let ptype  = gn(a, "type").map(|v| val_to_str(&v)).unwrap_or_else(|| "p".into());

    let (ox, oy, w, h) = begin_plot();
    let (ml, mr, mt, mb) = resolve_margins(a, (78.0, 20.0, 36.0, 40.0));
    let pw = w - ml - mr;
    let ph = h - mt - mb;

    // xlim and ylim replace the data's range, then pad as R's "r" axis style does
    let (xmin_raw, xmax_raw) = lim_arg(a, "xlim").unwrap_or((
        x.iter().cloned().fold(f64::INFINITY, f64::min), x.iter().cloned().fold(f64::NEG_INFINITY, f64::max)));
    let (ymin_raw, ymax_raw) = lim_arg(a, "ylim").unwrap_or((
        y.iter().cloned().fold(f64::INFINITY, f64::min), y.iter().cloned().fold(f64::NEG_INFINITY, f64::max)));
    // 4 % padding on each side so the extreme data points don't sit
    // exactly on the axis frame — matches R's pretty-axis behavior in
    // spirit without re-implementing the full pretty() algorithm.
    let pad = 0.04;
    let xrange_raw = if (xmax_raw - xmin_raw).abs() < 1e-10 { 1.0 } else { xmax_raw - xmin_raw };
    let yrange_raw = if (ymax_raw - ymin_raw).abs() < 1e-10 { 1.0 } else { ymax_raw - ymin_raw };
    let xmin = xmin_raw - xrange_raw * pad;
    let xmax = xmax_raw + xrange_raw * pad;
    let ymin = ymin_raw - yrange_raw * pad;
    let ymax = ymax_raw + yrange_raw * pad;
    let xrange = xmax - xmin;
    let yrange = ymax - ymin;

    // Record the coordinate system so overlays (points/lines/abline/text/
    // rect/…) align with this plot — R's incremental graphics model.
    with_device(|d| d.coords = Some(crate::device::PlotCoords {
        px0: ox + ml, py0: oy + mt, pw, ph, xmin, xmax, ymin, ymax,
    }));

    let mut frag = String::new();
    // Plotting region border.
    frag.push_str(&format!(
        r#"<rect class="plot-region" data-usr="{}" x="{}" y="{}" width="{}" height="{}" fill="none" stroke="black" stroke-width="1.5"/>"#, crate::device::usr_text(),
        ox + ml, oy + mt, pw, ph
    ));

    // Title + subtitle + axis labels.
    let panel = PanelRect { ox, oy, w, h, ml, mt, pw, ph };
    frag.push_str(&render_chrome(&panel, &title, &sub, &xlab, &ylab, &opts));

    // Axis tick labels with `las` rotation support.
    // `xaxt = "n"` and `yaxt = "n"` leave an axis without its numbers.
    let ticks = |k: &str| gn(a, k).map(|v| val_to_str(&v)).as_deref() != Some("n");
    frag.push_str(&crate::chrome::render_axis_ticks_xy(&panel, xmin, ymin, xrange, yrange, &opts, ticks("xaxt"), ticks("yaxt")));

    // Pixel coordinates for each (x,y).
    let n = x.len().min(y.len());
    let pts: Vec<(f64, f64)> = (0..n).map(|i| {
        let px = ox + ml + (x[i] - xmin) / xrange * pw;
        let py = oy + mt + ph - (y[i] - ymin) / yrange * ph;
        (px, py)
    }).collect();

    // type=: "p" points (default), "l" lines, "b"/"o" both, "h" needles
    // to the x-axis baseline, "n" nothing (axes only). The line colour
    // uses the first recycled colour, matching R.
    let draw_lines  = matches!(ptype.as_str(), "l" | "b" | "o");
    let draw_points = matches!(ptype.as_str(), "p" | "b" | "o");
    let line_col = cols.first().map(|s| s.as_str()).unwrap_or("black");
    if ptype == "h" {
        let baseline = oy + mt + ph - (0.0_f64.max(ymin) - ymin) / yrange * ph;
        for (i, &(px, py)) in pts.iter().enumerate() {
            if !(px.is_finite() && py.is_finite()) { continue; }
            let c = &cols[i % cols.len()];
            frag.push_str(&format!(
                r#"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="{}" stroke-width="{:.1}"/>"#,
                px, baseline, px, py, c, lwd));
        }
    }
    if draw_lines && pts.len() > 1 {
        let path = path_data(&pts);
        frag.push_str(&format!(
            r#"<path d="{}" fill="none" stroke="{}" stroke-width="{:.1}"/>"#, path, line_col, lwd));
    }
    if draw_points {
        for (i, &(px, py)) in pts.iter().enumerate() {
            let c = &cols[i % cols.len()];
            frag.push_str(&point_symbol(px, py, 3.0 * cex_pt, pch, c));
        }
    }

    // Commit to the device. Cannot use append_svg() because the device's
    // has_plot is already true (begin_plot set it), but append_svg requires
    // the precondition we just satisfied — so the direct push is correct here.
    with_device(|d| d.svg_body.push_str(&frag));

    // Auto-flush to preserve the legacy "plot()  produces plot.svg" UX.
    // Print the absolute path so the user knows where to find it — the
    // default cwd is the user's Documents folder (R-style), not the
    // .exe's install dir, so the file lands somewhere they can actually
    // see in Explorer.
    // Display-aware: with a live display (GUI window / CLI browser) the
    // plot is shown by the device — don't write a file. Only a headless
    // script auto-saves (so output isn't lost); explicit save is
    // save_plot() / a filename.
    // Route to the active output (browser / GUI window / file) via the
    // single device hook. Returns the filename only when it wrote one.
    match crate::device::finish_plot("plot.svg") {
        Some(p) => Ok(rstr(&p)),
        None => Ok(RVal::Null),
    }
}

/// `plot.new()` — start a fresh, blank plot frame. Sets up an empty device
/// region (respecting `par(mar)`); subsequent low-level calls (`rect`,
/// `text`, `lines`, `points`, `axis`) draw into it. Coordinates default to
/// `[0,1] × [0,1]` until `plot.window()` overrides them.
pub fn bi_plot_new(_a: &[EvalArg]) -> Result<RVal, R2Err> {
    let (ox, oy, w, h) = begin_plot();
    with_device(|d| {
        let mar = d.params.mar; // [bottom, left, top, right] in "lines"
        let lp = 14.0;          // ~px per margin line
        let (ml, mb, mt, mr) = (mar[1] * lp, mar[0] * lp, mar[2] * lp, mar[3] * lp);
        d.coords = Some(crate::device::PlotCoords {
            px0: ox + ml, py0: oy + mt,
            pw: (w - ml - mr).max(1.0), ph: (h - mt - mb).max(1.0),
            xmin: 0.0, xmax: 1.0, ymin: 0.0, ymax: 1.0,
        });
    });
    Ok(RVal::Null)
}

/// `plot.window(xlim, ylim)` — set the user coordinate system on the current
/// (blank) plot, so subsequent low-level drawing uses data coordinates.
pub fn bi_plot_window(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let reals = |v: RVal| -> Vec<f64> { v.as_reals().ok().map(|r| r.into_iter().flatten().collect()).unwrap_or_default() };
    let xlim = gn(a, "xlim").map(reals).unwrap_or_else(|| reals(gv(a, 0)));
    let ylim = gn(a, "ylim").map(reals).unwrap_or_else(|| reals(gv(a, 1)));
    let (xmin, xmax) = if xlim.len() >= 2 { (xlim[0], xlim[1]) } else { (0.0, 1.0) };
    let (ymin, ymax) = if ylim.len() >= 2 { (ylim[0], ylim[1]) } else { (0.0, 1.0) };
    with_device(|d| {
        match &mut d.coords {
            Some(c) => { c.xmin = xmin; c.xmax = xmax; c.ymin = ymin; c.ymax = ymax; }
            None => {
                let (w, h) = (d.width, d.height);
                d.coords = Some(crate::device::PlotCoords { px0: 0.0, py0: 0.0, pw: w, ph: h, xmin, xmax, ymin, ymax });
            }
        }
    });
    Ok(RVal::Null)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::dev_off;
    fn nums(v: &[f64]) -> RVal {
        RVal::Numeric(v.iter().map(|x| Some(*x)).collect(), Attrs::default())
    }
    fn evarg(v: RVal) -> EvalArg { EvalArg { name: None, value: v } }

    #[test]
    fn plot_writes_svg() {
        dev_off();
        let a = vec![evarg(nums(&[1.0, 2.0, 3.0])), evarg(nums(&[4.0, 5.0, 6.0]))];
        let r = bi_plot(&a).unwrap();
        match r { RVal::Character(v, _) => assert_eq!(v[0].as_deref(), Some("plot.svg")), _ => panic!("plot must return path") }
        dev_off();
    }

    #[test]
    fn hist_draws_and_returns_the_histogram_object() {
        // R's hist(1:10): Sturges 5 cells -> pretty breaks 0, 2, ..., 10,
        // counts 2 2 2 2 2. The same object whether or not it draws.
        dev_off();
        let a = vec![evarg(nums(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]))];
        let field = |r: &RVal, k: &str| match r {
            RVal::TypeInstance(t) if &*t.type_name == "histogram" => t.fields[k].as_reals().unwrap(),
            other => panic!("hist returned {other:?}, not a histogram"),
        };
        let r = bi_hist(&a).unwrap();
        assert_eq!(field(&r, "breaks"), [0.0, 2.0, 4.0, 6.0, 8.0, 10.0].map(Some));
        assert_eq!(field(&r, "counts"), [2.0; 5].map(Some));
        dev_off();
    }

    #[test]
    fn boxplot_errors_with_no_groups() {
        dev_off();
        let r = bi_boxplot(&[]);
        assert!(r.is_err());
        dev_off();
    }

    #[test]
    /// R's barplot returns the bar midpoints, a one-column matrix: 0.7, 1.9, ...
    fn barplot_returns_the_bar_midpoints() {
        dev_off();
        let a = vec![evarg(nums(&[3.0, 1.0, 4.0, 1.0, 5.0]))];
        let r = bi_barplot(&a).unwrap();
        match r {
            RVal::Matrix(m) => {
                assert_eq!((m.nrow, m.ncol), (5, 1));
                for (got, want) in m.data.iter().zip([0.7, 1.9, 3.1, 4.3, 5.5]) { assert!((got - want).abs() < 1e-12); }
            }
            other => panic!("barplot must return the midpoints, got {}", other.type_name()),
        }
        dev_off();
    }

    /// pairs(): a short name keeps the full size on one line, a long one
    /// goes on two, and each line is inside its box.
    #[test]
    fn pairs_names_fit_their_boxes() {
        assert_eq!(label_lines("wt", 80.0, 60.0, 13.0), (13.0, vec!["wt".to_string()]));
        for w in [50.0, 70.0, 90.0] {
            let (size, rows) = label_lines("Culmen Length (mm)", w, 60.0, 13.0);
            assert_eq!(rows, ["Culmen", "Length (mm)"], "box {w}");
            for r in &rows { assert!(text_w(r, size, true) <= w + 1e-9, "{r:?} is wider than {w}"); }
        }
    }
}

