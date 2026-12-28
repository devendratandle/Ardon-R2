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
use r2_types::{Attrs, ErrKind, EvalArg, Matrix, R2Err, RVal};

// ─── Label / axis chrome — shared by every plot function ────────────
//
// `LabelOpts` snapshots the device's per-element font/color/scale
// defaults and applies any per-call overrides (main, sub, xlab, ylab,
// axis ticks). This lets a single `render_chrome()` call do the right
// thing for `plot()`, `hist()`, `boxplot()`, `barplot()` etc.

#[derive(Debug, Clone)]
pub(crate) struct LabelOpts {
    pub cex_main: f64, pub cex_sub: f64, pub cex_lab: f64, pub cex_axis: f64,
    pub font_main: i32, pub font_sub: i32, pub font_lab: i32, pub font_axis: i32,
    pub col_main: String, pub col_sub: String, pub col_lab: String, pub col_axis: String,
    /// las: 0 = parallel to axis (default), 1 = always horizontal,
    ///      2 = perpendicular to axis,        3 = always vertical.
    pub las: i32,
}

impl LabelOpts {
    pub(crate) fn from_args(a: &[EvalArg]) -> Self {
        // Defaults follow R's documented `par()` settings:
        //   font.main = 2 (bold)   — title visually darker than body
        //   font.sub  = 1 (plain)
        //   font.lab  = 1 (plain)
        //   font.axis = 1 (plain)
        // The user can override per-call via `font.main = 1`, etc.
        let (cm, cs, cl, cx, fm, fl, fa, com, cosu, col, coax, las) =
            with_device(|d| {
                let p = &d.params;
                (p.cex_main, p.cex.max(0.9), p.cex_lab, p.cex_axis,
                 2, 1, 1,
                 p.fg.clone(), p.fg.clone(), p.fg.clone(), p.fg.clone(),
                 p.las)
            });
        Self {
            cex_main:  gn(a, "cex.main") .and_then(num).unwrap_or(cm),
            cex_sub:   gn(a, "cex.sub")  .and_then(num).unwrap_or(cs),
            cex_lab:   gn(a, "cex.lab")  .and_then(num).unwrap_or(cl),
            cex_axis:  gn(a, "cex.axis") .and_then(num).unwrap_or(cx),
            font_main: gn(a, "font.main").and_then(int).unwrap_or(fm),
            font_sub:  gn(a, "font.sub") .and_then(int).unwrap_or(1),
            font_lab:  gn(a, "font.lab") .and_then(int).unwrap_or(fl),
            font_axis: gn(a, "font.axis").and_then(int).unwrap_or(fa),
            col_main:  gn(a, "col.main") .map(|v| val_to_str(&v)).unwrap_or(com),
            col_sub:   gn(a, "col.sub")  .map(|v| val_to_str(&v)).unwrap_or(cosu),
            col_lab:   gn(a, "col.lab")  .map(|v| val_to_str(&v)).unwrap_or(col),
            col_axis:  gn(a, "col.axis") .map(|v| val_to_str(&v)).unwrap_or(coax),
            las:       gn(a, "las")      .and_then(int).unwrap_or(las),
        }
    }
}

fn num(v: RVal) -> Option<f64> { v.as_reals().ok()?.into_iter().next()? }
fn int(v: RVal) -> Option<i32> { v.as_reals().ok()?.into_iter().next()?.map(|x| x as i32) }

/// Resolve a plot's pixel margins `(ml, mr, mt, mb)`. Precedence (R-faithful):
///   1. a per-call `mar = c(bottom, left, top, right)` argument (in "lines"),
///   2. else `par(mar=)` if the user changed it from R's default,
///   3. else the plot's own tuned pixel default.
/// `mar` lines are scaled to pixels at ~14 px/line (matches `bi_plot_new`).
pub(crate) fn resolve_margins(a: &[EvalArg], default_px: (f64, f64, f64, f64)) -> (f64, f64, f64, f64) {
    const LP: f64 = 14.0;
    const RDEF: [f64; 4] = [5.1, 4.1, 4.1, 2.1]; // R's par("mar") default (b,l,t,r)
    // (b, l, t, r) lines → (ml, mr, mt, mb) px.
    let to_px = |m: [f64; 4]| (m[1] * LP, m[3] * LP, m[2] * LP, m[0] * LP);
    if let Some(v) = gn(a, "mar") {
        let m: Vec<f64> = v.as_reals().ok().map(|r| r.into_iter().flatten().collect()).unwrap_or_default();
        if m.len() >= 4 { return to_px([m[0], m[1], m[2], m[3]]); }
    }
    let par_mar = with_device(|d| d.params.mar);
    if (0..4).any(|i| (par_mar[i] - RDEF[i]).abs() > 1e-6) {
        return to_px(par_mar);
    }
    default_px
}

/// Render a category label under an x-axis tick at `cx`, honoring `las`
/// (matches R): `las` 0/1 → horizontal & centred (the default); 2/3 →
/// rotated 90° (vertical), for long/many category names. `axis_y` is the
/// pixel y of the axis baseline the labels hang below.
pub(crate) fn cat_x_label(cx: f64, axis_y: f64, las: i32, col: &str, fs: f64, text: &str) -> String {
    let t = escape_xml(text);
    if matches!(las, 2 | 3) {
        let ty = axis_y + 12.0;
        format!(r#"<text x="{:.1}" y="{:.1}" text-anchor="end" font-family="Arial, Helvetica, sans-serif" font-size="{:.0}px" fill="{}" transform="rotate(-90,{:.1},{:.1})">{}</text>"#,
                cx, ty, fs, col, cx, ty, t)
    } else {
        let ty = axis_y + 16.0;
        format!(r#"<text x="{:.1}" y="{:.1}" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="{:.0}px" fill="{}">{}</text>"#,
                cx, ty, fs, col, t)
    }
}

/// R's default colour palette (1-based). `col=2` → red, etc. Index 0 /
/// out-of-range wraps like R's `palette()` recycling.
pub(crate) fn r_palette(i: i32) -> &'static str {
    const PAL: [&str; 8] = [
        "black", "red", "green3", "blue", "cyan", "magenta", "yellow", "gray",
    ];
    if i <= 0 { return "black"; }
    PAL[((i - 1) as usize) % PAL.len()]
}

/// Resolve a `col=` argument into a per-element colour vector (recycled
/// by the caller). Accepts a character vector of names/hex, or an integer
/// vector mapped through [`r_palette`]. Falls back to `default`.
pub(crate) fn color_vec(arg: Option<RVal>, default: &str) -> Vec<String> {
    match arg {
        Some(RVal::Character(v, _)) if !v.is_empty() => v
            .iter()
            .map(|c| c.as_ref().map(|s| s.to_string()).unwrap_or_else(|| default.to_string()))
            .collect(),
        Some(RVal::Integer(v, _)) if !v.is_empty() => v
            .iter()
            .map(|n| n.map(|n| r_palette(n).to_string()).unwrap_or_else(|| default.to_string()))
            .collect(),
        Some(RVal::Numeric(v, _)) if !v.is_empty() => v
            .iter()
            .map(|n| n.map(|n| r_palette(n as i32).to_string()).unwrap_or_else(|| default.to_string()))
            .collect(),
        // A factor maps its level codes to the palette — so e.g.
        // `pairs(iris[1:4], col = iris$Species)` colours by group, matching R.
        Some(RVal::Factor(f)) if !f.codes.is_empty() => f.codes
            .iter()
            .map(|&c| c.map(|i| r_palette(i as i32 + 1).to_string()).unwrap_or_else(|| default.to_string()))
            .collect(),
        _ => vec![default.to_string()],
    }
}

/// Render one R plotting symbol (`pch`) centred at `(px,py)` with radius
/// `r` in colour `col`. Covers the commonly-used codes; unknown codes
/// fall back to an open circle (R's default `pch=1`).
pub(crate) fn point_symbol(px: f64, py: f64, r: f64, pch: i32, col: &str) -> String {
    if !(px.is_finite() && py.is_finite()) { return String::new(); }
    let open = format!(r#"fill="none" stroke="{}" stroke-width="1""#, col);
    let fill = format!(r#"fill="{}" stroke="{}" stroke-width="0.5""#, col, col);
    match pch {
        16 | 19 => format!(r#"<circle cx="{:.1}" cy="{:.1}" r="{:.1}" {}/>"#, px, py, r, fill),
        20      => format!(r#"<circle cx="{:.1}" cy="{:.1}" r="{:.1}" {}/>"#, px, py, r * 0.66, fill),
        21      => format!(r#"<circle cx="{:.1}" cy="{:.1}" r="{:.1}" {}/>"#, px, py, r, fill),
        1       => format!(r#"<circle cx="{:.1}" cy="{:.1}" r="{:.1}" {}/>"#, px, py, r, open),
        0 | 15 | 22 => {
            let s = r * 1.8;
            let style = if pch == 0 { &open } else { &fill };
            format!(r#"<rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" {}/>"#,
                    px - s / 2.0, py - s / 2.0, s, s, style)
        }
        2 | 17 | 24 => {
            let s = r * 2.0;
            let style = if pch == 2 { &open } else { &fill };
            format!(r#"<polygon points="{:.1},{:.1} {:.1},{:.1} {:.1},{:.1}" {}/>"#,
                    px, py - s * 0.6, px - s * 0.55, py + s * 0.4, px + s * 0.55, py + s * 0.4, style)
        }
        5 | 18 | 23 => {
            let s = r * 1.6;
            let style = if pch == 5 { &open } else { &fill };
            format!(r#"<polygon points="{:.1},{:.1} {:.1},{:.1} {:.1},{:.1} {:.1},{:.1}" {}/>"#,
                    px, py - s, px + s, py, px, py + s, px - s, py, style)
        }
        3 => format!(
            r#"<path d="M{:.1},{:.1} L{:.1},{:.1} M{:.1},{:.1} L{:.1},{:.1}" stroke="{}" stroke-width="1"/>"#,
            px - r, py, px + r, py, px, py - r, px, py + r, col),
        4 => format!(
            r#"<path d="M{:.1},{:.1} L{:.1},{:.1} M{:.1},{:.1} L{:.1},{:.1}" stroke="{}" stroke-width="1"/>"#,
            px - r, py - r, px + r, py + r, px - r, py + r, px + r, py - r, col),
        _ => format!(r#"<circle cx="{:.1}" cy="{:.1}" r="{:.1}" {}/>"#, px, py, r, open),
    }
}

/// `xlim = c(a, b)` or `ylim =`: the range the user asked the axis to show.
pub(crate) fn lim_arg(a: &[EvalArg], name: &str) -> Option<(f64, f64)> {
    let v = gn(a, name)?.as_reals().ok()?;
    match v.as_slice() {
        [Some(lo), Some(hi)] if lo.is_finite() && hi.is_finite() && lo != hi => Some((*lo, *hi)),
        _ => None,
    }
}

/// R's `font` codes: 1 plain, 2 bold, 3 italic, 4 bold+italic.
fn font_attrs(code: i32) -> &'static str {
    match code {
        2 => r#" font-weight="bold""#,
        3 => r#" font-style="italic""#,
        4 => r#" font-weight="bold" font-style="italic""#,
        _ => "",
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct PanelRect {
    pub ox: f64, pub oy: f64, pub w: f64, pub h: f64,
    pub ml: f64, pub mt: f64, pub pw: f64, pub ph: f64,
}

pub(crate) fn render_chrome(p: &PanelRect, title: &str, sub: &str,
                            xlab: &str, ylab: &str, o: &LabelOpts) -> String {
    let mut s = String::new();
    if !title.is_empty() {
        let fs = 14.0 * o.cex_main;
        s.push_str(&format!(
            r#"<text class="main" x="{}" y="{}" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="{:.1}px" fill="{}"{}>{}</text>"#,
            p.ox + p.w / 2.0, p.oy + 18.0, fs, o.col_main, font_attrs(o.font_main), escape_xml(title)
        ));
    }
    if !sub.is_empty() {
        // Subtitle sits BELOW the panel (below xlab).
        let fs = 11.0 * o.cex_sub;
        s.push_str(&format!(
            r#"<text class="sub" x="{}" y="{}" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="{:.1}px" fill="{}"{}>{}</text>"#,
            p.ox + p.ml + p.pw / 2.0,
            p.oy + p.h - 4.0,
            fs, o.col_sub, font_attrs(o.font_sub), escape_xml(sub)
        ));
    }
    if !xlab.is_empty() {
        let fs = 12.0 * o.cex_lab;
        // xlab sits 18 px below the tick labels (which are at
        // p.oy + p.mt + p.ph + 14). Keeps the bottom margin tight —
        // earlier "p.h - 6" left a visible ~30-px empty band when
        // mb was 50.
        let tick_y = p.oy + p.mt + p.ph + 14.0;
        let y = if sub.is_empty() { tick_y + 18.0 } else { tick_y + 30.0 };
        s.push_str(&format!(
            r#"<text class="xlab" x="{}" y="{}" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="{:.1}px" fill="{}"{}>{}</text>"#,
            p.ox + p.ml + p.pw / 2.0, y, fs, o.col_lab, font_attrs(o.font_lab), escape_xml(xlab)
        ));
    }
    if !ylab.is_empty() {
        let fs = 12.0 * o.cex_lab;
        let yx = p.ox + 15.0;
        let yy = p.oy + p.mt + p.ph / 2.0;
        s.push_str(&format!(
            r#"<text class="ylab" x="{}" y="{}" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="{:.1}px" fill="{}"{} transform="rotate(-90,{},{})">{}</text>"#,
            yx, yy, fs, o.col_lab, font_attrs(o.font_lab), yx, yy, escape_xml(ylab)
        ));
    }
    s
}

/// Format an axis tick value compactly, adapting precision to the
/// step size — so count axes show `32058`, not `32058.00`, and data
/// axes still get the decimals they need. Mirrors R's tidy tick labels.
fn fmt_tick(v: f64, range: f64) -> String {
    let step = (range / 4.0).abs();
    if v.abs() < 1e-9 { return "0".to_string(); }
    if step >= 1.0 {
        if (v - v.round()).abs() < 1e-6 { format!("{}", v.round() as i64) }
        else { format!("{:.1}", v) }
    } else if step >= 0.01 {
        format!("{:.2}", v)
    } else {
        format!("{:.4}", v)
    }
}

pub(crate) fn render_axis_ticks(p: &PanelRect,
                                xmin: f64, _xmax: f64, ymin: f64, _ymax: f64,
                                xrange: f64, yrange: f64,
                                o: &LabelOpts) -> String {
    render_axis_ticks_ex(p, xmin, _xmax, ymin, _ymax, xrange, yrange, o, true)
}

/// As `render_axis_ticks`, but `draw_x=false` suppresses the numeric x-axis
/// ticks — used by categorical plots (barplot, boxplot) that draw their own
/// category names along the x-axis and must not overlay a numeric scale.
pub(crate) fn render_axis_ticks_ex(p: &PanelRect,
                                xmin: f64, _xmax: f64, ymin: f64, _ymax: f64,
                                xrange: f64, yrange: f64,
                                o: &LabelOpts, draw_x: bool) -> String {
    render_axis_ticks_xy(p, xmin, ymin, xrange, yrange, o, draw_x, true)
}

/// Numeric tick labels on either axis or both; a categorical axis draws its own.
pub(crate) fn render_axis_ticks_xy(p: &PanelRect, xmin: f64, ymin: f64, xrange: f64, yrange: f64,
                                   o: &LabelOpts, draw_x: bool, draw_y: bool) -> String {
    let mut s = String::new();
    let fs = 9.0 * o.cex_axis;
    // font.axis: 2/4 → bold tick labels (matches R's par(font.axis=)).
    let fw = if matches!(o.font_axis, 2 | 4) { r#" font-weight="bold""# } else { "" };
    // x-axis tick rotation: las=0 or 1 horizontal, las=2 or 3 vertical.
    let x_rot = matches!(o.las, 2 | 3);
    let y_rot = matches!(o.las, 0 | 3);
    for i in 0..=4 {
        let frac = i as f64 / 4.0;
        let xv = xmin + frac * xrange;
        let yv = ymin + frac * yrange;
        let px = p.ox + p.ml + frac * p.pw;
        let py = p.oy + p.mt + p.ph - frac * p.ph;
        // x-axis tick label below the panel.
        let tx = px;
        let ty = p.oy + p.mt + p.ph + 14.0;
        if draw_x && x_rot {
            s.push_str(&format!(
                r#"<text x="{:.0}" y="{}" text-anchor="end" font-family="Arial, Helvetica, sans-serif" font-size="{:.1}px"{} fill="{}" transform="rotate(-90,{:.0},{})">{}</text>"#,
                tx, ty, fs, fw, o.col_axis, tx, ty, fmt_tick(xv, xrange)
            ));
        } else if draw_x {
            s.push_str(&format!(
                r#"<text x="{:.0}" y="{}" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="{:.1}px"{} fill="{}">{}</text>"#,
                tx, ty, fs, fw, o.col_axis, fmt_tick(xv, xrange)
            ));
        }
        // y-axis tick label to the left of the panel.
        let lx = p.ox + p.ml - 5.0;
        let ly = py + 3.0;
        if !draw_y {
        } else if y_rot {
            s.push_str(&format!(
                r#"<text x="{}" y="{:.0}" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="{:.1}px"{} fill="{}" transform="rotate(-90,{},{:.0})">{}</text>"#,
                lx, ly, fs, fw, o.col_axis, lx, ly, fmt_tick(yv, yrange)
            ));
        } else {
            s.push_str(&format!(
                r#"<text x="{}" y="{:.0}" text-anchor="end" font-family="Arial, Helvetica, sans-serif" font-size="{:.1}px"{} fill="{}">{}</text>"#,
                lx, ly, fs, fw, o.col_axis, fmt_tick(yv, yrange)
            ));
        }
    }
    s
}

pub(crate) fn escape_xml(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
     .replace('"', "&quot;").replace('\'', "&apos;")
}

#[inline]
fn rstr(s: &str) -> RVal {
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
    frag.push_str(&render_axis_ticks(&panel, xmin, xmax, ymin, ymax, xrange, yrange, &opts));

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

/// Min/max of a slice, ignoring non-finite values.
fn minmax(v: &[f64]) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &x in v {
        if x.is_finite() {
            lo = lo.min(x);
            hi = hi.max(x);
        }
    }
    if !lo.is_finite() { (0.0, 1.0) } else { (lo, hi) }
}

/// Extract numeric columns + their names from a `pairs()` argument list.
/// Accepts a data.frame / list (named numeric columns) as the first arg,
/// or two-plus bare numeric-vector args. Non-numeric columns are skipped.
fn extract_columns(a: &[EvalArg]) -> (Vec<Vec<f64>>, Vec<String>) {
    let first = a.iter().find(|e| e.name.is_none()).map(|e| &e.value);
    // data.frame — the common pairs() input.
    if let Some(RVal::DataFrame(df)) = first {
        let mut cols = Vec::new();
        let mut names = Vec::new();
        for (nm, v) in &df.columns {
            if let Ok(reals) = v.as_reals() {
                let col: Vec<f64> = reals.into_iter().map(|x| x.unwrap_or(r2_types::na::NA_CELL)).collect();
                if !col.is_empty() {
                    cols.push(col);
                    names.push(nm.to_string());
                }
            }
        }
        return (cols, names);
    }
    // Plain list of named numeric columns.
    if let Some(RVal::List(items, _)) = first {
        let mut cols = Vec::new();
        let mut names = Vec::new();
        for (idx, (nm, v)) in items.iter().enumerate() {
            if let Ok(reals) = v.as_reals() {
                let col: Vec<f64> = reals.into_iter().map(|x| x.unwrap_or(r2_types::na::NA_CELL)).collect();
                if !col.is_empty() {
                    cols.push(col);
                    names.push(nm.as_ref().map(|s| s.to_string())
                        .unwrap_or_else(|| format!("V{}", idx + 1)));
                }
            }
        }
        return (cols, names);
    }
    // Fallback: multiple bare numeric vectors → columns V1, V2, …
    let mut cols = Vec::new();
    let mut names = Vec::new();
    for (i, e) in a.iter().filter(|e| e.name.is_none()).enumerate() {
        if let Ok(reals) = e.value.as_reals() {
            let col: Vec<f64> = reals.into_iter().map(|x| x.unwrap_or(r2_types::na::NA_CELL)).collect();
            if !col.is_empty() {
                cols.push(col);
                names.push(format!("V{}", i + 1));
            }
        }
    }
    (cols, names)
}

/// `pairs(x)` — scatterplot matrix. `x` is a data.frame / list of numeric
/// columns (or several numeric vectors). Draws an n×n grid: the diagonal
/// shows each variable's name; cell (row i, col j) scatters column j on x
/// against column i on y (R convention). Honors `col=`/`pch=`/`cex=`.
pub fn bi_pairs(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let (cols, names) = extract_columns(a);
    let n = cols.len();
    if n < 2 {
        return Err(R2Err {
            msg: "pairs(): need at least 2 numeric columns".into(),
            kind: ErrKind::Runtime,
        });
    }

    let main = gn(a, "main").map(|v| val_to_str(&v)).unwrap_or_default();
    let pch = gn(a, "pch").and_then(int).unwrap_or_else(|| with_device(|d| d.params.pch));
    let cex = gn(a, "cex").and_then(num).unwrap_or(1.0);
    // R: cex.labels sizes the names on the diagonal; labels= replaces them.
    let cex_labels = gn(a, "cex.labels").and_then(num).unwrap_or(1.0);
    let names: Vec<String> = match gn(a, "labels") {
        Some(RVal::Character(v, _)) => (0..n).map(|i| v.get(i).cloned().flatten().map(|s| s.to_string()).unwrap_or_else(|| names[i].to_string())).collect(),
        _ => names.iter().map(|s| s.to_string()).collect(),
    };
    let dev_col = with_device(|d| d.params.col.clone());
    let point_cols = color_vec(gn(a, "col"), &dev_col);

    // pairs() owns the whole figure — begin_plot opens a fresh panel and
    // returns its (x, y, w, h); with no mfrow active that's the full canvas.
    let (ox, oy, w, h) = begin_plot();

    // Per-variable data range, computed once: the x-axis of column j and the
    // y-axis of row i both use variable k's range (xr guarded against zero).
    let rng: Vec<(f64, f64, f64)> = cols.iter().map(|c| {
        let (lo, hi) = minmax(c);
        let r = if (hi - lo).abs() < 1e-10 { 1.0 } else { hi - lo };
        (lo, hi, r)
    }).collect();

    // Reserve outer margins for the edge tick labels (R's oma equivalent):
    // left/bottom always carry ticks; top/right carry the alternating ones.
    let title_h = if main.is_empty() { 4.0 } else { 24.0 };
    // Tick text is known before the layout, so the side margins can hold the
    // widest of it: "14202.5" ran off the page in a fixed 30px.
    let opts = LabelOpts::from_args(a);
    let ticks: Vec<[String; 3]> = rng.iter().map(|&(lo, _, r)| [0.0, 0.5, 1.0].map(|f| fmt_tick(lo + f * r, r))).collect();
    let widest = |odd: bool| (0..n).filter(|i| (i % 2 == 1) == odd)
        .flat_map(|i| ticks[i].iter()).map(|t| text_w(t, 8.0 * opts.cex_axis, false)).fold(0.0_f64, f64::max);
    let y_upright = matches!(opts.las, 0 | 3);
    let side = |odd: bool| if y_upright { 16.0 } else { (widest(odd) + 8.0).clamp(24.0, w / 5.0) };
    let (oml, omr, omt, omb) = (side(false), side(true), 16.0, 22.0);
    let gx = ox + oml;
    let gy = oy + title_h + omt;
    let gw = (w - oml - omr).max(1.0);
    let gh = (h - title_h - omt - omb).max(1.0);
    let cell_w = gw / n as f64;
    let cell_h = gh / n as f64;
    let pad = 6.0;

    let mut frag = String::new();
    if !main.is_empty() {
        frag.push_str(&format!(
            r#"<text x="{:.1}" y="{:.1}" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="15px" font-weight="bold" fill="black">{}</text>"#,
            ox + w / 2.0, oy + 18.0, escape_xml(&main)));
    }

    // Inner plotting region of a cell (cell minus padding minus a 4px inset).
    let in_x = |j: usize| gx + j as f64 * cell_w + pad + 4.0;
    let in_w = (cell_w - 2.0 * pad - 8.0).max(1.0);
    let in_y = |i: usize| gy + i as f64 * cell_h + pad + 4.0;
    let in_h = (cell_h - 2.0 * pad - 8.0).max(1.0);

    // One size for every name, as R's cex.labels: the largest that lets each fit.
    let label_size = names.iter().map(|s| label_lines(s, cell_w - 2.0 * pad - 8.0, cell_h - 2.0 * pad - 4.0, 13.0 * cex_labels).0).fold(f64::INFINITY, f64::min);
    for i in 0..n {            // row → y variable
        for j in 0..n {        // col → x variable
            let cx0 = gx + j as f64 * cell_w + pad;
            let cy0 = gy + i as f64 * cell_h + pad;
            let cwd = cell_w - 2.0 * pad;
            let chd = cell_h - 2.0 * pad;
            // Cell border.
            frag.push_str(&format!(
                r#"<rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" fill="none" stroke="black" stroke-width="1.5"/>"#,
                cx0, cy0, cwd, chd));
            if i == j {
                // Diagonal — the variable's name, shrunk to its box as R's
                // cex.labels default does, and on two lines when that lets it
                // stay larger ("Culmen Length (mm)" spilled over two boxes).
                let (_, rows) = label_lines(&names[i], cwd - 8.0, chd - 4.0, 13.0 * cex_labels);
                let size = label_size;
                let top = cy0 + chd / 2.0 - (rows.len() as f64 - 1.0) * size * 0.6 + size * 0.35;
                for (r, line) in rows.iter().enumerate() {
                    frag.push_str(&format!(
                        r#"<text x="{:.1}" y="{:.1}" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="{:.1}px" font-weight="bold" fill="black">{}</text>"#,
                        cx0 + cwd / 2.0, top + r as f64 * size * 1.2, size, escape_xml(line)));
                }
            } else {
                let (xmin, _, xr) = rng[j];
                let (ymin, _, yr) = rng[i];
                let xs = &cols[j];
                let ys = &cols[i];
                let (inx, iny) = (in_x(j), in_y(i));
                let m = xs.len().min(ys.len());
                for k in 0..m {
                    let px = inx + (xs[k] - xmin) / xr * in_w;
                    let py = iny + in_h - (ys[k] - ymin) / yr * in_h;
                    let c = &point_cols[k % point_cols.len()];
                    frag.push_str(&point_symbol(px, py, 2.0 * cex, pch, c));
                }
            }
        }
    }

    // Outer-edge tick labels, alternating sides so each variable's scale is
    // drawn exactly once (R-faithful): column j → bottom if even, top if odd;
    // row i → left if even, right if odd. Three ticks per axis (min/mid/max).
    // Honor the shared graphical params (par() + per-call) like every other
    // plot: col.axis / cex.axis colour & size the ticks, las rotates them
    // (x on las 2/3, y on las 0/3 — same rule as render_axis_ticks).
    // Ticks along a panel shrink to share its length ("13826 14202.5 14579"
    // ran together); where even that is too small the middle one goes.
    let fss = 8.0 * opts.cex_axis;
    let col = opts.col_axis.clone();
    let (x_rot, y_rot) = (matches!(opts.las, 2 | 3), y_upright);
    let fit = |t: &[String; 3], room: f64| -> (f64, bool) {
        let wide = t.iter().map(|s| text_w(s, 1.0, false)).fold(0.0_f64, f64::max).max(1e-9);
        let size = (room / 2.0 - 3.0) / wide;
        if size >= 6.0 { (size.min(fss), true) } else { (((room - 4.0) / wide).clamp(5.0, fss), false) }
    };
    let mut tick = |x: f64, y: f64, anchor: &str, rot: bool, size: f64, txt: &str| {
        let t = escape_xml(txt);
        let xform = if rot { format!(r#" transform="rotate(-90,{:.1},{:.1})""#, x, y) } else { String::new() };
        frag.push_str(&format!(
            r#"<text x="{:.1}" y="{:.1}" text-anchor="{}" font-family="Arial, Helvetica, sans-serif" font-size="{:.1}px" fill="{}"{}>{}</text>"#,
            x, y, anchor, size, col, xform, t));
    };
    for j in 0..n {                       // x-axis ticks for column j
        let on_top = j % 2 == 1;
        let ty = if on_top { gy - 5.0 } else { gy + gh + 11.0 };
        let anchor = if x_rot { "end" } else { "middle" };
        let (size, mid) = if x_rot { (fss, true) } else { fit(&ticks[j], in_w) };
        for (k, f) in [0.0_f64, 0.5, 1.0].into_iter().enumerate() {
            if k == 1 && !mid { continue; }
            tick(in_x(j) + f * in_w, ty, anchor, x_rot, size, &ticks[j][k]);
        }
    }
    for i in 0..n {                       // y-axis ticks for row i
        let on_right = i % 2 == 1;
        let anchor = if y_rot { "middle" } else if on_right { "start" } else { "end" };
        let tx = if on_right { gx + gw + 4.0 } else { gx - 4.0 };
        let (size, mid) = if y_rot { fit(&ticks[i], in_h) } else { (fss.min(in_h / 3.0), true) };
        for (k, f) in [0.0_f64, 0.5, 1.0].into_iter().enumerate() {
            if k == 1 && !mid { continue; }
            tick(tx, in_y(i) + in_h - f * in_h + 3.0, anchor, y_rot, size, &ticks[i][k]);
        }
    }

    with_device(|d| d.svg_body.push_str(&frag));
    match crate::device::finish_plot("pairs.svg") {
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

/// `pie(x, labels=, col=, main=)` — pie chart of non-negative values.
/// Slices are proportional to `x`; default colours cycle the R palette.
pub fn bi_pie(a: &[EvalArg]) -> Result<RVal, R2Err> {
    use std::f64::consts::PI;
    let x: Vec<f64> = gv(a, 0).as_reals()?.into_iter().flatten().filter(|v| *v > 0.0).collect();
    if x.is_empty() {
        return Err(R2Err {
            msg: "pie(): need at least one positive value".into(),
            kind: ErrKind::Runtime,
        });
    }
    let total: f64 = x.iter().sum();
    let labels: Vec<String> = match gn(a, "labels") {
        Some(RVal::Character(v, _)) =>
            v.iter().map(|s| s.as_ref().map(|x| x.to_string()).unwrap_or_default()).collect(),
        _ => (1..=x.len()).map(|i| i.to_string()).collect(),
    };
    let slice_cols: Vec<String> = match gn(a, "col") {
        Some(c) => color_vec(Some(c), "gray"),
        None => (0..x.len()).map(|i| r_palette(i as i32 + 1).to_string()).collect(),
    };
    let main = gn(a, "main").map(|v| val_to_str(&v)).unwrap_or_default();

    let (ox, oy, w, h) = begin_plot();
    // A pie has no Cartesian data coords — clear them so a stray overlay
    // doesn't try to align to a nonexistent axis system.
    with_device(|d| d.coords = None);
    let cx = ox + w / 2.0;
    let cy = oy + h / 2.0 + if main.is_empty() { 0.0 } else { 10.0 };
    let r = w.min(h) / 2.0 * 0.68;

    let mut frag = String::new();
    if !main.is_empty() {
        frag.push_str(&format!(
            r#"<text x="{:.1}" y="{:.1}" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="15px" font-weight="bold" fill="black">{}</text>"#,
            cx, oy + 20.0, escape_xml(&main)));
    }
    let mut a0 = -PI / 2.0; // start at 12 o'clock
    for (i, &val) in x.iter().enumerate() {
        let frac = val / total;
        let a1 = a0 + frac * 2.0 * PI;
        let (x0, y0) = (cx + r * smath::cos(a0), cy + r * smath::sin(a0));
        let (x1, y1) = (cx + r * smath::cos(a1), cy + r * smath::sin(a1));
        let large = if frac > 0.5 { 1 } else { 0 };
        let color = &slice_cols[i % slice_cols.len()];
        frag.push_str(&format!(
            r#"<path d="M{:.1},{:.1} L{:.1},{:.1} A{:.1},{:.1} 0 {} 1 {:.1},{:.1} Z" fill="{}" stroke="white" stroke-width="1"/>"#,
            cx, cy, x0, y0, r, r, large, x1, y1, color));
        // Label at the slice's mid-angle, just outside the radius.
        let am = (a0 + a1) / 2.0;
        let (lx, ly) = (cx + (r + 16.0) * smath::cos(am), cy + (r + 16.0) * smath::sin(am));
        let anchor = if smath::cos(am) > 0.1 { "start" } else if smath::cos(am) < -0.1 { "end" } else { "middle" };
        if let Some(lab) = labels.get(i) {
            frag.push_str(&format!(
                r#"<text x="{:.1}" y="{:.1}" text-anchor="{}" font-family="Arial, Helvetica, sans-serif" font-size="11px" fill="black">{}</text>"#,
                lx, ly + 3.0, anchor, escape_xml(lab)));
        }
        a0 = a1;
    }

    with_device(|d| d.svg_body.push_str(&frag));
    match crate::device::finish_plot("pie.svg") {
        Some(p) => Ok(rstr(&p)),
        None => Ok(RVal::Null),
    }
}

/// Extract columns + names from a matrix / data.frame / plain vector.
fn matrix_columns(v: &RVal) -> (Vec<Vec<f64>>, Vec<String>) {
    match v {
        RVal::Matrix(m) => {
            let cols = (0..m.ncol).map(|j| m.col_slice(j).to_vec()).collect();
            let names = (0..m.ncol).map(|j| {
                m.col_names.as_ref().and_then(|n| n.get(j)).map(|s| s.to_string())
                    .unwrap_or_else(|| format!("V{}", j + 1))
            }).collect();
            (cols, names)
        }
        RVal::DataFrame(df) => {
            let mut cols = Vec::new();
            let mut names = Vec::new();
            for (nm, col) in &df.columns {
                if let Ok(r) = col.as_reals() {
                    cols.push(r.into_iter().map(|x| x.unwrap_or(r2_types::na::NA_CELL)).collect());
                    names.push(nm.to_string());
                }
            }
            (cols, names)
        }
        other => match other.as_reals() {
            Ok(r) => (vec![r.into_iter().map(|x| x.unwrap_or(r2_types::na::NA_CELL)).collect()], vec!["V1".into()]),
            Err(_) => (Vec::new(), Vec::new()),
        },
    }
}

/// `matplot(x, y, type=, col=, pch=)` — plot the columns of a matrix (or
/// `matplot(y)` with x = row index) as separate series, each in its own
/// palette colour + symbol. Honors `type` p/l/b/o.
pub fn bi_matplot(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let pos: Vec<&RVal> = a.iter().filter(|e| e.name.is_none()).map(|e| &e.value).collect();
    let (xarg, yarg) = match pos.len() {
        0 => return Err(R2Err { msg: "matplot(): need a matrix or x, y".into(), kind: ErrKind::Runtime }),
        1 => (None, pos[0]),
        _ => (Some(pos[0]), pos[1]),
    };
    let (ycols, ynames) = matrix_columns(yarg);
    if ycols.is_empty() {
        return Err(R2Err { msg: "matplot(): no numeric columns in y".into(), kind: ErrKind::Runtime });
    }
    let nrow = ycols.iter().map(|c| c.len()).max().unwrap_or(0);
    let xcols: Vec<Vec<f64>> = match xarg {
        Some(xv) => {
            let (xc, _) = matrix_columns(xv);
            if xc.is_empty() { vec![(1..=nrow).map(|i| i as f64).collect()] } else { xc }
        }
        None => vec![(1..=nrow).map(|i| i as f64).collect()],
    };
    let x_for = |j: usize| -> &Vec<f64> { &xcols[j % xcols.len()] };

    let title = gn(a, "main").map(|v| val_to_str(&v)).unwrap_or_default();
    let xlab  = gn(a, "xlab").map(|v| val_to_str(&v)).unwrap_or_else(|| "x".into());
    let ylab  = gn(a, "ylab").map(|v| val_to_str(&v)).unwrap_or_else(|| "y".into());
    let opts  = LabelOpts::from_args(a);
    let ptype = gn(a, "type").map(|v| val_to_str(&v)).unwrap_or_else(|| "p".into());
    let user_cols = gn(a, "col").map(|c| color_vec(Some(c), "black"));

    // Ranges across every series.
    let mut xmin = f64::INFINITY; let mut xmax = f64::NEG_INFINITY;
    let mut ymin = f64::INFINITY; let mut ymax = f64::NEG_INFINITY;
    for (j, yc) in ycols.iter().enumerate() {
        let xc = x_for(j);
        for &v in yc { if v.is_finite() { ymin = ymin.min(v); ymax = ymax.max(v); } }
        for &v in xc { if v.is_finite() { xmin = xmin.min(v); xmax = xmax.max(v); } }
    }
    if !xmin.is_finite() { xmin = 0.0; xmax = 1.0; }
    if !ymin.is_finite() { ymin = 0.0; ymax = 1.0; }
    let pad = 0.04;
    let xr0 = if (xmax - xmin).abs() < 1e-10 { 1.0 } else { xmax - xmin };
    let yr0 = if (ymax - ymin).abs() < 1e-10 { 1.0 } else { ymax - ymin };
    let (xmin, xmax) = (xmin - xr0 * pad, xmax + xr0 * pad);
    let (ymin, ymax) = (ymin - yr0 * pad, ymax + yr0 * pad);
    let xrange = xmax - xmin; let yrange = ymax - ymin;

    let (ox, oy, w, h) = begin_plot();
    let (ml, mr, mt, mb) = resolve_margins(a, (78.0, 20.0, 36.0, 40.0));
    let pw = w - ml - mr; let ph = h - mt - mb;
    with_device(|d| d.coords = Some(crate::device::PlotCoords {
        px0: ox + ml, py0: oy + mt, pw, ph, xmin, xmax, ymin, ymax,
    }));

    let panel = PanelRect { ox, oy, w, h, ml, mt, pw, ph };
    let mut frag = format!(
        r#"<rect class="plot-region" data-usr="{}" x="{}" y="{}" width="{}" height="{}" fill="none" stroke="black" stroke-width="1.5"/>"#, crate::device::usr_text(),
        ox + ml, oy + mt, pw, ph);
    frag.push_str(&render_chrome(&panel, &title, "", &xlab, &ylab, &opts));
    frag.push_str(&render_axis_ticks(&panel, xmin, xmax, ymin, ymax, xrange, yrange, &opts));

    let to_px = |xv: f64, yv: f64| -> (f64, f64) {
        (ox + ml + (xv - xmin) / xrange * pw,
         oy + mt + ph - (yv - ymin) / yrange * ph)
    };
    let draw_lines  = matches!(ptype.as_str(), "l" | "b" | "o");
    let draw_points = matches!(ptype.as_str(), "p" | "b" | "o");
    let pch_cycle = [1, 2, 0, 5, 3, 4, 6];

    for (j, yc) in ycols.iter().enumerate() {
        let xc = x_for(j);
        let color = match &user_cols {
            Some(c) => c[j % c.len()].clone(),
            None => r_palette(j as i32 + 1).to_string(),
        };
        let pch = pch_cycle[j % pch_cycle.len()];
        let n = xc.len().min(yc.len());
        let pts: Vec<(f64, f64)> = (0..n).map(|i| to_px(xc[i], yc[i])).collect();
        if draw_lines && pts.len() > 1 {
            let path = path_data(&pts);
            frag.push_str(&format!(
                r#"<path d="{}" fill="none" stroke="{}" stroke-width="1.5"/>"#, path, color));
        }
        if draw_points {
            for &(px, py) in &pts {
                frag.push_str(&point_symbol(px, py, 3.0, pch, &color));
            }
        }
    }
    let _ = ynames;

    with_device(|d| d.svg_body.push_str(&frag));
    match crate::device::finish_plot("matplot.svg") {
        Some(p) => Ok(rstr(&p)),
        None => Ok(RVal::Null),
    }
}

/// `hist(x, breaks=, main=)` — text + SVG histogram into the device.
pub fn bi_hist(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let x: Vec<f64> = gv(a, 0).as_reals()?.into_iter().filter_map(|x| x).collect();
    // R's breaks and counts (crate::histogram), for the object returned
    // and for the bars drawn — one computation, so the picture is the
    // numbers. `plot = FALSE` returns the object and draws nothing.
    let hg = crate::histogram::compute(&x, gn(a, "breaks").as_ref())?;
    let obj = crate::histogram::to_rval(&hg, "x");
    let plot = gn(a, "plot").and_then(|v| v.as_logicals().ok())
        .and_then(|v| v.first().copied().flatten()).unwrap_or(true);
    if !plot { return Ok(obj); }
    let title = gn(a, "main").map(|v| val_to_str(&v)).unwrap_or_else(|| "Histogram".into());
    let sub   = gn(a, "sub" ).map(|v| val_to_str(&v)).unwrap_or_default();
    let xlab  = gn(a, "xlab").map(|v| val_to_str(&v)).unwrap_or_else(|| "x".into());
    let ylab  = gn(a, "ylab").map(|v| val_to_str(&v)).unwrap_or_else(|| "Frequency".into());

    let opts = LabelOpts::from_args(a);
    // R-style named color args. `col` = fill of each bar. `border` =
    // outline stroke. Defaults match R's hist(): light gray fill
    // with a black outline. User-supplied colors pass through
    // unchanged so any CSS name or "#rrggbb" works.
    let col_fill   = gn(a, "col"   ).map(|v| val_to_str(&v)).unwrap_or_else(|| "lightgray".into());
    let col_border = gn(a, "border").map(|v| val_to_str(&v)).unwrap_or_else(|| "black".into());

    // The breaks' range, then a 4 % cushion on each side so the first /
    // last bars don't sit flush against the axis frame. Y-axis stays
    // anchored at 0 (histogram convention).
    let (xmin_raw, xmax_raw) = (hg.breaks[0], hg.breaks[hg.breaks.len() - 1]);
    let xrange_raw = if (xmax_raw - xmin_raw).abs() < 1e-10 { 1.0 } else { xmax_raw - xmin_raw };
    let pad = 0.04;
    let (xmin, xmax) = match lim_arg(a, "xlim") {
        Some((lo, hi)) => (lo - (hi - lo) * pad, hi + (hi - lo) * pad),
        None => (xmin_raw - xrange_raw * pad, xmax_raw + xrange_raw * pad),
    };
    let counts: Vec<usize> = hg.counts.iter().map(|&c| c as usize).collect();
    let max_count = *counts.iter().max().unwrap_or(&1);
    let (y0, y1) = lim_arg(a, "ylim").unwrap_or((0.0, if max_count > 0 { max_count as f64 } else { 1.0 }));

    let (ox, oy, w, h) = begin_plot();
    // mb tightened from 50 to 40: the new xlab placement (right
    // below tick labels) no longer needs the extra 10 px margin
    // and the plot region gets that height back.
    let (ml, mr, mt, mb) = resolve_margins(a, (78.0, 20.0, 36.0, 40.0));
    let pw = w - ml - mr;
    let ph = h - mt - mb;
    // lines(density(x)) and the like draw over the bars in these coordinates
    with_device(|d| d.coords = Some(crate::device::PlotCoords {
        px0: ox + ml, py0: oy + mt, pw, ph, xmin, xmax, ymin: y0, ymax: y1,
    }));

    let mut frag = String::new();

    // Plot area frame.
    frag.push_str(&format!(
        r#"<rect class="plot-region" data-usr="{}" x="{}" y="{}" width="{}" height="{}" fill="none" stroke="black" stroke-width="1.5"/>"#, crate::device::usr_text(),
        ox + ml, oy + mt, pw, ph
    ));

    // Bars positioned over the padded x-axis so the cushion shows
    // on both sides. Each bar paints with `col` fill and `border`
    // stroke; R's hist() defaults are lightgray / black.
    let xrange_padded = xmax - xmin;
    // bars are kept inside the region, as R clips them to it
    let (left, right) = (ox + ml, ox + ml + pw);
    for (i, &count) in counts.iter().enumerate() {
        let bh = ((count as f64 - y0) / (y1 - y0) * ph).clamp(0.0, ph);
        let (bin_lo, bin_hi) = (hg.breaks[i], hg.breaks[i + 1]);
        let bx = (ox + ml + (bin_lo - xmin) / xrange_padded * pw).clamp(left, right);
        let bx_hi = (ox + ml + (bin_hi - xmin) / xrange_padded * pw).clamp(left, right);
        let bw_px = bx_hi - bx;
        if bw_px <= 0.0 { continue; }
        let by = oy + mt + ph - bh;
        frag.push_str(&format!(
            r#"<rect x="{:.2}" y="{:.2}" width="{:.2}" height="{:.2}" fill="{}" stroke="{}" stroke-width="0.5"/>"#,
            bx, by, bw_px, bh, col_fill, col_border
        ));
    }

    // Shared chrome — title / sub / xlab / ylab with R-style options.
    let panel = PanelRect { ox, oy, w, h, ml, mt, pw, ph };
    frag.push_str(&render_chrome(&panel, &title, &sub, &xlab, &ylab, &opts));

    // Axis ticks: x-axis along data range, y-axis 0..max_count (or the limits).
    frag.push_str(&render_axis_ticks(&panel, xmin, xmax, y0, y1,
                                     xmax - xmin, y1 - y0, &opts));

    with_device(|d| d.svg_body.push_str(&frag));
    crate::device::finish_plot("hist.svg");
    Ok(obj)
}

/// `boxplot(g1=, g2=, ..., main=)` — multi-group box-and-whisker into the device.
pub fn bi_boxplot(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let title = gn(a, "main").map(|v| val_to_str(&v)).unwrap_or("Boxplot".into());

    // R-style named color args.
    //   col       = fill of each box     (default: light blue like R)
    //   border    = outline + whiskers   (default: black)
    //   medcol    = median bar           (default: black)
    let col_box    = gn(a, "col"    ).map(|v| val_to_str(&v)).unwrap_or_else(|| "lightblue".into());
    let col_border = gn(a, "border" ).map(|v| val_to_str(&v)).unwrap_or_else(|| "black".into());
    let col_med    = gn(a, "medcol" ).map(|v| val_to_str(&v)).unwrap_or_else(|| col_border.clone());

    let mut groups: Vec<(String, Vec<f64>)> = Vec::new();
    for (gi, arg) in a.iter().enumerate() {
        let nm = arg.name.as_ref().map(|n| n.as_ref());
        // Skip args that name themselves as known scalar opts.
        if matches!(nm, Some("main") | Some("col") | Some("border") | Some("medcol")
                       | Some("sub") | Some("xlab") | Some("ylab")
                       | Some("cex.main") | Some("cex.sub") | Some("cex.lab") | Some("cex.axis")
                       | Some("font.main") | Some("font.sub") | Some("font.lab") | Some("font.axis")
                       | Some("col.main") | Some("col.sub") | Some("col.lab") | Some("col.axis")
                       | Some("las"))
        { continue; }
        let data: Vec<f64> = arg.value.as_reals()?.into_iter().flatten().filter(|x| !x.is_nan()).collect();
        let name = arg.name.as_ref().map(|n| n.to_string()).unwrap_or(format!("V{}", gi + 1));
        groups.push((name, data));
    }
    if groups.is_empty() {
        return Err(R2Err { msg: "boxplot needs data".into(), kind: ErrKind::Runtime });
    }

    let (ox, oy, w, h) = begin_plot();
    let (ml, mr, mt, mb) = resolve_margins(a, (78.0, 30.0, 36.0, 50.0));
    let pw = w - ml - mr;
    let ph = h - mt - mb;

    // 4 % cushion on the y-axis so whiskers aren't flush with the
    // frame. Same convention as bi_plot / bi_hist.
    let raw_min = groups.iter().flat_map(|(_, d)| d.iter()).cloned().fold(f64::INFINITY, f64::min);
    let raw_max = groups.iter().flat_map(|(_, d)| d.iter()).cloned().fold(f64::NEG_INFINITY, f64::max);
    let raw_range = if (raw_max - raw_min).abs() < 1e-10 { 1.0 } else { raw_max - raw_min };
    let all_min = raw_min - raw_range * 0.04;
    let all_max = raw_max + raw_range * 0.04;
    let range = all_max - all_min;

    let opts = LabelOpts::from_args(a);
    let sub  = gn(a, "sub" ).map(|v| val_to_str(&v)).unwrap_or_default();
    let xlab = gn(a, "xlab").map(|v| val_to_str(&v)).unwrap_or_default();
    let ylab = gn(a, "ylab").map(|v| val_to_str(&v)).unwrap_or_default();

    // the boxes stand at x = 1, 2, ... as in R
    let ng = groups.len() as f64;
    with_device(|d| d.coords = Some(crate::device::PlotCoords {
        px0: ox + ml, py0: oy + mt, pw, ph, xmin: 0.5, xmax: ng + 0.5, ymin: all_min, ymax: all_max,
    }));

    let mut frag = String::new();

    // Plot frame.
    frag.push_str(&format!(
        r#"<rect class="plot-region" data-usr="{}" x="{}" y="{}" width="{}" height="{}" fill="none" stroke="black" stroke-width="1.5"/>"#, crate::device::usr_text(),
        ox + ml, oy + mt, pw, ph
    ));

    let bw = pw / ng * 0.6;
    let gap = pw / ng;

    for (i, (name, data)) in groups.iter().enumerate() {
        if data.len() < 2 { continue; }
        let mut sorted = data.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        // Tukey's hinges (R's fivenum), and whiskers ending on the most
        // extreme values within 1.5 IQR of them, as R's boxplot.stats
        let n = sorted.len();
        let at = |d: f64| 0.5 * (sorted[d.floor() as usize - 1] + sorted[d.ceil() as usize - 1]);
        let n4 = ((n as f64 + 3.0) / 2.0).floor() / 2.0;
        let (q1, median, q3) = (at(n4), at((n as f64 + 1.0) / 2.0), at(n as f64 + 1.0 - n4));
        let iqr = q3 - q1;
        let lower_fence = sorted.iter().cloned().find(|v| *v >= q1 - 1.5 * iqr).unwrap_or(sorted[0]);
        let upper_fence = sorted.iter().rev().cloned().find(|v| *v <= q3 + 1.5 * iqr).unwrap_or(sorted[n - 1]);

        let cx = ox + ml + gap * i as f64 + gap / 2.0;
        let map_y = |v: f64| oy + mt + ph - (v - all_min) / range * ph;

        frag.push_str(&format!(r#"<line x1="{:.0}" y1="{:.0}" x2="{:.0}" y2="{:.0}" stroke="{}"/>"#, cx, map_y(lower_fence), cx, map_y(q1), col_border));
        frag.push_str(&format!(r#"<line x1="{:.0}" y1="{:.0}" x2="{:.0}" y2="{:.0}" stroke="{}"/>"#, cx, map_y(q3), cx, map_y(upper_fence), col_border));
        frag.push_str(&format!(r#"<line x1="{:.0}" y1="{:.0}" x2="{:.0}" y2="{:.0}" stroke="{}"/>"#, cx - bw / 4.0, map_y(lower_fence), cx + bw / 4.0, map_y(lower_fence), col_border));
        frag.push_str(&format!(r#"<line x1="{:.0}" y1="{:.0}" x2="{:.0}" y2="{:.0}" stroke="{}"/>"#, cx - bw / 4.0, map_y(upper_fence), cx + bw / 4.0, map_y(upper_fence), col_border));
        let by = map_y(q3); let bh = map_y(q1) - by;
        frag.push_str(&format!(r#"<rect x="{:.0}" y="{:.0}" width="{:.0}" height="{:.0}" fill="{}" stroke="{}"/>"#, cx - bw / 2.0, by, bw, bh, col_box, col_border));
        frag.push_str(&format!(r#"<line x1="{:.0}" y1="{:.0}" x2="{:.0}" y2="{:.0}" stroke="{}" stroke-width="2"/>"#, cx - bw / 2.0, map_y(median), cx + bw / 2.0, map_y(median), col_med));
        // values beyond the whiskers are outliers, drawn as R draws them
        for v in sorted.iter().filter(|v| **v < lower_fence || **v > upper_fence) {
            frag.push_str(&format!(r#"<circle class="outlier" cx="{:.1}" cy="{:.1}" r="3" fill="none" stroke="black"/>"#, cx, map_y(*v)));
        }
        // Group name beneath the box, honoring `las` (horizontal default,
        // vertical for las=2/3) like R.
        frag.push_str(&cat_x_label(cx, oy + mt + ph, opts.las, &opts.col_axis, 10.0, name));
    }

    // Shared chrome — title / subtitle / xlab / ylab + y-axis ticks.
    // No x-axis ticks (group names already drawn above).
    let panel = PanelRect { ox, oy, w, h, ml, mt, pw, ph };
    frag.push_str(&render_chrome(&panel, &title, &sub, &xlab, &ylab, &opts));
    frag.push_str(&render_axis_ticks_ex(&panel, 0.0, ng, all_min, all_max, ng.max(1.0), range, &opts, false));

    with_device(|d| d.svg_body.push_str(&frag));
    crate::device::finish_plot("boxplot.svg");
    Ok(RVal::Null)
}

/// `barplot(heights, names.arg=, main=)` — colour-cycled bars into the device.
pub fn bi_barplot(a: &[EvalArg]) -> Result<RVal, R2Err> {
    let heights: Vec<f64> = gv(a, 0).as_reals()?.into_iter().map(|x| x.filter(|x| !x.is_nan()).unwrap_or(0.0)).collect();
    let title = gn(a, "main").map(|v| val_to_str(&v)).unwrap_or_default();
    let sub   = gn(a, "sub" ).map(|v| val_to_str(&v)).unwrap_or_default();
    let xlab  = gn(a, "xlab").map(|v| val_to_str(&v)).unwrap_or_default();
    let ylab  = gn(a, "ylab").map(|v| val_to_str(&v)).unwrap_or_default();
    let names = gn(a, "names.arg");

    // names.arg, else the vector's own names; R labels nothing otherwise
    let own_names = match gv(a, 0) {
        RVal::Numeric(_, at) | RVal::Integer(_, at) => at.names,
        _ => None,
    };
    let labels: Vec<String> = if let Some(RVal::Character(v, _)) = &names {
        v.iter().map(|x| x.as_ref().map(|s| s.to_string()).unwrap_or_default()).collect()
    } else if let Some(n) = own_names {
        n.iter().map(|s| s.to_string()).collect()
    } else {
        Vec::new()
    };
    let horiz = gn(a, "horiz").is_some_and(|v| matches!(v, RVal::Logical(ref l, _) if l.first() == Some(&Some(true))));

    let opts = LabelOpts::from_args(a);
    // `col` can be a single color OR a character vector that cycles
    // across bars. Default palette is similar to R's `palette()`.
    let col_arg = gn(a, "col");
    let palette: Vec<String> = match col_arg {
        Some(RVal::Character(v, _)) if !v.is_empty() => v.iter()
            .map(|x| x.as_ref().map(|s| s.to_string()).unwrap_or_else(|| "gray".into()))
            .collect(),
        Some(other) => vec![val_to_str(&other)],
        None => vec!["#3b82f6".into(), "#ef4444".into(), "#22c55e".into(),
                     "#f59e0b".into(), "#8b5cf6".into(), "#ec4899".into(),
                     "#06b6d4".into(), "#f97316".into()],
    };
    let col_border = gn(a, "border").map(|v| val_to_str(&v)).unwrap_or_else(|| "black".into());

    let (ox, oy, w, h) = begin_plot();
    let (ml, mr, mt, mb) = resolve_margins(a, (78.0, 20.0, 36.0, 60.0));
    let pw = w - ml - mr;
    let ph = h - mt - mb;
    // R's layout: bars of width 1 with a gap of 0.2 before each, so bar i
    // is centred at 0.7 + 1.2 i; both axes padded 4 % (R's "r" style)
    let n = heights.len().max(1);
    let pad = |lo: f64, hi: f64| { let r = if hi > lo { hi - lo } else { 1.0 }; (lo - r * 0.04, hi + r * 0.04) };
    let (cmin, cmax) = pad(0.2, 1.2 * n as f64);
    let value_lim = if horiz { lim_arg(a, "xlim") } else { lim_arg(a, "ylim") };
    let (vlo, vhi) = value_lim.unwrap_or((heights.iter().cloned().fold(0.0f64, f64::min), heights.iter().cloned().fold(0.0f64, f64::max)));
    let (vmin, vmax) = pad(vlo, vhi);
    let (xmin, xmax, ymin, ymax) = if horiz { (vmin, vmax, cmin, cmax) } else { (cmin, cmax, vmin, vmax) };
    with_device(|d| d.coords = Some(crate::device::PlotCoords {
        px0: ox + ml, py0: oy + mt, pw, ph, xmin, xmax, ymin, ymax,
    }));
    let c = crate::device::PlotCoords { px0: ox + ml, py0: oy + mt, pw, ph, xmin, xmax, ymin, ymax };

    let mut frag = String::new();

    // Plot frame.
    frag.push_str(&format!(
        r#"<rect class="plot-region" data-usr="{}" x="{}" y="{}" width="{}" height="{}" fill="none" stroke="black" stroke-width="1.5"/>"#, crate::device::usr_text(),
        ox + ml, oy + mt, pw, ph
    ));

    let mut mids = Vec::with_capacity(heights.len());
    for (i, &val) in heights.iter().enumerate() {
        let mid = 0.7 + 1.2 * i as f64;
        mids.push(Some(mid));
        // the bar from 0 to its value, as two corners in user coordinates
        let ((x0, y0), (x1, y1)) = if horiz {
            (c.to_px(0.0, mid - 0.5), c.to_px(val, mid + 0.5))
        } else {
            (c.to_px(mid - 0.5, 0.0), c.to_px(mid + 0.5, val))
        };
        let color = &palette[i % palette.len()];
        frag.push_str(&format!(
            r#"<rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" fill="{}" stroke="{}" stroke-width="0.5"/>"#,
            x0.min(x1), y0.min(y1), (x1 - x0).abs(), (y1 - y0).abs(), color, col_border
        ));
        let label = labels.get(i).map(|s| s.as_str()).unwrap_or("");
        if label.is_empty() { continue; }
        if horiz {
            let (_, py) = c.to_px(0.0, mid);
            frag.push_str(&format!(
                r#"<text x="{:.1}" y="{:.1}" text-anchor="end" font-family="Arial, Helvetica, sans-serif" font-size="10px" fill="{}">{}</text>"#,
                ox + ml - 5.0, py + 3.0, opts.col_axis, escape_xml(label)));
        } else {
            let (px, _) = c.to_px(mid, 0.0);
            frag.push_str(&cat_x_label(px, oy + mt + ph, opts.las, &opts.col_axis, 10.0, label));
        }
    }

    // Shared chrome — title, subtitle, xlab, ylab, ticks on the value axis.
    let panel = PanelRect { ox, oy, w, h, ml, mt, pw, ph };
    frag.push_str(&render_chrome(&panel, &title, &sub, &xlab, &ylab, &opts));
    frag.push_str(&render_axis_ticks_xy(&panel, xmin, ymin, xmax - xmin, ymax - ymin, &opts, horiz, !horiz));

    with_device(|d| d.svg_body.push_str(&frag));
    crate::device::finish_plot("barplot.svg");
    // the bar midpoints, as R's barplot returns them
    let mids: Vec<f64> = mids.into_iter().flatten().collect();
    let n = mids.len();
    Ok(RVal::Matrix(Matrix::new(mids, n, 1)))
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

/// Width of `s` in px at font size `size`, from Arial's average advance
/// (digits 0.556 em; bold letters a little wider). Enough to fit text in a box.
fn text_w(s: &str, size: f64, bold: bool) -> f64 {
    let em: f64 = s.chars().map(|c| match c {
        '.' | ',' | ':' | ';' | 'i' | 'l' | 'j' | '\'' | '|' => 0.28,
        ' ' | '(' | ')' | '[' | ']' | '/' | 'f' | 't' | 'r' | '-' => 0.33,
        'm' | 'w' | 'M' | 'W' => 0.85,
        c if c.is_ascii_uppercase() => 0.70,
        _ => 0.556,
    }).sum();
    em * size * if bold { 1.08 } else { 1.0 }
}

/// A diagonal name for `pairs`: the font size and lines that fit `w` × `h`,
/// at most `max` px. One line if it fits at 9px or more; otherwise two lines,
/// split at the space nearest the middle, when that is larger.
fn label_lines(name: &str, w: f64, h: f64, max: f64) -> (f64, Vec<String>) {
    let one = (w / text_w(name, 1.0, true).max(1e-9)).min(max).min(h * 0.8);
    let mid = name.len() / 2;
    let split = name.char_indices().filter(|&(_, c)| c == ' ').map(|(k, _)| k)
        .min_by_key(|&k| (k as i64 - mid as i64).abs());
    if let (Some(k), true) = (split, one < 9.0_f64.min(max)) {
        let (a, b) = (name[..k].trim().to_string(), name[k..].trim().to_string());
        let wide = text_w(&a, 1.0, true).max(text_w(&b, 1.0, true)).max(1e-9);
        let two = (w / wide).min(max).min(h / 2.6);
        if two > one { return (two.max(5.0), vec![a, b]); }
    }
    (one.max(5.0), vec![name.to_string()])
}
