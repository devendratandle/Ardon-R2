//! What every plot shares: labels, margins, colours, symbols, limits, axes and ticks.

use crate::device::with_device;
use crate::{gn, val_to_str};
use r2_types::{EvalArg, RVal};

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

pub(crate) fn num(v: RVal) -> Option<f64> { v.as_reals().ok()?.into_iter().next()? }

pub(crate) fn int(v: RVal) -> Option<i32> { v.as_reals().ok()?.into_iter().next()?.map(|x| x as i32) }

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
pub(crate) fn font_attrs(code: i32) -> &'static str {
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
pub(crate) fn fmt_tick(v: f64, range: f64) -> String {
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

/// Width of `s` in px at font size `size`, from Arial's average advance
/// (digits 0.556 em; bold letters a little wider). Enough to fit text in a box.
pub(crate) fn text_w(s: &str, size: f64, bold: bool) -> f64 {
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
pub(crate) fn label_lines(name: &str, w: f64, h: f64, max: f64) -> (f64, Vec<String>) {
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
