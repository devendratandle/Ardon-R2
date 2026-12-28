//! Many columns at once: pairs() and matplot().

use crate::device::{begin_plot, with_device};
use crate::{gn, val_to_str};
use crate::overlays::path_data;
use crate::plots::*;
use r2_types::{ErrKind, EvalArg, R2Err, RVal};

/// Min/max of a slice, ignoring non-finite values.
pub(crate) fn minmax(v: &[f64]) -> (f64, f64) {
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
pub(crate) fn extract_columns(a: &[EvalArg]) -> (Vec<Vec<f64>>, Vec<String>) {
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

/// Extract columns + names from a matrix / data.frame / plain vector.
pub(crate) fn matrix_columns(v: &RVal) -> (Vec<Vec<f64>>, Vec<String>) {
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
