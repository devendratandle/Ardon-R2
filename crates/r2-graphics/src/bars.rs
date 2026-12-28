//! hist(), boxplot(), barplot() and pie().

use r2_kernel::smath;
use crate::device::{begin_plot, with_device};
use crate::{gn, gv, val_to_str};
use crate::plots::*;
use r2_types::{ErrKind, EvalArg, Matrix, R2Err, RVal};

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
