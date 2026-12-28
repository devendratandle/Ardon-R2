//! Data kept on disk: memory-mapped columns, Parquet and CSV, and fits on them.

use r2_kernel::smath;
use std::collections::HashMap;
use std::sync::Arc;
use r2_types::*;
use crate::{gv, gn, val_to_str, Engine};
use crate::err;
use super::ml_data::parse_csv_line;

// ── Out-of-core columnar (memory-mapped) ────────────────────────────
// mmap.write(x, path) writes a numeric vector as a packed-f64 file;
// mmap.col(path) opens it as a handle whose reductions (sum/mean/min/max/
// length) STREAM over the memory map — so files LARGER THAN RAM work with
// bounded memory (the OS demand-pages). Verified on an 8 GB > RAM file.

pub(crate) fn rstr_(s: &str) -> RVal { RVal::Character(vec![Some(Arc::from(s))].into(), Attrs::default()) }

pub(crate) fn bi_mmap_write(e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let x: Vec<f64> = e.as_reals(&gv(a, 0))?.into_iter().map(|v| v.unwrap_or(r2_types::na::NA_CELL)).collect();
    let path = val_to_str(&gv(a, 1));
    if path.is_empty() { return err!(Runtime, "mmap.write(x, path): a file path is required"); }
    r2_arrow::write_packed_f64(&path, &x)
        .map_err(|m| R2Err { msg: format!("mmap.write: {}", m), kind: ErrKind::Runtime })?;
    Ok(rstr_(&path))
}

/// `mmap.map(path_in, FUN, path_out)` — out-of-core scalar transform.
/// Streams a named unary transform over the input column and writes the
/// result to a new packed-f64 file, never holding either column fully in
/// RAM (>RAM in → >RAM out, bounded RSS). Returns an `mmapcol` handle to
/// the output, so it composes directly with `sum`/`mean`/`mmap.map`/…
pub(crate) fn bi_mmap_map(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let path_in = val_to_str(&gv(a, 0));
    let func = val_to_str(&gv(a, 1)).to_lowercase();
    let path_out = val_to_str(&gv(a, 2));
    if path_in.is_empty() || path_out.is_empty() {
        return err!(Runtime, "mmap.map(path_in, FUN, path_out): input and output paths are required");
    }
    let col = r2_arrow::MmapColumnar::open(&path_in)
        .map_err(|m| R2Err { msg: format!("mmap.map: {}", m), kind: ErrKind::Runtime })?;
    // Native scalar-transform allowlist, applied streaming/out-of-core.
    let f: fn(f64) -> f64 = match func.as_str() {
        "log" | "ln"     => smath::ln,
        "log2"           => smath::log2,
        "log10"          => smath::log10,
        "exp"            => smath::exp,
        "sqrt"           => f64::sqrt,
        "abs"            => f64::abs,
        "square" | "sq"  => |x| x * x,
        "neg"            => |x| -x,
        other => return Err(R2Err {
            msg: format!("mmap.map: unsupported transform '{}' (try log/log2/log10/exp/sqrt/abs/square/neg)", other),
            kind: ErrKind::Runtime }),
    };
    let n = col.map_to(&path_out, f)
        .map_err(|m| R2Err { msg: format!("mmap.map: {}", m), kind: ErrKind::Runtime })?;
    let mut fields = HashMap::new();
    fields.insert(Arc::from("path"), rstr_(&path_out));
    fields.insert(Arc::from("length"), RVal::Numeric(vec![Some(n as f64)].into(), Attrs::default()));
    Ok(RVal::TypeInstance(TypeInstance { type_name: Arc::from("mmapcol"), fields }))
}

/// `read.parquet(file)` — import a Parquet file as a data.frame.
/// Pure-Rust (parquet/arrow crates), reads row-group by row-group.
/// Numeric Parquet types → numeric, boolean → logical, strings → character,
/// other types (dates/timestamps/decimals) → character via cast.
pub(crate) fn bi_read_parquet(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let path = val_to_str(&gv(a, 0));
    if path.is_empty() { return err!(Runtime, "read.parquet(file): a file path is required"); }
    let table = r2_arrow::read_parquet(&path)
        .map_err(|m| R2Err { msg: m, kind: ErrKind::Runtime })?;
    let mut columns: Vec<(Arc<str>, RVal)> = Vec::with_capacity(table.columns.len());
    for (name, col) in table.names.into_iter().zip(table.columns.into_iter()) {
        let rv = match col {
            r2_arrow::ParquetCol::F64(v)  => RVal::Numeric(v.into(), Attrs::default()),
            r2_arrow::ParquetCol::Bool(v) => RVal::Logical(Logicals::new(v), Attrs::default()),
            r2_arrow::ParquetCol::Utf8(v) => RVal::Character(
                v.into_iter().map(|o| o.map(|s| Arc::from(s.as_str()))).collect(),
                Attrs::default()),
        };
        columns.push((Arc::from(name.as_str()), rv));
    }
    Ok(RVal::DataFrame(DataFrame { columns, row_names: None }))
}

/// Append one parsed CSV row's numeric fields to the per-column writers.
/// Non-numeric / missing cells in a numeric column become NaN (R's NA for
/// f64). Columns with `None` writers (detected non-numeric) are skipped.
pub(crate) fn csv_write_row(
    writers: &mut [Option<(String, r2_arrow::MmapWriter)>],
    fields: &[String],
) -> Result<(), String> {
    for (c, w) in writers.iter_mut().enumerate() {
        if let Some((_, ww)) = w.as_mut() {
            let v = fields.get(c).and_then(|s| s.parse::<f64>().ok()).unwrap_or(r2_types::na::NA_CELL);
            ww.append(&[v])?;
        }
    }
    Ok(())
}

/// `mmap.csv(file, sep=",")` — out-of-core CSV import. Streams the file
/// line by line (never holding it in RAM), writes each NUMERIC column to
/// its own packed-f64 sidecar (`<stem>__<col>.f64`) via the streaming
/// `MmapWriter`, and returns a named list of `mmap.col` handles. The
/// out-of-core reductions (`sum`/`mean`/`sd`/…) then run on each column,
/// so a larger-than-RAM CSV becomes analyzable with bounded memory.
/// Numeric columns are detected from the first data row; non-numeric
/// columns are skipped in this version (string columns await the Utf8
/// columnar dtype). Missing/garbled numeric cells import as NA (NaN).
pub(crate) fn bi_mmap_csv(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    use std::io::BufRead;
    let path = val_to_str(&gv(a, 0));
    if path.is_empty() { return err!(Runtime, "mmap.csv(file): a file path is required"); }
    let sep = gn(a, "sep").map(|v| val_to_str(&v)).filter(|s| !s.is_empty()).unwrap_or_else(|| ",".to_string());

    let f = std::fs::File::open(&path)
        .map_err(|e| R2Err { msg: format!("mmap.csv: cannot open '{}': {}", path, e), kind: ErrKind::Runtime })?;
    let mut reader = std::io::BufReader::new(f);
    let rderr = |e: std::io::Error| R2Err { msg: format!("mmap.csv: {}", e), kind: ErrKind::Runtime };

    // Header → column names.
    let mut header = String::new();
    if reader.read_line(&mut header).map_err(rderr)? == 0 {
        return err!(Runtime, "mmap.csv: empty file");
    }
    let names = parse_csv_line(header.trim_end_matches(['\r', '\n']), &sep);
    let ncol = names.len();

    // First data row → detect numeric columns.
    let mut first = String::new();
    if reader.read_line(&mut first).map_err(rderr)? == 0 {
        return err!(Runtime, "mmap.csv: file has a header but no data rows");
    }
    let first_fields = parse_csv_line(first.trim_end_matches(['\r', '\n']), &sep);
    let is_numeric: Vec<bool> = (0..ncol)
        .map(|c| first_fields.get(c).map(|s| s.parse::<f64>().is_ok()).unwrap_or(false))
        .collect();

    // One streaming writer per numeric column, sidecar next to the CSV.
    let dir = std::path::Path::new(&path).parent().map(|p| p.to_path_buf()).unwrap_or_default();
    let stem = std::path::Path::new(&path).file_stem()
        .map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "data".to_string());
    let mut writers: Vec<Option<(String, r2_arrow::MmapWriter)>> = Vec::with_capacity(ncol);
    for c in 0..ncol {
        if is_numeric[c] {
            let safe: String = names[c].chars().map(|ch| if ch.is_alphanumeric() { ch } else { '_' }).collect();
            let sidecar = dir.join(format!("{}__{}.f64", stem, if safe.is_empty() { format!("col{}", c) } else { safe }));
            let pstr = sidecar.to_string_lossy().to_string();
            let w = r2_arrow::MmapWriter::create(&pstr)
                .map_err(|m| R2Err { msg: format!("mmap.csv: {}", m), kind: ErrKind::Runtime })?;
            writers.push(Some((pstr, w)));
        } else {
            writers.push(None);
        }
    }

    let to_err = |m: String| R2Err { msg: m, kind: ErrKind::Runtime };
    csv_write_row(&mut writers, &first_fields).map_err(to_err)?;
    let mut line = String::new();
    loop {
        line.clear();
        if reader.read_line(&mut line).map_err(rderr)? == 0 { break; }
        let t = line.trim_end_matches(['\r', '\n']);
        if t.is_empty() { continue; }
        let fields = parse_csv_line(t, &sep);
        csv_write_row(&mut writers, &fields).map_err(to_err)?;
    }

    // Finish writers → mmap.col handles in a named list.
    let mut items: Vec<(Option<Arc<str>>, RVal)> = Vec::new();
    for c in 0..ncol {
        if let Some((pstr, w)) = writers[c].take() {
            let len = w.finish().map_err(to_err)?;
            let mut fields = HashMap::new();
            fields.insert(Arc::from("path"), rstr_(&pstr));
            fields.insert(Arc::from("length"), RVal::Numeric(vec![Some(len as f64)].into(), Attrs::default()));
            items.push((
                Some(Arc::from(names[c].as_str())),
                RVal::TypeInstance(TypeInstance { type_name: Arc::from("mmapcol"), fields }),
            ));
        }
    }
    if items.is_empty() { return err!(Runtime, "mmap.csv: no numeric columns detected in the first data row"); }
    Ok(RVal::list(items))
}

/// Look up an `mmap.col` handle by name in an `mmap.csv` result list and
/// return its packed-f64 file path.
pub(crate) fn ooc_col_path(list: &RVal, name: &str) -> Option<String> {
    if let RVal::List(items, _) = list {
        for (n, v) in items {
            if n.as_deref() == Some(name) {
                if let RVal::TypeInstance(i) = v {
                    if i.type_name.as_ref() == "mmapcol" {
                        return i.fields.get("path").map(val_to_str);
                    }
                }
            }
        }
    }
    None
}

/// `mmap.lm(data, response, predictors)` — out-of-core ordinary least
/// squares. `data` is an `mmap.csv` list; `response` and `predictors`
/// (a character vector) name its columns. Accumulates XᵀX (p×p) and Xᵀy
/// in a SINGLE streaming pass over the memory-mapped columns — peak RAM is
/// p² + the OS page cache, independent of row count — then solves the
/// small normal-equations system. Returns named coefficients
/// (`(Intercept)`, predictors…).
///
/// Note: normal equations (not QR), so very ill-conditioned designs lose
/// precision; NA (NaN) rows poison the fit (no na.omit yet). Fine for the
/// well-conditioned large-n case this targets.
pub(crate) fn bi_mmap_lm(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let data = gv(a, 0);
    let resp = val_to_str(&gv(a, 1));
    let preds: Vec<String> = match &gv(a, 2) {
        RVal::Character(v, _) => v.iter().filter_map(|o| o.as_ref().map(|s| s.to_string())).collect(),
        other => { let s = val_to_str(other); if s.is_empty() { vec![] } else { vec![s] } }
    };
    if resp.is_empty() || preds.is_empty() {
        return err!(Runtime, "mmap.lm(data, response, predictors): a response and at least one predictor are required");
    }

    let y_path = ooc_col_path(&data, &resp)
        .ok_or_else(|| R2Err { msg: format!("mmap.lm: response column '{}' not found in data", resp), kind: ErrKind::Runtime })?;
    let y_col = r2_arrow::MmapColumnar::open(&y_path)
        .map_err(|m| R2Err { msg: format!("mmap.lm: {}", m), kind: ErrKind::Runtime })?;
    let y = y_col.as_slice();
    let n = y.len();

    let mut pred_cols = Vec::with_capacity(preds.len());
    for pn in &preds {
        let pp = ooc_col_path(&data, pn)
            .ok_or_else(|| R2Err { msg: format!("mmap.lm: predictor column '{}' not found in data", pn), kind: ErrKind::Runtime })?;
        let c = r2_arrow::MmapColumnar::open(&pp)
            .map_err(|m| R2Err { msg: format!("mmap.lm: {}", m), kind: ErrKind::Runtime })?;
        if c.len() != n {
            return err!(Runtime, "mmap.lm: column '{}' has length {} but response has {}", pn, c.len(), n);
        }
        pred_cols.push(c);
    }
    let pred_slices: Vec<&[f64]> = pred_cols.iter().map(|c| c.as_slice()).collect();

    let npred = preds.len();
    let p = 1 + npred; // intercept + predictors
    let mut xtx = vec![0.0f64; p * p];
    let mut xty = vec![0.0f64; p];
    let mut xr = vec![0.0f64; p];
    for r in 0..n {
        xr[0] = 1.0;
        for j in 0..npred { xr[1 + j] = pred_slices[j][r]; }
        let yr = y[r];
        for i in 0..p {
            xty[i] += xr[i] * yr;
            for j in i..p { xtx[i * p + j] += xr[i] * xr[j]; }
        }
    }
    // XᵀX is symmetric — mirror the lower triangle (also makes it valid
    // column-major for Matrix, which is identical for a symmetric matrix).
    for i in 0..p {
        for j in 0..i { xtx[i * p + j] = xtx[j * p + i]; }
    }

    let beta = Matrix::new(xtx, p, p).solve(&xty)
        .map_err(|e| R2Err { msg: format!("mmap.lm: normal-equations solve failed (collinear predictors?): {}", e), kind: ErrKind::Runtime })?;

    let mut names: Vec<Arc<str>> = Vec::with_capacity(p);
    names.push(Arc::from("(Intercept)"));
    for pn in &preds { names.push(Arc::from(pn.as_str())); }
    let mut attrs = Attrs::default();
    attrs.names = Some(names);
    Ok(RVal::Numeric(beta.iter().map(|b| Some(*b)).collect::<Vec<_>>().into(), attrs))
}

pub(crate) fn bi_mmap_col(_e: &mut Engine, a: &[EvalArg], _: &EnvRef) -> Result<RVal, R2Err> {
    let path = val_to_str(&gv(a, 0));
    let col = r2_arrow::MmapColumnar::open(&path)
        .map_err(|m| R2Err { msg: format!("mmap.col: {}", m), kind: ErrKind::Runtime })?;
    let len = col.len();
    let mut fields = HashMap::new();
    fields.insert(Arc::from("path"), rstr_(&path));
    fields.insert(Arc::from("length"), RVal::Numeric(vec![Some(len as f64)].into(), Attrs::default()));
    Ok(RVal::TypeInstance(TypeInstance { type_name: Arc::from("mmapcol"), fields }))
}

/// If `v` is an `mmap.col` handle, stream-reduce it over the memory map
/// (`op` = sum/mean/min/max/length); otherwise `None` so the caller falls
/// back to the normal in-memory reduction.
/// If `v` is an `mmap.col` handle, compute approximate quantiles at
/// `probs` over the memory map (two-pass histogram, bounded RAM);
/// otherwise `None` so the caller falls back to the in-memory path.
pub(crate) fn mmap_quantile(v: &RVal, probs: &[f64]) -> Option<Result<Vec<f64>, R2Err>> {
    let inst = match v {
        RVal::TypeInstance(i) if i.type_name.as_ref() == "mmapcol" => i,
        _ => return None,
    };
    let path = inst.fields.get("path").map(val_to_str).unwrap_or_default();
    let probs = probs.to_vec();
    Some((|| {
        let col = r2_arrow::MmapColumnar::open(&path)
            .map_err(|m| R2Err { msg: format!("quantile(mmapcol): {}", m), kind: ErrKind::Runtime })?;
        Ok(col.quantile_hist(&probs, 1024))
    })())
}

pub(crate) fn mmap_reduce(v: &RVal, op: &str) -> Option<Result<RVal, R2Err>> {
    let inst = match v {
        RVal::TypeInstance(i) if i.type_name.as_ref() == "mmapcol" => i,
        _ => return None,
    };
    let path = inst.fields.get("path").map(val_to_str).unwrap_or_default();
    Some((|| {
        let col = r2_arrow::MmapColumnar::open(&path)
            .map_err(|m| R2Err { msg: format!("{}(mmapcol): {}", op, m), kind: ErrKind::Runtime })?;
        // `range` yields a length-2 vector; every other op is scalar.
        if op == "range" {
            let (mn, mx) = col.range();
            return Ok(RVal::Numeric(vec![Some(mn), Some(mx)].into(), Attrs::default()));
        }
        let r = match op {
            "sum" => col.sum(),
            "mean" => col.mean(),
            "min" => col.min(),
            "max" => col.max(),
            "length" => col.len() as f64,
            "prod" => col.prod(),
            "sd" => col.sd(1),   // R's sample sd (ddof = 1)
            "var" => col.var(1), // R's sample variance (ddof = 1)
            _ => return Err(R2Err { msg: format!("mmapcol: unsupported reduction '{}'", op), kind: ErrKind::Runtime }),
        };
        Ok(RVal::Numeric(vec![Some(r)].into(), Attrs::default()))
    })())
}
