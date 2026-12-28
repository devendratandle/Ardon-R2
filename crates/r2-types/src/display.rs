//! How values print: digits, quotes, vectors, matrices and lists.

use std::fmt;
use std::sync::Arc;
use crate::*;

thread_local! {
    /// Significant digits `fmt_num` prints: R's `digits`, 7 by default.
    static PRINT_DIGITS: std::cell::Cell<usize> = const { std::cell::Cell::new(7) };
}

/// Run `f` with `fmt_num` printing `digits` significant digits (R's
/// `print(x, digits = n)`), restoring the previous setting afterwards —
/// also on error, so one call cannot leak its digits into the next.
pub fn with_print_digits<R>(digits: usize, f: impl FnOnce() -> R) -> R {
    struct Restore(usize);
    impl Drop for Restore { fn drop(&mut self) { PRINT_DIGITS.with(|d| d.set(self.0)); } }
    let _restore = Restore(PRINT_DIGITS.with(|d| d.replace(digits.clamp(1, 22))));
    f()
}

/// The significant digits printing uses: 7, or `n` inside `print(x, digits = n)`.
pub fn print_digits() -> usize { PRINT_DIGITS.with(|d| d.get()) }

thread_local! {
    /// Whether printing puts text in quotes: not in `print(x, quote = FALSE)`.
    static PRINT_QUOTES: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// Run `f` with text printed bare, restoring the setting afterwards.
pub fn without_quotes<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore { fn drop(&mut self) { PRINT_QUOTES.with(|q| q.set(self.0)); } }
    let _restore = Restore(PRINT_QUOTES.with(|q| q.replace(false)));
    f()
}

/// A string as `print` shows it: quoted and escaped, or bare; a missing one
/// is NA, or <NA> where quotes do not tell it apart from the text "NA".
pub(crate) fn shown_text(x: &Character) -> String {
    match (x, PRINT_QUOTES.with(|q| q.get())) {
        (Some(s), true) => format!("\"{}\"", escape_string(s)),
        (Some(s), false) => s.to_string(),
        (None, true) => "NA".into(),
        (None, false) => "<NA>".into(),
    }
}

/// Central numeric formatting: one value as R's formatReal writes it alone
/// (what `cat()` prints): `digits` (7 unless `with_print_digits`)
/// significant digits, fixed unless scientific is narrower (1e5 is
/// "1e+05", 1e12 "1e+12"). The former hand-made rule trimmed the zeros of
/// a large whole number ("1000001000000" printed as "1000001").
pub fn fmt_num(n: f64) -> String {
    let digits = PRINT_DIGITS.with(|d| d.get());
    numfmt::format_reals(&[Some(n)], digits, 0).swap_remove(0).trim_start().to_string()
}

// ── Display ──────────────────────────────────────────────────────────

/// Attributes the type itself prints or R2 keeps for its own use.
pub(crate) const QUIET_ATTRS: [&str; 10] = ["dnn", "tsp", "index", "index.class", "units", "tzone", "match.length", "dimnames", "levels", ALL_CLASSES];

/// Classes with their own way of printing, so `attr(,"class")` would be noise.
pub(crate) const PRINTING_CLASSES: [&str; 9] = ["noquote", "Date", "POSIXct", "difftime", "proc_time", "summaryDefault", "table", "ts", "xts"];

/// A list as R prints it: each element under its tag, then a blank line, with the
/// elements of a nested list tagged `$a$b`.
pub(crate) fn list_text(items: &[(Option<Arc<str>>, RVal)], prefix: &str) -> String {
    let mut out = String::new();
    for (i, (name, val)) in items.iter().enumerate() {
        let tag = match name {
            Some(n) if !n.is_empty() => format!("{}${}", prefix, n),
            _ => format!("{}[[{}]]", prefix, i + 1),
        };
        out.push_str(&tag);
        out.push('\n');
        match val {
            RVal::List(sub, at) if !sub.is_empty() && at.class.is_none() && at.custom.is_empty() => out.push_str(&list_text(sub, &tag)),
            other => { out.push_str(&other.to_string()); out.push('\n'); }
        }
        out.push('\n');
    }
    out
}

/// `attr(,"note")` and `attr(,"class")` after a value, as R prints them.
pub(crate) fn write_attributes(v: &RVal, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    let at = match v {
        RVal::Numeric(_, at) | RVal::Integer(_, at) | RVal::Character(_, at) | RVal::Logical(_, at) | RVal::List(_, at) => at,
        _ => return Ok(()),
    };
    let mut keys: Vec<&Arc<str>> = at.custom.keys().filter(|k| !QUIET_ATTRS.contains(&k.as_ref())).collect();
    keys.sort();
    for k in keys { write!(f, "\nattr(,\"{}\")\n{}", k, at.custom[k])?; }
    match &at.class {
        Some(c) if !PRINTING_CLASSES.contains(&c.as_ref()) => {
            let classes = RVal::Character(at.classes().into_iter().map(Some).collect(), Attrs::default());
            write!(f, "\nattr(,\"class\")\n{}", classes)
        }
        _ => Ok(()),
    }
}

impl fmt::Display for RVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(t) = crate::dist_text::dist_text(self) { return write!(f, "{t}"); }
        self.fmt_value(f)?;
        write_attributes(self, f)
    }
}

impl RVal {
    fn fmt_value(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let RVal::Character(x, at) = self {
            if at.class.as_deref() == Some("noquote") && PRINT_QUOTES.with(|q| q.get()) {
                let bare = RVal::Character(x.clone(), Attrs { class: None, ..at.clone() });
                return without_quotes(|| bare.fmt_value(f));
            }
        }
        if let Some(text) = dim_text(self) { return write!(f, "{}", text); }
        if let (RVal::Numeric(_, at), Some(hook)) = (self, CLASS_TEXT.get()) {
            if matches!(at.class.as_deref(), Some("Date" | "POSIXct" | "difftime")) {
                match hook(self) {
                    Some(ClassText::Text(t)) => return write!(f, "{}", t),
                    Some(ClassText::Elements(strs)) => {
                        if let Some(r) = write_named(f, at, &strs) { return r; }
                        return write_vec(f, &strs, |s| s.clone(), false, "Date of length 0");
                    }
                    None => {}
                }
            }
        }
        match self {
            RVal::Numeric(v, at) if v.is_empty() && at.names.is_some() => write!(f, "named numeric(0)"),
            RVal::Integer(v, at) if v.is_empty() && at.names.is_some() => write!(f, "named integer(0)"),
            RVal::Logical(v, at) if v.is_empty() && at.names.is_some() => write!(f, "named logical(0)"),
            RVal::Character(v, at) if v.is_empty() && at.names.is_some() => write!(f, "named character(0)"),
            RVal::Null => write!(f, "NULL"),
            RVal::Numeric(v, attrs) => {
                // system.time(): R prints user / system / elapsed only.
                if attrs.class.as_deref() == Some("proc_time") && v.len() >= 3 {
                    let shown = Attrs { names: Some(vec![Arc::from("user"), Arc::from("system"), Arc::from("elapsed")]), ..Default::default() };
                    let strs: Vec<String> = v[..3].iter().map(|x| x.map_or("NA".into(), |n| format!("{:.3}", n))).collect();
                    if let Some(r) = write_named(f, &shown, &strs) { return r; }
                }
                // logLik(fit): print.logLik's one line.
                if attrs.class.as_deref() == Some("logLik") {
                    let vals: Vec<String> = format_reals(v, print_digits(), 0).into_iter().map(|s| s.trim().to_string()).collect();
                    let df = match attrs.custom.get("df") { Some(RVal::Numeric(d, _)) => d.first().copied().flatten(), _ => None };
                    let df = df.map_or("NA".to_string(), |d| format!("{}", d));
                    return write!(f, "'log Lik.' {} (df={})", vals.join(", "), df);
                }
                // summary(x): 4 significant digits (R: digits - 3), the NA
                // count as a whole number.
                if attrs.class.as_deref() == Some("summaryDefault") && attrs.names.is_some() {
                    let k = v.len().min(6);
                    let mut strs = format_reals(&v[..k], print_digits().saturating_sub(3).max(3), 0);
                    strs.extend(v[k..].iter().map(|x| x.map_or("NA".into(), |n| format!("{}", n as i64))));
                    if let Some(r) = write_named(f, attrs, &strs) { return r; }
                }
                // One common format for the whole vector, as R prints it.
                let strs = format_reals(v, print_digits(), 0);
                if attrs.names.is_some() {
                    if let Some(r) = write_named(f, attrs, &strs) { return r; }
                }
                // Already padded to formatReal's common width; trimming would lose the
                // room R keeps for a sign plus a 3-digit exponent on different elements.
                write_vec(f, &strs, |s| s.clone(), false, "numeric(0)")
            }
            RVal::Single(v, _) => {
                // Print like Numeric but with `(single)` annotation
                // after the value list. f32-as-displayed loses precision
                // beyond ~7 digits; the `fmt_num` helper handles that.
                write_vec(f, v, |x| match x { Some(n) => fmt_num(*n as f64), None => "NA".into() }, false, "single(0)")
            }
            RVal::Integer(v, attrs) => {
                if attrs.names.is_some() {
                    let strs: Vec<String> = v.iter().map(|x| match x { Some(n) => format!("{}", n), None => "NA".into() }).collect();
                    if let Some(r) = write_named(f, attrs, &strs) { return r; }
                }
                write_vec(f, v, |x| match x { Some(n) => format!("{}", n), None => "NA".into() }, false, "integer(0)")
            }
            RVal::Character(v, attrs) => {
                let cell = shown_text;
                if attrs.names.is_some() {
                    let strs: Vec<String> = v.iter().map(cell).collect();
                    if let Some(r) = write_named(f, attrs, &strs) { return r; }
                }
                write_vec(f, v, cell, true, "character(0)")
            }
            RVal::Logical(v, attrs) => {
                let cell = |x: &Logical| match x { Some(true) => "TRUE".into(), Some(false) => "FALSE".into(), None => "NA".into() };
                if attrs.names.is_some() {
                    let strs: Vec<String> = v.iter().map(cell).collect();
                    if let Some(r) = write_named(f, attrs, &strs) { return r; }
                }
                write_vec(f, v, cell, false, "logical(0)")
            }
            RVal::Tensor(t) => {
                write!(f, "Tensor {:?}", t.shape)?;
                if t.numel() <= 20 {
                    write!(f, " [")?;
                    for (i, v) in t.data.iter().enumerate() {
                        if i > 0 { write!(f, ", ")?; }
                        write!(f, "{}", fmt_num(*v))?;
                    }
                    write!(f, "]")?;
                }
                Ok(())
            }
            RVal::Matrix(m) => {
                let max_rows = m.nrow.min(20);
                // Row labels: names left-aligned to the longest (R), else "[i,]" right-aligned.
                let rn_width = match &m.row_names {
                    Some(rn) => rn.iter().take(max_rows).map(|s| s.chars().count()).max().unwrap_or(0),
                    None => format!("[{},]", max_rows).len(),
                };
                // Compute column widths
                let mut col_widths: Vec<usize> = Vec::new();
                let mut col_headers: Vec<String> = Vec::new();
                // R formats each column as one vector: common decimals per column.
                let mut cells: Vec<Vec<String>> = Vec::with_capacity(m.ncol);
                for c in 0..m.ncol {
                    let header = m.col_names.as_ref().and_then(|cn| cn.get(c)).map(|s| s.to_string()).unwrap_or(format!("[,{}]", c + 1));
                    // A matrix keeps NA as NaN; show it as R shows NA.
                    let col: Vec<Real> = (0..m.nrow).map(|r| na::from_cell(m.get(r, c))).collect();
                    let strs: Vec<String> = format_reals(&col, print_digits(), 0).into_iter().take(max_rows)
                        .map(|s| s.trim_start().to_string()).collect();
                    let max_val = strs.iter().map(|s| s.len()).max().unwrap_or(1);
                    col_widths.push(header.len().max(max_val));
                    col_headers.push(header);
                    cells.push(strs);
                }
                // Header
                write!(f, "{:>w$}", "", w = rn_width)?;
                for (c, h) in col_headers.iter().enumerate() { write!(f, " {:>w$}", h, w = col_widths[c])?; }
                if max_rows > 0 { writeln!(f)?; }
                // Rows
                // Newlines between rows only: the printer ends the last line.
                for r in 0..max_rows {
                    if r > 0 { writeln!(f)?; }
                    let rn = m.row_names.as_ref().and_then(|rn| rn.get(r)).map(|s| s.to_string()).unwrap_or(format!("[{},]", r + 1));
                    if m.row_names.is_some() { write!(f, "{:<w$}", rn, w = rn_width)?; } else { write!(f, "{:>w$}", rn, w = rn_width)?; }
                    for c in 0..m.ncol { write!(f, " {:>w$}", cells[c][r], w = col_widths[c])?; }
                }
                if m.nrow > 20 { write!(f, "\n... ({} more rows)", m.nrow - 20)?; }
                Ok(())
            }
            RVal::DataFrame(df) => {
                let nrow = df.nrow().min(20);
                let ncol = df.columns.len();
                let rn_width = format!("{}", nrow).len().max(1);

                // Compute column widths based on content and header
                let mut col_strs: Vec<Vec<String>> = Vec::new();
                let mut col_widths: Vec<usize> = Vec::new();
                for (name, col) in &df.columns {
                    // A numeric column is one vector to R: common decimals.
                    let elems: Vec<String> = match col {
                        RVal::Numeric(v, _) => format_reals(v, print_digits(), 0).into_iter()
                            .map(|s| s.trim_start().to_string()).collect(),
                        _ => (0..nrow).map(|r| fmt_elem(col, r)).collect(),
                    };
                    let max_elem = elems.iter().map(|s| s.len()).max().unwrap_or(0);
                    let w = name.len().max(max_elem);
                    col_widths.push(w);
                    col_strs.push(elems);
                }

                // Row labels: the row names if set, else 1..n; left-aligned
                // as R prints them.
                let labels: Vec<String> = (0..nrow).map(|r| df.row_names.as_ref()
                    .and_then(|rn| rn.get(r)).map(|s| s.to_string()).unwrap_or_else(|| (r + 1).to_string())).collect();
                let rn_width = labels.iter().map(|l| l.chars().count()).max().unwrap_or(rn_width);

                // Header row (no trailing newline: the printer adds one)
                write!(f, "{:>w$}", "", w = rn_width)?;
                for (i, (name, _)) in df.columns.iter().enumerate() {
                    write!(f, " {:>w$}", name, w = col_widths[i])?;
                }
                // Data rows; strings right-aligned, as print.data.frame does
                for (r, label) in labels.iter().enumerate() {
                    writeln!(f)?;
                    write!(f, "{:<w$}", label, w = rn_width)?;
                    for c in 0..ncol {
                        write!(f, " {:>w$}", col_strs[c][r], w = col_widths[c])?;
                    }
                }
                if df.nrow() > 20 { write!(f, "\n... ({} more rows)", df.nrow() - 20)?; }
                Ok(())
            }
            RVal::TypeInstance(inst) => {
                if inst.type_name.as_ref() == "qr" {
                    for name in ["qr", "rank", "qraux", "pivot"] {
                        if let Some(v) = inst.fields.get(name) { write!(f, "${}\n{}\n\n", name, v)?; }
                    }
                    return write!(f, "attr(,\"class\")\n[1] \"qr\"");
                }
                // A result that carries its report (a hypothesis test: the
                // engine keeps the text the test produced on the result
                // instead of printing it when the test RUNS) displays as
                // that report — so it appears when the result is printed or
                // auto-printed, and `res$p.value` alone shows only the number.
                if let Some(RVal::Character(lines, _)) = inst.fields.get(".report") {
                    let text: String = lines.iter().flatten().map(|s| s.as_ref()).collect();
                    return write!(f, "{}", text.strip_suffix('\n').unwrap_or(&text));
                }
                match inst.type_name.as_ref() {
                    "lm" | "glm" => {
                        writeln!(f, "\nCall: {}(formula)\n", inst.type_name)?;
                        writeln!(f, "Coefficients:")?;
                        if let Some(coefs) = inst.fields.get("coefficients") {
                            write!(f, "{}", coefs)?;
                        }
                        Ok(())
                    }
                    "rpart" | "rf" | "kmeans" | "prcomp" | "naive.bayes" | "gbm" | "cv" | "confusion" | "aov" | "anova" | "cor.test" | "shapiro.test" | "wilcox.test" | "fisher.test" | "htest" => {
                        write!(f, "<{} model>", inst.type_name)
                    }
                    _ => {
                        // User-defined types: show fields
                        writeln!(f, "<{}>", inst.type_name)?;
                        for (k, v) in &inst.fields { writeln!(f, "  ${}: {}", k, v)?; }
                        Ok(())
                    }
                }
            }
            RVal::List(items, _) => {
                if items.is_empty() { return write!(f, "list()"); }
                // The caller ends the line, which makes the last blank one.
                let text = list_text(items, "");
                write!(f, "{}", text.strip_suffix('\n').unwrap_or(&text))
            }
            RVal::Factor(fct) => {
                let display_vals: Vec<String> = fct.codes.iter().map(|c| match c {
                    Some(idx) => fct.levels.get(*idx as usize).map(|s| s.to_string()).unwrap_or("NA".into()),
                    None => "<NA>".into(),
                }).collect();
                write_vec(f, &display_vals, |s| s.clone(), true, "factor(0)")?;
                write!(f, "\nLevels: {}", fct.levels.iter().map(|l| l.to_string()).collect::<Vec<_>>().join(if fct.ordered { " < " } else { " " }))
            }
            RVal::BuiltinFn(name) => {
                let sig = builtin_signature(name);
                write!(f, "{}", sig)
            }
            // A function prints as its code, R's deparse layout (deparse.rs).
            RVal::Closure(cls) => write!(f, "{}", deparse_function(&cls.params, &cls.body)),
            // A quoted expression prints as its deparsed source (R's behaviour).
            RVal::Lang(e) => write!(f, "{}", deparse(e)),
            _ => write!(f, "<{}>", self.type_name()),
        }
    }
}

/// A string as R's `print` shows it inside quotes (`encodeString`):
/// backslash, the quote and control characters escaped, so
/// "C:\\Users" prints with its backslashes doubled and a newline stays on
/// one line as `\n`. `cat` writes the raw text.
pub fn escape_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            '\x07' => out.push_str("\\a"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\x0b' => out.push_str("\\v"),
            c if (c as u32) < 0x20 || c as u32 == 0x7f => out.push_str(&format!("\\{:03o}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// A named vector as R prints it: every field right-aligned to ONE common
/// width (the widest name or value) and followed by a space, names over
/// values, wrapped to 80 columns. A `table` first prints its dimnames
/// header line (the variable name, or empty).
pub(crate) fn write_named(f: &mut fmt::Formatter, attrs: &Attrs, strs: &[String]) -> Option<fmt::Result> {
    let names = attrs.names.as_ref().filter(|n| n.len() == strs.len() && !n.is_empty())?;
    Some((|| {
        if attrs.class.as_deref() == Some("table") {
            let dnn = match attrs.custom.get("dnn") { Some(RVal::Character(d, _)) => d.first().cloned().flatten(), _ => None };
            writeln!(f, "{}", dnn.as_deref().unwrap_or(""))?;
        }
        let w = names.iter().map(|n| n.chars().count()).chain(strs.iter().map(|s| s.chars().count())).max().unwrap_or(0);
        let per_line = (80 / (w + 1)).max(1);
        for (k, start) in (0..strs.len()).step_by(per_line).enumerate() {
            if k > 0 { writeln!(f)?; }
            let end = (start + per_line).min(strs.len());
            for n in &names[start..end] { write!(f, "{:>w$} ", n, w = w)?; }
            writeln!(f)?;
            for s in &strs[start..end] { write!(f, "{:>w$} ", s, w = w)?; }
        }
        Ok(())
    })())
}

/// How a date, a date-time or a time difference prints. The calendar lives in
/// r2-stats, so the engine installs the formatter (`set_class_text`).
pub enum ClassText {
    /// One string per element, laid out as a vector.
    Elements(Vec<String>),
    /// The whole printed form ("Time difference of 5 days").
    Text(String),
}

pub(crate) static CLASS_TEXT: std::sync::OnceLock<fn(&RVal) -> Option<ClassText>> = std::sync::OnceLock::new();

/// Install the formatter for dates, date-times and time differences. The
/// first one installed stays.
pub fn set_class_text(f: fn(&RVal) -> Option<ClassText>) { let _ = CLASS_TEXT.set(f); }

/// A two-way table as R prints one: the column variable's name over the
/// column labels, the row variable's name heading the row labels, which are
/// indented two spaces and left-aligned; counts right-aligned per column.
pub(crate) fn table_text(v: &RVal, nrow: usize, ncol: usize, dn: &[(Option<Arc<str>>, RVal)]) -> String {
    let labels = |k: usize| -> Vec<String> {
        match dn.get(k).map(|x| &x.1) {
            Some(RVal::Character(s, _)) => s.iter().map(|x| x.as_deref().unwrap_or("NA").to_string()).collect(),
            _ => Vec::new(),
        }
    };
    let name = |k: usize| dn.get(k).and_then(|x| x.0.as_deref()).unwrap_or("").to_string();
    let (rows, cols) = (labels(0), labels(1));
    let cells: Vec<String> = match v.as_reals() {
        Ok(x) => x.iter().map(|c| c.map(fmt_num).unwrap_or_else(|| "NA".into())).collect(),
        Err(_) => return String::new(),
    };
    let w = rows.iter().map(|r| r.len() + 2).max().unwrap_or(2).max(name(0).len());
    // the counts share one width, a column widens only for a longer label
    let cell_w = cells.iter().map(|c| c.len()).max().unwrap_or(0);
    let widths: Vec<usize> = (0..ncol).map(|j| cols.get(j).map_or(0, |c| c.len()).max(cell_w)).collect();
    let mut out = format!("{:w$}{}", "", name(1), w = w);
    out.push_str(&format!("\n{:<w$}", name(0), w = w));
    for (j, cw) in widths.iter().enumerate() { out.push_str(&format!(" {:>cw$}", cols.get(j).map_or("", |c| c.as_str()), cw = cw)); }
    for i in 0..nrow {
        out.push_str(&format!("\n{:<w$}", format!("  {}", rows.get(i).map_or("", |r| r.as_str())), w = w));
        for (j, cw) in widths.iter().enumerate() { out.push_str(&format!(" {:>cw$}", cells[j * nrow + i], cw = cw)); }
    }
    out
}

/// An atomic vector with two dimensions, as R prints a matrix. Numbers go
/// through `Matrix`'s own printing; logical and text cells are laid out here.
pub(crate) fn dim_text(v: &RVal) -> Option<String> {
    let at = match v {
        RVal::Numeric(_, at) | RVal::Integer(_, at) | RVal::Logical(_, at) | RVal::Character(_, at) => at,
        _ => return None,
    };
    let (nrow, ncol) = match at.dim.as_deref() { Some(&[r, c]) => (r, c), _ => return None };
    if nrow * ncol != rval_length(v) { return None; }
    if let (Some("table"), Some(RVal::List(dn, _))) = (at.class.as_deref(), at.custom.get("dimnames")) {
        return Some(table_text(v, nrow, ncol, dn));
    }
    let (cells, left): (Vec<String>, bool) = match v {
        RVal::Numeric(..) | RVal::Integer(..) => {
            let data = v.as_reals().ok()?.iter().map(|x| x.unwrap_or(crate::na::NA_CELL)).collect();
            return Some(RVal::Matrix(shape_of(v)?.matrix(data)).to_string());
        }
        RVal::Logical(x, _) => (x.iter().map(|b| match b { Some(true) => "TRUE".into(), Some(false) => "FALSE".into(), None => "NA".into() }).collect(), false),
        RVal::Character(x, _) => (x.iter().map(shown_text).collect(), true),
        _ => return None,
    };
    Some(shape::cells_text(&cells, &shape_of(v)?, left))
}

/// An unnamed vector as R's print.default writes it: every element padded
/// to one common width (text left-aligned, numbers right-aligned), the
/// `[k]` labels right-aligned to the widest label, as many elements per
/// line as fit in 80 columns. `empty` is what a length-0 vector prints
/// (`numeric(0)`, `character(0)`, ...).
pub(crate) fn write_vec<T>(f: &mut fmt::Formatter, v: &[T], fmt_fn: impl Fn(&T) -> String, left: bool, empty: &str) -> fmt::Result {
    if v.is_empty() { return write!(f, "{}", empty); }
    let strs: Vec<String> = v.iter().map(&fmt_fn).collect();
    let w = strs.iter().map(|s| s.chars().count()).max().unwrap_or(0);
    let label_w = format!("[{}]", strs.len()).len();
    let per_line = ((80 - label_w.min(79)) / (w + 1)).max(1);
    for (k, start) in (0..strs.len()).step_by(per_line).enumerate() {
        if k > 0 { writeln!(f)?; }
        write!(f, "{:>lw$}", format!("[{}]", start + 1), lw = label_w)?;
        for s in &strs[start..(start + per_line).min(strs.len())] {
            if left { write!(f, " {:<w$}", s, w = w)?; } else { write!(f, " {:>w$}", s, w = w)?; }
        }
    }
    Ok(())
}

pub(crate) fn fmt_elem(col: &RVal, row: usize) -> String {
    match col {
        RVal::Numeric(v, _) => v.get(row).map(|x| match x { Some(n) => fmt_num(*n), None => "NA".into() }).unwrap_or_default(),
        RVal::Integer(v, _) => v.get(row).map(|x| match x { Some(n) => format!("{}", n), None => "NA".into() }).unwrap_or_default(),
        RVal::Character(v, _) => v.get(row).map(|x| match x { Some(s) => s.to_string(), None => "<NA>".into() }).unwrap_or_default(),
        RVal::Logical(v, _) => v.get(row).map(|x| match x { Some(true) => "TRUE".into(), Some(false) => "FALSE".into(), None => "NA".into() }).unwrap_or_default(),
        // a factor cell prints its level, as R's print.data.frame does
        RVal::Factor(fc) => fc.codes.get(row).map(|c| c.and_then(|i| fc.levels.get(i as usize))
            .map(|s| s.to_string()).unwrap_or_else(|| "<NA>".into())).unwrap_or_default(),
        _ => "?".into(),
    }
}
