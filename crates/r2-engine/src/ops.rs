//! Engine operator methods — binary/unary operators, the `:` sequence,
//! and the label vector for string/factor comparison. Extracted from
//! lib.rs as a second `impl Engine` block (same crate, same exe).

use r2_kernel::smath;
use r2_types::*;
use crate::{err, Engine};

impl Engine {
    /// A side of a string comparison as shared strings: a character vector is
    /// its own handle (no copy), a factor its level `Arc`s, numbers pooled.
    fn label_vec(&self, v: &RVal) -> r2_types::Strs {
        match v {
            RVal::Character(c, _) => c.clone(),
            RVal::Factor(f) => f.codes.iter()
                .map(|c| c.and_then(|i| f.levels.get(i as usize).cloned())).collect(),
            other => match self.as_reals(other) {
                Ok(rs) => (0..rs.len()).map(|i| rs[i].map(|n| r2_types::intern(&r2_types::fmt_num(n)))).collect(),
                Err(_) => Default::default(),
            },
        }
    }

    pub(crate) fn binary_values(&mut self, op: BinOp, lhs: &RVal, rhs: &RVal) -> Result<RVal, R2Err> {
        // Matrix multiply: %*%
        if op == BinOp::MatMul {
            return match (lhs, rhs) {
                (RVal::Matrix(a), RVal::Matrix(b)) => {
                    a.matmul(b).map(RVal::Matrix).map_err(|e| R2Err{msg:e,kind:ErrKind::Runtime})
                }
                _ => {
                    // R's rules for a vector operand: two of one length are the
                    // inner product; else it is a row or a column, whichever fits.
                    let mat = |v: &RVal| -> Result<(Matrix, bool), R2Err> {
                        if let RVal::Matrix(m) = v { return Ok((m.clone(), false)); }
                        let shape = shape_of(v);
                        let d: Vec<f64> = self.as_reals(v)?.into_iter().map(|x| x.unwrap_or(f64::NAN)).collect();
                        let n = d.len();
                        Ok(match shape { Some(s) => (s.matrix(d), false), None => (Matrix::new(d, n, 1), true) })
                    };
                    let ((a, a_vec), (b, b_vec)) = (mat(lhs)?, mat(rhs)?);
                    let lm = if a_vec && (b_vec || a.nrow == b.nrow) { a.transpose() } else { a };
                    let rm = if b_vec && lm.ncol != b.nrow && lm.ncol == 1 { b.transpose() } else { b };
                    lm.matmul(&rm).map(RVal::Matrix).map_err(|e| R2Err{msg:e,kind:ErrKind::Runtime})
                }
            };
        }
        // Shapes that decide the result by themselves: recycle.rs.
        if !matches!(op, BinOp::AndShort | BinOp::OrShort | BinOp::Colon | BinOp::Tilde) {
            if let Some(done) = self.shape_rules(op, lhs, rhs)? { return Ok(done); }
        }
        // Element-wise arithmetic with a MATRIX operand keeps R's dims:
        // Matrix ⊙ Matrix (conformable), Matrix ⊙ vector/scalar (recycled
        // over the column-major data). Previously matrices were coerced to
        // plain vectors here, silently losing dim — surfaced by the aarch64
        // CI where the interpreter (not the JIT) runs these shapes.
        if matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Pow) {
            let mat_dims = match (lhs, rhs) {
                (RVal::Matrix(a), _) | (_, RVal::Matrix(a)) => Some((a.nrow, a.ncol)),
                _ => None,
            };
            if let Some((nr, nc)) = mat_dims {
                let to_data = |e: &mut Self, v: &RVal| -> Result<Vec<f64>, R2Err> {
                    Ok(match v {
                        RVal::Matrix(m) => m.data.to_vec(),
                        other => e.as_reals(other)?.into_iter()
                            .map(|o| o.unwrap_or(f64::NAN)).collect(),
                    })
                };
                let lv = to_data(self, lhs)?;
                let rv = to_data(self, rhs)?;
                let n = nr * nc;
                if n > 0 { self.recycled_len(lv.len(), rv.len())?; }
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    let a = lv[i % lv.len()];
                    let b = rv[i % rv.len()];
                    out.push(match op {
                        BinOp::Add => a + b, BinOp::Sub => a - b,
                        BinOp::Mul => a * b, BinOp::Div => a / b,
                        BinOp::Pow => smath::pow(a, b),
                        _ => unreachable!(),
                    });
                }
                let mut m = Matrix::new(out, nr, nc);
                if let RVal::Matrix(src) = lhs { m.col_names = src.col_names.clone(); m.row_names = src.row_names.clone(); }
                else if let RVal::Matrix(src) = rhs { m.col_names = src.col_names.clone(); m.row_names = src.row_names.clone(); }
                return Ok(RVal::Matrix(m));
            }
        }
        // Logical operators — handled before numeric coercion to preserve
        // R's NA semantics (`TRUE & NA = NA`, `FALSE & NA = FALSE`, etc.).
        //
        // BinOp naming note: the lexer maps single `&` → Token::And and
        // double `&&` → Token::AndShort. So:
        //   - `BinOp::And` / `BinOp::Or`           → R's `&` / `|`  (elementwise)
        //   - `BinOp::AndShort` / `BinOp::OrShort` → R's `&&` / `||` (scalar short-circuit)
        if matches!(op, BinOp::AndShort | BinOp::OrShort | BinOp::And | BinOp::Or) {
            let l = self.as_logicals(lhs)?;
            let r = self.as_logicals(rhs)?;
            // Scalar short-circuit forms `&&` / `||`: take first element of each side.
            if matches!(op, BinOp::AndShort | BinOp::OrShort) {
                let a = l.first().copied().flatten();
                let b = r.first().copied().flatten();
                let result = match op {
                    BinOp::AndShort => match (a, b) {
                        (Some(false), _) | (_, Some(false)) => Some(false),
                        (Some(true), Some(true)) => Some(true),
                        _ => None, // any NA with non-FALSE → NA
                    },
                    BinOp::OrShort => match (a, b) {
                        (Some(true), _) | (_, Some(true)) => Some(true),
                        (Some(false), Some(false)) => Some(false),
                        _ => None,
                    },
                    _ => unreachable!(),
                };
                return Ok(RVal::Logical(vec![result].into(), Attrs::default()));
            }
            // Elementwise vector forms `&` and `|`.
            let (ll, rl) = (l.len(), r.len());
            if ll == 0 || rl == 0 {
                return Ok(RVal::Logical(Vec::<Logical>::new().into(), Attrs::default()));
            }
            let len = self.recycled_len(ll, rl)?;
            let out: Vec<Logical> = (0..len).map(|i| {
                let a = l[i % ll];
                let b = r[i % rl];
                match op {
                    // R: TRUE & NA = NA; FALSE & NA = FALSE; NA & NA = NA
                    BinOp::And => match (a, b) {
                        (Some(false), _) | (_, Some(false)) => Some(false),
                        (Some(true), Some(true)) => Some(true),
                        _ => None,
                    },
                    // R: TRUE | NA = TRUE; FALSE | NA = NA; NA | NA = NA
                    BinOp::Or => match (a, b) {
                        (Some(true), _) | (_, Some(true)) => Some(true),
                        (Some(false), Some(false)) => Some(false),
                        _ => None,
                    },
                    _ => unreachable!(),
                }
            }).collect();
            return Ok(RVal::Logical(out.into(), Attrs::default()));
        }

        // ── Phase F.7: Single (f32) promotion semantics ────────────────
        //
        // `Single op Single` stays Single (f32). Mixed `Single op anything`
        // promotes to Numeric (f64). This matches NumPy's dtype promotion
        // rules and R's `as.single` discipline.
        if matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div) {
            if let (RVal::Single(a, _), RVal::Single(b, _)) = (lhs, rhs) {
                if a.len() == b.len() && a.len() >= 1 {
                    let av = a.as_vec();
                    let bv = b.as_vec();
                    let out: Vec<r2_types::Single> = (0..av.len()).map(|i| {
                        match (av[i], bv[i]) {
                            (Some(x), Some(y)) => Some(match op {
                                BinOp::Add => x + y, BinOp::Sub => x - y,
                                BinOp::Mul => x * y, BinOp::Div => x / y,
                                _ => unreachable!(),
                            }),
                            _ => None,
                        }
                    }).collect();
                    return Ok(RVal::Single(Singles::new(out), Attrs::default()));
                }
            }
            // Mixed Single+Numeric (or Single+Integer/Logical): promote
            // by falling through to the existing Numeric path.
            // (`as_reals` already handles Single → Vec<Real> below.)
        }

        // ── Columnar fast path for dense element-wise arithmetic ────────
        //
        // When both sides are `RVal::Numeric` of the same length and the op
        // is a real arithmetic op (Add/Sub/Mul/Div/Pow/Mod), route through
        // `ColumnarF64::binary` which operates on dense `&[f64]` slices via
        // a tight loop — no per-element `Option<f64>` match, no `as_reals`
        // clone, no `i%len` modulo. NA semantics preserved by the
        // columnar kernel: output bitmap = AND of input bitmaps.
        //
        // Threshold: only worth it above ~64 elements. Below that the
        // columnar setup cost dominates and the slow path is faster.
        if matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Pow | BinOp::Mod) {
            if let (RVal::Numeric(a, _), RVal::Numeric(b, _)) = (lhs, rhs) {
                // Use `len_fast()` (reads whichever form is cached) — calling
                // `.len()` here would Deref → materialise the boxed
                // `Vec<Option<f64>>`, the exact O(n) round-trip this columnar
                // path exists to avoid for `rnorm`/`seq`-style dense inputs.
                // Take the columnar kernel when the repack is free (both
                // operands already columnar — the producer-flip default) or
                // when n is large enough to amortise a repack.
                if a.len_fast() == b.len_fast()
                    && (a.len_fast() >= 64 || (a.len_fast() >= 2 && a.has_columnar() && b.has_columnar())) {
                    use r2_arrow::ArrowBinaryOp;
                    let arrow_op = match op {
                        BinOp::Add => Some(ArrowBinaryOp::Add),
                        BinOp::Sub => Some(ArrowBinaryOp::Sub),
                        BinOp::Mul => Some(ArrowBinaryOp::Mul),
                        BinOp::Div => Some(ArrowBinaryOp::Div),
                        BinOp::Pow => None, // arrow owns no maths: smath::pow below
                        BinOp::Mod => Some(ArrowBinaryOp::Mod),
                        _ => unreachable!(),
                    };
                    let ac = a.columnar();
                    let bc = b.columnar();
                    // NA-free both sides: the parallel dense kernel
                    if ac.is_dense() && bc.is_dense() {
                        let out = r2_kernel::binary_dense(kernel_op(op), ac.values(), bc.values());
                        return Ok(RVal::Numeric(Reals::from_dense_f64(out), Attrs::default()));
                    }
                    let result = match arrow_op { Some(o) => ac.binary(o, &bc), None => ac.binary_with(&bc, r2_kernel::smath::pow) }
                        .map_err(|e| R2Err { msg: e, kind: ErrKind::Runtime })?;
                    return Ok(RVal::Numeric(Reals::from_columnar(result), Attrs::default()));
                }
                // A shorter vector recycled over a longer one: laid out to the
                // full length, then the same dense kernel.
                let (la, lb) = (a.len_fast(), b.len_fast());
                if la != lb && la.min(lb) >= 2 && la.max(lb) >= 64 {
                    let (ac, bc) = (a.columnar(), b.columnar());
                    if ac.is_dense() && bc.is_dense() {
                        let n = self.recycled_len(la, lb)?;
                        let fill = |v: &[f64]| -> Vec<f64> { v.iter().copied().cycle().take(n).collect() };
                        let out = if la < lb { r2_kernel::binary_dense(kernel_op(op), &fill(ac.values()), bc.values()) }
                            else { r2_kernel::binary_dense(kernel_op(op), ac.values(), &fill(bc.values())) };
                        return Ok(RVal::Numeric(Reals::from_dense_f64(out), Attrs::default()));
                    }
                }
                // Scalar-vector recycling: vector OP scalar via binary_scalar.
                // Only safe when the scalar is not NA — propagate-NA path
                // falls back to the slow path below.
                if b.len_fast() == 1 && a.len_fast() >= 64 {
                    if let Some(s) = b[0] {
                        use r2_arrow::ArrowBinaryOp;
                        let arrow_op = match op {
                            BinOp::Add => Some(ArrowBinaryOp::Add),
                            BinOp::Sub => Some(ArrowBinaryOp::Sub),
                            BinOp::Mul => Some(ArrowBinaryOp::Mul),
                            BinOp::Div => Some(ArrowBinaryOp::Div),
                            BinOp::Pow => None, // arrow owns no maths: smath::pow below
                            BinOp::Mod => Some(ArrowBinaryOp::Mod),
                            _ => unreachable!(),
                        };
                        let ac = a.columnar();
                        if ac.is_dense() {
                            let out = r2_kernel::binary_dense_scalar(kernel_op(op), ac.values(), s);
                            return Ok(RVal::Numeric(Reals::from_dense_f64(out), Attrs::default()));
                        }
                        let result = match arrow_op { Some(o) => ac.binary_scalar(o, s), None => ac.binary_scalar_with(s, r2_kernel::smath::pow) };
                        return Ok(RVal::Numeric(Reals::from_columnar(result), Attrs::default()));
                    }
                }
            }
        }

        // String / factor comparisons (== != < > <= >=) compare LABELS,
        // not numeric codes — so `iris$Species == "setosa"` works. Engaged
        // only when a side is character/factor; pure-numeric comparisons
        // still take the fast numeric path below.
        if matches!(op, BinOp::Eq|BinOp::Ne|BinOp::Lt|BinOp::Gt|BinOp::Le|BinOp::Ge)
            && (matches!(lhs, RVal::Character(..)|RVal::Factor(..))
                || matches!(rhs, RVal::Character(..)|RVal::Factor(..)))
        {
            let ls = self.label_vec(lhs);
            let rs = self.label_vec(rhs);
            let (ll, rl) = (ls.len(), rs.len());
            if ll == 0 || rl == 0 { return Ok(RVal::Logical(Vec::<Logical>::new().into(), Attrs::default())); }
            // One side a single string (`x == "a"`, `x < "m"`): equality by
            // pointer then content, element by element; an ordering decided
            // once per distinct string (collation is costly), pooled strings
            // recognised by pointer.
            if ll == 1 || rl == 1 {
                let scalar_right = rl == 1;
                let (many, one) = if scalar_right { (&ls, &rs[0]) } else { (&rs, &ls[0]) };
                let Some(s) = one else {
                    return Ok(RVal::Logical(vec![None; many.len()].into(), Attrs::default()));
                };
                let decide = |e: &std::sync::Arc<str>| -> bool {
                    let (a, b) = if scalar_right { (e, s) } else { (s, e) };
                    match op {
                        BinOp::Eq => r2_types::str_eq(a, b), BinOp::Ne => !r2_types::str_eq(a, b),
                        BinOp::Lt => r2_types::str_collate(a, b).is_lt(), BinOp::Gt => r2_types::str_collate(a, b).is_gt(),
                        BinOp::Le => r2_types::str_collate(a, b).is_le(), _ => r2_types::str_collate(a, b).is_ge(),
                    }
                };
                let out: Vec<Logical> = if matches!(op, BinOp::Eq | BinOp::Ne) {
                    many.iter().map(|e| e.as_ref().map(decide)).collect()
                } else {
                    let mut ids = r2_types::StrIds::default();
                    let mut memo: Vec<bool> = Vec::new();
                    many.iter().map(|e| e.as_ref().map(|e| {
                        let i = ids.id(e) as usize;
                        if i == memo.len() { memo.push(decide(e)); }
                        memo[i]
                    })).collect()
                };
                return Ok(RVal::Logical(out.into(), Attrs::default()));
            }
            let len = self.recycled_len(ll, rl)?;
            let out: Vec<Logical> = (0..len).map(|i| match (&ls[i % ll], &rs[i % rl]) {
                (Some(a), Some(b)) => Some(match op {
                    // equality: the same pooled pointer first; order: R's collation
                    BinOp::Eq => r2_types::str_eq(a, b), BinOp::Ne => !r2_types::str_eq(a, b),
                    BinOp::Lt => r2_types::str_collate(a, b).is_lt(), BinOp::Gt => r2_types::str_collate(a, b).is_gt(),
                    BinOp::Le => r2_types::str_collate(a, b).is_le(), BinOp::Ge => r2_types::str_collate(a, b).is_ge(),
                    _ => false }),
                _ => None,
            }).collect();
            return Ok(RVal::Logical(out.into(), Attrs::default()));
        }

        if matches!(lhs, RVal::Character(..)) || matches!(rhs, RVal::Character(..)) {
            return err!(Runtime, "non-numeric argument to binary operator");
        }
        let l = self.as_reals(lhs)?; let r = self.as_reals(rhs)?;
        let (ll, rl) = (l.len(), r.len());
        // a zero-length operand gives a zero-length result, as in R
        let len = self.recycled_len(ll, rl)?;
        match op {
            BinOp::Eq|BinOp::Ne|BinOp::Lt|BinOp::Gt|BinOp::Le|BinOp::Ge => {
                let r: Vec<Logical> = (0..len).map(|i| { let (a,b) = (l[i%ll], r[i%rl]); match (a,b) { (Some(a),Some(b)) => if a.is_nan() || b.is_nan() { None } else { Some(match op { BinOp::Eq => a==b, BinOp::Ne => a!=b, BinOp::Lt => a<b, BinOp::Gt => a>b, BinOp::Le => a<=b, BinOp::Ge => a>=b, _ => false }) }, _ => None } }).collect();
                Ok(RVal::Logical(r.into(), Attrs::default()))
            }
            _ => {
                // R semantics: division by zero is IEEE (1/0 = Inf, 0/0 = NaN),
                // never an error. %% is FLOORED modulo (sign of the divisor):
                // -7 %% 3 = 2, matching R, not Rust's truncated `%`.
                let r: Vec<Real> = (0..len).map(|i| { let (a,b) = (l[i%ll], r[i%rl]); match (a,b) { (Some(a),Some(b)) => Some(match op { BinOp::Add => a+b, BinOp::Sub => a-b, BinOp::Mul => a*b, BinOp::Div => a/b, BinOp::Pow => smath::pow(a, b), BinOp::Mod => a - (a/b).floor()*b, BinOp::IntDiv => (a/b).floor(), _ => 0.0 }), _ => None } }).collect(); Ok(RVal::Numeric(r.into(), Attrs::default()))
            }
        }
    }
    pub(crate) fn unary_values(&self, op: UnOp, v: &RVal) -> Result<RVal, R2Err> { match op { UnOp::Neg => { let r = self.as_reals(v)?; Ok(RVal::Numeric(r.into_iter().map(|x| x.map(|n| -n)).collect(), Attrs::default())) } UnOp::Pos => Ok(v.clone()), UnOp::Not => { let r = self.as_logicals(v)?; Ok(RVal::Logical(r.into_iter().map(|x| x.map(|b| !b)).collect(), Attrs::default())) } } }
    // `a:b` — columnar-first: ranges are dense i32 with no NAs, so build
    // ColumnarI32 directly; the boxed Vec<Option<i32>> view materialises
    // only if a caller walks elements.
    pub(crate) fn seq_colon(&self, l: &RVal, r: &RVal) -> Result<RVal, R2Err> { let from = self.scalar_f64(l)?.ok_or(R2Err{msg:"NA in seq".into(),kind:ErrKind::Runtime})? as i32; let to = self.scalar_f64(r)?.ok_or(R2Err{msg:"NA in seq".into(),kind:ErrKind::Runtime})? as i32; let s: Vec<i32> = if from<=to { (from..=to).collect() } else { (to..=from).rev().collect() }; Ok(RVal::Integer(Ints::from_dense_i32(s), Attrs::default())) }
}

/// The kernel's name for an arithmetic operator (callers match first).
fn kernel_op(op: BinOp) -> r2_kernel::BinaryOp {
    match op {
        BinOp::Add => r2_kernel::BinaryOp::Add,
        BinOp::Sub => r2_kernel::BinaryOp::Sub,
        BinOp::Mul => r2_kernel::BinaryOp::Mul,
        BinOp::Div => r2_kernel::BinaryOp::Div,
        BinOp::Pow => r2_kernel::BinaryOp::Pow,
        _ => r2_kernel::BinaryOp::Mod,
    }
}
