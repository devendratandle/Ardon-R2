//! What a list holds, per component: the Oracle decides serial or parallel from it.

use std::sync::Arc;
use crate::*;

// ═══════════════════════════════════════════════════════════════════════
// List-dispatch metadata — Phase L (auto-parallel over heterogeneous lists)
// ═══════════════════════════════════════════════════════════════════════
//
// A `list(a=..., b=...)` in R is a labeled heterogeneous container. When
// such a list is passed to an apply-family function (`lapply`/`sapply`),
// the natural parallelism axis is **across components** — each
// component's processing is an independent unit. R2's Oracle can pick
// Serial vs Rayon for this fork-join based on the aggregate work of the
// components.
//
// `ListMeta` is a lightweight snapshot of the per-component shape used
// by Oracle. Built on demand (not embedded in `RVal::List`, so legacy
// callers see no change in the type). Computed in one O(n) pass over
// the components — n is typically <10 so this is cheap.

/// Per-component shape information extracted from `RVal::List`.
#[derive(Debug, Clone)]
pub struct ComponentInfo {
    /// Component label, if named (`list(a = ...)`); `None` for positional.
    pub name: Option<Arc<str>>,
    /// The component's RVal variant as a stable string tag.
    /// Used by Oracle and apply-family to decide processing strategy.
    pub kind: &'static str,
    /// Length: vector size, df nrow, matrix nrow * ncol, etc.
    /// Sub-list length is 1 by convention (don't recurse — Oracle treats
    /// nested lists as one work unit and re-enters at apply time).
    pub len: usize,
}

/// Aggregate metadata over a list's components. Built via `list_meta()`.
#[derive(Debug, Clone)]
pub struct ListMeta {
    /// Per-component info, same order as the list.
    pub components: Vec<ComponentInfo>,
    /// Sum of component lengths — what Oracle uses for the parallel
    /// threshold check (a list of [1M numeric + 100 char] has aggregate
    /// work dominated by the big numeric component).
    pub total_work: usize,
    /// `Some(kind)` when every component shares the same RVal variant;
    /// `None` otherwise. Lets future passes specialize code (e.g. fuse
    /// per-component math when all numeric) without a runtime check.
    pub homogeneous_kind: Option<&'static str>,
}

/// Build a `ListMeta` snapshot for a list's components.
///
/// O(n_components) — typically n < 10 so the cost is negligible vs the
/// dispatch decision it enables.
pub fn list_meta(items: &[(Option<Arc<str>>, RVal)]) -> ListMeta {
    let mut components = Vec::with_capacity(items.len());
    let mut total_work = 0usize;
    let mut first_kind: Option<&'static str> = None;
    let mut homogeneous = true;
    for (name, val) in items {
        let kind = val.type_name();
        let len = match val {
            RVal::Numeric(v, _)   => v.len_fast(),
            RVal::Integer(v, _)   => v.len(),
            RVal::Logical(v, _)   => v.len(),
            RVal::Character(v, _) => v.len(),
            RVal::Raw(v, _)       => v.len(),
            RVal::List(v, _)         => v.len(),
            RVal::Matrix(m)       => m.nrow.saturating_mul(m.ncol),
            RVal::DataFrame(df)   => df.nrow().saturating_mul(df.ncol()),
            _ => 1,
        };
        match first_kind {
            None => first_kind = Some(kind),
            Some(k) if k != kind => homogeneous = false,
            _ => {}
        }
        total_work = total_work.saturating_add(len);
        components.push(ComponentInfo { name: name.clone(), kind, len });
    }
    ListMeta {
        components,
        total_work,
        homogeneous_kind: if homogeneous { first_kind } else { None },
    }
}
