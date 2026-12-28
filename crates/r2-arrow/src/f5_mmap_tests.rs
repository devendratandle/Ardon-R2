use super::*;

fn tmp(suffix: &str) -> std::path::PathBuf {
    let p = std::env::temp_dir().join(format!("r2arrow_mmap_{}_{}", std::process::id(), suffix));
    let _ = std::fs::remove_file(&p);
    p
}

#[test]
fn write_then_mmap_roundtrip() {
    let path = tmp("rt.f64");
    let values: Vec<f64> = (0..1000).map(|i| (i as f64) * 1.5).collect();
    write_packed_f64(&path, &values).unwrap();
    let m = MmapColumnar::open(&path).unwrap();
    assert_eq!(m.len(), 1000);
    let slice = m.as_slice();
    for i in 0..1000 {
        assert_eq!(slice[i], (i as f64) * 1.5);
    }
    std::fs::remove_file(&path).ok();
}

#[test]
fn mmap_reductions_match_owned() {
    let path = tmp("red.f64");
    let values = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    write_packed_f64(&path, &values).unwrap();
    let m = MmapColumnar::open(&path).unwrap();
    assert!((m.sum() - 15.0).abs() < 1e-12);
    assert!((m.mean() - 3.0).abs() < 1e-12);
    assert_eq!(m.min(), 1.0);
    assert_eq!(m.max(), 5.0);
    std::fs::remove_file(&path).ok();
}

#[test]
fn mmap_bridges_to_owned_columnar() {
    let path = tmp("bridge.f64");
    write_packed_f64(&path, &[10.0, 20.0, 30.0]).unwrap();
    let m = MmapColumnar::open(&path).unwrap();
    let owned = m.to_columnar();
    assert_eq!(owned.sum(false), Some(60.0));
    assert_eq!(owned.len(), 3);
    std::fs::remove_file(&path).ok();
}

#[test]
fn bad_file_size_errors() {
    // 7 bytes — not a multiple of 8, should refuse.
    let path = tmp("bad.f64");
    std::fs::write(&path, [0u8; 7]).unwrap();
    let r = MmapColumnar::open(&path);
    assert!(r.is_err());
    std::fs::remove_file(&path).ok();
}

#[test]
fn empty_file_yields_empty_view() {
    let path = tmp("empty.f64");
    std::fs::write(&path, []).unwrap();
    let m = MmapColumnar::open(&path).unwrap();
    assert_eq!(m.len(), 0);
    assert!(m.is_empty());
    std::fs::remove_file(&path).ok();
}

#[test]
fn clone_shares_mapping() {
    // Cloning should not re-mmap or copy data — Arc<Mmap> is shared.
    let path = tmp("clone.f64");
    write_packed_f64(&path, &[1.0, 2.0, 3.0]).unwrap();
    let a = MmapColumnar::open(&path).unwrap();
    let b = a.clone();
    assert_eq!(a.as_slice().as_ptr(), b.as_slice().as_ptr(),
        "cloned MmapColumnar should point to the same mapped bytes");
    std::fs::remove_file(&path).ok();
}

// ── Phase F.5: out-of-core ops beyond reductions ────────────────

#[test]
fn mmap_var_sd_prod_range_match_r() {
    // Reference values computed in R for x = 1..10:
    //   var(x)=9.166667 (ddof=1), sd=3.027650, prod=3628800,
    //   range=c(1,10). Population var (ddof=0)=8.25.
    let path = tmp("vsp.f64");
    let values: Vec<f64> = (1..=10).map(|i| i as f64).collect();
    write_packed_f64(&path, &values).unwrap();
    let m = MmapColumnar::open(&path).unwrap();
    assert!((m.var(1) - 9.166666666666666).abs() < 1e-9, "var={}", m.var(1));
    assert!((m.var(0) - 8.25).abs() < 1e-9);
    assert!((m.sd(1) - 3.0276503540974917).abs() < 1e-9, "sd={}", m.sd(1));
    assert!((m.prod() - 3628800.0).abs() < 1e-3, "prod={}", m.prod());
    assert_eq!(m.range(), (1.0, 10.0));
    std::fs::remove_file(&path).ok();
}

#[test]
fn mmap_var_needs_enough_elements() {
    let path = tmp("var1.f64");
    write_packed_f64(&path, &[42.0]).unwrap();
    let m = MmapColumnar::open(&path).unwrap();
    assert!(m.var(1).is_nan(), "var of a single element with ddof=1 is NA");
    std::fs::remove_file(&path).ok();
}

#[test]
fn mmap_writer_builds_file_in_chunks() {
    // Build a file by appending several blocks; verify it reads back
    // as one contiguous column (the >RAM build path, in miniature).
    let path = tmp("chunked.f64");
    let mut w = MmapWriter::create(&path).unwrap();
    let mut expected: Vec<f64> = Vec::new();
    for blk in 0..5 {
        let block: Vec<f64> = (0..1000).map(|i| (blk * 1000 + i) as f64).collect();
        w.append(&block).unwrap();
        expected.extend_from_slice(&block);
    }
    let n = w.finish().unwrap();
    assert_eq!(n, 5000);
    let m = MmapColumnar::open(&path).unwrap();
    assert_eq!(m.len(), 5000);
    assert_eq!(m.as_slice(), &expected[..]);
    std::fs::remove_file(&path).ok();
}

#[test]
fn mmap_map_to_streams_transform() {
    // x*2+1 streamed from one mmap file to another, out-of-core.
    let src = tmp("map_src.f64");
    let dst = tmp("map_dst.f64");
    let values: Vec<f64> = (0..200_000).map(|i| i as f64).collect();
    write_packed_f64(&src, &values).unwrap();
    let m = MmapColumnar::open(&src).unwrap();
    let n = m.map_to(&dst, |x| x * 2.0 + 1.0).unwrap();
    assert_eq!(n, 200_000);
    let out = MmapColumnar::open(&dst).unwrap();
    assert_eq!(out.len(), 200_000);
    let s = out.as_slice();
    assert_eq!(s[0], 1.0);
    assert_eq!(s[1], 3.0);
    assert_eq!(s[199_999], 199_999.0 * 2.0 + 1.0);
    std::fs::remove_file(&src).ok();
    std::fs::remove_file(&dst).ok();
}
