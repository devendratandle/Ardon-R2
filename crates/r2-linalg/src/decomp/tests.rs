use super::*;
use crate::symeig::dsyev_full;

#[test]
fn test_dpotrf() {
    // A = [[4, 12], [12, 37]] column-major  — positive definite
    let mut a = vec![4.0, 12.0, 12.0, 37.0];
    dpotrf(2, &mut a).unwrap();
    // L should be [[2, 0], [6, 1]] column-major → [2, 6, 0, 1]
    assert!((a[0] - 2.0).abs() < 1e-10);
    assert!((a[1] - 6.0).abs() < 1e-10);
    assert!((a[3] - 1.0).abs() < 1e-10);
}

/// The blocked path (every n > 4), which `test_dpotrf` (2x2) never
/// reached. It once left the in-block columns out of the diagonal —
/// wrong from 5x5, one block — and, past one NB = 32 block, subtracted
/// the earlier blocks' columns twice (the trailing update had already
/// removed them). At one block, at its edge and at several: L·Lᵀ must
/// give A back and L must equal the unblocked factor.
#[test]
fn dpotrf_blocked_reconstructs_a() {
    for &n in &[5usize, 6, 16, 32, 33, 50, 64, 100, 200] {
        // SPD: A = BᵀB + n·I, column-major
        let b: Vec<f64> = (0..n * n).map(|i| ((i * 7 + 3) % 17) as f64 * 0.1 - 0.8).collect();
        let mut a0 = vec![0.0; n * n];
        for j in 0..n {
            for i in 0..n {
                let mut s = 0.0;
                for p in 0..n { s += b[i * n + p] * b[j * n + p]; }
                a0[j * n + i] = s + if i == j { n as f64 } else { 0.0 };
            }
        }
        let mut l = a0.clone();
        dpotrf(n, &mut l).unwrap();
        let mut lu = a0.clone();
        dpotrf_unblocked(n, &mut lu).unwrap();
        let scale = a0.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        for j in 0..n {
            for i in 0..n {
                // upper triangle of L is zeroed
                if i < j { assert_eq!(l[j * n + i], 0.0, "n={n}: upper ({i},{j}) not zero"); }
                // (L·Lᵀ)[i][j] = Σ_k L[i][k]·L[j][k]
                let mut s = 0.0;
                for k in 0..=i.min(j) { s += l[k * n + i] * l[k * n + j]; }
                assert!((s - a0[j * n + i]).abs() <= 1e-10 * scale,
                    "n={n}: (L·Lᵀ)[{i}][{j}] = {s}, A = {}", a0[j * n + i]);
                assert!((l[j * n + i] - lu[j * n + i]).abs() <= 1e-10 * scale,
                    "n={n}: blocked L[{i}][{j}] differs from unblocked");
            }
        }
    }
}

#[test]
fn test_dgetrf() {
    // A = [[4, 3], [6, 3]] column-major = [4, 6, 3, 3]
    let mut a = vec![4.0, 6.0, 3.0, 3.0];
    let _p = dgetrf(2, &mut a).unwrap();
    // Factorization should succeed
    assert!(a[0].abs() > 0.0);
}

fn approx(a: f64, b: f64, tol: f64) -> bool { (a - b).abs() < tol }

/// Reconstruct A from (eigenvalues, vectors) and check A ≈ Q D Qᵀ.
fn reconstruct(n: usize, eig: &[f64], q: &[f64]) -> Vec<f64> {
    // Q is column-major n×n.  R[i,j] = Σ_k Q[i,k] · eig[k] · Q[j,k]
    let mut r = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut s = 0.0;
            for k in 0..n { s += q[k * n + i] * eig[k] * q[k * n + j]; }
            r[j * n + i] = s;   // column-major
        }
    }
    r
}

#[test]
fn dsyev_full_diagonal_matrix() {
    // diag(3, 7) — trivial. Eigenvalues = {7, 3}, vectors = ±e_i.
    let a = vec![3.0, 0.0, 0.0, 7.0];
    let (eig, q) = dsyev_full(2, &a).unwrap();
    assert!(approx(eig[0], 7.0, 1e-12));
    assert!(approx(eig[1], 3.0, 1e-12));
    let r = reconstruct(2, &eig, &q);
    for k in 0..4 { assert!(approx(r[k], a[k], 1e-12), "reconstruction mismatch at {}", k); }
}

#[test]
fn dsyev_full_two_by_two_known_closed_form() {
    // A = [[2, 1], [1, 2]] → eigenvalues 3 and 1, vectors (1,1)/√2 and (-1,1)/√2.
    let a = vec![2.0, 1.0, 1.0, 2.0];
    let (eig, q) = dsyev_full(2, &a).unwrap();
    assert!(approx(eig[0], 3.0, 1e-10));
    assert!(approx(eig[1], 1.0, 1e-10));
    let r = reconstruct(2, &eig, &q);
    for k in 0..4 { assert!(approx(r[k], a[k], 1e-10)); }
}

#[test]
fn dsyev_full_3x3_reconstructs() {
    // Symmetric 3×3 with known but non-trivial eigenstructure.
    // A = [[4,1,2],[1,3,0],[2,0,5]] column-major.
    let a = vec![4.0, 1.0, 2.0, 1.0, 3.0, 0.0, 2.0, 0.0, 5.0];
    let (eig, q) = dsyev_full(3, &a).unwrap();
    // Eigenvalues sorted descending.
    assert!(eig[0] > eig[1] && eig[1] > eig[2]);
    // Reconstruction within tolerance — the real correctness test.
    let r = reconstruct(3, &eig, &q);
    for k in 0..9 { assert!(approx(r[k], a[k], 1e-8), "k={} got {} want {}", k, r[k], a[k]); }
}

#[test]
fn dsyev_full_eigenvectors_are_orthonormal() {
    // Q must satisfy Qᵀ Q ≈ I.
    let a = vec![5.0, 2.0, 1.0,  2.0, 6.0, 3.0,  1.0, 3.0, 7.0];
    let (_, q) = dsyev_full(3, &a).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            let mut dot = 0.0;
            for k in 0..3 { dot += q[i * 3 + k] * q[j * 3 + k]; }
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!(approx(dot, expected, 1e-10),
                "Qᵀ Q[{},{}] = {}, expected {}", i, j, dot, expected);
        }
    }
}

/// Check that A ≈ U · diag(σ) · Vᵀ on a small well-conditioned 3×2.
#[test]
fn test_dgesvd_full_reconstructs_3x2() {
    // A (column-major 3×2): col0 = [1, 2, 3], col1 = [4, 5, 6]
    let a = vec![1.0, 2.0, 3.0,  4.0, 5.0, 6.0];
    let m = 3; let n = 2;
    let (sigma, u, vt) = dgesvd_full(m, n, &a).expect("svd ok");
    // Sigma values for this matrix are ≈ (9.5080, 0.7729).
    assert!(sigma.len() == 2);
    assert!(sigma[0] >= sigma[1]);
    assert!((sigma[0] - 9.5080).abs() < 1e-3);
    assert!((sigma[1] - 0.7729).abs() < 1e-3);

    // Reconstruction: A_reconstructed[i, j] = Σ_k U[i, k] · σ_k · Vᵀ[k, j]
    //   U is m×n column-major, Vᵀ is n×n column-major (so Vᵀ[k, j] = vt[j*n + k]).
    let mut a_rec = vec![0.0; m * n];
    for j in 0..n {
        for i in 0..m {
            let mut s = 0.0;
            for k in 0..n { s += u[k * m + i] * sigma[k] * vt[j * n + k]; }
            a_rec[j * m + i] = s;
        }
    }
    for (orig, got) in a.iter().zip(a_rec.iter()) {
        assert!((orig - got).abs() < 1e-9, "reconstruction: orig {} got {}", orig, got);
    }

    // Orthogonality: Uᵀ · U ≈ I_n.
    for c1 in 0..n {
        for c2 in 0..n {
            let mut dot = 0.0;
            for i in 0..m { dot += u[c1 * m + i] * u[c2 * m + i]; }
            let want = if c1 == c2 { 1.0 } else { 0.0 };
            assert!((dot - want).abs() < 1e-9, "U col dot[{},{}]={}, want {}", c1, c2, dot, want);
        }
    }
    // Orthogonality: Vᵀ rows orthonormal ⇔ Vᵀ · V ≈ I where V = (Vᵀ)ᵀ.
    // Equivalently: Σ_k Vᵀ[k, i] · Vᵀ[k, j] = δ_{ij}.
    for i in 0..n {
        for j in 0..n {
            let mut dot = 0.0;
            for k in 0..n { dot += vt[i * n + k] * vt[j * n + k]; }
            let want = if i == j { 1.0 } else { 0.0 };
            assert!((dot - want).abs() < 1e-9, "V row dot[{},{}]={}, want {}", i, j, dot, want);
        }
    }
}

/// Reconstruction + orthogonality on a non-trivial 4×3.
#[test]
fn test_dgesvd_full_reconstructs_4x3() {
    // Column-major: col0=[1,2,3,4], col1=[5,6,7,8], col2=[9,10,11,13].
    // Last entry perturbed so the matrix isn't rank-deficient.
    let a = vec![1.0, 2.0, 3.0, 4.0,  5.0, 6.0, 7.0, 8.0,  9.0, 10.0, 11.0, 13.0];
    let m = 4; let n = 3;
    let (sigma, u, vt) = dgesvd_full(m, n, &a).expect("svd ok");
    assert!(sigma[0] >= sigma[1] && sigma[1] >= sigma[2]);
    assert!(sigma[2] > 1e-6, "smallest σ unexpectedly tiny: {}", sigma[2]);

    // A_rec[i,j] = Σ_k U[i,k] · σ_k · Vᵀ[k, j]
    for j in 0..n {
        for i in 0..m {
            let mut s = 0.0;
            for k in 0..n { s += u[k * m + i] * sigma[k] * vt[j * n + k]; }
            let orig = a[j * m + i];
            assert!((orig - s).abs() < 1e-8, "rec[{},{}]: orig={} got={}", i, j, orig, s);
        }
    }
    // Uᵀ U ≈ I_n
    for c1 in 0..n {
        for c2 in 0..n {
            let mut dot = 0.0;
            for i in 0..m { dot += u[c1 * m + i] * u[c2 * m + i]; }
            let want = if c1 == c2 { 1.0 } else { 0.0 };
            assert!((dot - want).abs() < 1e-9);
        }
    }
    // Vᵀ Vᵀᵀ ≈ I_n  (rows of Vᵀ orthonormal)
    for i in 0..n {
        for j in 0..n {
            let mut dot = 0.0;
            for k in 0..n { dot += vt[i * n + k] * vt[j * n + k]; }
            let want = if i == j { 1.0 } else { 0.0 };
            assert!((dot - want).abs() < 1e-9);
        }
    }
}

/// Diagonal 4×3 with known σ.
#[test]
fn test_dgesvd_full_diagonal() {
    // A column-major 4×3 with diag entries 5, 3, 1 in the top 3×3.
    let mut a = vec![0.0; 12];
    a[0 * 4 + 0] = 5.0;
    a[1 * 4 + 1] = 3.0;
    a[2 * 4 + 2] = 1.0;
    let (sigma, _u, _vt) = dgesvd_full(4, 3, &a).expect("svd ok");
    assert!((sigma[0] - 5.0).abs() < 1e-10);
    assert!((sigma[1] - 3.0).abs() < 1e-10);
    assert!((sigma[2] - 1.0).abs() < 1e-10);
}
