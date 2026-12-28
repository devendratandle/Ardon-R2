//! cuBLAS: the matrix products of the CUDA backend. A part of `ffi`, and
//! under its rules.

use super::*;

/// cuBLAS, found at run time. It is optional: the tiled GEMM is always there.
pub struct Blas { dev: &'static Device, cb: Cb, handle: Handle, lock: Mutex<()> }
// SAFETY: an opaque handle; calls hold `lock`, as a cuBLAS handle is not
// promised to be usable from two threads at once.
unsafe impl Send for Blas {}
unsafe impl Sync for Blas {}

impl Blas {
    /// `C = op(A) op(B) + beta C` in cuBLAS's column-major terms, `alpha` = 1,
    /// with `ta` / `tb` true for a transposed operand. Extents are checked
    /// against the buffers, as cuBLAS would otherwise fault the context.
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm(&self, ta: bool, tb: bool, m: usize, n: usize, k: usize,
                 a: &DeviceBuffer<f32>, lda: usize, b: &DeviceBuffer<f32>, ldb: usize,
                 beta: f32, c: &DeviceBuffer<f32>, ldc: usize) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 { return Err("empty cuBLAS operand".into()); }
        let (arows, acols) = if ta { (k, m) } else { (m, k) };
        let (brows, bcols) = if tb { (n, k) } else { (k, n) };
        let need = |cols: usize, ld: usize, rows: usize| (cols - 1).saturating_mul(ld).saturating_add(rows);
        if lda < arows || ldb < brows || ldc < m
            || a.len() < need(acols, lda, arows) || b.len() < need(bcols, ldb, brows) || c.len() < need(n, ldc, m) {
            return Err("cuBLAS operand too small".into());
        }
        let dim = |x: usize| c_int::try_from(x).map_err(|_| "cuBLAS dimension too large".to_string());
        let (mi, ni, ki, ldai, ldbi, ldci) = (dim(m)?, dim(n)?, dim(k)?, dim(lda)?, dim(ldb)?, dim(ldc)?);
        const NOTRANS: c_int = 0; // CUBLAS_OP_N
        const TRANS: c_int = 1;   // CUBLAS_OP_T
        let alpha = 1.0f32;
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.dev.bind()?;
        // SAFETY: the handle is live; the extents were checked above; alpha
        // and beta are read through host pointers (cuBLAS's default mode)
        // before this returns.
        let code = unsafe {
            (self.cb.sgemm)(self.handle, if ta { TRANS } else { NOTRANS }, if tb { TRANS } else { NOTRANS },
                            mi, ni, ki, &alpha, a.ptr, ldai, b.ptr, ldbi, &beta, c.ptr, ldci)
        };
        if code == 0 { Ok(()) } else { Err(format!("cublasSgemm_v2: status {code}")) }
    }

    /// `C = A B`, no transposes, in cuBLAS's column-major terms, through
    /// `cublasGemmEx`: storage and arithmetic types chosen per call. Only
    /// `examples/cuda_ceiling.rs` uses this, to measure what tensor cores give.
    pub fn gemm_ex(&self, form: GemmForm, m: usize, n: usize, k: usize, a: &DeviceBuffer<f32>, b: &DeviceBuffer<f32>,
                   c: &DeviceBuffer<f32>) -> Result<(), String> {
        const R_32F: c_int = 0;              // CUDA_R_32F
        const R_16F: c_int = 2;              // CUDA_R_16F (6 is CUDA_C_16F, complex: run 34 refused it)
        const COMPUTE_32F: c_int = 0;        // CUBLAS_COMPUTE_32F
        const COMPUTE_16F: c_int = 64;       // CUBLAS_COMPUTE_16F
        const COMPUTE_32F_FAST_16F: c_int = 74;
        const GEMM_DEFAULT: c_int = -1;
        let (store, compute, algo) = match form {
            GemmForm::F32 => (R_32F, COMPUTE_32F, GEMM_DEFAULT),
            // the compute type alone asks for tensor cores; algorithm 160 was refused (run 33)
            GemmForm::F16 => (R_16F, COMPUTE_16F, GEMM_DEFAULT),
            // f16 operands and output, f32 sums: PyTorch's f16 matmul (run 36: f16 sums cost 7x the error)
            GemmForm::F16Sum32 => (R_16F, COMPUTE_32F, GEMM_DEFAULT),
            GemmForm::F32Fast16 => (R_32F, COMPUTE_32F_FAST_16F, GEMM_DEFAULT),
        };
        // a buffer holds f32 slots, and two f16 fit in each
        let slots = |elems: usize| if store == R_16F { elems.div_ceil(2) } else { elems };
        if a.len() < slots(m * k) || b.len() < slots(k * n) || c.len() < slots(m * n) {
            return Err("cuBLAS operand too small".into());
        }
        let dim = |x: usize| c_int::try_from(x).map_err(|_| "cuBLAS dimension too large".to_string());
        let (mi, ni, ki) = (dim(m)?, dim(n)?, dim(k)?);
        // alpha and beta have the arithmetic's type: 16-bit one and zero, or f32
        let (a16, z16) = (0x3C00u16, 0u16);
        let (a32, z32) = (1.0f32, 0.0f32);
        let (alpha, beta): (*const c_void, *const c_void) = if compute == COMPUTE_16F {
            (&a16 as *const u16 as *const c_void, &z16 as *const u16 as *const c_void)
        } else {
            (&a32 as *const f32 as *const c_void, &z32 as *const f32 as *const c_void)
        };
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.dev.bind()?;
        // SAFETY: the handle is live; the extents were checked above in units of the
        // storage type; alpha and beta are read through host pointers before this returns.
        let code = unsafe {
            (self.cb.gemm_ex)(self.handle, 0, 0, mi, ni, ki, alpha, a.ptr, store, mi, b.ptr, store, ki,
                              beta, c.ptr, store, mi, compute, algo)
        };
        if code == 0 { Ok(()) } else { Err(format!("cublasGemmEx: status {code}")) }
    }

    /// `op(A_b) op(B_b) alpha -> C_b` for every `b` in `0..batch`, the matrices
    /// at `offset + b * stride` in cuBLAS's column-major terms. Each operand's
    /// extent is checked against its buffer, as in [`Blas::sgemm`].
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm_strided(&self, m: usize, n: usize, k: usize, alpha: f32, a: Strided<'_>, b: Strided<'_>, c: Strided<'_>,
                         batch: usize) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 || batch == 0 { return Err("empty cuBLAS operand".into()); }
        if c.trans { return Err("cuBLAS cannot transpose its output".into()); }
        let (ab, bb, cb) = (a.extent(if a.trans { (k, m) } else { (m, k) }, batch), b.extent(if b.trans { (n, k) } else { (k, n) }, batch), c.extent((m, n), batch));
        if !(ab && bb && cb) { return Err("cuBLAS operand too small".into()); }
        let dim = |x: usize| c_int::try_from(x).map_err(|_| "cuBLAS dimension too large".to_string());
        let stride = |x: usize| i64::try_from(x).map_err(|_| "cuBLAS stride too large".to_string());
        let op = |t: bool| if t { 1 } else { 0 }; // CUBLAS_OP_T, CUBLAS_OP_N
        let beta = 0.0f32;
        let (ma, na, ka, la, lb, lc, ba) = (dim(m)?, dim(n)?, dim(k)?, dim(a.ld)?, dim(b.ld)?, dim(c.ld)?, dim(batch)?);
        let (sa, sb, sc) = (stride(a.stride)?, stride(b.stride)?, stride(c.stride)?);
        let at = |s: &Strided<'_>| s.buf.ptr + (s.offset * std::mem::size_of::<f32>()) as DevPtr;
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.dev.bind()?;
        // SAFETY: the handle is live; every matrix of the batch was checked to
        // lie inside its buffer; alpha and beta are read through host pointers
        // before this returns.
        let code = unsafe {
            (self.cb.sgemm_strided)(self.handle, op(a.trans), op(b.trans), ma, na, ka, &alpha,
                                    at(&a), la, sa, at(&b), lb, sb, &beta, at(&c), lc, sc, ba)
        };
        if code == 0 { Ok(()) } else { Err(format!("cublasSgemmStridedBatched: status {code}")) }
    }
}

/// What [`Blas::gemm_ex`] stores and computes in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GemmForm {
    /// f32 throughout, the control.
    F32,
    /// f16 storage and tensor-core arithmetic.
    F16,
    /// f16 storage, f32 sums on the tensor cores: PyTorch's f16 product.
    F16Sum32,
    /// f32 storage, with cuBLAS free to do the arithmetic in f16.
    F32Fast16,
}

/// One operand of a strided batch: matrix `b` starts `offset + b * stride`
/// elements into `buf`, its columns `ld` apart. `trans` asks for `op` = transpose.
#[derive(Clone, Copy)]
pub struct Strided<'a> { pub buf: &'a DeviceBuffer<f32>, pub offset: usize, pub trans: bool, pub ld: usize, pub stride: usize }

impl Strided<'_> {
    /// Whether all `batch` matrices of `(rows, cols)` lie inside the buffer.
    fn extent(&self, (rows, cols): (usize, usize), batch: usize) -> bool {
        let end = (batch - 1).checked_mul(self.stride)
            .and_then(|e| e.checked_add((cols - 1).checked_mul(self.ld)?))
            .and_then(|e| e.checked_add(rows)).and_then(|e| e.checked_add(self.offset));
        self.ld >= rows && end.is_some_and(|e| e <= self.buf.len())
    }
}

static BLAS: OnceLock<Result<Blas, String>> = OnceLock::new();

fn open_blas(lib: &str) -> Result<Blas, String> {
    let dev = device().map_err(str::to_string)?;
    let h = open_lib(lib).ok_or_else(|| format!("{lib} not found"))?;
    let cb = Cb::load(h)?;
    dev.bind()?;
    let mut handle: Handle = std::ptr::null_mut();
    // SAFETY: `handle` is a valid out pointer; the context is current.
    let code = unsafe { (cb.create)(&mut handle) };
    if code != 0 { return Err(format!("cublasCreate_v2: status {code}")); }
    Ok(Blas { dev, cb, handle, lock: Mutex::new(()) })
}

/// cuBLAS, opened on first use. `Err` says why it is not available.
pub fn blas() -> Result<&'static Blas, &'static str> {
    BLAS.get_or_init(|| open_blas("libcublas.so.13")).as_ref().map_err(|e| e.as_str())
}
