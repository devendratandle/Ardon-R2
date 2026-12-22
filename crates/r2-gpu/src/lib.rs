//! r2-gpu — GPU compute dispatcher (Pillar 1 foundation).
//!
//! # The accuracy contract (this is the load-bearing decision)
//!
//! WGSL has **no f64**. Ardon-R2's promise is R-faithful accuracy, so the
//! GPU is NEVER the truth source and NEVER runs statistics silently:
//!
//! 1. **Opt-in only.** The Oracle routes an op to the GPU only when the
//!    caller enabled it (`options(r2.gpu = TRUE)` → `gpu_enabled()`).
//! 2. **f32-safe op list only.** Only operations whose f32 rounding is
//!    acceptable for their use (ML-class element maps, matmul for training
//!    /inference — never `sum`/`var`/`cor`, where f32 cancellation is
//!    unacceptable) are eligible. `Op::is_f32_safe()` encodes this.
//! 3. **CPU is the reference.** Every kernel has a CPU implementation
//!    (`cpu::`) that is ALWAYS compiled and unit-tested; the GPU path must
//!    match it within a stated f32 tolerance (verified in tests, gated by
//!    the `gpu` feature). CI, with no GPU, still tests the CPU reference.
//! 4. **Fallback is silent and safe.** Any GPU error, missing adapter, or
//!    ineligible op falls back to the CPU path — never a wrong answer,
//!    never a crash. `dispatch()` embodies this: try GPU if eligible+
//!    enabled+available, else CPU.
//!
//! Default build = CPU reference only (no wgpu). `--features gpu` adds the
//! real device path; `--features cuda` adds the CUDA one (`cuda`), which
//! `dispatch` tries first when both are compiled. `last_backend()` says which
//! one really ran, so a fallback cannot be mistaken for a GPU run.

/// GPU-eligible element-wise operations. Only ops where f32 precision is
/// acceptable for their intended (ML) use are listed; statistics stay on
/// the CPU f64 path and never appear here.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Op {
    /// x -> x (transfer sanity kernel).
    Identity,
    /// Rectified linear unit: max(x, 0).
    Relu,
    /// Logistic sigmoid: 1/(1+e^-x).
    Sigmoid,
    /// Hyperbolic tangent.
    Tanh,
    /// Exponential.
    Exp,
    /// Scale by a constant (a*x).
    Scale(f32),
}

impl Op {
    /// Is this op acceptable to run in f32 on the GPU? All listed ops are
    /// activation/element maps whose ~1e-7 relative error is fine for
    /// training and inference. (Reductions are deliberately NOT here.)
    pub fn is_f32_safe(self) -> bool {
        matches!(self,
            Op::Identity | Op::Relu | Op::Sigmoid | Op::Tanh | Op::Exp | Op::Scale(_))
    }

    #[inline]
    fn apply_scalar(self, x: f32) -> f32 {
        match self {
            Op::Identity => x,
            Op::Relu => if x > 0.0 { x } else { 0.0 },
            Op::Sigmoid => (1.0 / (1.0 + smath::exp(-x as f64))) as f32,
            Op::Tanh => smath::tanh(x as f64) as f32,
            Op::Exp => smath::exp(x as f64) as f32,
            Op::Scale(a) => a * x,
        }
    }

    /// The WGSL expression body for this op (used by the gpu feature).
    #[cfg(feature = "gpu")]
    fn wgsl_expr(self) -> String {
        match self {
            Op::Identity => "x".into(),
            Op::Relu => "max(x, 0.0)".into(),
            Op::Sigmoid => "1.0 / (1.0 + exp(-x))".into(),
            Op::Tanh => "tanh(x)".into(),
            Op::Exp => "exp(x)".into(),
            Op::Scale(a) => format!("{:?} * x", a),
        }
    }
}

/// CPU reference kernels — always compiled, always the accuracy truth.
pub mod cpu {
    use super::Op;
    /// Apply an element-wise op to an f32 slice (reference implementation).
    pub fn map(op: Op, xs: &[f32]) -> Vec<f32> {
        xs.iter().map(|&x| op.apply_scalar(x)).collect()
    }
}

// ── Opt-in gate (set from the engine when options(r2.gpu=TRUE)) ─────────

use r2_kernel::smath;
use std::sync::atomic::{AtomicBool, Ordering};
static GPU_ENABLED: AtomicBool = AtomicBool::new(false);

/// Enable/disable GPU routing (the engine calls this from options()).
pub fn set_gpu_enabled(on: bool) { GPU_ENABLED.store(on, Ordering::Relaxed); }
/// Is GPU routing enabled by the caller?
pub fn gpu_enabled() -> bool { GPU_ENABLED.load(Ordering::Relaxed) }

/// Minimum element count below which GPU transfer never amortizes — always
/// CPU regardless of the enable flag. (Tunable; conservative default.)
pub const GPU_MIN_ELEMS: usize = 1 << 16; // 65536

/// The single entry point. Runs `op` over `xs`, choosing GPU only when:
/// enabled AND the op is f32-safe AND the input is large enough AND a GPU
/// path is compiled and a device is available. Otherwise the CPU
/// reference. Never errors — the accuracy/availability policy guarantees a
/// correct CPU result in every fallback case.
pub fn dispatch(op: Op, xs: &[f32]) -> Vec<f32> {
    if gpu_enabled() && op.is_f32_safe() && xs.len() >= GPU_MIN_ELEMS {
        #[cfg(feature = "cuda")]
        {
            if let Some(out) = cuda::pays_for_copies(op).then(|| cuda::try_map(op, xs)).flatten() {
                ran(Backend::Cuda);
                return out;
            }
        }
        #[cfg(feature = "gpu")]
        {
            if let Some(out) = gpu::try_map(op, xs) {
                ran(Backend::Wgpu);
                return out;
            }
        }
    }
    ran(Backend::Cpu);
    cpu::map(op, xs)
}

/// Where a `dispatch` or `matmul` call really ran.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend { Cpu, Wgpu, Cuda }

impl std::fmt::Display for Backend {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(match self { Backend::Cpu => "CPU", Backend::Wgpu => "wgpu", Backend::Cuda => "CUDA" })
    }
}

thread_local! {
    static LAST: std::cell::Cell<Backend> = const { std::cell::Cell::new(Backend::Cpu) };
}

fn ran(b: Backend) { LAST.with(|l| l.set(b)); }

/// The backend this thread's most recent `dispatch` or `matmul` used (a
/// `matmul` that returned `None` counts as CPU, since the caller's CPU path
/// runs). Benchmarks print this, so a CPU fallback can't pass as a GPU figure.
pub fn last_backend() -> Backend { LAST.with(|l| l.get()) }

/// Human-readable backend report for `explain()`-style introspection.
pub fn backend_report(n: usize, op: Op) -> String {
    let would_gpu = gpu_enabled() && op.is_f32_safe() && n >= GPU_MIN_ELEMS;
    #[cfg(any(feature = "gpu", feature = "cuda"))]
    let compiled = "compiled";
    #[cfg(not(any(feature = "gpu", feature = "cuda")))]
    let compiled = "not compiled (build with --features gpu or cuda)";
    format!(
        "op={:?} n={} f32_safe={} gpu_enabled={} threshold={} → {} (gpu path: {})",
        op, n, op.is_f32_safe(), gpu_enabled(), GPU_MIN_ELEMS,
        if would_gpu { "GPU-eligible" } else { "CPU" }, compiled,
    )
}

/// Name/kind of the adapter that would serve GPU work, if any.
/// Integrated GPUs (Intel UHD/Iris, AMD APU, Apple silicon) count fully —
/// wgpu reaches them via Vulkan/DX12/Metal, so machines without discrete
/// cards still get offload capability (slower, but the job completes).
pub fn adapter_info() -> String {
    #[cfg(feature = "cuda")]
    {
        // wgpu, when compiled too, still serves when there is no CUDA device
        #[cfg(feature = "gpu")]
        if cuda::ffi::device().is_err() { return gpu::adapter_info(); }
        cuda::device_line()
    }
    #[cfg(all(feature = "gpu", not(feature = "cuda")))]
    { gpu::adapter_info() }
    #[cfg(not(any(feature = "gpu", feature = "cuda")))]
    { "gpu feature not compiled (build with --features gpu or cuda)".into() }
}

// ── CUDA path (only under --features cuda) ──────────────────────────────
#[cfg(feature = "cuda")]
pub mod cuda;

// ── Real GPU path (only under --features gpu) ───────────────────────────
#[cfg(feature = "gpu")]
pub mod device;
#[cfg(feature = "gpu")]
pub mod half;
#[cfg(feature = "gpu")]
pub mod numerics;
#[cfg(feature = "gpu")]
pub mod gemm;
#[cfg(feature = "gpu")]
pub mod attention;
#[cfg(feature = "gpu")]
pub mod attn_tiled;
#[cfg(feature = "gpu")]
pub mod elementwise;
#[cfg(feature = "gpu")]
pub mod optim;

#[cfg(feature = "gpu")]
mod gpu {
    use super::Op;
    use crate::device::{gpu, Tensor};
    use std::collections::HashMap;
    use std::sync::Mutex;

    pub fn adapter_info() -> String { crate::device::adapter_line() }

    /// One compiled pipeline per element-wise op, built on first use.
    static MAPS: Mutex<Option<HashMap<String, wgpu::ComputePipeline>>> = Mutex::new(None);

    fn map_pipeline(expr: &str) -> Option<wgpu::ComputePipeline> {
        let g = gpu()?;
        let mut guard = MAPS.lock().ok()?;
        let table = guard.get_or_insert_with(HashMap::new);
        if let Some(p) = table.get(expr) { return Some(p.clone()); }
        let src = format!(
            "struct N {{ n: u32, p0: u32, p1: u32, p2: u32 }};
             @group(0) @binding(0) var<storage, read_write> data: array<f32>;
             @group(0) @binding(1) var<uniform> len: N;
             @compute @workgroup_size(256)
             fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
               let i = gid.x;
               if (i >= len.n) {{ return; }}
               let x = data[i];
               data[i] = {expr};
             }}");
        let module = g.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("r2gpu-map"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let p = g.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("r2gpu-map"), layout: None, module: &module,
            entry_point: Some("main"), compilation_options: Default::default(), cache: None,
        });
        table.insert(expr.to_string(), p.clone());
        Some(p)
    }

    /// Try to run the op on a GPU. Returns None on ANY failure (no adapter,
    /// device request failed, etc.) so `dispatch` falls back to CPU.
    pub fn try_map(op: Op, xs: &[f32]) -> Option<Vec<f32>> {
        use wgpu::util::DeviceExt;
        let g = gpu()?;
        let pipeline = map_pipeline(&op.wgsl_expr())?;
        let t = Tensor::upload(xs)?;
        let n = xs.len() as u32;
        let ubuf = g.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("r2gpu-map-n"), contents: bytemuck::cast_slice(&[n, 0, 0, 0]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bind = g.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: t.buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: ubuf.as_entire_binding() },
            ],
        });
        let mut enc = g.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(n.div_ceil(256), 1, 1);
        }
        g.queue.submit(Some(enc.finish()));
        Some(t.download())
    }

    // ── Matrix multiply ────────────────────────────────────────────────

    /// A matrix that LIVES on the device across calls.
    ///
    /// The single biggest waste in a naive GPU path is re-uploading the
    /// same weights every step. A training loop touches identical weight
    /// matrices thousands of times; uploading them once and keeping the
    /// buffer removes that traffic entirely. This is not an integrated-GPU
    /// optimization — it matters MORE on a discrete card, where the
    /// operands cross PCIe instead of shared memory.
    pub struct Resident {
        t: Tensor,
        pub rows: usize,
        pub cols: usize,
    }

    /// Upload a matrix once and keep it on the device.
    pub fn upload(data: &[f32], rows: usize, cols: usize) -> Option<Resident> {
        if data.len() != rows * cols { return None; }
        Some(Resident { t: Tensor::upload(data)?, rows, cols })
    }

    /// A(m×k) · B(k×n) where B is already on the device.
    pub fn matmul_resident(a: &[f32], b: &Resident, m: usize) -> Option<Vec<f32>> {
        let (k, n) = (b.rows, b.cols);
        if a.len() != m * k { return None; }
        let ta = Tensor::upload(a)?;
        let tc = Tensor::zeros(m * n)?;
        if !crate::gemm::gemm(&ta, false, &b.t, false, m, k, n, &tc, false) { return None; }
        Some(tc.download())
    }

    /// A(m×k)·B(k×n) → C(m×n), row-major f32. `None` on any failure so the
    /// caller keeps its CPU path.
    pub fn try_matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize)
        -> Option<Vec<f32>>
    {
        if a.len() != m * k || b.len() != k * n { return None; }
        crate::gemm::sgemm(a, false, b, false, m, k, n)
    }
}

/// Matrix multiply on the GPU when enabled and available, else `None` so
/// the caller keeps its CPU path. Behind the same opt-in switch as the
/// element-wise ops: correctness never depends on a device being present.
#[cfg(any(feature = "gpu", feature = "cuda"))]
pub fn matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Option<Vec<f32>> {
    ran(Backend::Cpu);
    if !gpu_enabled() { return None; }
    #[cfg(feature = "cuda")]
    if let Some(c) = cuda::gemm::try_matmul(a, b, m, k, n) {
        ran(Backend::Cuda);
        return Some(c);
    }
    #[cfg(feature = "gpu")]
    if let Some(c) = gpu::try_matmul(a, b, m, k, n) {
        ran(Backend::Wgpu);
        return Some(c);
    }
    None
}

#[cfg(not(any(feature = "gpu", feature = "cuda")))]
pub fn matmul(_a: &[f32], _b: &[f32], _m: usize, _k: usize, _n: usize) -> Option<Vec<f32>> {
    ran(Backend::Cpu);
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_reference_kernels_correct() {
        let xs = [-2.0f32, -0.5, 0.0, 0.5, 2.0];
        assert_eq!(cpu::map(Op::Relu, &xs), vec![0.0, 0.0, 0.0, 0.5, 2.0]);
        assert_eq!(cpu::map(Op::Identity, &xs), xs.to_vec());
        let sig = cpu::map(Op::Sigmoid, &xs);
        assert!((sig[2] - 0.5).abs() < 1e-6); // sigmoid(0) = 0.5
        let sc = cpu::map(Op::Scale(3.0), &xs);
        assert_eq!(sc, vec![-6.0, -1.5, 0.0, 1.5, 6.0]);
    }

    #[test]
    fn statistics_ops_are_not_in_the_f32_safe_set() {
        // The accuracy contract: only ML element maps are eligible. There
        // is deliberately no Sum/Var/Cor Op variant — statistics can never
        // be routed to f32 hardware. Every declared Op is f32-safe.
        for op in [Op::Identity, Op::Relu, Op::Sigmoid, Op::Tanh, Op::Exp, Op::Scale(2.0)] {
            assert!(op.is_f32_safe());
        }
    }

    #[test]
    fn dispatch_below_threshold_uses_cpu_even_if_enabled() {
        set_gpu_enabled(true);
        let xs = vec![1.0f32; 100]; // < GPU_MIN_ELEMS
        let out = dispatch(Op::Scale(2.0), &xs);
        assert_eq!(out, vec![2.0f32; 100]);
        set_gpu_enabled(false);
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn gpu_matches_cpu_within_f32_tolerance_when_available() {
        // Only meaningful on a machine with a GPU; if none, dispatch falls
        // back to CPU and the equality trivially holds.
        set_gpu_enabled(true);
        let xs: Vec<f32> = (0..GPU_MIN_ELEMS).map(|i| (i as f32) * 1e-3 - 30.0).collect();
        for op in [Op::Relu, Op::Sigmoid, Op::Tanh, Op::Scale(0.7)] {
            let g = dispatch(op, &xs);
            let c = cpu::map(op, &xs);
            let maxerr = g.iter().zip(&c).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(maxerr < 1e-5, "{:?} GPU vs CPU maxerr {}", op, maxerr);
        }
        set_gpu_enabled(false);
    }
}

/// Upload a matrix to the device and keep it there across calls.
#[cfg(feature = "gpu")]
pub fn upload(data: &[f32], rows: usize, cols: usize) -> Option<gpu::Resident> {
    gpu::upload(data, rows, cols)
}

/// A(m×k) · B where B already lives on the device.
#[cfg(feature = "gpu")]
pub fn matmul_resident(a: &[f32], b: &gpu::Resident, m: usize) -> Option<Vec<f32>> {
    gpu::matmul_resident(a, b, m)
}

/// Upload a matrix to the CUDA device and keep it there across calls. (With
/// the `gpu` feature also on, `upload` stays the wgpu one and this is
/// `cuda::gemm::upload`.)
#[cfg(all(feature = "cuda", not(feature = "gpu")))]
pub fn upload(data: &[f32], rows: usize, cols: usize) -> Option<cuda::gemm::Resident> {
    cuda::gemm::upload(data, rows, cols)
}

/// A(m×k) · B where B already lives on the CUDA device.
#[cfg(all(feature = "cuda", not(feature = "gpu")))]
pub fn matmul_resident(a: &[f32], b: &cuda::gemm::Resident, m: usize) -> Option<Vec<f32>> {
    cuda::gemm::matmul_resident(a, b, m)
}
