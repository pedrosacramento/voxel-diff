//! Browser build: a small C-style API over WebAssembly linear memory.
//! JavaScript copies the two STL files in, calls `vd_diff`, then reads the
//! triangle positions, voxel bits and counts straight out of memory.
use crate::cpu::CpuBackend;
use crate::export::RegionExporter;
use crate::grid::{self, Grid};
use crate::stl::{self, Tri};
use crate::Backend;
use std::io::Cursor;
use std::sync::Mutex;

struct State {
    meshes: [Vec<Tri>; 2],
    grid: Option<Grid>,
    bits: [Vec<u32>; 2],
    totals: [u64; 5],
    out: Vec<u8>,
    error: String,
}

static STATE: Mutex<State> = Mutex::new(State {
    meshes: [Vec::new(), Vec::new()],
    grid: None,
    bits: [Vec::new(), Vec::new()],
    totals: [0; 5],
    out: Vec::new(),
    error: String::new(),
});

fn fail(s: &mut State, e: impl std::fmt::Display) -> i32 {
    s.error = e.to_string();
    -1
}

#[unsafe(no_mangle)]
pub extern "C" fn vd_alloc(len: usize) -> *mut u8 {
    let mut v = Vec::<u8>::with_capacity(len.max(1));
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    p
}

/// # Safety
/// `ptr`/`len` must come from `vd_alloc`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vd_free(ptr: *mut u8, len: usize) {
    drop(unsafe { Vec::from_raw_parts(ptr, 0, len.max(1)) });
}

/// Parse an STL file into slot 0 (A) or 1 (B). Returns the triangle count, or -1.
///
/// # Safety
/// `ptr`/`len` must describe a readable buffer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vd_load(which: usize, ptr: *const u8, len: usize) -> i32 {
    let s = &mut *STATE.lock().unwrap();
    let data = unsafe { std::slice::from_raw_parts(ptr, len) };
    match stl::parse(data) {
        Ok(t) if stl::bounds(&t).is_some() => {
            s.meshes[which & 1] = t;
            s.grid = None;
            s.meshes[which & 1].len() as i32
        }
        Ok(_) => fail(s, "the mesh is empty or has invalid coordinates"),
        Err(e) => fail(s, format!("{e:#}")),
    }
}

/// Triangle soup of a loaded mesh: 9 floats per triangle.
#[unsafe(no_mangle)]
pub extern "C" fn vd_positions(which: usize) -> *const f32 {
    STATE.lock().unwrap().meshes[which & 1].as_ptr().cast()
}

/// Writes the joint bounds of both meshes: min xyz, max xyz. Returns -1 if a mesh is missing.
///
/// # Safety
/// `out` must point to 6 writable f64.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vd_bounds(out: *mut f64) -> i32 {
    let s = &mut *STATE.lock().unwrap();
    let (Some(a), Some(b)) = (stl::bounds(&s.meshes[0]), stl::bounds(&s.meshes[1])) else {
        return fail(s, "load both meshes first");
    };
    let out = unsafe { std::slice::from_raw_parts_mut(out, 6) };
    for c in 0..3 {
        out[c] = a.0[c].min(b.0[c]);
        out[3 + c] = a.1[c].max(b.1[c]);
    }
    0
}

/// Voxelize both meshes and diff them. Returns 0, or -1 (see `vd_error`).
#[unsafe(no_mangle)]
pub extern "C" fn vd_diff(voxel: f64) -> i32 {
    let s = &mut *STATE.lock().unwrap();
    let (Some(a), Some(b)) = (stl::bounds(&s.meshes[0]), stl::bounds(&s.meshes[1])) else {
        return fail(s, "load both meshes first");
    };
    let lo = std::array::from_fn(|c| a.0[c].min(b.0[c]));
    let hi = std::array::from_fn(|c| a.1[c].max(b.1[c]));
    let g = match Grid::fit(lo, hi, voxel) {
        Ok(g) => g,
        Err(e) => return fail(s, e),
    };
    s.bits = [Vec::new(), Vec::new()];
    let mut cpu = CpuBackend::new(g, grid::prepare(&s.meshes[0], &g), grid::prepare(&s.meshes[1], &g));
    let out = match cpu.slab(0, g.nz, true) {
        Ok(o) => o,
        Err(e) => return fail(s, e),
    };
    s.totals = [0; 5];
    for c in &out.counts {
        for i in 0..5 {
            s.totals[i] += c[i] as u64;
        }
    }
    let (ba, bb) = out.bits.unwrap();
    s.bits = [ba, bb];
    s.grid = Some(g);
    0
}

/// Writes 13 numbers: origin xyz, voxel, nx, ny, nz, words per row,
/// then voxel counts: intersection, added, removed, open rows A, open rows B.
///
/// # Safety
/// `out` must point to 13 writable f64.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vd_info(out: *mut f64) -> i32 {
    let s = &mut *STATE.lock().unwrap();
    let Some(g) = s.grid else { return fail(s, "run the diff first") };
    let out = unsafe { std::slice::from_raw_parts_mut(out, 13) };
    out[..3].copy_from_slice(&g.origin);
    out[3] = g.voxel;
    out[4] = g.nx as f64;
    out[5] = g.ny as f64;
    out[6] = g.nz as f64;
    out[7] = g.wpr() as f64;
    for i in 0..5 {
        out[8 + i] = s.totals[i] as f64;
    }
    0
}

/// Filled voxel bits of a mesh: nz * ny * wpr words, bit i of a row is voxel x = i.
#[unsafe(no_mangle)]
pub extern "C" fn vd_bits(which: usize) -> *const u32 {
    STATE.lock().unwrap().bits[which & 1].as_ptr()
}

/// Build a binary STL of a region (0 intersection, 1 added, 2 removed).
/// Returns its length in bytes (read it at `vd_out`), or -1.
#[unsafe(no_mangle)]
pub extern "C" fn vd_export(region: u32) -> i32 {
    let s = &mut *STATE.lock().unwrap();
    let Some(g) = s.grid else { return fail(s, "run the diff first") };
    let op: fn(u32, u32) -> u32 = match region {
        0 => |x, y| x & y,
        1 => |x, y| y & !x,
        _ => |x, y| x & !y,
    };
    let lw = g.words_per_layer();
    let mut scratch = vec![0u32; lw];
    let mut build = || -> anyhow::Result<Vec<u8>> {
        let mut e = RegionExporter::new(Cursor::new(Vec::new()), g)?;
        for (la, lb) in s.bits[0].chunks_exact(lw).zip(s.bits[1].chunks_exact(lw)) {
            for ((d, &x), &y) in scratch.iter_mut().zip(la).zip(lb) {
                *d = op(x, y);
            }
            e.layer(&scratch)?;
        }
        Ok(e.finish()?.1.into_inner())
    };
    match build() {
        Ok(v) => {
            s.out = v;
            s.out.len() as i32
        }
        Err(e) => fail(s, e),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn vd_out() -> *const u8 {
    STATE.lock().unwrap().out.as_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn vd_error() -> *const u8 {
    STATE.lock().unwrap().error.as_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn vd_error_len() -> usize {
    STATE.lock().unwrap().error.len()
}
