//! Voxel grid definition and the exact fixed-point triangle setup shared by
//! the CPU and GPU voxelizers.
//!
//! All geometry is snapped to a lattice of 1/256 voxel and every inside/outside
//! decision is made in exact 64-bit integer arithmetic. That makes the result
//! independent of how a surface happens to be triangulated, and bit-identical
//! between the CPU and GPU backends.
use crate::stl::Tri;
use anyhow::{bail, Result};
use bytemuck::{Pod, Zeroable};
#[cfg(feature = "native")]
use rayon::prelude::*;

/// Fixed-point units per voxel.
pub const SUB: i32 = 256;
pub const SUB_SHIFT: u32 = 8;
/// Offset of a voxel centre inside its voxel, in fixed-point units.
pub const HALF: i32 = 128;
/// Largest grid dimension the 64-bit exact arithmetic is proven for.
pub const MAX_DIM: u32 = 4096;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grid {
    /// World position (mm) of the corner of voxel (0,0,0).
    pub origin: [f64; 3],
    /// Voxel edge length in mm.
    pub voxel: f64,
    pub nx: u32,
    pub ny: u32,
    pub nz: u32,
}

impl Grid {
    /// Grid covering `lo..hi` with one voxel of padding. The lattice is anchored
    /// to world coordinates (multiples of `voxel`), so a part voxelizes the same
    /// way no matter what it is being compared against.
    pub fn fit(lo: [f64; 3], hi: [f64; 3], voxel: f64) -> Result<Grid> {
        if !(voxel > 0.0) {
            bail!("voxel size must be positive");
        }
        let mut origin = [0.0; 3];
        let mut n = [0u32; 3];
        for c in 0..3 {
            let i0 = (lo[c] / voxel).floor() - 1.0;
            let i1 = (hi[c] / voxel).ceil() + 1.0;
            origin[c] = i0 * voxel;
            let dim = (i1 - i0).max(1.0);
            if dim > MAX_DIM as f64 {
                bail!(
                    "grid would be {} voxels along axis {} (max {}); use a larger --voxel",
                    dim, c, MAX_DIM
                );
            }
            n[c] = dim as u32;
        }
        Ok(Grid { origin, voxel, nx: n[0], ny: n[1], nz: n[2] })
    }

    /// 32-bit words per voxel row (rows run along x).
    pub fn wpr(&self) -> u32 {
        self.nx.div_ceil(32)
    }
    pub fn words_per_layer(&self) -> usize {
        self.wpr() as usize * self.ny as usize
    }
    pub fn voxels(&self) -> u64 {
        self.nx as u64 * self.ny as u64 * self.nz as u64
    }
    /// Mask of valid bits in the last word of a row.
    pub fn last_mask(&self) -> u32 {
        match self.nx % 32 {
            0 => !0,
            r => (1u32 << r) - 1,
        }
    }
}

/// A triangle prepared for rasterization: fixed-point vertices, oriented so
/// its projection on the YZ plane is counter-clockwise, plus its exact plane
/// normal (`n.x > 0`). Layout matches `Tri` in the WGSL shaders.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct TriRec {
    pub a: [i32; 3],
    pub b: [i32; 3],
    pub c: [i32; 3],
    /// Normal components as (lo, hi) halves of a two's-complement i64.
    pub n: [[u32; 2]; 3],
    pub _pad: u32,
}

impl TriRec {
    pub fn normal(&self) -> [i64; 3] {
        self.n.map(|[lo, hi]| ((hi as u64) << 32 | lo as u64) as i64)
    }
    /// Inclusive range of voxel indices whose centres fall inside the
    /// triangle's extent along `axis`, clamped to `0..dim`. Empty if lo > hi.
    pub fn span(&self, axis: usize, dim: u32) -> (i32, i32) {
        let lo = self.a[axis].min(self.b[axis]).min(self.c[axis]);
        let hi = self.a[axis].max(self.b[axis]).max(self.c[axis]);
        (
            ((lo - HALF + SUB - 1) >> SUB_SHIFT).max(0),
            ((hi - HALF) >> SUB_SHIFT).min(dim as i32 - 1),
        )
    }
}

fn split(v: i64) -> [u32; 2] {
    [v as u32, (v >> 32) as u32]
}

/// Snap triangles to the grid lattice and precompute their plane normals.
/// Triangles that are edge-on to the x axis cover no voxel column and are dropped.
pub fn prepare(tris: &[Tri], g: &Grid) -> Vec<TriRec> {
    let scale = SUB as f64 / g.voxel;
    let fix = |v: [f32; 3]| -> [i32; 3] {
        std::array::from_fn(|c| ((v[c] as f64 - g.origin[c]) * scale).round() as i32)
    };
    #[cfg(feature = "native")]
    let iter = tris.par_iter();
    #[cfg(not(feature = "native"))]
    let iter = tris.iter();
    iter.filter_map(|t| {
            let a = fix(t[0]);
            let mut b = fix(t[1]);
            let mut c = fix(t[2]);
            let cross = |a: [i32; 3], b: [i32; 3], c: [i32; 3]| -> [i64; 3] {
                let u = [0, 1, 2].map(|i| (b[i] - a[i]) as i64);
                let v = [0, 1, 2].map(|i| (c[i] - a[i]) as i64);
                [
                    u[1] * v[2] - u[2] * v[1],
                    u[2] * v[0] - u[0] * v[2],
                    u[0] * v[1] - u[1] * v[0],
                ]
            };
            let mut n = cross(a, b, c);
            if n[0] == 0 {
                return None;
            }
            if n[0] < 0 {
                std::mem::swap(&mut b, &mut c);
                n = cross(a, b, c);
            }
            Some(TriRec { a, b, c, n: n.map(split), _pad: 0 })
        })
        .collect()
}

/// Work items for one z-slab: `[triangle index, global layer k]` for every
/// voxel layer a triangle touches. One GPU thread handles one item.
pub fn slab_items(tris: &[TriRec], g: &Grid, z0: u32, sz: u32) -> Vec<[u32; 2]> {
    let per_tri = |(i, t): (usize, &TriRec)| {
            let (j0, j1) = t.span(1, g.ny);
            let (k0, k1) = t.span(2, g.nz);
            let k0 = k0.max(z0 as i32);
            let k1 = if j0 > j1 { -1 } else { k1.min((z0 + sz) as i32 - 1) };
        (k0..=k1).map(move |k| [i as u32, k as u32])
    };
    #[cfg(feature = "native")]
    return tris.par_iter().enumerate().flat_map_iter(per_tri).collect();
    #[cfg(not(feature = "native"))]
    return tris.iter().enumerate().flat_map(per_tri).collect();
}
