//! Multithreaded CPU backend. Same algorithm and same bits as the GPU backend.
use crate::grid::{slab_items, Grid, TriRec, HALF, SUB, SUB_SHIFT};
use crate::{Backend, SlabOut, COUNTS};
use anyhow::Result;
#[cfg(feature = "native")]
use rayon::prelude::*;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

/// Rasterize one triangle on one voxel layer `k`. Calls `flip(j, i)` for each
/// voxel column (row j of layer k) the triangle crosses, where `i` is the first
/// voxel along x whose centre lies beyond the surface.
#[inline]
pub fn raster_row(t: &TriRec, k: i32, g: &Grid, mut flip: impl FnMut(u32, u32)) {
    let (jmin, jmax) = t.span(1, g.ny);
    if jmin > jmax {
        return;
    }
    let py0 = (jmin * SUB + HALF) as i64;
    let pz = (k * SUB + HALF) as i64;
    let [nx, ny, nz] = t.normal();

    // Edge functions in the YZ projection, with a top-left tie rule so a voxel
    // column lying exactly on a shared edge is claimed by exactly one triangle.
    let edge = |u: [i32; 3], v: [i32; 3]| -> (i64, i64, bool) {
        let dy = (v[1] - u[1]) as i64;
        let dz = (v[2] - u[2]) as i64;
        let e = dy * (pz - u[2] as i64) - dz * (py0 - u[1] as i64);
        (e, -dz * SUB as i64, dy > 0 || (dy == 0 && dz < 0))
    };
    let mut e = [edge(t.a, t.b), edge(t.b, t.c), edge(t.c, t.a)];

    // Plane term: the surface crosses the column at x where nx*(x - a.x) + r == 0.
    let mut r = ny * (py0 - t.a[1] as i64) + nz * (pz - t.a[2] as i64);
    let r_step = ny * SUB as i64;
    let base = nx * (HALF - t.a[0]) as i64;
    let denom = nx << SUB_SHIFT;

    for j in jmin..=jmax {
        if e.iter().all(|&(v, _, tl)| v > 0 || (v == 0 && tl)) {
            // Smallest i >= 0 with nx*(i*SUB + HALF - a.x) + r > 0.
            let i = ((-r - base).div_euclid(denom) + 1).max(0);
            if i < g.nx as i64 {
                flip(j as u32, i as u32);
            }
        }
        for x in &mut e {
            x.0 += x.1;
        }
        r += r_step;
    }
}

#[inline]
pub fn prefix_xor(mut x: u32) -> u32 {
    x ^= x << 1;
    x ^= x << 2;
    x ^= x << 4;
    x ^= x << 8;
    x ^= x << 16;
    x
}

pub struct CpuBackend {
    grid: Grid,
    a: Vec<TriRec>,
    b: Vec<TriRec>,
}

impl CpuBackend {
    pub fn new(grid: Grid, a: Vec<TriRec>, b: Vec<TriRec>) -> Self {
        Self { grid, a, b }
    }

    fn voxelize(&self, tris: &[TriRec], z0: u32, sz: u32) -> Vec<AtomicU32> {
        let g = &self.grid;
        let wpr = g.wpr() as usize;
        let mut bits = Vec::new();
        bits.resize_with(wpr * g.ny as usize * sz as usize, || AtomicU32::new(0));
        let items = slab_items(tris, g, z0, sz);
        #[cfg(feature = "native")]
        let iter = items.par_iter();
        #[cfg(not(feature = "native"))]
        let iter = items.iter();
        iter.for_each(|&[ti, k]| {
            let row0 = (k - z0) as usize * g.ny as usize;
            raster_row(&tris[ti as usize], k as i32, g, |j, i| {
                let w = (row0 + j as usize) * wpr + (i >> 5) as usize;
                bits[w].fetch_xor(1 << (i & 31), Relaxed);
            });
        });
        bits
    }
}

impl Backend for CpuBackend {
    fn name(&self) -> String {
        #[cfg(feature = "native")]
        return format!("CPU ({} threads)", rayon::current_num_threads());
        #[cfg(not(feature = "native"))]
        return "CPU (WebAssembly)".into();
    }

    fn slab(&mut self, z0: u32, sz: u32, want_bits: bool) -> Result<SlabOut> {
        let g = self.grid;
        let wpr = g.wpr() as usize;
        #[cfg(feature = "native")]
        let (mut a, mut b) = rayon::join(
            || self.voxelize(&self.a, z0, sz),
            || self.voxelize(&self.b, z0, sz),
        );
        #[cfg(not(feature = "native"))]
        let (mut a, mut b) = (self.voxelize(&self.a, z0, sz), self.voxelize(&self.b, z0, sz));
        let layer_words = g.words_per_layer();
        let mask = g.last_mask();
        // Fill each row with a running XOR, then diff and count, one layer per task.
        #[cfg(feature = "native")]
        let layers = a.par_chunks_mut(layer_words).zip(b.par_chunks_mut(layer_words));
        #[cfg(not(feature = "native"))]
        let layers = a.chunks_mut(layer_words).zip(b.chunks_mut(layer_words));
        let counts: Vec<[u32; COUNTS]> = layers
            .map(|(la, lb)| {
                let mut c = [0u32; COUNTS];
                for (ra, rb) in la.chunks_exact_mut(wpr).zip(lb.chunks_exact_mut(wpr)) {
                    let (mut ca, mut cb) = (0u32, 0u32);
                    for w in 0..wpr {
                        let mut x = prefix_xor(*ra[w].get_mut());
                        let mut y = prefix_xor(*rb[w].get_mut());
                        if ca != 0 {
                            x = !x;
                        }
                        if cb != 0 {
                            y = !y;
                        }
                        ca = x >> 31;
                        cb = y >> 31;
                        if w == wpr - 1 {
                            x &= mask;
                            y &= mask;
                        }
                        *ra[w].get_mut() = x;
                        *rb[w].get_mut() = y;
                        c[0] += (x & y).count_ones();
                        c[1] += (y & !x).count_ones();
                        c[2] += (x & !y).count_ones();
                    }
                    c[3] += ca;
                    c[4] += cb;
                }
                c
            })
            .collect();
        let unwrap = |v: Vec<AtomicU32>| v.into_iter().map(AtomicU32::into_inner).collect();
        Ok(SlabOut { counts, bits: want_bits.then(|| (unwrap(a), unwrap(b))) })
    }
}
