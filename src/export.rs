//! Turns a voxel region into a surface mesh (binary STL), streamed layer by
//! layer. Faces are merged into strips so flat areas stay small on disk.
use crate::grid::Grid;
use crate::stl::StlWriter;
use anyhow::Result;
use std::fs::File;
use std::io::{BufWriter, Seek, Write};
use std::path::Path;

pub struct RegionExporter<W: Write + Seek = BufWriter<File>> {
    w: StlWriter<W>,
    g: Grid,
    prev: Vec<u32>,
    /// Per-column start row of the open -x / +x face strip.
    start: [Vec<u32>; 2],
    k: u32,
}

/// Call `f(start, end)` for every run of consecutive set bits.
fn runs(words: impl Iterator<Item = u32>, nbits: u32, mut f: impl FnMut(u32, u32) -> Result<()>) -> Result<()> {
    let mut open: Option<u32> = None;
    for (w, x) in words.enumerate() {
        let base = w as u32 * 32;
        let mut pos = 0u32;
        while pos < 32 {
            match open {
                Some(s) => {
                    let rest = !x >> pos;
                    if rest == 0 {
                        break;
                    }
                    pos += rest.trailing_zeros();
                    f(s, base + pos)?;
                    open = None;
                }
                None => {
                    let rest = x >> pos;
                    if rest == 0 {
                        break;
                    }
                    pos += rest.trailing_zeros();
                    open = Some(base + pos);
                }
            }
        }
    }
    if let Some(s) = open {
        f(s, nbits)?;
    }
    Ok(())
}

impl RegionExporter {
    pub fn create(path: &Path, g: Grid) -> Result<Self> {
        Self::new(BufWriter::with_capacity(1 << 20, File::create(path)?), g)
    }
}

impl<W: Write + Seek> RegionExporter<W> {
    pub fn new(w: W, g: Grid) -> Result<Self> {
        Ok(Self {
            w: StlWriter::new(w)?,
            g,
            prev: vec![0; g.words_per_layer()],
            start: [vec![0; g.nx as usize + 1], vec![0; g.nx as usize + 1]],
            k: 0,
        })
    }

    /// Quad on the plane `axis = at`, spanning `u0..u1` and `v0..v1` on the two
    /// other axes (in cyclic order), facing along +axis or -axis.
    fn quad(&mut self, axis: usize, at: u32, u: (u32, u32), v: (u32, u32), positive: bool) -> Result<()> {
        let (ua, va) = ((axis + 1) % 3, (axis + 2) % 3);
        let p = |uu: u32, vv: u32| -> [f32; 3] {
            let mut idx = [0u32; 3];
            idx[axis] = at;
            idx[ua] = uu;
            idx[va] = vv;
            std::array::from_fn(|c| (self.g.origin[c] + idx[c] as f64 * self.g.voxel) as f32)
        };
        let mut q = [p(u.0, v.0), p(u.1, v.0), p(u.1, v.1), p(u.0, v.1)];
        let mut n = [0f32; 3];
        n[axis] = if positive { 1.0 } else { -1.0 };
        if !positive {
            q.swap(1, 3);
        }
        self.w.tri(n, &[q[0], q[1], q[2]])?;
        self.w.tri(n, &[q[0], q[2], q[3]])
    }

    /// Feed the next layer (ny * wpr words).
    pub fn layer(&mut self, cur: &[u32]) -> Result<()> {
        let g = self.g;
        let (wpr, ny, k) = (g.wpr() as usize, g.ny, self.k);
        let prev = std::mem::take(&mut self.prev);
        let row = |j: u32| j as usize * wpr..(j as usize + 1) * wpr;
        let zero = vec![0u32; wpr];

        // Faces between this layer and the one below (z plane k).
        for j in 0..ny {
            let (p, c) = (&prev[row(j)], &cur[row(j)]);
            runs(p.iter().zip(c).map(|(p, c)| p & !c), g.nx, |s, e| {
                self.quad(2, k, (s, e), (j, j + 1), true)
            })?;
            runs(p.iter().zip(c).map(|(p, c)| c & !p), g.nx, |s, e| {
                self.quad(2, k, (s, e), (j, j + 1), false)
            })?;
        }

        // Faces between neighbouring rows (y planes), merged along x.
        for j in 0..=ny {
            let lo = if j > 0 { &cur[row(j - 1)] } else { &zero[..] };
            let hi = if j < ny { &cur[row(j)] } else { &zero[..] };
            // axis=1 (y): u is z, v is x.
            runs(lo.iter().zip(hi).map(|(l, h)| l & !h), g.nx, |s, e| {
                self.quad(1, j, (k, k + 1), (s, e), true)
            })?;
            runs(lo.iter().zip(hi).map(|(l, h)| h & !l), g.nx, |s, e| {
                self.quad(1, j, (k, k + 1), (s, e), false)
            })?;
        }

        // Faces along x, merged into strips along y. Face bit i means "a face on
        // the plane x = i": bit i set and bit i-1 clear is a -x face of voxel i;
        // bit i-1 set and bit i clear is a +x face of voxel i-1.
        let face_masks = |r: &[u32]| -> (Vec<u32>, Vec<u32>) {
            let mut minus = vec![0u32; wpr + 1];
            let mut plus = vec![0u32; wpr + 1];
            let mut carry = 0u32;
            for w in 0..=wpr {
                let x = if w < wpr { r[w] } else { 0 };
                let shifted = (x << 1) | carry;
                carry = x >> 31;
                minus[w] = x & !shifted;
                plus[w] = shifted & !x;
            }
            (minus, plus)
        };
        let mut last = (vec![0u32; wpr + 1], vec![0u32; wpr + 1]);
        for j in 0..=ny {
            let now = if j < ny { face_masks(&cur[row(j)]) } else { (vec![0; wpr + 1], vec![0; wpr + 1]) };
            for (side, (l, n)) in [(&last.0, &now.0), (&last.1, &now.1)].into_iter().enumerate() {
                for w in 0..=wpr {
                    let mut ends = l[w] & !n[w];
                    while ends != 0 {
                        let i = w as u32 * 32 + ends.trailing_zeros();
                        ends &= ends - 1;
                        let s = self.start[side][i as usize];
                        // axis=0 (x): u is y, v is z.
                        self.quad(0, i, (s, j), (k, k + 1), side == 1)?;
                    }
                    let mut starts = n[w] & !l[w];
                    while starts != 0 {
                        let i = w as u32 * 32 + starts.trailing_zeros();
                        starts &= starts - 1;
                        self.start[side][i as usize] = j;
                    }
                }
            }
            last = now;
        }

        self.prev = prev;
        self.prev.copy_from_slice(cur);
        self.k += 1;
        Ok(())
    }

    /// Close the top of the mesh and finish the file. Returns the triangle count and the stream.
    pub fn finish(mut self) -> Result<(u32, W)> {
        let g = self.g;
        let (wpr, k) = (g.wpr() as usize, self.k);
        let prev = std::mem::take(&mut self.prev);
        for j in 0..g.ny {
            let p = &prev[j as usize * wpr..(j as usize + 1) * wpr];
            runs(p.iter().copied(), g.nx, |s, e| self.quad(2, k, (s, e), (j, j + 1), true))?;
        }
        self.w.finish()
    }
}
