//! Native driver: picks a backend, walks the volume slab by slab, writes exports.
use crate::grid::Grid;
use crate::stl::{self, Tri};
use crate::{cpu, export, gpu, grid, Backend, COUNTS};
use anyhow::{bail, Result};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum BackendKind {
    /// Real GPU if there is one, otherwise CPU.
    Auto,
    Gpu,
    Cpu,
}

#[derive(Clone, Debug)]
pub struct Options {
    /// Voxel edge length in mm.
    pub voxel: f64,
    pub backend: BackendKind,
    /// Memory budget per mesh per slab, in MiB.
    pub slab_mb: u64,
    /// Write intersection.stl / added.stl / removed.stl here.
    pub export_dir: Option<PathBuf>,
}

impl Default for Options {
    fn default() -> Self {
        Self { voxel: 0.25, backend: BackendKind::Auto, slab_mb: 256, export_dir: None }
    }
}

#[derive(Clone, Debug)]
pub struct Report {
    pub grid: Grid,
    pub backend: String,
    pub triangles: [usize; 2],
    /// Voxel counts.
    pub intersection: u64,
    pub added: u64,
    pub removed: u64,
    /// Voxel rows that did not close, per mesh. Non-zero means the mesh is not watertight.
    pub open_rows: [u64; 2],
    /// World z range (mm) of the layers that contain any change.
    pub changed_z: Option<(f64, f64)>,
    pub seconds: f64,
    pub exported: Vec<(PathBuf, u32)>,
}

impl Report {
    pub fn mm3(&self, voxels: u64) -> f64 {
        voxels as f64 * self.grid.voxel.powi(3)
    }
    pub fn identical(&self) -> bool {
        self.added == 0 && self.removed == 0
    }
}

fn make_backend(kind: BackendKind, grid: Grid, a: &[Tri], b: &[Tri], budget: u64) -> Result<(Box<dyn Backend>, u32)> {
    let ra = grid::prepare(a, &grid);
    let rb = grid::prepare(b, &grid);
    let layer_bytes = grid.words_per_layer() as u64 * 4;
    let layers = |budget: u64| ((budget / layer_bytes).max(1) as u32).min(grid.nz);
    let gpu = match kind {
        BackendKind::Cpu => None,
        BackendKind::Gpu => Some(gpu::GpuContext::new()?),
        // A software rasterizer posing as a GPU is slower than the native CPU path.
        BackendKind::Auto => gpu::GpuContext::new().ok().filter(|c| !c.is_software),
    };
    if let Some(ctx) = gpu {
        if layer_bytes > ctx.max_binding {
            bail!("one voxel layer does not fit in a GPU buffer; use --backend cpu");
        }
        let n = layers(budget.min(ctx.max_binding));
        return Ok((Box::new(gpu::GpuBackend::new(ctx, grid, ra, rb, n)?), n));
    }
    Ok((Box::new(cpu::CpuBackend::new(grid, ra, rb)), layers(budget)))
}

/// Diff mesh `b` against mesh `a`. Both must already be in the same coordinate frame.
pub fn diff(a: &[Tri], b: &[Tri], opt: &Options) -> Result<Report> {
    let (Some((alo, ahi)), Some((blo, bhi))) = (stl::bounds(a), stl::bounds(b)) else {
        bail!("a mesh is empty or has non-finite coordinates");
    };
    let lo = std::array::from_fn(|c| alo[c].min(blo[c]));
    let hi = std::array::from_fn(|c| ahi[c].max(bhi[c]));
    let grid = Grid::fit(lo, hi, opt.voxel)?;

    let start = Instant::now();
    let (mut backend, slab_layers) = make_backend(opt.backend, grid, a, b, opt.slab_mb << 20)?;

    const NAMES: [&str; 3] = ["intersection", "added", "removed"];
    let mut exporters = match &opt.export_dir {
        Some(dir) => {
            std::fs::create_dir_all(dir)?;
            let mut v = Vec::new();
            for n in NAMES {
                let path = dir.join(format!("{n}.stl"));
                v.push((path.clone(), export::RegionExporter::create(&path, grid)?));
            }
            Some(v)
        }
        None => None,
    };

    let mut total = [0u64; COUNTS];
    let mut changed: Option<(u32, u32)> = None;
    let lw = grid.words_per_layer();
    let mut scratch = vec![0u32; lw];
    let mut z0 = 0;
    while z0 < grid.nz {
        let sz = slab_layers.min(grid.nz - z0);
        let out = backend.slab(z0, sz, exporters.is_some())?;
        for (dz, c) in out.counts.iter().enumerate() {
            for i in 0..COUNTS {
                total[i] += c[i] as u64;
            }
            if c[1] != 0 || c[2] != 0 {
                let k = z0 + dz as u32;
                changed = Some((changed.map_or(k, |r| r.0), k));
            }
        }
        if let (Some(ex), Some((ba, bb))) = (exporters.as_mut(), out.bits.as_ref()) {
            for (la, lb) in ba.chunks_exact(lw).zip(bb.chunks_exact(lw)) {
                let ops: [fn(u32, u32) -> u32; 3] = [|x, y| x & y, |x, y| y & !x, |x, y| x & !y];
                for ((_, e), op) in ex.iter_mut().zip(ops) {
                    for ((s, &x), &y) in scratch.iter_mut().zip(la).zip(lb) {
                        *s = op(x, y);
                    }
                    e.layer(&scratch)?;
                }
            }
        }
        z0 += sz;
    }

    let mut exported = Vec::new();
    for (path, e) in exporters.into_iter().flatten() {
        exported.push((path, e.finish()?.0));
    }
    Ok(Report {
        grid,
        backend: backend.name(),
        triangles: [a.len(), b.len()],
        intersection: total[0],
        added: total[1],
        removed: total[2],
        open_rows: [total[3], total[4]],
        changed_z: changed.map(|(k0, k1)| {
            (grid.origin[2] + k0 as f64 * grid.voxel, grid.origin[2] + (k1 + 1) as f64 * grid.voxel)
        }),
        seconds: start.elapsed().as_secs_f64(),
        exported,
    })
}
