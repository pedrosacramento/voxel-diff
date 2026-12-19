//! voxel-diff: exact, bit-packed voxel diff of two triangle meshes.
//!
//! Pipeline: snap both meshes to one shared voxel lattice, mark where each
//! surface crosses every voxel column, fill columns with a running XOR, then
//! diff with bitwise ops and popcount. The volume is processed in z-slabs so
//! memory stays bounded at any resolution.
pub mod cpu;
pub mod export;
#[cfg(feature = "native")]
pub mod gpu;
pub mod grid;
pub mod meshgen;
pub mod stl;
#[cfg(not(feature = "native"))]
pub mod web;

use anyhow::Result;

/// Per-layer counters: intersection, added, removed, open rows in A, open rows in B.
pub const COUNTS: usize = 5;

pub struct SlabOut {
    pub counts: Vec<[u32; COUNTS]>,
    /// Filled voxel bits of A and B for this slab, when requested.
    pub bits: Option<(Vec<u32>, Vec<u32>)>,
}

pub trait Backend {
    fn name(&self) -> String;
    /// Voxelize and diff layers `z0..z0+sz`.
    fn slab(&mut self, z0: u32, sz: u32, want_bits: bool) -> Result<SlabOut>;
}

#[cfg(feature = "native")]
mod driver;
#[cfg(feature = "native")]
pub use driver::*;
