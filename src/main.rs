use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use std::path::PathBuf;
use voxel_diff::{meshgen, stl, BackendKind, Options, Report};

#[derive(Parser)]
#[command(name = "voxel-diff", version, about = "Voxel diff of two STL files: what is shared, added and removed")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Compare two STL files (A = before, B = after).
    Diff {
        a: PathBuf,
        b: PathBuf,
        /// Voxel size in mm.
        #[arg(long, default_value_t = 0.25)]
        voxel: f64,
        #[arg(long, value_enum, default_value_t = BackendKind::Auto)]
        backend: BackendKind,
        /// Write intersection.stl, added.stl and removed.stl into this folder.
        #[arg(long)]
        export: Option<PathBuf>,
        /// Print the result as JSON.
        #[arg(long)]
        json: bool,
        /// 4x4 row-major transform applied to B before diffing (16 comma-separated numbers).
        #[arg(long, value_delimiter = ',', num_args = 16, allow_hyphen_values = true)]
        transform_b: Option<Vec<f64>>,
        /// Memory budget per mesh per slab, in MiB.
        #[arg(long, default_value_t = 256)]
        slab_mb: u64,
        /// Exit with status 1 when the meshes differ.
        #[arg(long)]
        fail_on_diff: bool,
    },
    /// Write random before/after pairs: <dir>/case-N/before.stl and after.stl.
    Cases {
        dir: PathBuf,
        #[arg(long, default_value_t = 5)]
        count: u64,
        #[arg(long, default_value_t = 1)]
        seed: u64,
    },
    /// Write a sample STL (for tests and benchmarks).
    Gen {
        /// "box" or "sphere".
        shape: String,
        out: PathBuf,
        /// Size in mm (box edge or sphere diameter).
        #[arg(long, default_value_t = 100.0)]
        size: f32,
        /// Offset of the shape along x in mm.
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        shift: f32,
        /// Tessellation detail (sphere bands or box face subdivisions).
        #[arg(long, default_value_t = 64)]
        detail: u32,
    },
}

fn print_text(r: &Report) {
    let g = &r.grid;
    let total_b = r.intersection + r.added;
    let total_a = r.intersection + r.removed;
    let pct = |v: u64, of: u64| if of == 0 { 0.0 } else { 100.0 * v as f64 / of as f64 };
    println!("grid          {} x {} x {} voxels at {} mm ({:.1} M voxels)", g.nx, g.ny, g.nz, g.voxel, g.voxels() as f64 / 1e6);
    println!("backend       {}", r.backend);
    println!("triangles     A {}   B {}", r.triangles[0], r.triangles[1]);
    println!("volume A      {:>14.3} mm3", r.mm3(total_a));
    println!("volume B      {:>14.3} mm3", r.mm3(total_b));
    println!("intersection  {:>14.3} mm3", r.mm3(r.intersection));
    println!("added         {:>14.3} mm3  ({:.3}% of B)", r.mm3(r.added), pct(r.added, total_b));
    println!("removed       {:>14.3} mm3  ({:.3}% of A)", r.mm3(r.removed), pct(r.removed, total_a));
    match r.changed_z {
        Some((z0, z1)) => println!("changed z     {z0:.3} to {z1:.3} mm"),
        None => println!("changed z     none, the solids are identical at this voxel size"),
    }
    for (i, name) in ["A", "B"].iter().enumerate() {
        if r.open_rows[i] != 0 {
            println!("warning       mesh {name} is not watertight ({} voxel rows did not close); its volume is unreliable", r.open_rows[i]);
        }
    }
    for (path, tris) in &r.exported {
        println!("wrote         {} ({} triangles)", path.display(), tris);
    }
    println!("time          {:.3} s ({:.0} M voxels/s)", r.seconds, g.voxels() as f64 / 1e6 / r.seconds);
}

fn print_json(r: &Report) {
    let g = &r.grid;
    let z = match r.changed_z {
        Some((a, b)) => format!("[{a}, {b}]"),
        None => "null".into(),
    };
    let files: Vec<String> = r.exported.iter().map(|(p, _)| format!("{:?}", p.display().to_string())).collect();
    println!(
        "{{\n  \"voxel_mm\": {},\n  \"grid\": [{}, {}, {}],\n  \"origin_mm\": [{}, {}, {}],\n  \"backend\": {:?},\n  \"identical\": {},\n  \"volume_mm3\": {{\"a\": {}, \"b\": {}, \"intersection\": {}, \"added\": {}, \"removed\": {}}},\n  \"voxels\": {{\"intersection\": {}, \"added\": {}, \"removed\": {}}},\n  \"changed_z_mm\": {},\n  \"open_rows\": {{\"a\": {}, \"b\": {}}},\n  \"exported\": [{}],\n  \"seconds\": {}\n}}",
        g.voxel, g.nx, g.ny, g.nz, g.origin[0], g.origin[1], g.origin[2], r.backend, r.identical(),
        r.mm3(r.intersection + r.removed), r.mm3(r.intersection + r.added), r.mm3(r.intersection), r.mm3(r.added), r.mm3(r.removed),
        r.intersection, r.added, r.removed, z, r.open_rows[0], r.open_rows[1], files.join(", "), r.seconds
    );
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Diff { a, b, voxel, backend, export, json, transform_b, slab_mb, fail_on_diff } => {
            let ta = stl::load(&a)?;
            let mut tb = stl::load(&b)?;
            if let Some(m) = transform_b {
                stl::transform(&mut tb, m.as_slice().try_into().context("--transform-b needs 16 numbers")?);
            }
            let r = voxel_diff::diff(&ta, &tb, &Options { voxel, backend, slab_mb, export_dir: export })?;
            if json { print_json(&r) } else { print_text(&r) }
            if fail_on_diff && !r.identical() {
                std::process::exit(1);
            }
        }
        Cmd::Cases { dir, count, seed } => {
            for i in 0..count {
                let case = dir.join(format!("case-{}", i + 1));
                std::fs::create_dir_all(&case)?;
                let (before, after) = meshgen::random_case(seed.wrapping_add(i));
                stl::save(&case.join("before.stl"), &before)?;
                stl::save(&case.join("after.stl"), &after)?;
                println!("wrote {} ({} and {} triangles)", case.display(), before.len(), after.len());
            }
        }
        Cmd::Gen { shape, out, size, shift, detail } => {
            let h = size / 2.0;
            let tris = match shape.as_str() {
                "box" => meshgen::cuboid([shift - h, -h, -h], [shift + h, h, h], detail.max(1), false),
                "sphere" => meshgen::sphere([shift, 0.0, 0.0], h, detail.max(2)),
                other => bail!("unknown shape {other:?} (use box or sphere)"),
            };
            stl::save(&out, &tris)?;
            println!("wrote {} ({} triangles)", out.display(), tris.len());
        }
    }
    Ok(())
}
