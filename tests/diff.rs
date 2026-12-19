use voxel_diff::grid::{self, Grid};
use voxel_diff::meshgen::{cuboid, inverted, random_case, rotated_z, sphere};
use voxel_diff::stl::Tri;
use voxel_diff::{cpu::CpuBackend, diff, gpu, Backend, BackendKind, Options, Report};

fn run(a: &[Tri], b: &[Tri], voxel: f64, backend: BackendKind) -> Report {
    diff(a, b, &Options { voxel, backend, ..Default::default() }).unwrap()
}

fn close(got: f64, want: f64, rel: f64) {
    assert!((got - want).abs() <= rel * want.abs(), "got {got}, want {want}");
}

#[test]
fn box_volume_is_exact() {
    let a = cuboid([0.0; 3], [10.0; 3], 1, false);
    let r = run(&a, &a, 0.5, BackendKind::Cpu);
    assert_eq!(r.intersection, 20 * 20 * 20);
    assert!(r.identical());
    assert_eq!(r.open_rows, [0, 0]);
    assert_eq!(r.changed_z, None);
}

#[test]
fn shifted_box_added_and_removed() {
    let a = cuboid([0.0; 3], [10.0; 3], 1, false);
    let b = cuboid([2.0, 0.0, 0.0], [12.0, 10.0, 10.0], 1, false);
    let r = run(&a, &b, 0.25, BackendKind::Cpu);
    close(r.mm3(r.intersection), 800.0, 1e-9);
    close(r.mm3(r.added), 200.0, 1e-9);
    close(r.mm3(r.removed), 200.0, 1e-9);
}

#[test]
fn boss_added_on_top_reports_z_range() {
    let a = cuboid([0.0; 3], [20.0, 20.0, 5.0], 1, false);
    let mut b = a.clone();
    // A separate, non-overlapping shell sitting on top.
    b.extend(cuboid([5.0, 5.0, 5.0], [10.0, 10.0, 8.0], 1, false));
    let r = run(&a, &b, 0.25, BackendKind::Cpu);
    assert_eq!(r.removed, 0);
    close(r.mm3(r.added), 75.0, 1e-9);
    let (z0, z1) = r.changed_z.unwrap();
    close(z0, 5.0, 1e-9);
    close(z1, 8.0, 1e-9);
}

#[test]
fn sphere_volume_converges() {
    let s = sphere([0.3, -0.2, 0.1], 20.0, 96);
    let r = run(&s, &s, 0.25, BackendKind::Cpu);
    close(r.mm3(r.intersection), 4.0 / 3.0 * std::f64::consts::PI * 8000.0, 5e-3);
    assert_eq!(r.open_rows, [0, 0]);
}

#[test]
fn cavity_is_subtracted() {
    let mut a = cuboid([0.0; 3], [10.0; 3], 1, false);
    a.extend(inverted(cuboid([2.0; 3], [8.0; 3], 1, false)));
    let r = run(&a, &a, 0.5, BackendKind::Cpu);
    close(r.mm3(r.intersection), 1000.0 - 216.0, 1e-9);
}

#[test]
fn retriangulation_is_not_a_diff() {
    // Same solid, three different triangulations, including a rotated one whose
    // faces are not axis-aligned and cut through voxel centres.
    let a = cuboid([0.0; 3], [12.5, 7.75, 9.0], 1, false);
    for b in [cuboid([0.0; 3], [12.5, 7.75, 9.0], 1, true), cuboid([0.0; 3], [12.5, 7.75, 9.0], 7, true)] {
        assert!(run(&a, &b, 0.25, BackendKind::Cpu).identical());
    }
    for deg in [45.0, 30.0, 12.3] {
        let a = rotated_z(cuboid([-8.0; 3], [8.0; 3], 1, false), deg);
        let b = rotated_z(cuboid([-8.0; 3], [8.0; 3], 1, true), deg);
        let r = run(&a, &b, 0.25, BackendKind::Cpu);
        assert!(r.identical(), "{deg} degrees: +{} -{}", r.added, r.removed);
        close(r.mm3(r.intersection), 4096.0, 2e-2);
    }
}

#[test]
fn open_mesh_is_flagged() {
    let mut a = cuboid([0.0; 3], [10.0; 3], 1, false);
    a.truncate(2); // keep one face only
    let b = cuboid([0.0; 3], [10.0; 3], 1, false);
    let r = run(&a, &b, 0.5, BackendKind::Cpu);
    assert!(r.open_rows[0] > 0);
    assert_eq!(r.open_rows[1], 0);
}

#[test]
fn slabs_do_not_change_the_result() {
    let a = sphere([0.0; 3], 15.0, 48);
    let b = sphere([1.5, 0.5, -2.0], 15.0, 40);
    let whole = run(&a, &b, 0.3, BackendKind::Cpu);
    let sliced = diff(&a, &b, &Options { voxel: 0.3, backend: BackendKind::Cpu, slab_mb: 0, export_dir: None }).unwrap();
    assert_eq!(
        (whole.intersection, whole.added, whole.removed),
        (sliced.intersection, sliced.added, sliced.removed)
    );
}

#[test]
fn export_writes_closed_surfaces() {
    let a = cuboid([0.0; 3], [10.0; 3], 1, false);
    let b = cuboid([2.0, 0.0, 0.0], [12.0, 10.0, 10.0], 1, false);
    let dir = std::env::temp_dir().join(format!("voxel-diff-test-{}", std::process::id()));
    let r = diff(&a, &b, &Options { voxel: 0.5, backend: BackendKind::Cpu, slab_mb: 0, export_dir: Some(dir.clone()) }).unwrap();
    assert_eq!(r.exported.len(), 3);
    // Re-voxelizing each exported region must give back exactly that region.
    for ((path, tris), want) in r.exported.iter().zip([r.intersection, r.added, r.removed]) {
        assert!(*tris > 0);
        let mesh = voxel_diff::stl::load(path).unwrap();
        let back = run(&mesh, &mesh, 0.5, BackendKind::Cpu);
        assert_eq!(back.intersection, want, "{}", path.display());
        assert_eq!(back.open_rows, [0, 0]);
    }
    std::fs::remove_dir_all(dir).ok();
}

/// The GPU path must produce the same bits as the CPU path, not just similar volumes.
#[test]
fn gpu_matches_cpu_bit_for_bit() {
    let Ok(ctx) = gpu::GpuContext::new() else {
        eprintln!("no GPU adapter available, skipping");
        return;
    };
    eprintln!("GPU adapter: {}", ctx.name);
    let mut a = sphere([0.0; 3], 12.0, 40);
    a.extend(rotated_z(cuboid([-9.0; 3], [9.0; 3], 3, false), 33.0));
    let mut b = sphere([1.0, -0.5, 0.75], 12.5, 36);
    b.extend(cuboid([-20.0, -3.0, -3.0], [20.0, 3.0, 3.0], 2, true));
    let (lo, hi) = ([-21.0; 3], [21.0; 3]);
    let g = Grid::fit(lo, hi, 0.2).unwrap();
    let (ra, rb) = (grid::prepare(&a, &g), grid::prepare(&b, &g));
    let slab = 50;
    let mut cpu = CpuBackend::new(g, ra.clone(), rb.clone());
    let mut gpu = gpu::GpuBackend::new(ctx, g, ra, rb, slab).unwrap();
    let mut z0 = 0;
    let mut filled = 0u64;
    while z0 < g.nz {
        let sz = slab.min(g.nz - z0);
        let c = cpu.slab(z0, sz, true).unwrap();
        let x = gpu.slab(z0, sz, true).unwrap();
        assert_eq!(c.counts, x.counts, "counts differ in slab at layer {z0}");
        assert!(c.bits == x.bits, "voxel bits differ in slab at layer {z0}");
        filled += c.counts.iter().map(|c| (c[0] + c[1] + c[2]) as u64).sum::<u64>();
        z0 += sz;
    }
    assert!(filled > 1_000_000);
}

#[test]
fn random_cases_are_watertight_and_differ() {
    for seed in 1..=8 {
        let (a, b) = random_case(seed);
        let r = run(&a, &b, 0.25, BackendKind::Cpu);
        assert_eq!(r.open_rows, [0, 0], "seed {seed}");
        assert!(!r.identical(), "seed {seed}");
        assert!(r.mm3(r.intersection) >= 70.0 * 60.0 * 6.0, "seed {seed}");
    }
}
