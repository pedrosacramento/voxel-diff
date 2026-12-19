//! Procedural test meshes.
use crate::stl::Tri;

type V = [f32; 3];

/// Axis-aligned box. `flip_diagonals` triangulates each face the other way and
/// `cuts` subdivides each face into a cuts x cuts grid, both without changing the shape.
pub fn cuboid(lo: V, hi: V, cuts: u32, flip_diagonals: bool) -> Vec<Tri> {
    let mut out = Vec::new();
    for axis in 0..3 {
        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
        for side in 0..2 {
            let at = if side == 0 { lo[axis] } else { hi[axis] };
            let p = |iu: u32, iv: u32| -> V {
                let mut q = [0.0; 3];
                q[axis] = at;
                q[u] = lo[u] + (hi[u] - lo[u]) * iu as f32 / cuts as f32;
                q[v] = lo[v] + (hi[v] - lo[v]) * iv as f32 / cuts as f32;
                q
            };
            for iu in 0..cuts {
                for iv in 0..cuts {
                    let q = [p(iu, iv), p(iu + 1, iv), p(iu + 1, iv + 1), p(iu, iv + 1)];
                    let mut t = if flip_diagonals {
                        [[q[0], q[1], q[3]], [q[1], q[2], q[3]]]
                    } else {
                        [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
                    };
                    if side == 0 {
                        for tri in &mut t {
                            tri.swap(1, 2);
                        }
                    }
                    out.extend(t);
                }
            }
        }
    }
    out
}

/// UV sphere with `n` latitude bands and `2n` longitude segments.
pub fn sphere(center: V, radius: f32, n: u32) -> Vec<Tri> {
    let p = |i: u32, j: u32| -> V {
        let th = std::f64::consts::PI * i as f64 / n as f64;
        let ph = std::f64::consts::PI * (j % (2 * n)) as f64 / n as f64;
        let (st, ct) = if i == 0 { (0.0, 1.0) } else if i == n { (0.0, -1.0) } else { th.sin_cos() };
        [
            center[0] + radius * (st * ph.cos()) as f32,
            center[1] + radius * (st * ph.sin()) as f32,
            center[2] + radius * ct as f32,
        ]
    };
    let mut out = Vec::new();
    for i in 0..n {
        for j in 0..2 * n {
            let q = [p(i, j), p(i + 1, j), p(i + 1, j + 1), p(i, j + 1)];
            if i > 0 {
                out.push([q[0], q[1], q[3]]);
            }
            if i < n - 1 {
                out.push([q[1], q[2], q[3]]);
            }
        }
    }
    out
}

/// Reverse every triangle (turns a solid into a cavity when added to another mesh).
pub fn inverted(mut tris: Vec<Tri>) -> Vec<Tri> {
    for t in &mut tris {
        t.swap(1, 2);
    }
    tris
}

/// Rotate about the z axis through the origin.
pub fn rotated_z(mut tris: Vec<Tri>, degrees: f64) -> Vec<Tri> {
    let (s, c) = degrees.to_radians().sin_cos();
    for v in tris.iter_mut().flatten() {
        let (x, y) = (v[0] as f64, v[1] as f64);
        v[0] = (c * x - s * y) as f32;
        v[1] = (s * x + c * y) as f32;
    }
    tris
}

/// Closed cylinder along z with `n` sides.
pub fn cylinder(cx: f32, cy: f32, r: f32, z0: f32, z1: f32, n: u32) -> Vec<Tri> {
    let p = |i: u32, z: f32| -> V {
        let a = std::f64::consts::TAU * (i % n) as f64 / n as f64;
        [cx + r * a.cos() as f32, cy + r * a.sin() as f32, z]
    };
    let mut out = Vec::new();
    for i in 0..n {
        out.push([[cx, cy, z0], p(i + 1, z0), p(i, z0)]);
        out.push([[cx, cy, z1], p(i, z1), p(i + 1, z1)]);
        out.push([p(i, z0), p(i + 1, z0), p(i + 1, z1)]);
        out.push([p(i, z0), p(i + 1, z1), p(i, z1)]);
    }
    out
}

/// Small deterministic generator (SplitMix64), so cases are reproducible from a seed.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in `lo..hi`, rounded to 0.5 mm.
    pub fn mm(&mut self, lo: f32, hi: f32) -> f32 {
        let t = (self.next() >> 40) as f32 / (1u64 << 24) as f32;
        ((lo + (hi - lo) * t) * 2.0).round() / 2.0
    }
    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Feature {
    None,
    Block { w: f32, d: f32, h: f32 },
    Post { r: f32, h: f32 },
    Ball { r: f32 },
}

fn random_feature(rng: &mut Rng) -> Feature {
    match rng.below(4) {
        0 => Feature::None,
        1 => Feature::Block { w: rng.mm(6.0, 16.0), d: rng.mm(6.0, 16.0), h: rng.mm(3.0, 20.0) },
        2 => Feature::Post { r: rng.mm(3.0, 8.0), h: rng.mm(4.0, 24.0) },
        _ => Feature::Ball { r: rng.mm(4.0, 8.0) },
    }
}

/// A random before/after pair: a plate carrying blocks, posts and balls on a
/// 4 x 3 layout, where "after" removes, adds, resizes or swaps a few of them
/// and sometimes changes the plate itself. Features never overlap each other.
pub fn random_case(seed: u64) -> (Vec<Tri>, Vec<Tri>) {
    const CELL: f32 = 20.0;
    const THICK: f32 = 6.0;
    let mut rng = Rng(seed);
    let before: Vec<Feature> = (0..12).map(|_| random_feature(&mut rng)).collect();
    let mut after = before.clone();
    let mut changes = 0;
    while changes < 3 {
        let i = rng.below(12) as usize;
        let new = match (after[i], rng.below(3)) {
            (Feature::None, _) => random_feature(&mut rng),
            (_, 0) => Feature::None,
            (Feature::Block { w, d, h }, 1) => Feature::Block { w, d, h: (h + rng.mm(-6.0, 8.0)).max(1.0) },
            (Feature::Post { r, h }, 1) => Feature::Post { r, h: (h + rng.mm(-6.0, 8.0)).max(1.0) },
            (Feature::Post { h, .. }, _) => Feature::Post { r: rng.mm(3.0, 8.0), h },
            _ => random_feature(&mut rng),
        };
        if new != after[i] {
            after[i] = new;
            changes += 1;
        }
    }
    let plate_after = if rng.below(2) == 0 { [80.0, 60.0] } else { [80.0 - rng.mm(2.0, 8.0), 60.0] };
    let build = |features: &[Feature], plate: [f32; 2]| -> Vec<Tri> {
        let mut m = cuboid([0.0, 0.0, 0.0], [plate[0], plate[1], THICK], 1, false);
        for (i, f) in features.iter().enumerate() {
            let cx = (i % 4) as f32 * CELL + CELL / 2.0;
            let cy = (i / 4) as f32 * CELL + CELL / 2.0;
            // Keep features on the plate when it has been shortened.
            if cx + CELL / 2.0 > plate[0] {
                continue;
            }
            match *f {
                Feature::None => {}
                Feature::Block { w, d, h } => {
                    m.extend(cuboid([cx - w / 2.0, cy - d / 2.0, THICK], [cx + w / 2.0, cy + d / 2.0, THICK + h], 1, false))
                }
                Feature::Post { r, h } => m.extend(cylinder(cx, cy, r, THICK, THICK + h, 96)),
                Feature::Ball { r } => m.extend(sphere([cx, cy, THICK + r], r, 48)),
            }
        }
        m
    };
    (build(&before, [80.0, 60.0]), build(&after, plate_after))
}
