// Solid voxelization, step 1: one invocation per (triangle, voxel layer).
// For every voxel column the triangle crosses, flip the bit of the first voxel
// behind the surface. The fill pass then turns those marks into solid rows.
// Mirrors cpu::raster_row exactly.

struct Tri {
    ax: i32, ay: i32, az: i32,
    bx: i32, by: i32, bz: i32,
    cx: i32, cy: i32, cz: i32,
    nx_lo: u32, nx_hi: u32,
    ny_lo: u32, ny_hi: u32,
    nz_lo: u32, nz_hi: u32,
    pad: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> tris: array<Tri>;
@group(0) @binding(2) var<storage, read> items: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> bits: array<atomic<u32>>;

const SUB: i32 = 256;
const HALF: i32 = 128;

fn edge0(uy: i32, uz: i32, vy: i32, vz: i32, py: i32, pz: i32) -> I64 {
    return add64(mul_i32(vy - uy, pz - uz), neg64(mul_i32(vz - uz, py - uy)));
}

fn top_left(uy: i32, uz: i32, vy: i32, vz: i32) -> bool {
    let dy = vy - uy;
    return dy > 0 || (dy == 0 && (vz - uz) < 0);
}

fn covers(e: I64, tl: bool) -> bool {
    return !is_neg(e) && ((e.lo | e.hi) != 0u || tl);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * P.dispatch_w;
    if (idx >= P.count) { return; }
    let item = items[idx];
    let t = tris[item.x];
    let k = i32(item.y);

    let miny = min(t.ay, min(t.by, t.cy));
    let maxy = max(t.ay, max(t.by, t.cy));
    let jmin = max(0, (miny - HALF + SUB - 1) >> 8u);
    let jmax = min(i32(P.ny) - 1, (maxy - HALF) >> 8u);
    if (jmin > jmax) { return; }

    let py0 = jmin * SUB + HALF;
    let pz = k * SUB + HALF;
    let nx = I64(t.nx_lo, t.nx_hi);
    let ny = I64(t.ny_lo, t.ny_hi);
    let nz = I64(t.nz_lo, t.nz_hi);

    var e0 = edge0(t.ay, t.az, t.by, t.bz, py0, pz);
    var e1 = edge0(t.by, t.bz, t.cy, t.cz, py0, pz);
    var e2 = edge0(t.cy, t.cz, t.ay, t.az, py0, pz);
    let s0 = from_i32(-(t.bz - t.az) * SUB);
    let s1 = from_i32(-(t.cz - t.bz) * SUB);
    let s2 = from_i32(-(t.az - t.cz) * SUB);
    let tl0 = top_left(t.ay, t.az, t.by, t.bz);
    let tl1 = top_left(t.by, t.bz, t.cy, t.cz);
    let tl2 = top_left(t.cy, t.cz, t.ay, t.az);

    var r = add64(mul_i64_i32(ny, py0 - t.ay), mul_i64_i32(nz, pz - t.az));
    let r_step = I64(ny.lo << 8u, (ny.hi << 8u) | (ny.lo >> 24u));
    let inv_nx = 1.0 / to_f32(nx);
    let gx = i32(P.nx);
    let row0 = (u32(k) - P.z0) * P.ny;

    for (var j = jmin; j <= jmax; j++) {
        if (covers(e0, tl0) && covers(e1, tl1) && covers(e2, tl2)) {
            // Want the smallest i >= 0 with G(i) = nx*(i*SUB + HALF - a.x) + r > 0.
            // Estimate in floating point, then settle it exactly in integers.
            let x_hit = f32(t.ax) - to_f32(r) * inv_nx;
            var i = clamp(i32(floor((x_hit - f32(HALF)) / f32(SUB))) + 1, 0, gx);
            loop {
                if (i <= 0) { break; }
                if (!is_pos(add64(mul_i64_i32(nx, (i - 1) * SUB + HALF - t.ax), r))) { break; }
                i -= 1;
            }
            loop {
                if (i >= gx) { break; }
                if (is_pos(add64(mul_i64_i32(nx, i * SUB + HALF - t.ax), r))) { break; }
                i += 1;
            }
            if (i < gx) {
                let w = (row0 + u32(j)) * P.wpr + (u32(i) >> 5u);
                atomicXor(&bits[w], 1u << (u32(i) & 31u));
            }
        }
        e0 = add64(e0, s0);
        e1 = add64(e1, s1);
        e2 = add64(e2, s2);
        r = add64(r, r_step);
    }
}
