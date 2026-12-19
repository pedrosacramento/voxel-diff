// Shared by both shaders: parameters and exact 64-bit integer helpers.
// WGSL has no i64, so a 64-bit two's-complement value is a (lo, hi) pair.

struct Params {
    nx: u32,         // grid size along x (bits per row)
    ny: u32,         // rows per layer
    sz: u32,         // layers in this slab
    z0: u32,         // first layer of this slab
    wpr: u32,        // 32-bit words per row
    count: u32,      // work items (voxelize) or rows (fill + diff)
    dispatch_w: u32, // invocations per dispatch row, for 2D dispatch
    flags: u32,      // bit 0: write filled rows back
}

struct I64 { lo: u32, hi: u32 }

fn add64(a: I64, b: I64) -> I64 {
    let lo = a.lo + b.lo;
    return I64(lo, a.hi + b.hi + u32(lo < a.lo));
}

fn neg64(a: I64) -> I64 {
    let lo = ~a.lo + 1u;
    return I64(lo, ~a.hi + u32(lo == 0u));
}

fn is_neg(a: I64) -> bool { return (a.hi >> 31u) != 0u; }
fn is_pos(a: I64) -> bool { return !is_neg(a) && (a.lo | a.hi) != 0u; }

fn from_i32(v: i32) -> I64 {
    return I64(bitcast<u32>(v), bitcast<u32>(v >> 31u));
}

// Unsigned 32 x 32 -> 64 multiply from 16-bit limbs.
fn mul_u32(a: u32, b: u32) -> I64 {
    let a0 = a & 0xffffu; let a1 = a >> 16u;
    let b0 = b & 0xffffu; let b1 = b >> 16u;
    let p00 = a0 * b0; let p01 = a0 * b1; let p10 = a1 * b0; let p11 = a1 * b1;
    let t = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
    return I64((p00 & 0xffffu) | (t << 16u), p11 + (p01 >> 16u) + (p10 >> 16u) + (t >> 16u));
}

fn mul_i32(a: i32, b: i32) -> I64 {
    let r = mul_u32(u32(abs(a)), u32(abs(b)));
    if ((a < 0) != (b < 0)) { return neg64(r); }
    return r;
}

// Signed 64 x 32 multiply; the caller guarantees the result fits in 64 bits.
fn mul_i64_i32(a: I64, m: i32) -> I64 {
    var ua = a;
    if (is_neg(a)) { ua = neg64(a); }
    let um = u32(abs(m));
    var r = mul_u32(ua.lo, um);
    r.hi += ua.hi * um;
    if (is_neg(a) != (m < 0)) { return neg64(r); }
    return r;
}

fn to_f32(a: I64) -> f32 {
    if (is_neg(a)) {
        let n = neg64(a);
        return -(f32(n.hi) * 4294967296.0 + f32(n.lo));
    }
    return f32(a.hi) * 4294967296.0 + f32(a.lo);
}
