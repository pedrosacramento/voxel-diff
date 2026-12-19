// Step 2: one invocation per voxel row. A running XOR along the row turns the
// surface marks into solid voxels for both meshes, then the diff is three
// bitwise ops and a popcount per word.
// counts[layer*5 + ..] = intersection, added, removed, open rows in A, open rows in B.

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> bits_a: array<u32>;
@group(0) @binding(2) var<storage, read_write> bits_b: array<u32>;
@group(0) @binding(3) var<storage, read_write> counts: array<atomic<u32>>;

fn prefix_xor(v: u32) -> u32 {
    var x = v;
    x ^= x << 1u;
    x ^= x << 2u;
    x ^= x << 4u;
    x ^= x << 8u;
    x ^= x << 16u;
    return x;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x + gid.y * P.dispatch_w;
    if (row >= P.count) { return; }
    let base = row * P.wpr;
    let rem = P.nx & 31u;
    var mask = 0xffffffffu;
    if (rem != 0u) { mask = (1u << rem) - 1u; }
    let write = (P.flags & 1u) != 0u;

    var ca = 0u; var cb = 0u;
    var n_both = 0u; var n_added = 0u; var n_removed = 0u;
    for (var w = 0u; w < P.wpr; w++) {
        var a = prefix_xor(bits_a[base + w]);
        var b = prefix_xor(bits_b[base + w]);
        if (ca != 0u) { a = ~a; }
        if (cb != 0u) { b = ~b; }
        ca = a >> 31u;
        cb = b >> 31u;
        if (w == P.wpr - 1u) { a &= mask; b &= mask; }
        if (write) { bits_a[base + w] = a; bits_b[base + w] = b; }
        n_both += countOneBits(a & b);
        n_added += countOneBits(b & ~a);
        n_removed += countOneBits(a & ~b);
    }
    let c = (row / P.ny) * 5u;
    if (n_both != 0u) { atomicAdd(&counts[c], n_both); }
    if (n_added != 0u) { atomicAdd(&counts[c + 1u], n_added); }
    if (n_removed != 0u) { atomicAdd(&counts[c + 2u], n_removed); }
    if (ca != 0u) { atomicAdd(&counts[c + 3u], 1u); }
    if (cb != 0u) { atomicAdd(&counts[c + 4u], 1u); }
}
