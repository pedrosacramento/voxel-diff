// Runs the voxel diff (Rust compiled to WebAssembly) off the main thread.
import wasmUrl from "./voxel-diff.wasm?url";

let wasm;

async function core() {
  if (!wasm) {
    const { instance } = await WebAssembly.instantiateStreaming(fetch(wasmUrl), {});
    wasm = instance.exports;
  }
  return wasm;
}

const bytes = () => new Uint8Array(wasm.memory.buffer);

function lastError() {
  const text = new TextDecoder().decode(bytes().subarray(wasm.vd_error(), wasm.vd_error() + wasm.vd_error_len()));
  return new Error(text || "unknown error");
}

function load(slot, buffer) {
  const ptr = wasm.vd_alloc(buffer.byteLength);
  bytes().set(new Uint8Array(buffer), ptr);
  const count = wasm.vd_load(slot, ptr, buffer.byteLength);
  wasm.vd_free(ptr, buffer.byteLength);
  if (count < 0) throw lastError();
  return count;
}

function f64(ptr, n) {
  return Array.from(new Float64Array(wasm.memory.buffer, ptr, n));
}

// Largest voxel grid we are willing to hold per mesh, in 32-bit words (256 MB).
const MAX_WORDS = 64 * 1024 * 1024;

// Smallest voxel size offered, and the largest one picked automatically, in mm.
const MIN_VOXEL = 0.1;
const MAX_AUTO = 1;

function pickVoxel(bounds, wanted, maxTexture) {
  const size = [0, 1, 2].map((c) => bounds[3 + c] - bounds[c]);
  const fits = (v) => {
    const n = size.map((s) => Math.ceil(s / v) + 3);
    const wpr = Math.ceil(n[0] / 32);
    return n.every((d) => d <= 4096) && n[1] <= maxTexture && n[2] <= maxTexture && wpr * n[1] * n[2] <= MAX_WORDS;
  };
  // The size asked for. With none, about 640 voxels along the longest side, in 0.1 mm steps.
  let v = wanted || Math.min(MAX_AUTO, Math.ceil(Math.max(...size) / 640 / 0.1 - 1e-9) / 10);
  v = Math.max(MIN_VOXEL, Math.round(v * 10) / 10);
  // Then the next 0.1 mm step that fits in memory.
  while (!fits(v)) v = Math.round((v + 0.1) * 10) / 10;
  return v;
}

const handlers = {
  async diff({ a, b, voxel, maxTexture }) {
    await core();
    const started = performance.now();
    const triangles = [load(0, a), load(1, b)];
    const scratch = wasm.vd_alloc(13 * 8);
    try {
      if (wasm.vd_bounds(scratch) < 0) throw lastError();
      const size = pickVoxel(f64(scratch, 6), voxel, maxTexture);
      if (wasm.vd_diff(size) < 0) throw lastError();
      if (wasm.vd_info(scratch) < 0) throw lastError();
      const n = f64(scratch, 13);
      const [nx, ny, nz, wpr] = n.slice(4, 8);
      const info = {
        origin: n.slice(0, 3),
        voxel: n[3],
        grid: [nx, ny, nz],
        wpr,
        voxels: { intersection: n[8], added: n[9], removed: n[10] },
        openRows: [n[11], n[12]],
        triangles,
      };
      // Copy out of WebAssembly memory so the buffers can be handed to the page.
      const positions = [0, 1].map((i) => new Float32Array(wasm.memory.buffer, wasm.vd_positions(i), triangles[i] * 9).slice());
      const bits = [0, 1].map((i) => new Uint32Array(wasm.memory.buffer, wasm.vd_bits(i), wpr * ny * nz).slice());
      info.ms = performance.now() - started;
      return [{ info, positions, bits }, [...positions, ...bits].map((x) => x.buffer)];
    } finally {
      wasm.vd_free(scratch, 13 * 8);
    }
  },

  async export({ region }) {
    await core();
    const len = wasm.vd_export(region);
    if (len < 0) throw lastError();
    const stl = bytes().slice(wasm.vd_out(), wasm.vd_out() + len);
    return [{ stl }, [stl.buffer]];
  },
};

self.onmessage = async ({ data }) => {
  try {
    const [result, transfer] = await handlers[data.type](data);
    self.postMessage({ id: data.id, result }, transfer);
  } catch (err) {
    self.postMessage({ id: data.id, error: String(err.message || err) });
  }
};
