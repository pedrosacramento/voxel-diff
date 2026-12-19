// Builds the famous-model samples in public/samples/ from their sources:
//   bunny   -> the `bunny` npm package (Stanford bunny, Stanford Computer Graphics Laboratory)
//   suzanne -> three.js examples/models/json/suzanne_buffergeometry.json (Blender's monkey)
// Usage: node scripts/make-samples.mjs <path to suzanne_buffergeometry.json> <path to node_modules/bunny>
// Both end up Z-up, 60 mm tall, standing on z = 0 and centred on the origin in x and y.
import fs from "node:fs";
import { createRequire } from "node:module";

const [suzannePath, bunnyPath] = process.argv.slice(2);
const out = new URL("../public/samples/", import.meta.url);

function writeStl(name, tris) {
  const buf = Buffer.alloc(84 + tris.length * 50);
  buf.write(`voxel-diff sample: ${name}`);
  buf.writeUInt32LE(tris.length, 80);
  tris.forEach((t, i) => t.flat().forEach((v, j) => buf.writeFloatLE(v, 84 + i * 50 + 12 + j * 4)));
  fs.writeFileSync(new URL(`${name}.stl`, out), buf);
  console.log(`${name}.stl: ${tris.length} triangles`);
}

// Y-up source to Z-up, scaled to `height` mm, bottom on z = 0, centred in x and y.
function place(tris, height) {
  const zup = tris.map((t) => t.map(([x, y, z]) => [x, -z, y]));
  const lo = [Infinity, Infinity, Infinity];
  const hi = [-Infinity, -Infinity, -Infinity];
  for (const v of zup.flat()) for (let c = 0; c < 3; c++) (lo[c] = Math.min(lo[c], v[c])), (hi[c] = Math.max(hi[c], v[c]));
  const s = height / (hi[2] - lo[2]);
  return zup.map((t) => t.map((v) => [(v[0] - (lo[0] + hi[0]) / 2) * s, (v[1] - (lo[1] + hi[1]) / 2) * s, (v[2] - lo[2]) * s]));
}

// Drop stray "fin" triangles: two free edges, hanging off an edge that already has two faces.
function dropFins(cells) {
  const count = new Map();
  const key = (a, b) => (a < b ? `${a}_${b}` : `${b}_${a}`);
  for (const c of cells) for (let i = 0; i < 3; i++) count.set(key(c[i], c[(i + 1) % 3]), (count.get(key(c[i], c[(i + 1) % 3])) || 0) + 1);
  const kept = cells.filter((c) => {
    const n = [0, 1, 2].map((i) => count.get(key(c[i], c[(i + 1) % 3])));
    return !(n.filter((x) => x === 1).length === 2 && n.some((x) => x > 2));
  });
  console.log(`dropped ${cells.length - kept.length} fin triangles`);
  return kept;
}

// Close every hole with a fan of triangles around its centre, wound to continue the surface.
function capHoles(positions, cells) {
  const directed = new Set(cells.flatMap((c) => [0, 1, 2].map((i) => `${c[i]}_${c[(i + 1) % 3]}`)));
  const next = new Map();
  for (const c of cells)
    for (let i = 0; i < 3; i++) {
      const [a, b] = [c[i], c[(i + 1) % 3]];
      if (!directed.has(`${b}_${a}`)) next.set(b, a); // boundary edge a->b, walked backwards
    }
  const caps = [];
  let holes = 0;
  while (next.size) {
    const start = next.keys().next().value;
    const loop = [];
    for (let v = start; next.has(v); ) {
      loop.push(v);
      const n = next.get(v);
      next.delete(v);
      v = n;
    }
    const centre = [0, 1, 2].map((c) => loop.reduce((s, v) => s + positions[v][c], 0) / loop.length);
    loop.forEach((v, i) => caps.push([positions[v], positions[loop[(i + 1) % loop.length]], centre]));
    holes++;
  }
  console.log(`capped ${holes} holes with ${caps.length} triangles`);
  return caps;
}

{
  const { data } = JSON.parse(fs.readFileSync(suzannePath));
  const p = data.attributes.position.array;
  const positions = Array.from({ length: p.length / 3 }, (_, i) => [p[i * 3], p[i * 3 + 1], p[i * 3 + 2]]);
  const idx = data.index.array;
  const cells = dropFins(Array.from({ length: idx.length / 3 }, (_, i) => [idx[i * 3], idx[i * 3 + 1], idx[i * 3 + 2]]));
  const tris = cells.map((c) => c.map((i) => positions[i]));
  writeStl("suzanne", place([...tris, ...capHoles(positions, cells)], 60));
}
{
  const bunny = createRequire(import.meta.url)(bunnyPath);
  writeStl("stanford-bunny", place(bunny.cells.map((c) => c.map((i) => bunny.positions[i])), 60));
}
