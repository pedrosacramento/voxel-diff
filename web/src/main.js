import "./styles.css";
import { Viewer } from "./viewer.js";

const $ = (id) => document.getElementById(id);
const viewer = new Viewer($("scene"));
const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });

let nextId = 1;
const waiting = new Map();
worker.onmessage = ({ data }) => {
  const { resolve, reject } = waiting.get(data.id);
  waiting.delete(data.id);
  if (data.error) reject(new Error(data.error));
  else resolve(data.result);
};
function call(type, payload = {}, transfer = []) {
  return new Promise((resolve, reject) => {
    const id = nextId++;
    waiting.set(id, { resolve, reject });
    worker.postMessage({ id, type, ...payload }, transfer);
  });
}

const files = [null, null]; // { name, buffer }
let report = null;

function setStatus(text, error = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", error);
}

function setFile(slot, name, buffer) {
  files[slot] = { name, buffer };
  // A new part starts again at a voxel size that suits it.
  voxelChosen = false;
  showVoxel();
  $(slot ? "name-b" : "name-a").textContent = name;
  document.querySelector(`.file[data-slot="${slot}"]`).classList.add("ok");
  $("compare").disabled = !(files[0] && files[1]);
}

async function readInto(slot, file) {
  setFile(slot, file.name, await file.arrayBuffer());
}

const number = new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 });
function volume(mm3) {
  return mm3 >= 1000 ? `${number.format(mm3 / 1000)} cm³` : `${number.format(mm3)} mm³`;
}
function percent(part, whole) {
  return whole ? `${number.format((100 * part) / whole)}%` : "";
}

// Voxel size in mm. Until the slider is touched, the size is picked to suit the part
// (0 asks the worker to choose), and the slider then moves to the size that was used.
let voxelChosen = false;
const wantedVoxel = () => (voxelChosen ? parseFloat($("voxel").value) : 0);
function showVoxel(mm = wantedVoxel()) {
  $("voxel-value").textContent = mm ? `${number.format(mm)} mm` : "auto";
}

let busy = false;
let again = false;

// keepMenu: leave the menu open on a phone, for when the slider triggered the run.
async function compare(keepMenu = false) {
  if (!(files[0] && files[1])) return;
  if (busy) {
    // The slider moved while a diff was running: run once more when it ends.
    again = true;
    return;
  }
  busy = true;
  $("compare").disabled = true;
  setStatus("Computing…");
  try {
    const wanted = wantedVoxel();
    const result = await call("diff", {
      // Copies, so the same files can be compared again with another voxel size.
      a: files[0].buffer.slice(0),
      b: files[1].buffer.slice(0),
      voxel: wanted,
      maxTexture: viewer.maxTexture,
    });
    result.info.wanted = wanted;
    show(result, keepMenu);
  } catch (err) {
    setStatus(err.message, true);
  } finally {
    busy = false;
    $("compare").disabled = false;
  }
  if (again) {
    again = false;
    compare(true);
  }
}

function show(result, keepMenu) {
  const { info } = result;
  const mm3 = (voxels) => voxels * info.voxel ** 3;
  const { intersection, added, removed } = info.voxels;
  report = {
    files: { a: files[0].name, b: files[1].name },
    voxel_mm: info.voxel,
    grid: info.grid,
    origin_mm: info.origin,
    identical: added === 0 && removed === 0,
    volume_mm3: {
      a: mm3(intersection + removed),
      b: mm3(intersection + added),
      intersection: mm3(intersection),
      added: mm3(added),
      removed: mm3(removed),
    },
    voxels: info.voxels,
    open_rows: { a: info.openRows[0], b: info.openRows[1] },
    triangles: { a: info.triangles[0], b: info.triangles[1] },
  };
  const v = report.volume_mm3;
  $("v-a").textContent = volume(v.a);
  $("v-b").textContent = volume(v.b);
  $("v-common").textContent = volume(v.intersection);
  $("v-add").textContent = volume(v.added);
  $("v-rem").textContent = volume(v.removed);
  $("p-add").textContent = percent(v.added, v.b);
  $("p-rem").textContent = percent(v.removed, v.a);
  let grid = `Grid of ${info.grid.join(" × ")} voxels at ${number.format(info.voxel)} mm, computed in ${info.ms < 10 ? "under 0.01" : number.format(info.ms / 1000)} s.`;
  if (info.wanted && info.voxel > info.wanted + 1e-9) {
    // The worker had to pick a coarser grid than the one asked for.
    grid += ` This part is too big for ${number.format(info.wanted)} mm in the browser, so ${number.format(info.voxel)} mm was used.`;
  }
  // Show the size that was really used.
  $("voxel").value = info.voxel;
  showVoxel(info.voxel);
  $("grid").textContent = grid;
  const open = ["A", "B"].filter((_, i) => info.openRows[i] > 0);
  $("warning").hidden = open.length === 0;
  $("warning").textContent = open.length
    ? `Mesh ${open.join(" and ")} is not watertight (it has holes), so its volumes are unreliable.`
    : "";
  $("result").hidden = false;
  $("footer").hidden = false;
  setStatus(report.identical ? "The two solids are identical at this voxel size." : "");
  viewer.setResult(result);
  if (small.matches && !keepMenu) setMenu(false);
}

function download(name, data, type) {
  const url = URL.createObjectURL(new Blob([data], { type }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function downloadRegion(region, name, button) {
  button.disabled = true;
  try {
    const { stl } = await call("export", { region });
    download(name, stl, "model/stl");
  } catch (err) {
    setStatus(err.message, true);
  } finally {
    button.disabled = false;
  }
}

$("file-a").addEventListener("change", (e) => e.target.files[0] && readInto(0, e.target.files[0]));
$("file-b").addEventListener("change", (e) => e.target.files[0] && readInto(1, e.target.files[0]));
$("compare").addEventListener("click", () => compare());
$("voxel").addEventListener("input", () => {
  voxelChosen = true;
  showVoxel();
});
// Once there is a result, releasing the slider recomputes it at the new size.
$("voxel").addEventListener("change", () => report && compare(true));
showVoxel();

// The example: two famous test models, 60 mm tall, standing on the same spot.
const example = ["suzanne.stl", "stanford-bunny.stl"];

$("example").addEventListener("click", async () => {
  setStatus("Loading example…");
  try {
    const buffers = await Promise.all(
      example.map(async (name) => {
        const res = await fetch(`${import.meta.env.BASE_URL}samples/${name}`);
        if (!res.ok) throw new Error(`Could not load ${name}.`);
        return res.arrayBuffer();
      }),
    );
    buffers.forEach((buffer, slot) => setFile(slot, example[slot], buffer));
    await compare();
  } catch (err) {
    setStatus(err.message, true);
  }
});

// Menu: open at first, closed after a comparison on small screens so the model is visible.
const small = window.matchMedia("(max-width: 760px)");
function setMenu(open) {
  $("panel").hidden = !open;
  $("menu-button").setAttribute("aria-expanded", String(open));
  $("menu-button").setAttribute("aria-label", open ? "Close menu" : "Open menu");
}
$("menu-button").addEventListener("click", () => setMenu($("panel").hidden));
window.addEventListener("keydown", (e) => e.key === "Escape" && setMenu(false));

// Region toggles.
const chips = { same: $("show-same"), added: $("show-added"), removed: $("show-removed") };
const toggles = () =>
  viewer.setShow({
    same: chips.same.getAttribute("aria-pressed") === "true",
    added: chips.added.getAttribute("aria-pressed") === "true",
    removed: chips.removed.getAttribute("aria-pressed") === "true",
    opacity: parseFloat($("opacity").value),
  });
for (const chip of Object.values(chips)) {
  chip.addEventListener("click", () => {
    chip.setAttribute("aria-pressed", String(chip.getAttribute("aria-pressed") !== "true"));
    toggles();
  });
}
$("opacity").addEventListener("input", toggles);

$("download-json").addEventListener("click", () => download("voxel-diff.json", JSON.stringify(report, null, 2), "application/json"));
$("download-added").addEventListener("click", (e) => downloadRegion(1, "added.stl", e.currentTarget));
$("download-removed").addEventListener("click", (e) => downloadRegion(2, "removed.stl", e.currentTarget));

// Drag and drop: one file fills the next empty slot, two files fill A then B.
let dragDepth = 0;
window.addEventListener("dragenter", (e) => {
  e.preventDefault();
  dragDepth++;
  $("drop").hidden = false;
});
window.addEventListener("dragleave", () => {
  if (--dragDepth <= 0) $("drop").hidden = true;
});
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", async (e) => {
  e.preventDefault();
  dragDepth = 0;
  $("drop").hidden = true;
  const dropped = [...e.dataTransfer.files].filter((f) => /\.stl$/i.test(f.name)).slice(0, 2);
  if (dropped.length === 2) {
    await Promise.all(dropped.map((f, i) => readInto(i, f)));
    compare();
  } else if (dropped.length === 1) {
    await readInto(files[0] && !files[1] ? 1 : 0, dropped[0]);
    if (files[0] && files[1]) compare();
  }
});

// Lets automated checks wait for a finished comparison.
window.voxelDiff = { get report() { return report; } };
