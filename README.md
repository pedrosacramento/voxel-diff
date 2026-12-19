# voxel-diff

A high-performance voxel diff for STL files. It compares two solids and reports what changed: what both share, what the second one adds, and what it removes. Two parts with a million triangles each, at 0.25 mm voxels (a billion voxels), take 0.21 s on a laptop CPU. The full numbers are under [Performance](#performance).

Built for 3D printing and fast enough to run on every pull request.

Open source under the [MIT license](LICENSE).

## Motivation

voxel-diff is a general-purpose tool for comparing two STL files. It started from a specific need: helping AI agents follow along while someone iterates on CAD designs. An agent can't easily tell what changed between two mesh exports, but given voxel-diff's output (what was added, what was removed, where, and how much), an LLM can reason about the change and give feedback.

voxel-diff itself contains no AI. It just produces precise, structured facts (`--json`) that people, CI pipelines, or agents can use however they like.

## Command line

```bash
cargo install --git https://github.com/pedrosacramento/voxel-diff

voxel-diff diff before.stl after.stl --voxel 0.25
```

It prints the volume of each solid, of the intersection, and of what was added and removed. Useful options: `--json`, `--fail-on-diff` (exit status 1 when the solids differ, for CI), `--export out/` (writes the three regions as STL) and `--transform-b` (a 4 × 4 matrix to align the second file). `voxel-diff diff --help` lists the rest.

## Performance

Voxels are stored one bit each, so filling and diffing work on 32 voxels per machine word, on all CPU cores or on a GPU. Both give bit-identical results.

Measured on two 250 mm spheres with about a million triangles each:

| Voxel size | Voxels | Laptop CPU (16 threads) | Laptop GPU (RTX 3060) | Cloud VM (4 cores) |
| --- | --- | --- | --- | --- |
| 0.4 mm | 0.25 billion | 0.13 s | 0.32 s | 0.17 s |
| 0.25 mm | 1 billion | 0.21 s | 0.35 s | 0.29 s |
| 0.1 mm | 15.8 billion | 1.6 s | 0.55 s | 2.5 s |

The times cover voxelizing both meshes and diffing them. Reading the two STL files (98 MB together) adds about 0.15 s. At printing resolutions the CPU is faster, because the work is small enough that GPU setup and transfer dominate. The GPU pulls ahead at 0.1 mm. `--backend cpu` or `--backend gpu` picks one. By default the GPU is used when there is one.

## Web viewer

`web/` is a static page that does the same diff in the browser, with no upload and no server. It shows the two original meshes in three.js, colored by region (unchanged, added, removed), with a switch for each.

```bash
cd web
npm install
npm run dev
```

## How it works

Both meshes are voxelized onto one grid at one bit per voxel, using exact integer arithmetic. The diff is then bitwise: `A & B` is shared, `B & ~A` is added, `A & ~B` is removed.

## Design scope

voxel-diff was built with desktop 3D printing in mind, and its defaults reflect that. It is tuned for parts that fit a typical desktop printer's build volume, around 256 × 256 × 256 mm, at voxel sizes down to 0.1 mm, which is about the finest detail an FDM printer can reproduce. At that scale, a full-volume diff is around 16 billion voxels, small enough to run in under two seconds on a laptop. The web viewer keeps the whole grid in memory, so for a full build volume it works at 0.3 mm or coarser.

Larger parts or finer resolutions will still work, up to 4,096 voxels along each axis, but they fall outside what it has been optimized and tested for. Expect run time to grow with the cube of the size-to-resolution ratio.

## Limits

Meshes must be watertight, and overlapping shells inside one STL cancel out where they overlap. The two files must already be in the same position, or be aligned with `--transform-b`.

## Sample models

The MIT license covers the code. The two example models in `web/public/samples/` keep their own terms:

- **Stanford bunny**: from the [Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/), courtesy of the Stanford Computer Graphics Laboratory, which asks for acknowledgment and for permission before commercial use.
- **Suzanne**: Blender's monkey, by the Blender Foundation. This copy has its eye holes closed so it is watertight.
