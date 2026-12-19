# voxel-diff

Compare two STL files and see what changed: what both solids share, what the second one adds, and what it removes. Built for 3D printing and fast enough to run on every pull request.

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

It runs on the CPU (multithreaded) or on a GPU, with identical results. Two 250 mm parts with a million triangles each take about 0.3 s at 0.25 mm voxels on a 4-core machine.

## Web viewer

`web/` is a static page that does the same diff in the browser, with no upload and no server. It shows the two original meshes in three.js, colored by region (unchanged, added, removed), with a switch for each.

```bash
cd web
npm install
npm run dev
```

## How it works

Both meshes are voxelized onto one grid at one bit per voxel, using exact integer arithmetic. The diff is then bitwise: `A & B` is shared, `B & ~A` is added, `A & ~B` is removed.

## Limits

Meshes must be watertight, and overlapping shells inside one STL cancel out where they overlap. The two files must already be in the same position, or be aligned with `--transform-b`.

## Sample models

The MIT license covers the code. The two example models in `web/public/samples/` keep their own terms:

- **Stanford bunny**: from the [Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/), courtesy of the Stanford Computer Graphics Laboratory, which asks for acknowledgment and for permission before commercial use.
- **Suzanne**: Blender's monkey, by the Blender Foundation. This copy has its eye holes closed so it is watertight.
