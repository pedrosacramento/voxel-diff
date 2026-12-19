//! Minimal STL reader (binary + ASCII) and streaming binary writer.
use anyhow::{bail, Context, Result};
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

/// One triangle: three vertices, each `[x, y, z]` in millimetres.
pub type Tri = [[f32; 3]; 3];

pub fn load(path: &Path) -> Result<Vec<Tri>> {
    let data = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    parse(&data).with_context(|| format!("parsing {}", path.display()))
}

pub fn parse(data: &[u8]) -> Result<Vec<Tri>> {
    if data.len() >= 84 {
        let n = u32::from_le_bytes(data[80..84].try_into().unwrap()) as usize;
        if data.len() == 84 + n * 50 {
            return Ok(parse_binary(&data[84..], n));
        }
    }
    parse_ascii(data)
}

fn parse_binary(body: &[u8], n: usize) -> Vec<Tri> {
    let f = |b: &[u8]| f32::from_le_bytes(b.try_into().unwrap());
    body.chunks_exact(50)
        .take(n)
        .map(|rec| {
            let mut t = [[0f32; 3]; 3];
            for v in 0..3 {
                for c in 0..3 {
                    let o = 12 + v * 12 + c * 4;
                    t[v][c] = f(&rec[o..o + 4]);
                }
            }
            t
        })
        .collect()
}

fn parse_ascii(data: &[u8]) -> Result<Vec<Tri>> {
    let text = std::str::from_utf8(data).context("not a binary STL and not valid ASCII")?;
    let mut verts: Vec<[f32; 3]> = Vec::new();
    let mut tok = text.split_ascii_whitespace();
    while let Some(t) = tok.next() {
        if t == "vertex" {
            let mut v = [0f32; 3];
            for c in &mut v {
                *c = tok
                    .next()
                    .context("truncated vertex")?
                    .parse()
                    .context("bad vertex coordinate")?;
            }
            verts.push(v);
        }
    }
    if verts.is_empty() || verts.len() % 3 != 0 {
        bail!("no triangles found (not an STL file?)");
    }
    Ok(verts.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect())
}

/// Apply a row-major 4x4 affine transform in place.
pub fn transform(tris: &mut [Tri], m: &[f64; 16]) {
    for t in tris {
        for v in t.iter_mut() {
            let p = [v[0] as f64, v[1] as f64, v[2] as f64];
            for r in 0..3 {
                v[r] = (m[r * 4] * p[0] + m[r * 4 + 1] * p[1] + m[r * 4 + 2] * p[2] + m[r * 4 + 3])
                    as f32;
            }
        }
    }
}

/// Axis-aligned bounds of a triangle soup. `None` if empty or non-finite.
pub fn bounds(tris: &[Tri]) -> Option<([f64; 3], [f64; 3])> {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for t in tris {
        for v in t {
            for c in 0..3 {
                if !v[c].is_finite() {
                    return None;
                }
                lo[c] = lo[c].min(v[c] as f64);
                hi[c] = hi[c].max(v[c] as f64);
            }
        }
    }
    (!tris.is_empty()).then_some((lo, hi))
}

/// Streaming binary STL writer; the triangle count is patched in on `finish`.
pub struct StlWriter<W: Write + Seek = BufWriter<File>> {
    w: W,
    count: u32,
}

impl StlWriter {
    pub fn create(path: &Path) -> Result<Self> {
        Self::new(BufWriter::with_capacity(1 << 20, File::create(path)?))
    }
}

impl<W: Write + Seek> StlWriter<W> {
    pub fn new(mut w: W) -> Result<Self> {
        let mut header = [0u8; 84];
        header[..10].copy_from_slice(b"voxel-diff");
        w.write_all(&header)?;
        Ok(Self { w, count: 0 })
    }

    pub fn tri(&mut self, n: [f32; 3], t: &Tri) -> Result<()> {
        let mut rec = [0u8; 50];
        for (i, v) in n.iter().chain(t.iter().flatten()).enumerate() {
            rec[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        self.w.write_all(&rec)?;
        self.count += 1;
        Ok(())
    }

    /// Patch the triangle count into the header and hand the stream back.
    pub fn finish(mut self) -> Result<(u32, W)> {
        self.w.seek(SeekFrom::Start(80))?;
        self.w.write_all(&self.count.to_le_bytes())?;
        self.w.flush()?;
        Ok((self.count, self.w))
    }
}

pub fn save(path: &Path, tris: &[Tri]) -> Result<()> {
    let mut w = StlWriter::create(path)?;
    for t in tris {
        w.tri([0.0; 3], t)?;
    }
    w.finish()?;
    Ok(())
}
