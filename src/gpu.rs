//! GPU backend: wgpu compute shaders (Vulkan / Metal / DX12).
use crate::grid::{slab_items, Grid, TriRec};
use crate::{Backend, SlabOut, COUNTS};
use anyhow::{anyhow, bail, Context, Result};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    nx: u32,
    ny: u32,
    sz: u32,
    z0: u32,
    wpr: u32,
    count: u32,
    dispatch_w: u32,
    flags: u32,
}

const GROUP: u32 = 64;
/// Workgroups per dispatch row once the work no longer fits one dimension.
const WIDE: u32 = 4096;

fn dispatch_dims(count: u32) -> (u32, u32) {
    let groups = count.div_ceil(GROUP).max(1);
    if groups <= WIDE {
        (groups, 1)
    } else {
        (WIDE, groups.div_ceil(WIDE))
    }
}

struct MeshGpu {
    tris_cpu: Vec<TriRec>,
    tris: wgpu::Buffer,
    params: wgpu::Buffer,
    bits: wgpu::Buffer,
    items: Option<wgpu::Buffer>,
}

pub struct GpuBackend {
    grid: Grid,
    name: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    voxelize: wgpu::ComputePipeline,
    fill_diff: wgpu::ComputePipeline,
    meshes: [MeshGpu; 2],
    fill_params: wgpu::Buffer,
    counts: wgpu::Buffer,
    counts_read: wgpu::Buffer,
    bits_read: Option<[wgpu::Buffer; 2]>,
    slab_layers: u32,
}

/// The GPU's own limit on how many voxel layers fit in one slab, given a memory budget.
pub struct GpuContext {
    adapter: wgpu::Adapter,
    pub name: String,
    pub is_software: bool,
    pub max_binding: u64,
}

impl GpuContext {
    pub fn new() -> Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .context("no GPU adapter found")?;
        let info = adapter.get_info();
        let limits = adapter.limits();
        Ok(Self {
            name: format!("{} ({:?})", info.name, info.backend),
            is_software: info.device_type == wgpu::DeviceType::Cpu,
            max_binding: limits.max_storage_buffer_binding_size.min(limits.max_buffer_size),
            adapter,
        })
    }
}

impl GpuBackend {
    pub fn new(ctx: GpuContext, grid: Grid, a: Vec<TriRec>, b: Vec<TriRec>, slab_layers: u32) -> Result<Self> {
        let (device, queue) = pollster::block_on(ctx.adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("voxel-diff"),
            required_limits: ctx.adapter.limits(),
            ..Default::default()
        }))
        .context("opening GPU device")?;

        let common = include_str!("shaders/common.wgsl");
        let module = |label: &str, src: &str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(format!("{common}\n{src}").into()),
            })
        };
        let pipeline = |label: &str, src: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module: &module(label, src),
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let voxelize = pipeline("voxelize", include_str!("shaders/voxelize.wgsl"));
        let fill_diff = pipeline("fill_diff", include_str!("shaders/fill_diff.wgsl"));

        let slab_bytes = grid.words_per_layer() as u64 * 4 * slab_layers as u64;
        if slab_bytes > ctx.max_binding {
            bail!("slab of {slab_bytes} bytes exceeds the GPU buffer limit of {}", ctx.max_binding);
        }
        let uniform = |label| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: std::mem::size_of::<Params>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let mesh = |tris_cpu: Vec<TriRec>| -> Result<MeshGpu> {
            let dummy = [TriRec::zeroed()];
            let src: &[TriRec] = if tris_cpu.is_empty() { &dummy } else { &tris_cpu };
            let bytes: &[u8] = bytemuck::cast_slice(src);
            if bytes.len() as u64 > ctx.max_binding {
                bail!("mesh has too many triangles for one GPU buffer");
            }
            Ok(MeshGpu {
                tris: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("tris"),
                    contents: bytes,
                    usage: wgpu::BufferUsages::STORAGE,
                }),
                params: uniform("voxelize params"),
                bits: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("bits"),
                    size: slab_bytes.max(4),
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                items: None,
                tris_cpu,
            })
        };
        let meshes = [mesh(a)?, mesh(b)?];
        let counts_size = (slab_layers as u64 * COUNTS as u64 * 4).max(4);
        let counts = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("counts"),
            size: counts_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let counts_read = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("counts readback"),
            size: counts_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(Self {
            grid,
            name: ctx.name,
            fill_params: uniform("fill params"),
            device,
            queue,
            voxelize,
            fill_diff,
            meshes,
            counts,
            counts_read,
            bits_read: None,
            slab_layers,
        })
    }

    fn read<T: Pod>(&self, buf: &wgpu::Buffer, bytes: u64) -> Result<Vec<T>> {
        let slice = buf.slice(..bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| anyhow!("GPU poll failed: {e:?}"))?;
        rx.recv()?.map_err(|e| anyhow!("GPU readback failed: {e:?}"))?;
        let out = bytemuck::cast_slice(&slice.get_mapped_range()?).to_vec();
        buf.unmap();
        Ok(out)
    }
}

impl Backend for GpuBackend {
    fn name(&self) -> String {
        format!("GPU: {}", self.name)
    }

    fn slab(&mut self, z0: u32, sz: u32, want_bits: bool) -> Result<SlabOut> {
        assert!(sz <= self.slab_layers);
        let g = self.grid;
        let slab_bytes = g.words_per_layer() as u64 * 4 * sz as u64;
        let counts_bytes = sz as u64 * COUNTS as u64 * 4;
        let base = Params { nx: g.nx, ny: g.ny, sz, z0, wpr: g.wpr(), count: 0, dispatch_w: 0, flags: 0 };

        // Upload this slab's work lists.
        let mut dims = [(0u32, 0u32); 2];
        for (m, d) in self.meshes.iter_mut().zip(&mut dims) {
            let items = slab_items(&m.tris_cpu, &g, z0, sz);
            *d = dispatch_dims(items.len() as u32);
            let p = Params { count: items.len() as u32, dispatch_w: d.0 * GROUP, ..base };
            self.queue.write_buffer(&m.params, 0, bytemuck::bytes_of(&p));
            let bytes: &[u8] = bytemuck::cast_slice(&items);
            let need = (bytes.len() as u64).max(8);
            if m.items.as_ref().is_none_or(|b| b.size() < need) {
                m.items = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("items"),
                    size: need.next_power_of_two(),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
            }
            self.queue.write_buffer(m.items.as_ref().unwrap(), 0, bytes);
        }
        let rows = sz * g.ny;
        let fill_dims = dispatch_dims(rows);
        let fp = Params { count: rows, dispatch_w: fill_dims.0 * GROUP, flags: want_bits as u32, ..base };
        self.queue.write_buffer(&self.fill_params, 0, bytemuck::bytes_of(&fp));

        fn entry(binding: u32, buf: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding, resource: buf.as_entire_binding() }
        }
        let vox_groups: Vec<wgpu::BindGroup> = self
            .meshes
            .iter()
            .map(|m| {
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.voxelize.get_bind_group_layout(0),
                    entries: &[
                        entry(0, &m.params),
                        entry(1, &m.tris),
                        entry(2, m.items.as_ref().unwrap()),
                        entry(3, &m.bits),
                    ],
                })
            })
            .collect();
        let fill_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.fill_diff.get_bind_group_layout(0),
            entries: &[
                entry(0, &self.fill_params),
                entry(1, &self.meshes[0].bits),
                entry(2, &self.meshes[1].bits),
                entry(3, &self.counts),
            ],
        });

        let mut enc = self.device.create_command_encoder(&Default::default());
        for m in &self.meshes {
            enc.clear_buffer(&m.bits, 0, None);
        }
        enc.clear_buffer(&self.counts, 0, None);
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.voxelize);
            for (grp, d) in vox_groups.iter().zip(dims) {
                pass.set_bind_group(0, grp, &[]);
                pass.dispatch_workgroups(d.0, d.1, 1);
            }
            pass.set_pipeline(&self.fill_diff);
            pass.set_bind_group(0, &fill_group, &[]);
            pass.dispatch_workgroups(fill_dims.0, fill_dims.1, 1);
        }
        enc.copy_buffer_to_buffer(&self.counts, 0, &self.counts_read, 0, counts_bytes);
        if want_bits {
            if self.bits_read.is_none() {
                let mk = || {
                    self.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("bits readback"),
                        size: self.meshes[0].bits.size(),
                        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    })
                };
                self.bits_read = Some([mk(), mk()]);
            }
            for (m, r) in self.meshes.iter().zip(self.bits_read.as_ref().unwrap()) {
                enc.copy_buffer_to_buffer(&m.bits, 0, r, 0, slab_bytes);
            }
        }
        self.queue.submit([enc.finish()]);

        let flat: Vec<u32> = self.read(&self.counts_read, counts_bytes)?;
        let counts = flat.chunks_exact(COUNTS).map(|c| c.try_into().unwrap()).collect();
        let bits = if want_bits {
            let r = self.bits_read.as_ref().unwrap();
            Some((self.read(&r[0], slab_bytes)?, self.read(&r[1], slab_bytes)?))
        } else {
            None
        };
        Ok(SlabOut { counts, bits })
    }
}
