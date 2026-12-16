use std::collections::VecDeque;
use std::num::NonZeroU64;
use std::sync::mpsc::{self, Receiver};

use anyhow::{Context, Result, anyhow};

use crate::engine::{
    FilmTileEngine, MAX_CRYSTALS_PER_CELL, SceneSlice, TileResult, TileSpec, TileUniforms,
    compute_scene_slice,
};
use crate::profile::FilmProfile;
use crate::scene::IrradianceField;

const WGSL_SOURCE: &str = include_str!("../shaders/bw_tile.wgsl");
const SLOT_COUNT: usize = 2;

#[derive(Default)]
struct TileSlot {
    uniform_buffers: Vec<wgpu::Buffer>,
    scene_buf: Option<wgpu::Buffer>,
    scene_cap: usize,
    scene_pack: Vec<f32>,
    out_readout_buf: Option<wgpu::Buffer>,
    out_readout_cap: usize,
    staging_readout_buf: Option<wgpu::Buffer>,
    staging_readout_cap: usize,
    staging_density_buf: Option<wgpu::Buffer>,
    staging_density_cap: usize,
    bind_groups: Vec<wgpu::BindGroup>,
    bind_group_gen: u64,
}

struct InFlightTile {
    slot_idx: usize,
    tile_idx: usize,
    sub_idx: Option<wgpu::SubmissionIndex>,
    out_len: usize,
    grid_len: usize,
    estimated_crystals: u64,
    readout_rx: Receiver<std::result::Result<(), wgpu::BufferAsyncError>>,
    density_rx: Option<Receiver<std::result::Result<(), wgpu::BufferAsyncError>>>,
}

struct TileJobDesc<'a> {
    slot_idx: usize,
    tile_idx: usize,
    scene: &'a IrradianceField,
    profile: &'a FilmProfile,
    tile: &'a TileSpec,
    exposure_scale: f32,
    seed: u32,
}

fn compute_bw_tile_slice(uniforms: &[TileUniforms], scene: &IrradianceField) -> SceneSlice {
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for u in uniforms {
        let x0 = (u.cell_origin_x as f32) * u.cell_size_um;
        let x1 = ((u.cell_origin_x + (u.cell_grid_w as i32)) as f32) * u.cell_size_um;
        let y0 = (u.cell_origin_y as f32) * u.cell_size_um;
        let y1 = ((u.cell_origin_y + (u.cell_grid_h as i32)) as f32) * u.cell_size_um;
        min_x = min_x.min(x0);
        max_x = max_x.max(x1);
        min_y = min_y.min(y0);
        max_y = max_y.max(y1);
        if u.chem_enabled != 0 {
            let cx0 = (u.chem_cell_origin_x as f32) * u.cell_size_um;
            let cx1 =
                ((u.chem_cell_origin_x + (u.chem_cell_grid_w as i32)) as f32) * u.cell_size_um;
            let cy0 = (u.chem_cell_origin_y as f32) * u.cell_size_um;
            let cy1 =
                ((u.chem_cell_origin_y + (u.chem_cell_grid_h as i32)) as f32) * u.cell_size_um;
            min_x = min_x.min(cx0);
            max_x = max_x.max(cx1);
            min_y = min_y.min(cy0);
            max_y = max_y.max(cy1);
        }
    }
    compute_scene_slice(
        [min_x, max_x, min_y, max_y],
        scene.frame_w_um,
        scene.frame_h_um,
        scene.width,
        scene.height,
    )
}

/// GPU tile engine backed by `wgpu` (Apple Metal on macOS) with cached bind groups,
/// per-tile scene slice streaming, and 2-deep double-buffered tile pipelining.
pub struct WgpuTileEngine {
    adapter_name: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    bind_group_layout: wgpu::BindGroupLayout,
    clear_pipeline: wgpu::ComputePipeline,
    clear_screening_pipeline: wgpu::ComputePipeline,
    clear_chem_pipeline: wgpu::ComputePipeline,
    expose_chem_pipeline: wgpu::ComputePipeline,
    accum_chem_crystals_pipeline: wgpu::ComputePipeline,
    diffuse_h_pipeline: wgpu::ComputePipeline,
    diffuse_v_pipeline: wgpu::ComputePipeline,
    gen_pipeline: wgpu::ComputePipeline,
    accum_pipeline: wgpu::ComputePipeline,
    transmittance_pipeline: wgpu::ComputePipeline,
    readout_pipeline: wgpu::ComputePipeline,

    optical_density_buf: Option<wgpu::Buffer>,
    optical_density_cap: usize,
    optical_density_copy_src: bool,

    cell_counts_buf: Option<wgpu::Buffer>,
    cell_counts_cap: usize,

    cell_crystals_buf: Option<wgpu::Buffer>,
    cell_crystals_cap: usize,

    screening_od_buf: Option<wgpu::Buffer>,
    screening_od_cap: usize,

    chem_a_buf: Option<wgpu::Buffer>,
    chem_a_cap: usize,

    chem_b_buf: Option<wgpu::Buffer>,
    chem_b_cap: usize,

    shared_buf_gen: u64,
    slots: [TileSlot; SLOT_COUNT],
    peak_gpu_bytes: usize,
}

impl WgpuTileEngine {
    /// Initializes the `wgpu` device, compiles the WGSL compute pipelines, and caches adapter info.
    pub fn new() -> Result<Self> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .map_err(|e| anyhow!("failed to acquire wgpu GPU adapter: {e:?}"))?;

        let info = adapter.get_info();
        let adapter_name = format!("{} ({:?})", info.name, info.backend);

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("film-m1-device"),
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            ..Default::default()
        }))
        .context("failed to request wgpu device")?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bw_tile.wgsl"),
            source: wgpu::ShaderSource::Wgsl(WGSL_SOURCE.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bw-tile-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<TileUniforms>() as u64,
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bw-tile-layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let make_pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };

        let clear_pipeline = make_pipeline("clear_density");
        let clear_screening_pipeline = make_pipeline("clear_screening");
        let clear_chem_pipeline = make_pipeline("clear_chem");
        let expose_chem_pipeline = make_pipeline("expose_cells_for_chem");
        let accum_chem_crystals_pipeline = make_pipeline("accumulate_chem_from_crystals");
        let diffuse_h_pipeline = make_pipeline("diffuse_chem_h");
        let diffuse_v_pipeline = make_pipeline("diffuse_chem_v");
        let gen_pipeline = make_pipeline("generate_and_expose_cells");
        let accum_pipeline = make_pipeline("accumulate_sublayer_density");
        let transmittance_pipeline = make_pipeline("density_to_transmittance");
        let readout_pipeline = make_pipeline("readout_scanner_psf");

        Ok(Self {
            adapter_name,
            device,
            queue,
            bind_group_layout,
            clear_pipeline,
            clear_screening_pipeline,
            clear_chem_pipeline,
            expose_chem_pipeline,
            accum_chem_crystals_pipeline,
            diffuse_h_pipeline,
            diffuse_v_pipeline,
            gen_pipeline,
            accum_pipeline,
            transmittance_pipeline,
            readout_pipeline,
            optical_density_buf: None,
            optical_density_cap: 0,
            optical_density_copy_src: false,
            cell_counts_buf: None,
            cell_counts_cap: 0,
            cell_crystals_buf: None,
            cell_crystals_cap: 0,
            screening_od_buf: None,
            screening_od_cap: 0,
            chem_a_buf: None,
            chem_a_cap: 0,
            chem_b_buf: None,
            chem_b_cap: 0,
            shared_buf_gen: 1,
            slots: [TileSlot::default(), TileSlot::default()],
            peak_gpu_bytes: 0,
        })
    }

    /// Returns the active GPU adapter name and backend.
    pub fn adapter_info(&self) -> &str {
        &self.adapter_name
    }

    fn update_peak_gpu_bytes(&mut self) {
        let mut total = self.optical_density_cap
            + self.cell_counts_cap
            + self.cell_crystals_cap
            + self.screening_od_cap
            + self.chem_a_cap
            + self.chem_b_cap;
        for slot in &self.slots {
            total += slot.uniform_buffers.len() * std::mem::size_of::<TileUniforms>()
                + slot.scene_cap
                + slot.out_readout_cap
                + slot.staging_readout_cap
                + slot.staging_density_cap;
        }
        self.peak_gpu_bytes = self.peak_gpu_bytes.max(total);
    }

    fn ensure_shared_buffers(
        &mut self,
        grid_len: usize,
        max_cells: usize,
        chem_plane_len: usize,
        need_density_copy_src: bool,
    ) {
        let mut reallocated = false;

        let od_bytes = (grid_len * std::mem::size_of::<f32>()).max(64);
        let need_recreate_od = self.optical_density_buf.is_none()
            || self.optical_density_cap < od_bytes
            || (need_density_copy_src && !self.optical_density_copy_src);
        if need_recreate_od {
            let copy_src = need_density_copy_src || self.optical_density_copy_src;
            let usage = if copy_src {
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC
            } else {
                wgpu::BufferUsages::STORAGE
            };
            self.optical_density_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("optical-density"),
                size: od_bytes as u64,
                usage,
                mapped_at_creation: false,
            }));
            self.optical_density_cap = od_bytes;
            self.optical_density_copy_src = copy_src;
            reallocated = true;
        }

        let counts_bytes = (max_cells * std::mem::size_of::<u32>()).max(64);
        if self.cell_counts_buf.is_none() || self.cell_counts_cap < counts_bytes {
            self.cell_counts_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("cell-counts"),
                size: counts_bytes as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }));
            self.cell_counts_cap = counts_bytes;
            reallocated = true;
        }

        let crystals_bytes = (max_cells
            * (MAX_CRYSTALS_PER_CELL as usize)
            * std::mem::size_of::<[u32; 2]>())
        .max(64);
        if self.cell_crystals_buf.is_none() || self.cell_crystals_cap < crystals_bytes {
            self.cell_crystals_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("cell-crystals"),
                size: crystals_bytes as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }));
            self.cell_crystals_cap = crystals_bytes;
            reallocated = true;
        }

        let screening_bytes =
            (grid_len.max(chem_plane_len) * std::mem::size_of::<f32>()).max(64);
        if self.screening_od_buf.is_none() || self.screening_od_cap < screening_bytes {
            self.screening_od_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("screening-od"),
                size: screening_bytes as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }));
            self.screening_od_cap = screening_bytes;
            reallocated = true;
        }

        let chem_bytes = (chem_plane_len * std::mem::size_of::<f32>()).max(64);
        if self.chem_a_buf.is_none() || self.chem_a_cap < chem_bytes {
            self.chem_a_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("bw-chem-a"),
                size: chem_bytes as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }));
            self.chem_a_cap = chem_bytes;
            reallocated = true;
        }
        if self.chem_b_buf.is_none() || self.chem_b_cap < chem_bytes {
            self.chem_b_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("bw-chem-b"),
                size: chem_bytes as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }));
            self.chem_b_cap = chem_bytes;
            reallocated = true;
        }

        if reallocated {
            self.shared_buf_gen += 1;
        }
    }

    fn ensure_slot_buffers(
        &mut self,
        slot_idx: usize,
        n_sublayers: usize,
        scene_len: usize,
        out_len: usize,
        grid_len: usize,
        need_density_staging: bool,
    ) {
        let mut slot_reallocated = false;
        let slot = &mut self.slots[slot_idx];

        while slot.uniform_buffers.len() < n_sublayers {
            let idx = slot.uniform_buffers.len();
            let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("slot-{slot_idx}-uniforms-{idx}")),
                size: std::mem::size_of::<TileUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            slot.uniform_buffers.push(buf);
            slot_reallocated = true;
        }

        let scene_bytes = (scene_len * std::mem::size_of::<f32>()).max(64);
        if slot.scene_buf.is_none() || slot.scene_cap < scene_bytes {
            slot.scene_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("slot-{slot_idx}-scene")),
                size: scene_bytes as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            slot.scene_cap = scene_bytes;
            slot_reallocated = true;
        }

        let readout_bytes = (out_len * std::mem::size_of::<f32>()).max(64);
        if slot.out_readout_buf.is_none() || slot.out_readout_cap < readout_bytes {
            slot.out_readout_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("slot-{slot_idx}-out-readout")),
                size: readout_bytes as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
            slot.out_readout_cap = readout_bytes;
            slot_reallocated = true;
        }

        if slot.staging_readout_buf.is_none() || slot.staging_readout_cap < readout_bytes {
            slot.staging_readout_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("slot-{slot_idx}-staging-readout")),
                size: readout_bytes as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            slot.staging_readout_cap = readout_bytes;
        }

        if need_density_staging {
            let density_bytes = (grid_len * std::mem::size_of::<f32>()).max(64);
            if slot.staging_density_buf.is_none() || slot.staging_density_cap < density_bytes {
                slot.staging_density_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("slot-{slot_idx}-staging-density")),
                    size: density_bytes as u64,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
                slot.staging_density_cap = density_bytes;
            }
        }

        if slot_reallocated
            || slot.bind_group_gen != self.shared_buf_gen
            || slot.bind_groups.len() < n_sublayers
        {
            let scene_buf = slot.scene_buf.as_ref().expect("slot scene buf");
            let od_buf = self.optical_density_buf.as_ref().expect("od buf");
            let counts_buf = self.cell_counts_buf.as_ref().expect("counts buf");
            let crystals_buf = self.cell_crystals_buf.as_ref().expect("crystals buf");
            let readout_buf = slot.out_readout_buf.as_ref().expect("readout buf");
            let screening_buf = self.screening_od_buf.as_ref().expect("screening buf");
            let chem_a = self.chem_a_buf.as_ref().expect("chem a buf");
            let chem_b = self.chem_b_buf.as_ref().expect("chem b buf");

            slot.bind_groups.clear();
            for idx in 0..n_sublayers {
                slot.bind_groups.push(self.device.create_bind_group(
                    &wgpu::BindGroupDescriptor {
                        label: Some(&format!("slot-{slot_idx}-bg-{idx}")),
                        layout: &self.bind_group_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: slot.uniform_buffers[idx].as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: scene_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: od_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: counts_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: crystals_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: readout_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 6,
                                resource: screening_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 7,
                                resource: chem_a.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 8,
                                resource: chem_b.as_entire_binding(),
                            },
                        ],
                    },
                ));
            }
            slot.bind_group_gen = self.shared_buf_gen;
        }
    }

    fn submit_tile_to_slot(&mut self, desc: TileJobDesc<'_>) -> Result<InFlightTile> {
        let TileJobDesc {
            slot_idx,
            tile_idx,
            scene,
            profile,
            tile,
            exposure_scale,
            seed,
        } = desc;

        let n_sublayers = profile.sublayers.len();
        let mut uniforms = Vec::with_capacity(n_sublayers);
        let mut max_cells = 1usize;
        let mut estimated_crystals = 0u64;

        for (idx, sub) in profile.sublayers.iter().enumerate() {
            let u = TileUniforms::for_sublayer(
                tile,
                scene,
                profile,
                idx as u32,
                sub,
                exposure_scale,
                seed,
            );
            let mut n_cells = (u.cell_grid_w as usize) * (u.cell_grid_h as usize);
            if u.chem_enabled != 0 {
                n_cells = n_cells.max((u.chem_cell_grid_w as usize) * (u.chem_cell_grid_h as usize));
            }
            max_cells = max_cells.max(n_cells);
            let cell_area = sub.cell_size_um * sub.cell_size_um;
            estimated_crystals += ((n_cells as f64)
                * (sub.density_per_um2 as f64)
                * (cell_area as f64))
                .round() as u64;
            uniforms.push(u);
        }

        let slice = compute_bw_tile_slice(&uniforms, scene);
        for u in &mut uniforms {
            *u = u.with_scene_slice(slice);
        }

        let u0 = uniforms[0];
        let chem_plane_len = (u0.chem_w as usize) * (u0.chem_h as usize);
        let scene_len = (slice.width as usize) * (slice.height as usize);
        let grid_len = (tile.grid_w as usize) * (tile.grid_h as usize);
        let out_len = (tile.out_w as usize) * (tile.out_h as usize);

        self.ensure_shared_buffers(
            grid_len,
            max_cells,
            chem_plane_len,
            tile.return_micron_density,
        );
        self.ensure_slot_buffers(
            slot_idx,
            n_sublayers,
            scene_len,
            out_len,
            grid_len,
            tile.return_micron_density,
        );
        self.update_peak_gpu_bytes();

        let slot = &mut self.slots[slot_idx];
        slot.scene_pack.clear();
        slot.scene_pack.reserve(scene_len);
        let sw = scene.width as usize;
        for sy in slice.offset_y..(slice.offset_y + slice.height) {
            let start = (sy as usize) * sw + (slice.offset_x as usize);
            slot.scene_pack
                .extend_from_slice(&scene.data[start..start + (slice.width as usize)]);
        }

        let scene_buf = slot.scene_buf.as_ref().expect("slot scene buf");
        self.queue
            .write_buffer(scene_buf, 0, bytemuck::cast_slice(&slot.scene_pack));
        for (idx, u) in uniforms.iter().enumerate() {
            self.queue
                .write_buffer(&slot.uniform_buffers[idx], 0, bytemuck::bytes_of(u));
        }

        let od_buf = self.optical_density_buf.as_ref().expect("od buf");
        let readout_buf = slot.out_readout_buf.as_ref().expect("readout buf");
        let staging_readout = slot.staging_readout_buf.as_ref().expect("staging readout");

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bw-tile-encoder"),
            });

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("clear_density"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.clear_pipeline);
            pass.set_bind_group(0, &slot.bind_groups[0], &[]);
            pass.dispatch_workgroups(tile.grid_w.div_ceil(8), tile.grid_h.div_ceil(8), 1);
        }

        if u0.chem_enabled != 0 {
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("clear_chem"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.clear_chem_pipeline);
                pass.set_bind_group(0, &slot.bind_groups[0], &[]);
                pass.dispatch_workgroups(u0.chem_w.div_ceil(8), u0.chem_h.div_ceil(8), 1);
            }
            for (idx, u) in uniforms.iter().enumerate() {
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("expose_cells_for_chem"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.expose_chem_pipeline);
                    pass.set_bind_group(0, &slot.bind_groups[idx], &[]);
                    pass.dispatch_workgroups(
                        u.chem_cell_grid_w.div_ceil(8),
                        u.chem_cell_grid_h.div_ceil(8),
                        1,
                    );
                }
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("accumulate_chem_from_crystals"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.accum_chem_crystals_pipeline);
                    pass.set_bind_group(0, &slot.bind_groups[idx], &[]);
                    pass.dispatch_workgroups(u0.chem_w.div_ceil(8), u0.chem_h.div_ceil(8), 1);
                }
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("clear_screening"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.clear_screening_pipeline);
                pass.set_bind_group(0, &slot.bind_groups[0], &[]);
                pass.dispatch_workgroups(tile.grid_w.div_ceil(8), tile.grid_h.div_ceil(8), 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("diffuse_chem_h"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.diffuse_h_pipeline);
                pass.set_bind_group(0, &slot.bind_groups[0], &[]);
                pass.dispatch_workgroups(u0.chem_w.div_ceil(8), u0.chem_h.div_ceil(8), 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("diffuse_chem_v"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.diffuse_v_pipeline);
                pass.set_bind_group(0, &slot.bind_groups[0], &[]);
                pass.dispatch_workgroups(u0.chem_w.div_ceil(8), u0.chem_h.div_ceil(8), 1);
            }
        }

        for (idx, u) in uniforms.iter().enumerate() {
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("generate_and_expose_cells"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.gen_pipeline);
                pass.set_bind_group(0, &slot.bind_groups[idx], &[]);
                pass.dispatch_workgroups(u.cell_grid_w.div_ceil(8), u.cell_grid_h.div_ceil(8), 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("accumulate_sublayer_density"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.accum_pipeline);
                pass.set_bind_group(0, &slot.bind_groups[idx], &[]);
                pass.dispatch_workgroups(tile.grid_w.div_ceil(8), tile.grid_h.div_ceil(8), 1);
            }
        }

        if tile.return_micron_density {
            let staging_density = slot.staging_density_buf.as_ref().expect("staging density");
            encoder.copy_buffer_to_buffer(
                od_buf,
                0,
                staging_density,
                0,
                (grid_len * std::mem::size_of::<f32>()) as u64,
            );
        }

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("density_to_transmittance"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.transmittance_pipeline);
            pass.set_bind_group(0, &slot.bind_groups[0], &[]);
            pass.dispatch_workgroups(tile.grid_w.div_ceil(8), tile.grid_h.div_ceil(8), 1);
        }

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("readout_scanner_psf"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.readout_pipeline);
            pass.set_bind_group(0, &slot.bind_groups[0], &[]);
            pass.dispatch_workgroups(tile.out_w.div_ceil(8), tile.out_h.div_ceil(8), 1);
        }

        encoder.copy_buffer_to_buffer(
            readout_buf,
            0,
            staging_readout,
            0,
            (out_len * std::mem::size_of::<f32>()) as u64,
        );

        let sub_idx = self.queue.submit(std::iter::once(encoder.finish()));

        let (readout_tx, readout_rx) = mpsc::channel();
        let readout_bytes = (out_len * std::mem::size_of::<f32>()) as u64;
        staging_readout
            .slice(0..readout_bytes)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = readout_tx.send(res);
            });

        let density_rx = if tile.return_micron_density {
            let (tx, rx) = mpsc::channel();
            let staging_density = slot.staging_density_buf.as_ref().expect("staging density");
            let density_bytes = (grid_len * std::mem::size_of::<f32>()) as u64;
            staging_density
                .slice(0..density_bytes)
                .map_async(wgpu::MapMode::Read, move |res| {
                    let _ = tx.send(res);
                });
            Some(rx)
        } else {
            None
        };

        Ok(InFlightTile {
            slot_idx,
            tile_idx,
            sub_idx,
            out_len,
            grid_len,
            estimated_crystals,
            readout_rx,
            density_rx,
        })
    }

    fn complete_in_flight(&self, job: InFlightTile) -> Result<TileResult> {
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: job.sub_idx,
                timeout: None,
            })
            .map_err(|e| anyhow!("wgpu device poll failed: {e:?}"))?;

        job.readout_rx
            .recv()
            .context("readout staging map channel closed")?
            .map_err(|e| anyhow!("failed to map readout staging buffer: {e:?}"))?;

        let slot = &self.slots[job.slot_idx];
        let staging_readout = slot.staging_readout_buf.as_ref().expect("staging readout");
        let readout_bytes = (job.out_len * std::mem::size_of::<f32>()) as u64;
        let readout_slice = staging_readout.slice(0..readout_bytes);
        let readout_view = readout_slice
            .get_mapped_range()
            .map_err(|e| anyhow!("failed to read mapped readout buffer: {e:?}"))?;
        let readout_transmittance: Vec<f32> = bytemuck::cast_slice(&readout_view).to_vec();
        drop(readout_view);
        staging_readout.unmap();

        let micron_density = if let Some(rx) = job.density_rx {
            rx.recv()
                .context("density staging map channel closed")?
                .map_err(|e| anyhow!("failed to map density staging buffer: {e:?}"))?;
            let staging_density = slot.staging_density_buf.as_ref().expect("staging density");
            let density_bytes = (job.grid_len * std::mem::size_of::<f32>()) as u64;
            let density_slice = staging_density.slice(0..density_bytes);
            let density_view = density_slice
                .get_mapped_range()
                .map_err(|e| anyhow!("failed to read mapped density buffer: {e:?}"))?;
            let vals: Vec<f32> = bytemuck::cast_slice(&density_view).to_vec();
            drop(density_view);
            staging_density.unmap();
            Some(vals)
        } else {
            None
        };

        Ok(TileResult {
            readout_transmittance,
            micron_density,
            estimated_crystals: job.estimated_crystals,
        })
    }
}

impl FilmTileEngine for WgpuTileEngine {
    fn name(&self) -> &'static str {
        "wgpu"
    }

    fn peak_gpu_memory_bytes(&self) -> usize {
        self.peak_gpu_bytes
    }

    fn simulate_tile(
        &mut self,
        scene: &IrradianceField,
        profile: &FilmProfile,
        tile: &TileSpec,
        exposure_scale: f32,
        seed: u32,
    ) -> Result<TileResult> {
        let job = self.submit_tile_to_slot(TileJobDesc {
            slot_idx: 0,
            tile_idx: 0,
            scene,
            profile,
            tile,
            exposure_scale,
            seed,
        })?;
        self.complete_in_flight(job)
    }

    fn simulate_tiles(
        &mut self,
        scene: &IrradianceField,
        profile: &FilmProfile,
        tiles: &[TileSpec],
        exposure_scale: f32,
        seed: u32,
        on_tile: &mut dyn FnMut(usize, &TileSpec, TileResult),
    ) -> Result<()> {
        if tiles.is_empty() {
            return Ok(());
        }

        let mut max_grid_len = 1usize;
        let mut max_out_len = 1usize;
        let mut max_cells = 1usize;
        let mut max_scene_len = 1usize;
        let mut max_chem_plane_len = 1usize;
        let mut any_return_density = false;
        let mut tile_uniforms = Vec::with_capacity(profile.sublayers.len());

        for tile in tiles {
            max_grid_len = max_grid_len.max((tile.grid_w as usize) * (tile.grid_h as usize));
            max_out_len = max_out_len.max((tile.out_w as usize) * (tile.out_h as usize));
            any_return_density |= tile.return_micron_density;
            tile_uniforms.clear();
            for (idx, sub) in profile.sublayers.iter().enumerate() {
                let u = TileUniforms::for_sublayer(
                    tile,
                    scene,
                    profile,
                    idx as u32,
                    sub,
                    exposure_scale,
                    seed,
                );
                let mut n_cells = (u.cell_grid_w as usize) * (u.cell_grid_h as usize);
                if u.chem_enabled != 0 {
                    n_cells = n_cells
                        .max((u.chem_cell_grid_w as usize) * (u.chem_cell_grid_h as usize));
                    max_chem_plane_len =
                        max_chem_plane_len.max((u.chem_w as usize) * (u.chem_h as usize));
                }
                max_cells = max_cells.max(n_cells);
                tile_uniforms.push(u);
            }
            let slice = compute_bw_tile_slice(&tile_uniforms, scene);
            max_scene_len = max_scene_len.max((slice.width as usize) * (slice.height as usize));
        }

        let n_sublayers = profile.sublayers.len();
        self.ensure_shared_buffers(
            max_grid_len,
            max_cells,
            max_chem_plane_len,
            any_return_density,
        );
        for slot_idx in 0..SLOT_COUNT {
            self.ensure_slot_buffers(
                slot_idx,
                n_sublayers,
                max_scene_len,
                max_out_len,
                max_grid_len,
                any_return_density,
            );
        }
        self.update_peak_gpu_bytes();

        let mut pending: VecDeque<InFlightTile> = VecDeque::with_capacity(SLOT_COUNT);
        for (tile_idx, tile) in tiles.iter().enumerate() {
            if pending.len() == SLOT_COUNT {
                let done = pending.pop_front().expect("non-empty pending queue");
                let res = self.complete_in_flight(done)?;
                on_tile(tile_idx - SLOT_COUNT, &tiles[tile_idx - SLOT_COUNT], res);
            }
            let slot_idx = tile_idx % SLOT_COUNT;
            let job = self.submit_tile_to_slot(TileJobDesc {
                slot_idx,
                tile_idx,
                scene,
                profile,
                tile,
                exposure_scale,
                seed,
            })?;
            pending.push_back(job);
        }

        while let Some(done) = pending.pop_front() {
            let idx = done.tile_idx;
            let res = self.complete_in_flight(done)?;
            on_tile(idx, &tiles[idx], res);
        }

        Ok(())
    }
}
