use std::collections::VecDeque;
use std::num::NonZeroU64;
use std::sync::mpsc::{self, Receiver};
use std::time::Instant;

use anyhow::{Context, Result, anyhow};

use crate::engine::color::{ColorFilmTileEngine, ColorTileResult, ColorTileUniforms};
use crate::engine::{
    EngineTimingSummary, GpuMemoryBreakdown, MAX_CRYSTALS_PER_CELL, PassTiming, SceneSlice,
    TileSpec, compute_scene_slice,
};
use crate::profile::FilmProfile;
use crate::scene::RgbIrradianceField;

const WGSL_SOURCE: &str = include_str!("../shaders/color_tile.wgsl");
const SLOT_COUNT: usize = 2;

#[derive(Default)]
struct ColorTileSlot {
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
    query_set: Option<wgpu::QuerySet>,
    query_resolve_buf: Option<wgpu::Buffer>,
    query_staging_buf: Option<wgpu::Buffer>,
    query_cap_passes: usize,
    bind_groups: Vec<wgpu::BindGroup>,
    chem_bind_groups: Vec<wgpu::BindGroup>,
    bind_group_gen: u64,
}

struct ColorJobDesc<'a> {
    slot_idx: usize,
    tile_idx: usize,
    scene: &'a RgbIrradianceField,
    profile: &'a FilmProfile,
    tile: &'a TileSpec,
    exposure_scale: f32,
    seed: u32,
}

struct InFlightColorTile {
    slot_idx: usize,
    tile_idx: usize,
    sub_idx: Option<wgpu::SubmissionIndex>,
    out_len: usize,
    grid_len: usize,
    estimated_crystals: u64,
    readout_rx: Receiver<std::result::Result<(), wgpu::BufferAsyncError>>,
    density_rx: Option<Receiver<std::result::Result<(), wgpu::BufferAsyncError>>>,
    timestamp_rx: Option<Receiver<std::result::Result<(), wgpu::BufferAsyncError>>>,
    pass_labels: Vec<&'static str>,
}

fn compute_color_tile_slice(
    uniforms: &[ColorTileUniforms],
    scene: &RgbIrradianceField,
) -> SceneSlice {
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;

    let u0 = &uniforms[0];
    if u0.chem_enabled != 0 {
        min_x = min_x.min(u0.chem_origin_x_um);
        max_x = max_x.max(u0.chem_origin_x_um + (u0.chem_w as f32) * u0.chem_bin_um);
        min_y = min_y.min(u0.chem_origin_y_um);
        max_y = max_y.max(u0.chem_origin_y_um + (u0.chem_h as f32) * u0.chem_bin_um);
    }

    for u in uniforms {
        let x0 = (u.cell_origin_x as f32) * u.cell_size_um;
        let x1 = ((u.cell_origin_x + (u.cell_grid_w as i32)) as f32) * u.cell_size_um;
        let y0 = (u.cell_origin_y as f32) * u.cell_size_um;
        let y1 = ((u.cell_origin_y + (u.cell_grid_h as i32)) as f32) * u.cell_size_um;
        min_x = min_x.min(x0);
        max_x = max_x.max(x1);
        min_y = min_y.min(y0);
        max_y = max_y.max(y1);
        if u.chem_enabled != 0 && u.discrete_chem != 0 {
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

/// GPU 9-sublayer color negative tile engine backed by `wgpu` (Apple Metal on macOS)
/// with per-tile scene slice streaming so high-megapixel RAWs never exceed GPU limits.
pub struct ColorWgpuTileEngine {
    adapter_name: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    bind_group_layout: wgpu::BindGroupLayout,
    chem_bind_group_layout: wgpu::BindGroupLayout,
    clear_density_pipeline: wgpu::ComputePipeline,
    clear_chem_pipeline: wgpu::ComputePipeline,
    accum_chem_pipeline: wgpu::ComputePipeline,
    expose_chem_pipeline: wgpu::ComputePipeline,
    flush_chem_screening_pipeline: wgpu::ComputePipeline,
    finalize_chem_atomic_pipeline: wgpu::ComputePipeline,
    diffuse_h_pipeline: wgpu::ComputePipeline,
    diffuse_v_dir_pipeline: wgpu::ComputePipeline,
    gen_pipeline: wgpu::ComputePipeline,
    accum_dye_pipeline: wgpu::ComputePipeline,
    diffuse_dye_h_pipeline: wgpu::ComputePipeline,
    diffuse_dye_v_pipeline: wgpu::ComputePipeline,
    resolve_mask_pipeline: wgpu::ComputePipeline,
    transmittance_pipeline: wgpu::ComputePipeline,
    readout_pipeline: wgpu::ComputePipeline,

    optical_density_buf: Option<wgpu::Buffer>,
    optical_density_cap: usize,
    optical_density_copy_src: bool,

    screening_od_buf: Option<wgpu::Buffer>,
    screening_od_cap: usize,

    cell_counts_buf: Option<wgpu::Buffer>,
    cell_counts_cap: usize,

    cell_crystals_buf: Option<wgpu::Buffer>,
    cell_crystals_cap: usize,

    chem_a_buf: Option<wgpu::Buffer>,
    chem_a_cap: usize,

    chem_b_buf: Option<wgpu::Buffer>,
    chem_b_cap: usize,

    chem_atomic_buf: Option<wgpu::Buffer>,
    chem_atomic_cap: usize,

    shared_buf_gen: u64,
    slots: [ColorTileSlot; SLOT_COUNT],
    peak_gpu_bytes: usize,
    gpu_timestamps_supported: bool,
    timestamp_period_ns: f64,
    profile_timing: bool,
    timing: EngineTimingSummary,
}

impl ColorWgpuTileEngine {
    /// Initializes the `wgpu` device and compiles the 9-sublayer color negative compute pipelines.
    pub fn new() -> Result<Self> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .map_err(|e| anyhow!("failed to acquire wgpu GPU adapter: {e:?}"))?;

        let info = adapter.get_info();
        let adapter_name = format!("{} ({:?})", info.name, info.backend);
        let gpu_timestamps_supported = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("film-m4-color-device"),
            required_features: if gpu_timestamps_supported {
                wgpu::Features::TIMESTAMP_QUERY
            } else {
                wgpu::Features::empty()
            },
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            ..Default::default()
        }))
        .context("failed to request wgpu device")?;
        let timestamp_period_ns = f64::from(queue.get_timestamp_period());

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("color_tile.wgsl"),
            source: wgpu::ShaderSource::Wgsl(WGSL_SOURCE.into()),
        });

        let storage_entry = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("color-tile-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<ColorTileUniforms>() as u64,
                        ),
                    },
                    count: None,
                },
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, false),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(6, false),
                storage_entry(7, false),
                storage_entry(8, false),
            ],
        });

        let chem_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("color-chem-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: NonZeroU64::new(
                                std::mem::size_of::<ColorTileUniforms>() as u64,
                            ),
                        },
                        count: None,
                    },
                    storage_entry(1, true),
                    storage_entry(5, false),
                    storage_entry(8, false),
                    storage_entry(9, false),
                ],
            });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("color-tile-layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let chem_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("color-chem-layout"),
            bind_group_layouts: &[Some(&chem_bind_group_layout)],
            immediate_size: 0,
        });

        let make_pipeline = |layout: &wgpu::PipelineLayout, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };

        let clear_density_pipeline = make_pipeline(&pipeline_layout, "clear_density");
        let clear_chem_pipeline = make_pipeline(&chem_pipeline_layout, "clear_chem");
        let accum_chem_pipeline = make_pipeline(&pipeline_layout, "accumulate_chem_sublayer");
        let expose_chem_pipeline = make_pipeline(&chem_pipeline_layout, "expose_cells_for_chem");
        let flush_chem_screening_pipeline =
            make_pipeline(&chem_pipeline_layout, "flush_chem_screening");
        let finalize_chem_atomic_pipeline =
            make_pipeline(&chem_pipeline_layout, "finalize_chem_atomic");
        let diffuse_h_pipeline = make_pipeline(&pipeline_layout, "diffuse_chem_h");
        let diffuse_v_dir_pipeline = make_pipeline(&pipeline_layout, "diffuse_chem_v_and_dir");
        let gen_pipeline = make_pipeline(&pipeline_layout, "generate_and_expose_cells");
        let accum_dye_pipeline = make_pipeline(&pipeline_layout, "accumulate_sublayer_dye");
        let diffuse_dye_h_pipeline = make_pipeline(&pipeline_layout, "diffuse_dye_h");
        let diffuse_dye_v_pipeline = make_pipeline(&pipeline_layout, "diffuse_dye_v");
        let resolve_mask_pipeline = make_pipeline(&pipeline_layout, "resolve_dye_and_mask");
        let transmittance_pipeline = make_pipeline(&pipeline_layout, "density_to_transmittance");
        let readout_pipeline = make_pipeline(&pipeline_layout, "readout_scanner_psf");

        Ok(Self {
            adapter_name,
            device,
            queue,
            bind_group_layout,
            chem_bind_group_layout,
            clear_density_pipeline,
            clear_chem_pipeline,
            accum_chem_pipeline,
            expose_chem_pipeline,
            flush_chem_screening_pipeline,
            finalize_chem_atomic_pipeline,
            diffuse_h_pipeline,
            diffuse_v_dir_pipeline,
            gen_pipeline,
            accum_dye_pipeline,
            diffuse_dye_h_pipeline,
            diffuse_dye_v_pipeline,
            resolve_mask_pipeline,
            transmittance_pipeline,
            readout_pipeline,
            optical_density_buf: None,
            optical_density_cap: 0,
            optical_density_copy_src: false,
            screening_od_buf: None,
            screening_od_cap: 0,
            cell_counts_buf: None,
            cell_counts_cap: 0,
            cell_crystals_buf: None,
            cell_crystals_cap: 0,
            chem_a_buf: None,
            chem_a_cap: 0,
            chem_b_buf: None,
            chem_b_cap: 0,
            chem_atomic_buf: None,
            chem_atomic_cap: 0,
            shared_buf_gen: 1,
            slots: [ColorTileSlot::default(), ColorTileSlot::default()],
            peak_gpu_bytes: 0,
            gpu_timestamps_supported,
            timestamp_period_ns,
            profile_timing: false,
            timing: EngineTimingSummary::default(),
        })
    }

    fn reset_timing(&mut self) {
        self.timing = EngineTimingSummary {
            gpu_timestamps_supported: self.gpu_timestamps_supported,
            ..Default::default()
        };
    }

    fn record_gpu_pass(&mut self, name: &'static str, gpu_ms: f64) {
        if let Some(entry) = self.timing.gpu_passes.iter_mut().find(|p| p.name == name) {
            entry.gpu_ms += gpu_ms;
            entry.dispatches += 1;
        } else {
            self.timing.gpu_passes.push(PassTiming {
                name: name.to_string(),
                gpu_ms,
                dispatches: 1,
            });
        }
    }

    fn update_memory_breakdown(&mut self) {
        let mut slot_buffers_bytes = 0usize;
        for slot in &self.slots {
            slot_buffers_bytes += slot.uniform_buffers.len() * std::mem::size_of::<ColorTileUniforms>()
                + slot.scene_cap
                + slot.out_readout_cap
                + slot.staging_readout_cap
                + slot.staging_density_cap;
        }
        self.timing.memory = Some(GpuMemoryBreakdown {
            optical_density_bytes: self.optical_density_cap,
            cell_counts_bytes: self.cell_counts_cap,
            cell_crystals_bytes: self.cell_crystals_cap,
            screening_od_bytes: self.screening_od_cap,
            chem_bytes: self.chem_a_cap + self.chem_b_cap + self.chem_atomic_cap,
            slot_buffers_bytes,
        });
    }

    /// Returns the active GPU adapter name and backend.
    pub fn adapter_info(&self) -> &str {
        &self.adapter_name
    }

    fn update_peak_gpu_bytes(&mut self) {
        let mut total = self.optical_density_cap
            + self.screening_od_cap
            + self.cell_counts_cap
            + self.cell_crystals_cap
            + self.chem_a_cap
            + self.chem_b_cap
            + self.chem_atomic_cap;
        for slot in &self.slots {
            total += slot.uniform_buffers.len() * std::mem::size_of::<ColorTileUniforms>()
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

        let od_bytes = (3 * grid_len * std::mem::size_of::<f32>()).max(64);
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
                label: Some("color-optical-density"),
                size: od_bytes as u64,
                usage,
                mapped_at_creation: false,
            }));
            self.optical_density_cap = od_bytes;
            self.optical_density_copy_src = copy_src;
            reallocated = true;
        }

        let screening_bytes =
            (grid_len.max(chem_plane_len) * std::mem::size_of::<f32>()).max(64);
        if self.screening_od_buf.is_none() || self.screening_od_cap < screening_bytes {
            self.screening_od_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("color-screening-od"),
                size: screening_bytes as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }));
            self.screening_od_cap = screening_bytes;
            reallocated = true;
        }

        let counts_bytes = (max_cells * std::mem::size_of::<[u32; 2]>()).max(64);
        if self.cell_counts_buf.is_none() || self.cell_counts_cap < counts_bytes {
            self.cell_counts_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("color-cell-counts"),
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
                label: Some("color-cell-crystals"),
                size: crystals_bytes as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }));
            self.cell_crystals_cap = crystals_bytes;
            reallocated = true;
        }

        let chem_a_bytes = (6 * chem_plane_len * std::mem::size_of::<f32>()).max(64);
        if self.chem_a_buf.is_none() || self.chem_a_cap < chem_a_bytes {
            self.chem_a_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("color-chem-a"),
                size: chem_a_bytes as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }));
            self.chem_a_cap = chem_a_bytes;
            reallocated = true;
        }
        let chem_b_bytes = (3 * chem_plane_len * std::mem::size_of::<f32>()).max(64);
        if self.chem_b_buf.is_none() || self.chem_b_cap < chem_b_bytes {
            self.chem_b_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("color-chem-b"),
                size: chem_b_bytes as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }));
            self.chem_b_cap = chem_b_bytes;
            reallocated = true;
        }
        let chem_atomic_bytes = (4 * chem_plane_len * std::mem::size_of::<u32>()).max(64);
        if self.chem_atomic_buf.is_none() || self.chem_atomic_cap < chem_atomic_bytes {
            self.chem_atomic_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("color-chem-atomic"),
                size: chem_atomic_bytes as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }));
            self.chem_atomic_cap = chem_atomic_bytes;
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
        scene_plane_len: usize,
        out_len: usize,
        grid_len: usize,
        need_density_staging: bool,
    ) {
        let mut slot_reallocated = false;
        let slot = &mut self.slots[slot_idx];

        while slot.uniform_buffers.len() < n_sublayers {
            let idx = slot.uniform_buffers.len();
            let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("color-slot-{slot_idx}-u-{idx}")),
                size: std::mem::size_of::<ColorTileUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            slot.uniform_buffers.push(buf);
            slot_reallocated = true;
        }

        let scene_bytes = (3 * scene_plane_len * std::mem::size_of::<f32>()).max(64);
        if slot.scene_buf.is_none() || slot.scene_cap < scene_bytes {
            slot.scene_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("color-slot-{slot_idx}-scene")),
                size: scene_bytes as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            slot.scene_cap = scene_bytes;
            slot_reallocated = true;
        }

        let readout_bytes = (3 * out_len * std::mem::size_of::<f32>()).max(64);
        if slot.out_readout_buf.is_none() || slot.out_readout_cap < readout_bytes {
            slot.out_readout_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("color-slot-{slot_idx}-out")),
                size: readout_bytes as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
            slot.out_readout_cap = readout_bytes;
            slot_reallocated = true;
        }

        if slot.staging_readout_buf.is_none() || slot.staging_readout_cap < readout_bytes {
            slot.staging_readout_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("color-slot-{slot_idx}-staging-out")),
                size: readout_bytes as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            slot.staging_readout_cap = readout_bytes;
        }

        if need_density_staging {
            let density_bytes = (3 * grid_len * std::mem::size_of::<f32>()).max(64);
            if slot.staging_density_buf.is_none() || slot.staging_density_cap < density_bytes {
                slot.staging_density_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("color-slot-{slot_idx}-staging-od")),
                    size: density_bytes as u64,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
                slot.staging_density_cap = density_bytes;
            }
        }

        if self.profile_timing && self.gpu_timestamps_supported {
            let max_passes = (wgpu::QUERY_SET_MAX_QUERIES as usize) / 2;
            let needed_passes = (20 + 4 * n_sublayers).min(max_passes);
            if slot.query_set.is_none() || slot.query_cap_passes < needed_passes {
                let query_count = (needed_passes * 2) as u32;
                let query_bytes = (query_count as u64) * 8;
                slot.query_set = Some(self.device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some(&format!("color-slot-{slot_idx}-ts-queries")),
                    ty: wgpu::QueryType::Timestamp,
                    count: query_count,
                }));
                slot.query_resolve_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("color-slot-{slot_idx}-ts-resolve")),
                    size: query_bytes,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }));
                slot.query_staging_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("color-slot-{slot_idx}-ts-staging")),
                    size: query_bytes,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
                slot.query_cap_passes = needed_passes;
            }
        }

        if slot_reallocated
            || slot.bind_group_gen != self.shared_buf_gen
            || slot.bind_groups.len() < n_sublayers
            || slot.chem_bind_groups.len() < n_sublayers
        {
            let scene_buf = slot.scene_buf.as_ref().expect("slot scene buf");
            let od_buf = self.optical_density_buf.as_ref().expect("od buf");
            let counts_buf = self.cell_counts_buf.as_ref().expect("counts buf");
            let crystals_buf = self.cell_crystals_buf.as_ref().expect("crystals buf");
            let chem_a = self.chem_a_buf.as_ref().expect("chem a buf");
            let chem_b = self.chem_b_buf.as_ref().expect("chem b buf");
            let chem_atomic = self.chem_atomic_buf.as_ref().expect("chem atomic buf");
            let readout_buf = slot.out_readout_buf.as_ref().expect("readout buf");
            let screening_buf = self.screening_od_buf.as_ref().expect("screening buf");

            slot.bind_groups.clear();
            slot.chem_bind_groups.clear();
            for idx in 0..n_sublayers {
                slot.bind_groups.push(self.device.create_bind_group(
                    &wgpu::BindGroupDescriptor {
                        label: Some(&format!("color-slot-{slot_idx}-bg-{idx}")),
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
                                resource: chem_a.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 6,
                                resource: chem_b.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 7,
                                resource: readout_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 8,
                                resource: screening_buf.as_entire_binding(),
                            },
                        ],
                    },
                ));
                slot.chem_bind_groups.push(self.device.create_bind_group(
                    &wgpu::BindGroupDescriptor {
                        label: Some(&format!("color-slot-{slot_idx}-chem-bg-{idx}")),
                        layout: &self.chem_bind_group_layout,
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
                                binding: 5,
                                resource: chem_a.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 8,
                                resource: screening_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 9,
                                resource: chem_atomic.as_entire_binding(),
                            },
                        ],
                    },
                ));
            }
            slot.bind_group_gen = self.shared_buf_gen;
        }
    }

    fn submit_tile_to_slot(&mut self, desc: ColorJobDesc<'_>) -> Result<InFlightColorTile> {
        let t_prep = self.profile_timing.then(Instant::now);
        let ColorJobDesc {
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
            let u = ColorTileUniforms::for_sublayer(
                tile,
                scene,
                profile,
                idx as u32,
                sub,
                exposure_scale,
                seed,
            );
            let n_cells = (u.cell_grid_w as usize) * (u.cell_grid_h as usize);
            max_cells = max_cells.max(n_cells);
            let cell_area = sub.cell_size_um * sub.cell_size_um;
            estimated_crystals += ((n_cells as f64)
                * (sub.density_per_um2 as f64)
                * (cell_area as f64))
                .round() as u64;
            uniforms.push(u);
        }

        let slice = compute_color_tile_slice(&uniforms, scene);
        for u in &mut uniforms {
            *u = u.with_scene_slice(slice);
        }

        let u0 = uniforms[0];
        let chem_plane_len = (u0.chem_w as usize) * (u0.chem_h as usize);
        let scene_plane_len = (slice.width as usize) * (slice.height as usize);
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
            scene_plane_len,
            out_len,
            grid_len,
            tile.return_micron_density,
        );
        self.update_peak_gpu_bytes();
        if self.profile_timing {
            self.update_memory_breakdown();
        }

        let slot = &mut self.slots[slot_idx];
        slot.scene_pack.clear();
        slot.scene_pack.reserve(3 * scene_plane_len);
        let sw = scene.width as usize;
        for plane in [&scene.r, &scene.g, &scene.b] {
            for sy in slice.offset_y..(slice.offset_y + slice.height) {
                let start = (sy as usize) * sw + (slice.offset_x as usize);
                slot.scene_pack
                    .extend_from_slice(&plane[start..start + (slice.width as usize)]);
            }
        }

        let scene_buf = slot.scene_buf.as_ref().expect("slot scene buf");
        self.queue
            .write_buffer(scene_buf, 0, bytemuck::cast_slice(&slot.scene_pack));
        for (idx, u) in uniforms.iter().enumerate() {
            self.queue
                .write_buffer(&slot.uniform_buffers[idx], 0, bytemuck::bytes_of(u));
        }

        if let Some(t0) = t_prep {
            self.timing.host_prep_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }
        let t_encode = self.profile_timing.then(Instant::now);

        let od_buf = self.optical_density_buf.as_ref().expect("od buf");
        let readout_buf = slot.out_readout_buf.as_ref().expect("readout buf");
        let staging_readout = slot.staging_readout_buf.as_ref().expect("staging readout");
        let collect_ts = self.profile_timing && self.gpu_timestamps_supported;
        let query_set = collect_ts.then(|| slot.query_set.as_ref().expect("query set"));
        let query_cap_passes = slot.query_cap_passes;
        let mut pass_labels: Vec<&'static str> = if collect_ts {
            Vec::with_capacity(20 + 4 * n_sublayers)
        } else {
            Vec::new()
        };

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("color-tile-encoder"),
            });

        macro_rules! ts_writes {
            ($label:expr) => {
                if let Some(qs) = query_set
                    && pass_labels.len() < query_cap_passes
                {
                    let idx = pass_labels.len() as u32;
                    pass_labels.push($label);
                    Some(wgpu::ComputePassTimestampWrites {
                        query_set: qs,
                        beginning_of_pass_write_index: Some(idx * 2),
                        end_of_pass_write_index: Some(idx * 2 + 1),
                    })
                } else {
                    None
                }
            };
        }

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("clear_density"),
                timestamp_writes: ts_writes!("clear_density"),
            });
            pass.set_pipeline(&self.clear_density_pipeline);
            pass.set_bind_group(0, &slot.bind_groups[0], &[]);
            pass.dispatch_workgroups(tile.grid_w.div_ceil(8), tile.grid_h.div_ceil(8), 1);
        }

        if u0.chem_enabled != 0 {
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("clear_chem"),
                    timestamp_writes: ts_writes!("clear_chem"),
                });
                pass.set_pipeline(&self.clear_chem_pipeline);
                pass.set_bind_group(0, &slot.chem_bind_groups[0], &[]);
                pass.dispatch_workgroups(u0.chem_w.div_ceil(8), u0.chem_h.div_ceil(8), 1);
            }
            if u0.discrete_chem != 0 {
                for (idx, u) in uniforms.iter().enumerate() {
                    {
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("expose_cells_for_chem"),
                            timestamp_writes: ts_writes!("expose_cells_for_chem"),
                        });
                        pass.set_pipeline(&self.expose_chem_pipeline);
                        pass.set_bind_group(0, &slot.chem_bind_groups[idx], &[]);
                        pass.dispatch_workgroups(
                            u.chem_cell_grid_w.div_ceil(8),
                            u.chem_cell_grid_h.div_ceil(8),
                            1,
                        );
                    }
                    if u.unexposed_shielding_od > 0.0 && idx + 1 < uniforms.len() {
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("flush_chem_screening"),
                            timestamp_writes: ts_writes!("flush_chem_screening"),
                        });
                        pass.set_pipeline(&self.flush_chem_screening_pipeline);
                        pass.set_bind_group(0, &slot.chem_bind_groups[idx], &[]);
                        pass.dispatch_workgroups(
                            u0.chem_w.div_ceil(8),
                            u0.chem_h.div_ceil(8),
                            1,
                        );
                    }
                }
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("finalize_chem_atomic"),
                        timestamp_writes: ts_writes!("finalize_chem_atomic"),
                    });
                    pass.set_pipeline(&self.finalize_chem_atomic_pipeline);
                    pass.set_bind_group(0, &slot.chem_bind_groups[0], &[]);
                    pass.dispatch_workgroups(u0.chem_w.div_ceil(8), u0.chem_h.div_ceil(8), 1);
                }
            } else {
                for idx in 0..n_sublayers {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("accumulate_chem_sublayer"),
                        timestamp_writes: ts_writes!("accumulate_chem_sublayer"),
                    });
                    pass.set_pipeline(&self.accum_chem_pipeline);
                    pass.set_bind_group(0, &slot.bind_groups[idx], &[]);
                    pass.dispatch_workgroups(u0.chem_w.div_ceil(8), u0.chem_h.div_ceil(8), 1);
                }
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("diffuse_chem_h"),
                    timestamp_writes: ts_writes!("diffuse_chem_h"),
                });
                pass.set_pipeline(&self.diffuse_h_pipeline);
                pass.set_bind_group(0, &slot.bind_groups[0], &[]);
                pass.dispatch_workgroups(u0.chem_w.div_ceil(8), u0.chem_h.div_ceil(8), 3);
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("diffuse_chem_v_and_dir"),
                    timestamp_writes: ts_writes!("diffuse_chem_v_and_dir"),
                });
                pass.set_pipeline(&self.diffuse_v_dir_pipeline);
                pass.set_bind_group(0, &slot.bind_groups[0], &[]);
                pass.dispatch_workgroups(u0.chem_w.div_ceil(8), u0.chem_h.div_ceil(8), 1);
            }
        }

        for (idx, u) in uniforms.iter().enumerate() {
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("generate_and_expose_cells"),
                    timestamp_writes: ts_writes!("generate_and_expose_cells"),
                });
                pass.set_pipeline(&self.gen_pipeline);
                pass.set_bind_group(0, &slot.bind_groups[idx], &[]);
                pass.dispatch_workgroups(u.cell_grid_w.div_ceil(8), u.cell_grid_h.div_ceil(8), 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("accumulate_sublayer_dye"),
                    timestamp_writes: ts_writes!("accumulate_sublayer_dye"),
                });
                pass.set_pipeline(&self.accum_dye_pipeline);
                pass.set_bind_group(0, &slot.bind_groups[idx], &[]);
                pass.dispatch_workgroups(tile.grid_w.div_ceil(8), tile.grid_h.div_ceil(8), 1);
            }
        }

        for layer in 0u32..3u32 {
            if let Some((idx, _)) = uniforms
                .iter()
                .enumerate()
                .find(|(_, u)| u.color_layer == layer && u.dye_diff_sigma_um > 1e-4)
            {
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("diffuse_dye_h"),
                        timestamp_writes: ts_writes!("diffuse_dye_h"),
                    });
                    pass.set_pipeline(&self.diffuse_dye_h_pipeline);
                    pass.set_bind_group(0, &slot.bind_groups[idx], &[]);
                    pass.dispatch_workgroups(tile.grid_w.div_ceil(8), tile.grid_h.div_ceil(8), 1);
                }
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("diffuse_dye_v"),
                        timestamp_writes: ts_writes!("diffuse_dye_v"),
                    });
                    pass.set_pipeline(&self.diffuse_dye_v_pipeline);
                    pass.set_bind_group(0, &slot.bind_groups[idx], &[]);
                    pass.dispatch_workgroups(tile.grid_w.div_ceil(8), tile.grid_h.div_ceil(8), 1);
                }
            }
        }

        if u0.mask_enabled != 0 && u0.readout_mode == 0 {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("resolve_dye_and_mask"),
                timestamp_writes: ts_writes!("resolve_dye_and_mask"),
            });
            pass.set_pipeline(&self.resolve_mask_pipeline);
            pass.set_bind_group(0, &slot.bind_groups[0], &[]);
            pass.dispatch_workgroups(tile.grid_w.div_ceil(8), tile.grid_h.div_ceil(8), 1);
        }

        if tile.return_micron_density {
            let staging_density = slot.staging_density_buf.as_ref().expect("staging density");
            encoder.copy_buffer_to_buffer(
                od_buf,
                0,
                staging_density,
                0,
                (3 * grid_len * std::mem::size_of::<f32>()) as u64,
            );
        }

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("density_to_transmittance"),
                timestamp_writes: ts_writes!("density_to_transmittance"),
            });
            pass.set_pipeline(&self.transmittance_pipeline);
            pass.set_bind_group(0, &slot.bind_groups[0], &[]);
            pass.dispatch_workgroups(tile.grid_w.div_ceil(8), tile.grid_h.div_ceil(8), 1);
        }

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("readout_scanner_psf"),
                timestamp_writes: ts_writes!("readout_scanner_psf"),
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
            (3 * out_len * std::mem::size_of::<f32>()) as u64,
        );

        let ts_bytes = (pass_labels.len() * 2 * std::mem::size_of::<u64>()) as u64;
        if let Some(qs) = query_set
            && !pass_labels.is_empty()
        {
            let resolve_buf = slot.query_resolve_buf.as_ref().expect("query resolve buf");
            let staging_ts = slot.query_staging_buf.as_ref().expect("query staging buf");
            encoder.resolve_query_set(qs, 0..(pass_labels.len() * 2) as u32, resolve_buf, 0);
            encoder.copy_buffer_to_buffer(resolve_buf, 0, staging_ts, 0, ts_bytes);
        }

        let sub_idx = self.queue.submit(std::iter::once(encoder.finish()));

        let (readout_tx, readout_rx) = mpsc::channel();
        let readout_bytes = (3 * out_len * std::mem::size_of::<f32>()) as u64;
        staging_readout
            .slice(0..readout_bytes)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = readout_tx.send(res);
            });

        let density_rx = if tile.return_micron_density {
            let (tx, rx) = mpsc::channel();
            let staging_density = slot.staging_density_buf.as_ref().expect("staging density");
            let density_bytes = (3 * grid_len * std::mem::size_of::<f32>()) as u64;
            staging_density
                .slice(0..density_bytes)
                .map_async(wgpu::MapMode::Read, move |res| {
                    let _ = tx.send(res);
                });
            Some(rx)
        } else {
            None
        };

        let timestamp_rx = if !pass_labels.is_empty() {
            let (tx, rx) = mpsc::channel();
            let staging_ts = slot.query_staging_buf.as_ref().expect("query staging buf");
            staging_ts
                .slice(0..ts_bytes)
                .map_async(wgpu::MapMode::Read, move |res| {
                    let _ = tx.send(res);
                });
            Some(rx)
        } else {
            None
        };

        if let Some(t0) = t_encode {
            self.timing.host_encode_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }

        Ok(InFlightColorTile {
            slot_idx,
            tile_idx,
            sub_idx,
            out_len,
            grid_len,
            estimated_crystals,
            readout_rx,
            density_rx,
            timestamp_rx,
            pass_labels,
        })
    }

    fn complete_in_flight(&mut self, job: InFlightColorTile) -> Result<ColorTileResult> {
        let t_wait = self.profile_timing.then(Instant::now);
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: job.sub_idx,
                timeout: None,
            })
            .map_err(|e| anyhow!("wgpu device poll failed: {e:?}"))?;

        job.readout_rx
            .recv()
            .context("color readout staging map channel closed")?
            .map_err(|e| anyhow!("failed to map color readout staging buffer: {e:?}"))?;

        let readout_transmittance: Vec<[f32; 3]>;
        let micron_density: Option<Vec<[f32; 3]>>;
        let mut ts_data: Option<Vec<u64>> = None;
        {
            let slot = &self.slots[job.slot_idx];
            let staging_readout = slot.staging_readout_buf.as_ref().expect("staging readout");
            let readout_bytes = (3 * job.out_len * std::mem::size_of::<f32>()) as u64;
            let readout_slice = staging_readout.slice(0..readout_bytes);
            let readout_view = readout_slice
                .get_mapped_range()
                .map_err(|e| anyhow!("failed to read mapped color readout buffer: {e:?}"))?;
            readout_transmittance = bytemuck::cast_slice(&readout_view).to_vec();
            drop(readout_view);
            staging_readout.unmap();

            micron_density = if let Some(rx) = job.density_rx {
                rx.recv()
                    .context("color density staging map channel closed")?
                    .map_err(|e| anyhow!("failed to map color density staging buffer: {e:?}"))?;
                let staging_density = slot.staging_density_buf.as_ref().expect("staging density");
                let density_bytes = (3 * job.grid_len * std::mem::size_of::<f32>()) as u64;
                let density_slice = staging_density.slice(0..density_bytes);
                let density_view = density_slice
                    .get_mapped_range()
                    .map_err(|e| anyhow!("failed to read mapped color density buffer: {e:?}"))?;
                let planar: &[f32] = bytemuck::cast_slice(&density_view);
                let n = job.grid_len;
                let mut vals = Vec::with_capacity(n);
                for i in 0..n {
                    vals.push([planar[i], planar[n + i], planar[2 * n + i]]);
                }
                drop(density_view);
                staging_density.unmap();
                Some(vals)
            } else {
                None
            };

            if let Some(rx) = job.timestamp_rx {
                rx.recv()
                    .context("color timestamp staging map channel closed")?
                    .map_err(|e| anyhow!("failed to map color timestamp staging buffer: {e:?}"))?;
                let staging_ts = slot.query_staging_buf.as_ref().expect("query staging buf");
                let ts_bytes = (job.pass_labels.len() * 2 * std::mem::size_of::<u64>()) as u64;
                let ts_slice = staging_ts.slice(0..ts_bytes);
                let ts_view = ts_slice
                    .get_mapped_range()
                    .map_err(|e| anyhow!("failed to read mapped color timestamp buffer: {e:?}"))?;
                ts_data = Some(bytemuck::cast_slice(&ts_view).to_vec());
                drop(ts_view);
                staging_ts.unmap();
            }
        }

        if let Some(ts) = ts_data {
            let period_ms = self.timestamp_period_ns * 1e-6;
            for (i, &label) in job.pass_labels.iter().enumerate() {
                let dt_ticks = ts[2 * i + 1].saturating_sub(ts[2 * i]);
                self.record_gpu_pass(label, (dt_ticks as f64) * period_ms);
            }
        }
        if self.profile_timing {
            self.timing.tiles += 1;
            if let Some(t0) = t_wait {
                self.timing.host_wait_ms += t0.elapsed().as_secs_f64() * 1000.0;
            }
        }

        Ok(ColorTileResult {
            readout_transmittance,
            micron_density,
            estimated_crystals: job.estimated_crystals,
        })
    }
}

impl ColorFilmTileEngine for ColorWgpuTileEngine {
    fn name(&self) -> &'static str {
        "wgpu-color"
    }

    fn peak_gpu_memory_bytes(&self) -> usize {
        self.peak_gpu_bytes
    }

    fn set_profile_timing(&mut self, enabled: bool) {
        self.profile_timing = enabled;
    }

    fn timing_summary(&self) -> Option<EngineTimingSummary> {
        self.profile_timing.then(|| self.timing.clone())
    }

    fn simulate_tile(
        &mut self,
        scene: &RgbIrradianceField,
        profile: &FilmProfile,
        tile: &TileSpec,
        exposure_scale: f32,
        seed: u32,
    ) -> Result<ColorTileResult> {
        if self.profile_timing {
            self.reset_timing();
        }
        let job = self.submit_tile_to_slot(ColorJobDesc {
            slot_idx: 0,
            tile_idx: 0,
            scene,
            profile,
            tile,
            exposure_scale,
            seed,
        })?;
        let res = self.complete_in_flight(job)?;
        if self.profile_timing {
            self.update_memory_breakdown();
        }
        Ok(res)
    }

    fn simulate_tiles(
        &mut self,
        scene: &RgbIrradianceField,
        profile: &FilmProfile,
        tiles: &[TileSpec],
        exposure_scale: f32,
        seed: u32,
        on_tile: &mut dyn FnMut(usize, &TileSpec, ColorTileResult),
    ) -> Result<()> {
        if self.profile_timing {
            self.reset_timing();
        }
        if tiles.is_empty() {
            return Ok(());
        }

        let mut max_grid_len = 1usize;
        let mut max_out_len = 1usize;
        let mut max_cells = 1usize;
        let mut max_chem_len = 1usize;
        let mut max_scene_plane_len = 1usize;
        let mut any_return_density = false;
        let mut tile_uniforms = Vec::with_capacity(profile.sublayers.len());

        for tile in tiles {
            max_grid_len = max_grid_len.max((tile.grid_w as usize) * (tile.grid_h as usize));
            max_out_len = max_out_len.max((tile.out_w as usize) * (tile.out_h as usize));
            any_return_density |= tile.return_micron_density;
            tile_uniforms.clear();
            for (idx, sub) in profile.sublayers.iter().enumerate() {
                let u = ColorTileUniforms::for_sublayer(
                    tile,
                    scene,
                    profile,
                    idx as u32,
                    sub,
                    exposure_scale,
                    seed,
                );
                let n_cells = (u.cell_grid_w as usize) * (u.cell_grid_h as usize);
                max_cells = max_cells.max(n_cells);
                max_chem_len = max_chem_len.max((u.chem_w as usize) * (u.chem_h as usize));
                tile_uniforms.push(u);
            }
            let slice = compute_color_tile_slice(&tile_uniforms, scene);
            max_scene_plane_len =
                max_scene_plane_len.max((slice.width as usize) * (slice.height as usize));
        }

        let n_sublayers = profile.sublayers.len();
        self.ensure_shared_buffers(max_grid_len, max_cells, max_chem_len, any_return_density);
        for slot_idx in 0..SLOT_COUNT {
            self.ensure_slot_buffers(
                slot_idx,
                n_sublayers,
                max_scene_plane_len,
                max_out_len,
                max_grid_len,
                any_return_density,
            );
        }
        self.update_peak_gpu_bytes();
        if self.profile_timing {
            self.update_memory_breakdown();
        }

        let mut pending: VecDeque<InFlightColorTile> = VecDeque::with_capacity(SLOT_COUNT);
        for (tile_idx, tile) in tiles.iter().enumerate() {
            if pending.len() == SLOT_COUNT {
                let done = pending.pop_front().expect("non-empty pending queue");
                let res = self.complete_in_flight(done)?;
                on_tile(tile_idx - SLOT_COUNT, &tiles[tile_idx - SLOT_COUNT], res);
            }
            let slot_idx = tile_idx % SLOT_COUNT;
            let job = self.submit_tile_to_slot(ColorJobDesc {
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
