pub mod color;
pub mod color_cpu;
pub mod color_wgpu;
pub mod cpu;
pub mod wgpu_engine;

use crate::rng::MAX_PEAK_DENSITY;
use anyhow::Result;
use bytemuck::{Pod, Zeroable};

use crate::profile::{FilmProfile, SublayerProfile};
use crate::scene::IrradianceField;

/// Maximum crystals stored per spatial cell so GPU cell buffers stay bounded.
pub const MAX_CRYSTALS_PER_CELL: u32 = 16;

/// Physical specification for a single overlapping simulation tile.
#[derive(Debug, Clone)]
pub struct TileSpec {
    /// Output image x-offset (pixels) owned by this tile.
    pub out_x0: u32,
    /// Output image y-offset (pixels) owned by this tile.
    pub out_y0: u32,
    /// Output image width (pixels) owned by this tile.
    pub out_w: u32,
    /// Output image height (pixels) owned by this tile.
    pub out_h: u32,
    /// Physical x coordinate (um) of output pixel `(0, 0)`'s top-left corner.
    pub out_origin_x_um: f32,
    /// Physical y coordinate (um) of output pixel `(0, 0)`'s top-left corner.
    pub out_origin_y_um: f32,
    /// Output pixel pitch in micrometers.
    pub out_pixel_um: f32,
    /// Micron optical density grid top-left x coordinate (snapped to `texel_um`).
    pub grid_origin_x_um: f32,
    /// Micron optical density grid top-left y coordinate (snapped to `texel_um`).
    pub grid_origin_y_um: f32,
    /// Micron optical density grid texel pitch in micrometers.
    pub texel_um: f32,
    /// Micron optical density grid width in texels.
    pub grid_w: u32,
    /// Micron optical density grid height in texels.
    pub grid_h: u32,
    /// Whether to return the full micron optical density buffer (used for parity tests).
    pub return_micron_density: bool,
}

/// Output from simulating a single tile.
#[derive(Debug, Clone)]
pub struct TileResult {
    /// Linear negative transmittance integrated through the scanner PSF (`out_w * out_h`).
    pub readout_transmittance: Vec<f32>,
    /// Optional micron-resolution optical density grid (`grid_w * grid_h`).
    pub micron_density: Option<Vec<f32>>,
    /// Estimated total silver halide crystals evaluated across all sublayers in this tile.
    pub estimated_crystals: u64,
}

/// Sub-rectangle of the full irradiance field uploaded per tile to stay well under GPU buffer limits.
#[derive(Debug, Clone, Copy)]
pub struct SceneSlice {
    pub offset_x: u32,
    pub offset_y: u32,
    pub width: u32,
    pub height: u32,
}

/// Computes the exact pixel sub-rectangle of `scene_w x scene_h` needed to bilinearly sample
/// any physical coordinate inside `[min_x_um, max_x_um] x [min_y_um, max_y_um]`.
pub fn compute_scene_slice(
    bounds_um: [f32; 4], // [min_x_um, max_x_um, min_y_um, max_y_um]
    frame_w_um: f32,
    frame_h_um: f32,
    scene_w: u32,
    scene_h: u32,
) -> SceneSlice {
    let [min_x_um, max_x_um, min_y_um, max_y_um] = bounds_um;
    let wf = scene_w as f32;
    let hf = scene_h as f32;
    let max_x_idx = (scene_w - 1) as f32;
    let max_y_idx = (scene_h - 1) as f32;

    let u_min = ((min_x_um / frame_w_um) * wf - 0.5).clamp(0.0, max_x_idx);
    let u_max = ((max_x_um / frame_w_um) * wf - 0.5).clamp(0.0, max_x_idx);
    let v_min = ((min_y_um / frame_h_um) * hf - 0.5).clamp(0.0, max_y_idx);
    let v_max = ((max_y_um / frame_h_um) * hf - 0.5).clamp(0.0, max_y_idx);

    let offset_x = (u_min.floor() as u32).saturating_sub(1);
    let max_ix = ((u_max.floor() as u32) + 2).min(scene_w - 1);
    let offset_y = (v_min.floor() as u32).saturating_sub(1);
    let max_iy = ((v_max.floor() as u32) + 2).min(scene_h - 1);

    SceneSlice {
        offset_x,
        offset_y,
        width: (max_ix - offset_x + 1).max(1),
        height: (max_iy - offset_y + 1).max(1),
    }
}

/// Scalar-only uniform buffer shared verbatim between Rust and `src/shaders/bw_tile.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct TileUniforms {
    pub grid_origin_x_um: f32,
    pub grid_origin_y_um: f32,
    pub texel_um: f32,
    pub base_d_min: f32,

    pub grid_w: u32,
    pub grid_h: u32,
    pub scene_w: u32,
    pub scene_h: u32,

    pub frame_w_um: f32,
    pub frame_h_um: f32,
    pub exposure_scale: f32,
    pub seed: u32,

    pub sublayer_index: u32,
    pub cell_origin_x: i32,
    pub cell_origin_y: i32,
    pub cell_grid_w: u32,

    pub cell_grid_h: u32,
    pub cell_size_um: f32,
    pub density_per_um2: f32,
    pub radius_median_um: f32,

    pub radius_sigma_ln: f32,
    pub clump_radius_scale: f32,
    pub quantum_efficiency: f32,
    pub sensitivity_gain: f32,

    pub activation_threshold: u32,
    pub fog_probability: f32,
    pub peak_density: f32,
    pub out_origin_x_um: f32,

    pub out_origin_y_um: f32,
    pub out_pixel_um: f32,
    pub out_w: u32,
    pub out_h: u32,

    pub scanner_psf_sigma_um: f32,
    pub callier_q: f32,
    pub scene_offset_x: u32,
    pub scene_offset_y: u32,

    pub scene_slice_w: u32,
    pub scene_slice_h: u32,
    pub unexposed_shielding_od: f32,
    pub screening_enabled: u32,

    pub cell_grid_offset_x_um: f32,
    pub cell_grid_offset_y_um: f32,
    pub exposure_time_s: f32,
    pub reciprocity_i_opt: f32,

    pub reciprocity_lirf_exp: f32,
    pub reciprocity_hirf_exp: f32,
    pub callier_saturation: f32,
    pub packing_exclusion: f32,

    pub solarization_threshold: f32,
    pub solarization_strength: f32,
    pub chem_origin_x_um: f32,
    pub chem_origin_y_um: f32,

    pub chem_bin_um: f32,
    pub chem_w: u32,
    pub chem_h: u32,
    pub chem_enabled: u32,

    pub dir_diffusion_sigma_um: f32,
    pub exhaustion_strength: f32,
    pub chem_cell_origin_x: i32,
    pub chem_cell_origin_y: i32,

    pub chem_cell_grid_w: u32,
    pub chem_cell_grid_h: u32,
    pub chem_cell_grid_offset_x_um: f32,
    pub chem_cell_grid_offset_y_um: f32,

    pub grain_clumping: f32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

const _: () = {
    assert!(std::mem::size_of::<TileUniforms>() == 272);
    assert!(std::mem::size_of::<TileUniforms>().is_multiple_of(16));
    assert!(std::mem::offset_of!(TileUniforms, grid_w) == 16);
    assert!(std::mem::offset_of!(TileUniforms, sublayer_index) == 48);
    assert!(std::mem::offset_of!(TileUniforms, activation_threshold) == 96);
    assert!(std::mem::offset_of!(TileUniforms, scanner_psf_sigma_um) == 128);
    assert!(std::mem::offset_of!(TileUniforms, scene_slice_w) == 144);
    assert!(std::mem::offset_of!(TileUniforms, unexposed_shielding_od) == 152);
    assert!(std::mem::offset_of!(TileUniforms, cell_grid_offset_x_um) == 160);
    assert!(std::mem::offset_of!(TileUniforms, exposure_time_s) == 168);
    assert!(std::mem::offset_of!(TileUniforms, reciprocity_lirf_exp) == 176);
    assert!(std::mem::offset_of!(TileUniforms, callier_saturation) == 184);
    assert!(std::mem::offset_of!(TileUniforms, packing_exclusion) == 188);
    assert!(std::mem::offset_of!(TileUniforms, solarization_threshold) == 192);
    assert!(std::mem::offset_of!(TileUniforms, chem_origin_x_um) == 200);
    assert!(std::mem::offset_of!(TileUniforms, chem_cell_origin_x) == 232);
    assert!(std::mem::offset_of!(TileUniforms, chem_cell_grid_offset_x_um) == 248);
    assert!(std::mem::offset_of!(TileUniforms, grain_clumping) == 256);
};

impl TileUniforms {
    /// Builds the uniform struct for a specific tile and sublayer, returning `(uniforms, cell_grid_w, cell_grid_h)`.
    pub fn for_sublayer(
        tile: &TileSpec,
        scene: &IrradianceField,
        profile: &FilmProfile,
        sublayer_index: u32,
        sublayer: &SublayerProfile,
        exposure_scale: f32,
        seed: u32,
    ) -> Self {
        let min_x_um = tile.grid_origin_x_um;
        let max_x_um = tile.grid_origin_x_um + ((tile.grid_w as f32) - 0.5) * tile.texel_um;
        let min_y_um = tile.grid_origin_y_um;
        let max_y_um = tile.grid_origin_y_um + ((tile.grid_h as f32) - 0.5) * tile.texel_um;

        let cell_origin_x = (min_x_um / sublayer.cell_size_um).floor() as i32 - 1;
        let cell_max_x = (max_x_um / sublayer.cell_size_um).floor() as i32 + 1;
        let cell_origin_y = (min_y_um / sublayer.cell_size_um).floor() as i32 - 1;
        let cell_max_y = (max_y_um / sublayer.cell_size_um).floor() as i32 + 1;

        let cell_grid_w = (cell_max_x - cell_origin_x + 1).max(1) as u32;
        let cell_grid_h = (cell_max_y - cell_origin_y + 1).max(1) as u32;

        let screening_enabled = u32::from(
            profile.sublayers[..(sublayer_index as usize)]
                .iter()
                .any(|s| s.unexposed_shielding_od > 0.0),
        );
        let cell_grid_offset_x_um = ((cell_origin_x as f64) * (sublayer.cell_size_um as f64)
            - (tile.grid_origin_x_um as f64)) as f32;
        let cell_grid_offset_y_um = ((cell_origin_y as f64) * (sublayer.cell_size_um as f64)
            - (tile.grid_origin_y_um as f64)) as f32;

        let exposure_time_s = if profile.reciprocity.enabled {
            profile.reciprocity.exposure_time_s.unwrap_or(0.0)
        } else {
            0.0
        };

        let push = profile.chemistry.push_stops;
        let sensitivity_gain = if push != 0.0 {
            sublayer.sensitivity_gain * (0.35 * push).exp2()
        } else {
            sublayer.sensitivity_gain
        };
        let peak_density = if push != 0.0 {
            (sublayer.peak_density * (1.0 + 0.18 * push).clamp(0.45, 2.0)).min(MAX_PEAK_DENSITY)
        } else {
            sublayer.peak_density
        };
        let clump_radius_scale = if push != 0.0 {
            sublayer.clump_radius_scale * (1.0 + 0.09 * push).clamp(0.75, 1.5)
        } else {
            sublayer.clump_radius_scale
        };
        let fog_probability = if push != 0.0 {
            (sublayer.fog_probability * (0.45 * push).exp()).clamp(0.0, 0.25)
        } else {
            sublayer.fog_probability
        };

        let chem_bin_um = profile.chemistry.chem_bin_um;
        let chem_margin_um = (3.5 * profile.chemistry.dir_diffusion_sigma_um).ceil() + 8.0;
        let chem_ix0 = ((min_x_um - chem_margin_um) / chem_bin_um).floor() as i32;
        let chem_ix1 = ((max_x_um + chem_margin_um) / chem_bin_um).ceil() as i32;
        let chem_iy0 = ((min_y_um - chem_margin_um) / chem_bin_um).floor() as i32;
        let chem_iy1 = ((max_y_um + chem_margin_um) / chem_bin_um).ceil() as i32;

        let chem_origin_x_um = (chem_ix0 as f32) * chem_bin_um;
        let chem_origin_y_um = (chem_iy0 as f32) * chem_bin_um;
        let chem_w = (chem_ix1 - chem_ix0).max(1) as u32;
        let chem_h = (chem_iy1 - chem_iy0).max(1) as u32;

        let chem_max_x_um = chem_origin_x_um + (chem_w as f32) * chem_bin_um;
        let chem_max_y_um = chem_origin_y_um + (chem_h as f32) * chem_bin_um;
        let chem_cell_origin_x = (chem_origin_x_um / sublayer.cell_size_um).floor() as i32 - 1;
        let chem_cell_max_x = (chem_max_x_um / sublayer.cell_size_um).floor() as i32 + 1;
        let chem_cell_origin_y = (chem_origin_y_um / sublayer.cell_size_um).floor() as i32 - 1;
        let chem_cell_max_y = (chem_max_y_um / sublayer.cell_size_um).floor() as i32 + 1;
        let chem_cell_grid_w = (chem_cell_max_x - chem_cell_origin_x + 1).max(1) as u32;
        let chem_cell_grid_h = (chem_cell_max_y - chem_cell_origin_y + 1).max(1) as u32;
        let chem_cell_grid_offset_x_um = ((chem_cell_origin_x as f64)
            * (sublayer.cell_size_um as f64)
            - (chem_origin_x_um as f64)) as f32;
        let chem_cell_grid_offset_y_um = ((chem_cell_origin_y as f64)
            * (sublayer.cell_size_um as f64)
            - (chem_origin_y_um as f64)) as f32;

        let chem_enabled =
            u32::from(profile.chemistry.enabled && profile.chemistry.exhaustion_strength > 0.0);
        let tier_clump_weight = match sublayer_index % 3 {
            0 => 1.0f32,
            1 => 0.65,
            _ => 0.25,
        };

        Self {
            grid_origin_x_um: tile.grid_origin_x_um,
            grid_origin_y_um: tile.grid_origin_y_um,
            texel_um: tile.texel_um,
            base_d_min: profile.base_d_min,
            grid_w: tile.grid_w,
            grid_h: tile.grid_h,
            scene_w: scene.width,
            scene_h: scene.height,
            frame_w_um: scene.frame_w_um,
            frame_h_um: scene.frame_h_um,
            exposure_scale,
            seed,
            sublayer_index,
            cell_origin_x,
            cell_origin_y,
            cell_grid_w,
            cell_grid_h,
            cell_size_um: sublayer.cell_size_um,
            density_per_um2: sublayer.density_per_um2,
            radius_median_um: sublayer.radius_median_um,
            radius_sigma_ln: sublayer.radius_sigma_ln,
            clump_radius_scale,
            quantum_efficiency: sublayer.quantum_efficiency,
            sensitivity_gain,
            activation_threshold: sublayer.activation_threshold,
            fog_probability,
            peak_density,
            out_origin_x_um: tile.out_origin_x_um,
            out_origin_y_um: tile.out_origin_y_um,
            out_pixel_um: tile.out_pixel_um,
            out_w: tile.out_w,
            out_h: tile.out_h,
            scanner_psf_sigma_um: profile.scanner.psf_sigma_um,
            callier_q: profile.scanner.callier_q,
            scene_offset_x: 0,
            scene_offset_y: 0,
            scene_slice_w: scene.width,
            scene_slice_h: scene.height,
            unexposed_shielding_od: sublayer.unexposed_shielding_od,
            screening_enabled,
            cell_grid_offset_x_um,
            cell_grid_offset_y_um,
            exposure_time_s,
            reciprocity_i_opt: profile.reciprocity.optimal_flux,
            reciprocity_lirf_exp: profile.reciprocity.lirf_exponent,
            reciprocity_hirf_exp: profile.reciprocity.hirf_exponent,
            callier_saturation: profile.scanner.callier_saturation,
            packing_exclusion: profile.packing_exclusion,
            solarization_threshold: profile.reciprocity.solarization_threshold,
            solarization_strength: profile.reciprocity.solarization_strength,
            chem_origin_x_um,
            chem_origin_y_um,
            chem_bin_um,
            chem_w,
            chem_h,
            chem_enabled,
            dir_diffusion_sigma_um: profile.chemistry.dir_diffusion_sigma_um,
            exhaustion_strength: profile.chemistry.exhaustion_strength,
            chem_cell_origin_x,
            chem_cell_origin_y,
            chem_cell_grid_w,
            chem_cell_grid_h,
            chem_cell_grid_offset_x_um,
            chem_cell_grid_offset_y_um,
            grain_clumping: profile.chemistry.grain_clumping * tier_clump_weight,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        }
    }

    /// Stamps the active per-tile `SceneSlice` offsets and dimensions onto this uniform block.
    #[inline]
    pub fn with_scene_slice(mut self, slice: SceneSlice) -> Self {
        self.scene_offset_x = slice.offset_x;
        self.scene_offset_y = slice.offset_y;
        self.scene_slice_w = slice.width;
        self.scene_slice_h = slice.height;
        self
    }
}

/// Per-compute-pass GPU execution timing accumulated across a tiled render.
#[derive(Debug, Clone, Default)]
pub struct PassTiming {
    pub name: String,
    pub gpu_ms: f64,
    pub dispatches: u64,
}

/// Breakdown of peak GPU buffer allocations in bytes.
#[derive(Debug, Clone, Default)]
pub struct GpuMemoryBreakdown {
    pub optical_density_bytes: usize,
    pub cell_counts_bytes: usize,
    pub cell_crystals_bytes: usize,
    pub screening_od_bytes: usize,
    pub chem_bytes: usize,
    pub slot_buffers_bytes: usize,
}

/// Host and GPU timing telemetry collected during a tiled render pass.
#[derive(Debug, Clone, Default)]
pub struct EngineTimingSummary {
    pub gpu_timestamps_supported: bool,
    pub tiles: usize,
    pub host_prep_ms: f64,
    pub host_encode_ms: f64,
    pub host_wait_ms: f64,
    pub host_stitch_ms: f64,
    pub gpu_passes: Vec<PassTiming>,
    pub memory: Option<GpuMemoryBreakdown>,
}

/// Backend-agnostic tile simulator trait (WGPU Metal GPU vs CPU reference).
pub trait FilmTileEngine {
    /// Human-readable backend name.
    fn name(&self) -> &'static str;

    /// Peak GPU buffer footprint in bytes observed by this engine (0 for CPU).
    fn peak_gpu_memory_bytes(&self) -> usize {
        0
    }

    /// Enables or disables detailed per-tile and per-pass timing telemetry.
    fn set_profile_timing(&mut self, _enabled: bool) {}

    /// Returns accumulated timing telemetry from the most recent render, if enabled.
    fn timing_summary(&self) -> Option<EngineTimingSummary> {
        None
    }

    /// Simulates all sublayers for a single tile and returns integrated scanner transmittance.
    fn simulate_tile(
        &mut self,
        scene: &IrradianceField,
        profile: &FilmProfile,
        tile: &TileSpec,
        exposure_scale: f32,
        seed: u32,
    ) -> Result<TileResult>;

    /// Simulates a slice of tiles, allowing backends to pipeline execution across tiles.
    fn simulate_tiles(
        &mut self,
        scene: &IrradianceField,
        profile: &FilmProfile,
        tiles: &[TileSpec],
        exposure_scale: f32,
        seed: u32,
        on_tile: &mut dyn FnMut(usize, &TileSpec, TileResult),
    ) -> Result<()> {
        for (idx, tile) in tiles.iter().enumerate() {
            let res = self.simulate_tile(scene, profile, tile, exposure_scale, seed)?;
            on_tile(idx, tile, res);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_struct_layout() {
        assert_eq!(std::mem::size_of::<TileUniforms>(), 272);
        assert_eq!(std::mem::size_of::<TileUniforms>() % 16, 0);
        assert_eq!(std::mem::align_of::<TileUniforms>(), 4);
    }
}
