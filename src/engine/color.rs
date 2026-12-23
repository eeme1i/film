use std::f32::consts::LN_10;

use crate::rng::MAX_PEAK_DENSITY;
use anyhow::Result;
use bytemuck::{Pod, Zeroable};

use crate::engine::{EngineTimingSummary, SceneSlice, TileSpec};
use crate::profile::{FilmProfile, SublayerProfile};
use crate::scene::RgbIrradianceField;

/// Output from simulating a single 9-sublayer color negative tile.
#[derive(Debug, Clone)]
pub struct ColorTileResult {
    /// Integrated linear RGB negative transmittance (`out_w * out_h`).
    pub readout_transmittance: Vec<[f32; 3]>,
    /// Optional micron-resolution `[D_R, D_G, D_B]` optical density grid (`grid_w * grid_h`).
    pub micron_density: Option<Vec<[f32; 3]>>,
    /// Estimated total silver halide crystals evaluated across all 9 sublayers.
    pub estimated_crystals: u64,
}

/// Scalar-only uniform buffer shared verbatim between Rust and `src/shaders/color_tile.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct ColorTileUniforms {
    pub grid_origin_x_um: f32,
    pub grid_origin_y_um: f32,
    pub texel_um: f32,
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
    pub base_d_min_r: f32,
    pub base_d_min_g: f32,

    pub base_d_min_b: f32,
    pub color_layer: u32,
    pub spec_sens_r: f32,
    pub spec_sens_g: f32,

    pub spec_sens_b: f32,
    pub dye_r: f32,
    pub dye_g: f32,
    pub dye_b: f32,

    pub chem_origin_x_um: f32,
    pub chem_origin_y_um: f32,
    pub chem_bin_um: f32,
    pub chem_w: u32,

    pub chem_h: u32,
    pub chem_enabled: u32,
    pub dir_diffusion_sigma_um: f32,
    pub exhaustion_strength: f32,

    pub dir_m00: f32,
    pub dir_m01: f32,
    pub dir_m02: f32,
    pub dir_m10: f32,

    pub dir_m11: f32,
    pub dir_m12: f32,
    pub dir_m20: f32,
    pub dir_m21: f32,

    pub dir_m22: f32,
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
    pub coupler_depletion_strength: f32,
    pub discrete_chem: u32,

    pub chem_cell_origin_x: i32,
    pub chem_cell_origin_y: i32,
    pub chem_cell_grid_w: u32,
    pub chem_cell_grid_h: u32,

    pub cell_grid_offset_x_um: f32,
    pub cell_grid_offset_y_um: f32,
    pub chem_cell_grid_offset_x_um: f32,
    pub chem_cell_grid_offset_y_um: f32,

    pub exposure_time_s: f32,
    pub reciprocity_i_opt: f32,
    pub reciprocity_lirf_exp: f32,
    pub reciprocity_hirf_exp: f32,

    pub callier_saturation: f32,
    pub mask_bleach_c: f32,
    pub mask_bleach_m: f32,
    pub mask_c_g: f32,

    pub mask_c_b: f32,
    pub mask_m_b: f32,
    pub dye_c_r: f32,
    pub dye_c_g: f32,

    pub dye_c_b: f32,
    pub dye_m_r: f32,
    pub dye_m_g: f32,
    pub dye_m_b: f32,

    pub dye_y_r: f32,
    pub dye_y_g: f32,
    pub dye_y_b: f32,
    pub clear_base_g: f32,

    pub clear_base_b: f32,
    pub mask_enabled: u32,
    pub packing_exclusion: f32,
    pub solarization_threshold: f32,

    pub solarization_strength: f32,
    pub readout_mode: u32,
    pub dye_diff_sigma_um: f32,
    pub grain_coupling: f32,

    pub grain_clumping: f32,
    pub _pad1: u32,
    pub _pad2: u32,
    pub _pad3: u32,
}

const _: () = {
    assert!(std::mem::size_of::<ColorTileUniforms>() == 432);
    assert!(std::mem::size_of::<ColorTileUniforms>().is_multiple_of(16));
    assert!(std::mem::offset_of!(ColorTileUniforms, grid_h) == 16);
    assert!(std::mem::offset_of!(ColorTileUniforms, cell_size_um) == 64);
    assert!(std::mem::offset_of!(ColorTileUniforms, chem_origin_x_um) == 144);
    assert!(std::mem::offset_of!(ColorTileUniforms, dir_m00) == 176);
    assert!(std::mem::offset_of!(ColorTileUniforms, out_w) == 224);
    assert!(std::mem::offset_of!(ColorTileUniforms, scene_offset_x) == 240);
    assert!(std::mem::offset_of!(ColorTileUniforms, unexposed_shielding_od) == 256);
    assert!(std::mem::offset_of!(ColorTileUniforms, chem_cell_origin_x) == 272);
    assert!(std::mem::offset_of!(ColorTileUniforms, cell_grid_offset_x_um) == 288);
    assert!(std::mem::offset_of!(ColorTileUniforms, exposure_time_s) == 304);
    assert!(std::mem::offset_of!(ColorTileUniforms, callier_saturation) == 320);
    assert!(std::mem::offset_of!(ColorTileUniforms, dye_c_r) == 344);
    assert!(std::mem::offset_of!(ColorTileUniforms, clear_base_g) == 380);
    assert!(std::mem::offset_of!(ColorTileUniforms, mask_enabled) == 388);
    assert!(std::mem::offset_of!(ColorTileUniforms, packing_exclusion) == 392);
    assert!(std::mem::offset_of!(ColorTileUniforms, readout_mode) == 404);
    assert!(std::mem::offset_of!(ColorTileUniforms, dye_diff_sigma_um) == 408);
    assert!(std::mem::offset_of!(ColorTileUniforms, grain_coupling) == 412);
    assert!(std::mem::offset_of!(ColorTileUniforms, grain_clumping) == 416);
};

/// Exact Poisson upper-tail activation probability `P(K >= threshold)` for `K ~ Poisson(lambda)`.
/// Matches the WGSL `poisson_tail_prob` implementation identically.
#[inline]
pub fn poisson_tail_prob(lambda: f32, threshold: u32) -> f32 {
    if lambda <= 0.0 {
        return 0.0;
    }
    if lambda >= 36.0 {
        return 1.0;
    }
    let mut term = 1.0f32;
    let mut sum = 1.0f32;
    for k in 1..threshold {
        term *= lambda / (k as f32);
        sum += term;
    }
    (1.0 - (-lambda).exp() * sum).clamp(0.0, 1.0)
}

impl ColorTileUniforms {
    /// Builds the scalar uniform struct for a single color tile and sublayer.
    pub fn for_sublayer(
        tile: &TileSpec,
        scene: &RgbIrradianceField,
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

        let yf = profile.yellow_filter_od_rgb;
        let yf_trans = if sublayer.receives_yellow_filter {
            [
                (-LN_10 * yf[0]).exp(),
                (-LN_10 * yf[1]).exp(),
                (-LN_10 * yf[2]).exp(),
            ]
        } else {
            [1.0, 1.0, 1.0]
        };

        let screening_enabled = u32::from(
            profile.sublayers[..(sublayer_index as usize)]
                .iter()
                .any(|s| s.unexposed_shielding_od > 0.0),
        );

        let cell_grid_offset_x_um = ((cell_origin_x as f64) * (sublayer.cell_size_um as f64)
            - (tile.grid_origin_x_um as f64)) as f32;
        let cell_grid_offset_y_um = ((cell_origin_y as f64) * (sublayer.cell_size_um as f64)
            - (tile.grid_origin_y_um as f64)) as f32;
        let chem_cell_grid_offset_x_um = ((chem_cell_origin_x as f64)
            * (sublayer.cell_size_um as f64)
            - (chem_origin_x_um as f64)) as f32;
        let chem_cell_grid_offset_y_um = ((chem_cell_origin_y as f64)
            * (sublayer.cell_size_um as f64)
            - (chem_origin_y_um as f64)) as f32;

        let base_rgb = profile.effective_base_d_min_rgb();
        let m = &profile.chemistry.dir_matrix;

        let exposure_time_s = if profile.reciprocity.enabled {
            profile.reciprocity.exposure_time_s.unwrap_or(0.0)
        } else {
            0.0
        };
        let layer_idx = (sublayer.color_layer as usize).min(2);
        let lirf_rgb = profile
            .reciprocity
            .lirf_exponent_rgb
            .unwrap_or([profile.reciprocity.lirf_exponent; 3]);
        let hirf_rgb = profile
            .reciprocity
            .hirf_exponent_rgb
            .unwrap_or([profile.reciprocity.hirf_exponent; 3]);

        let layer_dye = |target_layer: u32, fallback: [f32; 3]| -> [f32; 3] {
            profile
                .sublayers
                .iter()
                .find(|s| s.color_layer == target_layer)
                .map(|s| s.dye_density_rgb)
                .unwrap_or(fallback)
        };
        let dye_c = layer_dye(0, [1.0, 0.0, 0.0]);
        let dye_m = layer_dye(1, [0.0, 1.0, 0.0]);
        let dye_y = layer_dye(2, [0.0, 0.0, 1.0]);

        let mask_enabled = u32::from(
            profile.mask.enabled
                && (profile.mask.bleach_rate_c > 0.0 || profile.mask.bleach_rate_m > 0.0),
        );
        let clear_base_g = (base_rgb[1] - profile.mask.cyan_mask_g).max(0.0);
        let clear_base_b =
            (base_rgb[2] - profile.mask.cyan_mask_b - profile.mask.magenta_mask_b).max(0.0);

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

        let tier = sublayer_index % 3;
        let tier_clump_weight = match tier {
            0 => 1.0f32,
            1 => 0.65,
            _ => 0.25,
        };

        Self {
            grid_origin_x_um: tile.grid_origin_x_um,
            grid_origin_y_um: tile.grid_origin_y_um,
            texel_um: tile.texel_um,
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
            base_d_min_r: base_rgb[0],
            base_d_min_g: base_rgb[1],
            base_d_min_b: base_rgb[2],
            color_layer: sublayer.color_layer,
            spec_sens_r: sublayer.spectral_sensitivity_rgb[0] * yf_trans[0],
            spec_sens_g: sublayer.spectral_sensitivity_rgb[1] * yf_trans[1],
            spec_sens_b: sublayer.spectral_sensitivity_rgb[2] * yf_trans[2],
            dye_r: sublayer.dye_density_rgb[0],
            dye_g: sublayer.dye_density_rgb[1],
            dye_b: sublayer.dye_density_rgb[2],
            chem_origin_x_um,
            chem_origin_y_um,
            chem_bin_um,
            chem_w,
            chem_h,
            chem_enabled: u32::from(profile.chemistry.enabled),
            dir_diffusion_sigma_um: profile.chemistry.dir_diffusion_sigma_um,
            exhaustion_strength: profile.chemistry.exhaustion_strength,
            dir_m00: m[0][0],
            dir_m01: m[0][1],
            dir_m02: m[0][2],
            dir_m10: m[1][0],
            dir_m11: m[1][1],
            dir_m12: m[1][2],
            dir_m20: m[2][0],
            dir_m21: m[2][1],
            dir_m22: m[2][2],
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
            coupler_depletion_strength: profile.chemistry.coupler_depletion_strength,
            discrete_chem: u32::from(profile.chemistry.discrete_crystals),
            chem_cell_origin_x,
            chem_cell_origin_y,
            chem_cell_grid_w,
            chem_cell_grid_h,
            cell_grid_offset_x_um,
            cell_grid_offset_y_um,
            chem_cell_grid_offset_x_um,
            chem_cell_grid_offset_y_um,
            exposure_time_s,
            reciprocity_i_opt: profile.reciprocity.optimal_flux,
            reciprocity_lirf_exp: lirf_rgb[layer_idx],
            reciprocity_hirf_exp: hirf_rgb[layer_idx],
            callier_saturation: profile.scanner.callier_saturation,
            mask_bleach_c: profile.mask.bleach_rate_c,
            mask_bleach_m: profile.mask.bleach_rate_m,
            mask_c_g: profile.mask.cyan_mask_g,
            mask_c_b: profile.mask.cyan_mask_b,
            mask_m_b: profile.mask.magenta_mask_b,
            dye_c_r: dye_c[0],
            dye_c_g: dye_c[1],
            dye_c_b: dye_c[2],
            dye_m_r: dye_m[0],
            dye_m_g: dye_m[1],
            dye_m_b: dye_m[2],
            dye_y_r: dye_y[0],
            dye_y_g: dye_y[1],
            dye_y_b: dye_y[2],
            clear_base_g,
            clear_base_b,
            mask_enabled,
            packing_exclusion: profile.packing_exclusion,
            solarization_threshold: profile.reciprocity.solarization_threshold,
            solarization_strength: profile.reciprocity.solarization_strength,
            readout_mode: profile.scanner.readout_mode.as_u32(),
            dye_diff_sigma_um: profile.chemistry.dye_diffusion_sigma_um[layer_idx],
            grain_coupling: profile.chemistry.grain_coupling,
            grain_clumping: profile.chemistry.grain_clumping * tier_clump_weight,
            _pad1: 0,
            _pad2: 0,
            _pad3: 0,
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

/// Backend-agnostic 9-sublayer color negative tile simulator trait.
pub trait ColorFilmTileEngine {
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

    /// Simulates all color negative sublayers + DIR chemistry for a single tile.
    fn simulate_tile(
        &mut self,
        scene: &RgbIrradianceField,
        profile: &FilmProfile,
        tile: &TileSpec,
        exposure_scale: f32,
        seed: u32,
    ) -> Result<ColorTileResult>;

    /// Simulates a slice of tiles, allowing backends to pipeline execution across tiles.
    fn simulate_tiles(
        &mut self,
        scene: &RgbIrradianceField,
        profile: &FilmProfile,
        tiles: &[TileSpec],
        exposure_scale: f32,
        seed: u32,
        on_tile: &mut dyn FnMut(usize, &TileSpec, ColorTileResult),
    ) -> Result<()> {
        for (idx, tile) in tiles.iter().enumerate() {
            let res = self.simulate_tile(scene, profile, tile, exposure_scale, seed)?;
            on_tile(idx, tile, res);
        }
        Ok(())
    }
}
