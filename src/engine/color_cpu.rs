use std::f32::consts::{LN_10, PI};

use anyhow::Result;
use rayon::prelude::*;

use crate::engine::color::{
    ColorFilmTileEngine, ColorTileResult, ColorTileUniforms, poisson_tail_prob,
};
use crate::engine::{MAX_CRYSTALS_PER_CELL, TileSpec};
use crate::profile::{FilmProfile, ReadoutMode};
use crate::rng::{
    CellRng, MAX_PEAK_DENSITY, callier_effective_density, det_exp, pack_crystal_pos_and_r,
    pack_crystal_props, pow10_neg_screening, reciprocity_efficiency, sample_packed_crystal_count,
    sample_packed_crystal_pos, solarization_survival_prob, unpack_crystal_pos_and_r,
    unpack_crystal_props,
};
use crate::scene::RgbIrradianceField;
use crate::spectral::spectral_dye_transmittance_rgb;

/// Exact CPU reference engine for 9-sublayer color negative photochemistry and DIR couplers.
#[derive(Debug, Default)]
pub struct ColorCpuTileEngine;

impl ColorCpuTileEngine {
    pub fn new() -> Self {
        Self
    }
}

#[inline]
fn sample_chem_bilinear(
    chem: &[f32],
    layer: u32,
    u: &ColorTileUniforms,
    chem_x_um: f32,
    chem_y_um: f32,
) -> f32 {
    let cw = u.chem_w;
    let ch = u.chem_h;
    let plane = (layer as usize) * (cw as usize) * (ch as usize);
    let cu = (chem_x_um / u.chem_bin_um - 0.5).clamp(0.0, (cw - 1) as f32);
    let cv = (chem_y_um / u.chem_bin_um - 0.5).clamp(0.0, (ch - 1) as f32);

    let x0 = cu.floor() as usize;
    let y0 = cv.floor() as usize;
    let x1 = (x0 + 1).min((cw as usize) - 1);
    let y1 = (y0 + 1).min((ch as usize) - 1);
    let fx = cu - (x0 as f32);
    let fy = cv - (y0 as f32);

    let w = cw as usize;
    let c00 = chem[plane + y0 * w + x0];
    let c10 = chem[plane + y0 * w + x1];
    let c01 = chem[plane + y1 * w + x0];
    let c11 = chem[plane + y1 * w + x1];
    let c0 = (c10 - c00).mul_add(fx, c00);
    let c1 = (c11 - c01).mul_add(fx, c01);
    (c1 - c0).mul_add(fy, c0).max(0.0)
}

#[inline]
fn sample_chem_screening_bilinear(
    screening_od: &[f32],
    u: &ColorTileUniforms,
    local_x_um: f32,
    local_y_um: f32,
) -> f32 {
    let cw = u.chem_w;
    let ch = u.chem_h;
    let su = (local_x_um / u.chem_bin_um - 0.5).clamp(0.0, (cw - 1) as f32);
    let sv = (local_y_um / u.chem_bin_um - 0.5).clamp(0.0, (ch - 1) as f32);

    let x0 = su.floor() as usize;
    let y0 = sv.floor() as usize;
    let x1 = (x0 + 1).min((cw as usize) - 1);
    let y1 = (y0 + 1).min((ch as usize) - 1);
    let fx = su - (x0 as f32);
    let fy = sv - (y0 as f32);

    let w = cw as usize;
    let c00 = screening_od[y0 * w + x0];
    let c10 = screening_od[y0 * w + x1];
    let c01 = screening_od[y1 * w + x0];
    let c11 = screening_od[y1 * w + x1];
    let c0 = (c10 - c00).mul_add(fx, c00);
    let c1 = (c11 - c01).mul_add(fx, c01);
    (c1 - c0).mul_add(fy, c0).max(0.0)
}

#[inline]
fn sample_screening_bilinear(
    screening_od: &[f32],
    u: &ColorTileUniforms,
    local_x_um: f32,
    local_y_um: f32,
) -> f32 {
    let gw = u.grid_w;
    let gh = u.grid_h;
    let su = (local_x_um / u.texel_um - 0.5).clamp(0.0, (gw - 1) as f32);
    let sv = (local_y_um / u.texel_um - 0.5).clamp(0.0, (gh - 1) as f32);

    let x0 = su.floor() as usize;
    let y0 = sv.floor() as usize;
    let x1 = (x0 + 1).min((gw as usize) - 1);
    let y1 = (y0 + 1).min((gh as usize) - 1);
    let fx = su - (x0 as f32);
    let fy = sv - (y0 as f32);

    let w = gw as usize;
    let c00 = screening_od[y0 * w + x0];
    let c10 = screening_od[y0 * w + x1];
    let c01 = screening_od[y1 * w + x0];
    let c11 = screening_od[y1 * w + x1];
    let c0 = (c10 - c00).mul_add(fx, c00);
    let c1 = (c11 - c01).mul_add(fx, c01);
    (c1 - c0).mul_add(fy, c0).max(0.0)
}

impl ColorFilmTileEngine for ColorCpuTileEngine {
    fn name(&self) -> &'static str {
        "cpu-color"
    }

    fn simulate_tile(
        &mut self,
        scene: &RgbIrradianceField,
        profile: &FilmProfile,
        tile: &TileSpec,
        exposure_scale: f32,
        seed: u32,
    ) -> Result<ColorTileResult> {
        let grid_len = (tile.grid_w as usize) * (tile.grid_h as usize);
        let base_rgb = profile.effective_base_d_min_rgb();
        let sublayer_uniforms: Vec<ColorTileUniforms> = profile
            .sublayers
            .iter()
            .enumerate()
            .map(|(idx, sub)| {
                ColorTileUniforms::for_sublayer(
                    tile,
                    scene,
                    profile,
                    idx as u32,
                    sub,
                    exposure_scale,
                    seed,
                )
            })
            .collect();

        let u0 = &sublayer_uniforms[0];
        let raw_dye_mode = u0.mask_enabled != 0 || u0.readout_mode != 0;
        let mut optical_density = if raw_dye_mode {
            vec![[0.0f32; 3]; grid_len]
        } else {
            vec![[base_rgb[0], base_rgb[1], base_rgb[2]]; grid_len]
        };
        let chem_plane_len = (u0.chem_w as usize) * (u0.chem_h as usize);
        let mut screening_od = vec![0.0f32; grid_len.max(chem_plane_len)];
        let mut chem_a = vec![0.0f32; 6 * chem_plane_len];
        let mut cell_counts: Vec<u32> = Vec::new();
        let mut cell_crystals: Vec<[u32; 2]> = Vec::new();
        let stride = MAX_CRYSTALS_PER_CELL as usize;

        // Stage 1: Coarse reaction-diffusion DIR coupler & developer exhaustion field.
        if u0.chem_enabled != 0 {
            if u0.discrete_chem != 0 {
                for u in &sublayer_uniforms {
                    let n_cells = (u.chem_cell_grid_w as usize) * (u.chem_cell_grid_h as usize);
                    cell_counts.resize(n_cells, 0);
                    cell_crystals.resize(n_cells * stride, [0, 0]);
                    let screening_ref = &screening_od;

                    cell_counts
                        .par_iter_mut()
                        .zip(cell_crystals.par_chunks_exact_mut(stride))
                        .enumerate()
                        .for_each(|(cell_idx, (count_out, crystal_slice))| {
                            let lx = (cell_idx as u32) % u.chem_cell_grid_w;
                            let ly = (cell_idx as u32) / u.chem_cell_grid_w;
                            let global_cx = u.chem_cell_origin_x + (lx as i32);
                            let global_cy = u.chem_cell_origin_y + (ly as i32);

                            let mut rng =
                                CellRng::from_cell(u.seed, u.sublayer_index, global_cx, global_cy);
                            let cell_seed = rng.state_word();
                            let expected = u.density_per_um2 * u.cell_size_um * u.cell_size_um;
                            let total_crystals = sample_packed_crystal_count(
                                &mut rng,
                                expected,
                                u.packing_exclusion,
                                MAX_CRYSTALS_PER_CELL,
                            );
                            let (ox_u, oy_u, jitter_q) = if u.packing_exclusion > 0.0 {
                                (
                                    rng.next_u32(),
                                    rng.next_u32(),
                                    ((1.0 - u.packing_exclusion).clamp(0.0, 1.0) * 32768.0) as i32,
                                )
                            } else {
                                (0u32, 0u32, 0i32)
                            };

                            let mut dev_count = 0u32;
                            for i in 0..total_crystals {
                                let (rx, ry) = sample_packed_crystal_pos(
                                    &mut rng,
                                    i,
                                    ox_u,
                                    oy_u,
                                    jitter_q,
                                    u.packing_exclusion,
                                );
                                let z = rng.sample_normal();
                                let radius = u.radius_median_um * det_exp(u.radius_sigma_ln * z);

                                let x_um = ((global_cx as f32) + rx) * u.cell_size_um;
                                let y_um = ((global_cy as f32) + ry) * u.cell_size_um;
                                let rgb = scene.sample_bilinear_rgb(x_um, y_um);
                                let mut irrad = rgb[0].mul_add(
                                    u.spec_sens_r,
                                    rgb[1].mul_add(u.spec_sens_g, rgb[2] * u.spec_sens_b),
                                ) * u.exposure_scale;
                                if u.screening_enabled != 0 {
                                    let local_x_um = u.chem_cell_grid_offset_x_um
                                        + ((lx as f32) + rx) * u.cell_size_um;
                                    let local_y_um = u.chem_cell_grid_offset_y_um
                                        + ((ly as f32) + ry) * u.cell_size_um;
                                    irrad *= pow10_neg_screening(sample_chem_screening_bilinear(
                                        screening_ref,
                                        u,
                                        local_x_um,
                                        local_y_um,
                                    ));
                                }
                                irrad *= reciprocity_efficiency(
                                    irrad,
                                    u.exposure_time_s,
                                    u.reciprocity_i_opt,
                                    u.reciprocity_lirf_exp,
                                    u.reciprocity_hirf_exp,
                                );

                                let area = PI * radius * radius;
                                let lambda =
                                    irrad * area * u.quantum_efficiency * u.sensitivity_gain;

                                let mut dev_rng = CellRng::from_crystal(cell_seed, i);
                                let u_fog = dev_rng.next_f32();
                                let mut developed = u_fog < u.fog_probability;
                                if !developed && lambda > 0.0 {
                                    developed = dev_rng
                                        .sample_poisson_at_least(lambda, u.activation_threshold);
                                }
                                if developed
                                    && u.solarization_threshold > 0.0
                                    && u.solarization_strength > 0.0
                                    && lambda > u.solarization_threshold
                                {
                                    let u_sol = dev_rng.next_f32();
                                    developed = u_sol
                                        < solarization_survival_prob(
                                            lambda,
                                            u.solarization_threshold,
                                            u.solarization_strength,
                                        );
                                }

                                let r_norm = (radius / u.cell_size_um).clamp(0.0, 1.0);
                                if developed {
                                    let clump_r = radius * u.clump_radius_scale;
                                    let clump_r_norm = (clump_r / u.cell_size_um).clamp(0.0, 1.0);
                                    let raw_d =
                                        (u.peak_density / MAX_PEAK_DENSITY).clamp(0.0, 1.0);
                                    let density_norm = if u.peak_density > 0.0 {
                                        raw_d.max(1.0 / 65535.0)
                                    } else {
                                        0.0
                                    };
                                    crystal_slice[dev_count as usize] = [
                                        pack_crystal_pos_and_r(rx, ry, r_norm),
                                        pack_crystal_props(clump_r_norm, density_norm),
                                    ];
                                    dev_count += 1;
                                } else if u.unexposed_shielding_od > 0.0 {
                                    crystal_slice[dev_count as usize] = [
                                        pack_crystal_pos_and_r(rx, ry, r_norm),
                                        pack_crystal_props(0.0, 0.0),
                                    ];
                                    dev_count += 1;
                                }
                            }
                            *count_out = dev_count;
                        });

                    let plane_off = (u.color_layer as usize) * chem_plane_len;
                    let cell_counts_ref = &cell_counts;
                    let cell_crystals_ref = &cell_crystals;
                    let bin_area = u.chem_bin_um * u.chem_bin_um;
                    chem_a[plane_off..plane_off + chem_plane_len]
                        .par_iter_mut()
                        .zip(screening_od[..chem_plane_len].par_iter_mut())
                        .enumerate()
                        .for_each(|(idx, (acc, screen_acc))| {
                            let bx = (idx as u32) % u.chem_w;
                            let by = (idx as u32) / u.chem_w;
                            let x0 = (bx as f32) * u.chem_bin_um;
                            let x1 = x0 + u.chem_bin_um;
                            let y0 = (by as f32) * u.chem_bin_um;
                            let y1 = y0 + u.chem_bin_um;

                            let cell_to_chem_x = u.chem_cell_grid_offset_x_um;
                            let cell_to_chem_y = u.chem_cell_grid_offset_y_um;

                            let lx0 =
                                (((x0 - cell_to_chem_x) / u.cell_size_um).floor() as i32 - 1)
                                    .max(0);
                            let lx1 =
                                (((x1 - cell_to_chem_x) / u.cell_size_um).floor() as i32 + 1)
                                    .min((u.chem_cell_grid_w as i32) - 1);
                            let ly0 =
                                (((y0 - cell_to_chem_y) / u.cell_size_um).floor() as i32 - 1)
                                    .max(0);
                            let ly1 =
                                (((y1 - cell_to_chem_y) / u.cell_size_um).floor() as i32 + 1)
                                    .min((u.chem_cell_grid_h as i32) - 1);

                            let mut mass = 0.0f32;
                            let mut screen_mass = 0.0f32;
                            for ly in ly0..=ly1 {
                                for lx in lx0..=lx1 {
                                    let cell_idx =
                                        (ly as u32) * u.chem_cell_grid_w + (lx as u32);
                                    let count = cell_counts_ref[cell_idx as usize];
                                    let base = (cell_idx as usize) * stride;
                                    for c in 0..(count as usize) {
                                        let packed = cell_crystals_ref[base + c];
                                        let (rx, ry, unexposed_r_norm) =
                                            unpack_crystal_pos_and_r(packed[0]);
                                        let cx_um =
                                            cell_to_chem_x + ((lx as f32) + rx) * u.cell_size_um;
                                        let cy_um =
                                            cell_to_chem_y + ((ly as f32) + ry) * u.cell_size_um;
                                        if cx_um >= x0 && cx_um < x1 && cy_um >= y0 && cy_um < y1 {
                                            let (r_norm, d_norm) = unpack_crystal_props(packed[1]);
                                            let peak_d = d_norm * MAX_PEAK_DENSITY;
                                            if peak_d > 0.0 {
                                                let clump_r = r_norm * u.cell_size_um;
                                                let dye_area = (PI / 3.0) * clump_r * clump_r;
                                                mass += dye_area * peak_d;
                                            }
                                            if u.unexposed_shielding_od > 0.0 {
                                                let base_r = unexposed_r_norm * u.cell_size_um;
                                                let crystal_area = (PI / 3.0) * base_r * base_r;
                                                screen_mass +=
                                                    crystal_area * u.unexposed_shielding_od;
                                            }
                                        }
                                    }
                                }
                            }
                            *acc += mass / bin_area;
                            if u.unexposed_shielding_od > 0.0 {
                                *screen_acc += screen_mass / bin_area;
                            }
                        });
                }
                screening_od.fill(0.0);
            } else {
                for u in &sublayer_uniforms {
                    let plane_off = (u.color_layer as usize) * chem_plane_len;
                    let area = PI * u.radius_median_um * u.radius_median_um;
                    let clump_r = (u.radius_median_um * u.clump_radius_scale).min(u.cell_size_um);
                    let dye_area = (PI / 3.0) * clump_r * clump_r;
                    let screening_ref = &screening_od;
                    chem_a[plane_off..plane_off + chem_plane_len]
                        .par_iter_mut()
                        .enumerate()
                        .for_each(|(idx, acc)| {
                            let bx = (idx as u32) % u.chem_w;
                            let by = (idx as u32) / u.chem_w;
                            let x_um = u.chem_origin_x_um + ((bx as f32) + 0.5) * u.chem_bin_um;
                            let y_um = u.chem_origin_y_um + ((by as f32) + 0.5) * u.chem_bin_um;
                            let rgb = scene.sample_bilinear_rgb(x_um, y_um);
                            let mut irrad = (rgb[0] * u.spec_sens_r
                                + rgb[1] * u.spec_sens_g
                                + rgb[2] * u.spec_sens_b)
                                * u.exposure_scale;
                            if u.screening_enabled != 0 {
                                irrad *= pow10_neg_screening(sample_chem_screening_bilinear(
                                    screening_ref,
                                    u,
                                    ((bx as f32) + 0.5) * u.chem_bin_um,
                                    ((by as f32) + 0.5) * u.chem_bin_um,
                                ));
                            }
                            irrad *= reciprocity_efficiency(
                                irrad,
                                u.exposure_time_s,
                                u.reciprocity_i_opt,
                                u.reciprocity_lirf_exp,
                                u.reciprocity_hirf_exp,
                            );
                            let lambda = irrad * area * u.quantum_efficiency * u.sensitivity_gain;
                            let p_dev = u.fog_probability
                                + (1.0 - u.fog_probability)
                                    * poisson_tail_prob(lambda, u.activation_threshold);
                            *acc += u.density_per_um2 * dye_area * u.peak_density * p_dev;
                        });
                }
            }

            // Preserve raw un-diffused 2 um dye mass in planes 3..6 for localized coupler depletion.
            let raw_len = 3 * chem_plane_len;
            chem_a.copy_within(0..raw_len, raw_len);

            let sigma_bins = u0.dir_diffusion_sigma_um / u0.chem_bin_um;
            let rad = (3.0 * sigma_bins).ceil() as i32;
            let inv_2s2 = 0.5 / (sigma_bins * sigma_bins);
            let cw = u0.chem_w as usize;
            let ch = u0.chem_h as usize;

            let mut chem_b = vec![0.0f32; raw_len];
            // Horizontal 1D Gaussian blur: chem_a[0..3] -> chem_b[0..3]
            chem_b
                .par_chunks_exact_mut(cw)
                .enumerate()
                .for_each(|(global_row, dst_row)| {
                    let layer = global_row / ch;
                    let by = global_row % ch;
                    let src_row = &chem_a[layer * chem_plane_len + by * cw..][..cw];
                    for (bx, dst) in dst_row.iter_mut().enumerate() {
                        let mut sum_wv = 0.0f32;
                        let mut sum_w = 0.0f32;
                        for dx in -rad..=rad {
                            let sx = ((bx as i32) + dx).clamp(0, (cw as i32) - 1) as usize;
                            let w = det_exp(-((dx * dx) as f32) * inv_2s2);
                            sum_wv += w * src_row[sx];
                            sum_w += w;
                        }
                        *dst = if sum_w > 0.0 { sum_wv / sum_w } else { 0.0 };
                    }
                });

            // Vertical 1D Gaussian blur + 3x3 DIR matrix coupling: chem_b -> chem_a[0..3]
            chem_a[..raw_len]
                .par_chunks_exact_mut(cw)
                .enumerate()
                .for_each(|(global_row, dst_row)| {
                    let target_c = global_row / ch;
                    let by = global_row % ch;
                    let (m0, m1, m2) = match target_c {
                        0 => (u0.dir_m00, u0.dir_m01, u0.dir_m02),
                        1 => (u0.dir_m10, u0.dir_m11, u0.dir_m12),
                        _ => (u0.dir_m20, u0.dir_m21, u0.dir_m22),
                    };
                    for (bx, dst) in dst_row.iter_mut().enumerate() {
                        let mut d0 = 0.0f32;
                        let mut d1 = 0.0f32;
                        let mut d2 = 0.0f32;
                        let mut sum_w = 0.0f32;
                        for dy in -rad..=rad {
                            let sy = ((by as i32) + dy).clamp(0, (ch as i32) - 1) as usize;
                            let w = det_exp(-((dy * dy) as f32) * inv_2s2);
                            let off = sy * cw + bx;
                            d0 += w * chem_b[off];
                            d1 += w * chem_b[chem_plane_len + off];
                            d2 += w * chem_b[2 * chem_plane_len + off];
                            sum_w += w;
                        }
                        let inv = if sum_w > 0.0 { 1.0 / sum_w } else { 0.0 };
                        *dst = (m0 * d0 + m1 * d1 + m2 * d2) * inv;
                    }
                });
        }

        // Stage 2: Discrete 9-sublayer crystal generation + C/M/Y dye cloud accumulation.
        let mut estimated_crystals = 0u64;

        for u in &sublayer_uniforms {
            let n_cells = (u.cell_grid_w as usize) * (u.cell_grid_h as usize);
            cell_counts.resize(n_cells, 0);
            cell_crystals.resize(n_cells * stride, [0, 0]);
            let screening_ref = &screening_od;

            let cell_crystal_counts: Vec<u64> = cell_counts
                .par_iter_mut()
                .zip(cell_crystals.par_chunks_exact_mut(stride))
                .enumerate()
                .map(|(cell_idx, (count_out, crystal_slice))| {
                    let lx = (cell_idx as u32) % u.cell_grid_w;
                    let ly = (cell_idx as u32) / u.cell_grid_w;
                    let global_cx = u.cell_origin_x + (lx as i32);
                    let global_cy = u.cell_origin_y + (ly as i32);

                    let mut rng =
                        CellRng::from_cell(u.seed, u.sublayer_index, global_cx, global_cy);
                    let cell_seed = rng.state_word();
                    let expected = u.density_per_um2 * u.cell_size_um * u.cell_size_um;
                    let total_crystals = sample_packed_crystal_count(
                        &mut rng,
                        expected,
                        u.packing_exclusion,
                        MAX_CRYSTALS_PER_CELL,
                    );
                    let (ox_u, oy_u, jitter_q) = if u.packing_exclusion > 0.0 {
                        (
                            rng.next_u32(),
                            rng.next_u32(),
                            ((1.0 - u.packing_exclusion).clamp(0.0, 1.0) * 32768.0) as i32,
                        )
                    } else {
                        (0u32, 0u32, 0i32)
                    };

                    let mut dev_count = 0u32;
                    for i in 0..total_crystals {
                        let (rx, ry) = sample_packed_crystal_pos(
                            &mut rng,
                            i,
                            ox_u,
                            oy_u,
                            jitter_q,
                            u.packing_exclusion,
                        );
                        let z = rng.sample_normal();
                        let radius = u.radius_median_um * det_exp(u.radius_sigma_ln * z);

                        let x_um = ((global_cx as f32) + rx) * u.cell_size_um;
                        let y_um = ((global_cy as f32) + ry) * u.cell_size_um;
                        let rgb = scene.sample_bilinear_rgb(x_um, y_um);
                        let mut irrad = rgb[0].mul_add(
                            u.spec_sens_r,
                            rgb[1].mul_add(u.spec_sens_g, rgb[2] * u.spec_sens_b),
                        ) * u.exposure_scale;
                        if u.screening_enabled != 0 {
                            let local_x_um =
                                u.cell_grid_offset_x_um + ((lx as f32) + rx) * u.cell_size_um;
                            let local_y_um =
                                u.cell_grid_offset_y_um + ((ly as f32) + ry) * u.cell_size_um;
                            irrad *= pow10_neg_screening(sample_screening_bilinear(
                                screening_ref,
                                u,
                                local_x_um,
                                local_y_um,
                            ));
                        }
                        irrad *= reciprocity_efficiency(
                            irrad,
                            u.exposure_time_s,
                            u.reciprocity_i_opt,
                            u.reciprocity_lirf_exp,
                            u.reciprocity_hirf_exp,
                        );

                        let area = PI * radius * radius;
                        let lambda = irrad * area * u.quantum_efficiency * u.sensitivity_gain;

                        let mut dev_rng = CellRng::from_crystal(cell_seed, i);
                        let u_fog = dev_rng.next_f32();
                        let mut developed = u_fog < u.fog_probability;
                        if !developed && lambda > 0.0 {
                            developed =
                                dev_rng.sample_poisson_at_least(lambda, u.activation_threshold);
                        }
                        if developed
                            && u.solarization_threshold > 0.0
                            && u.solarization_strength > 0.0
                            && lambda > u.solarization_threshold
                        {
                            let u_sol = dev_rng.next_f32();
                            developed = u_sol
                                < solarization_survival_prob(
                                    lambda,
                                    u.solarization_threshold,
                                    u.solarization_strength,
                                );
                        }

                        let r_norm = (radius / u.cell_size_um).clamp(0.0, 1.0);
                        if developed {
                            let (eff_density, eff_clump_r) = if u.chem_enabled != 0 {
                                let local_x_um =
                                    u.cell_grid_offset_x_um + ((lx as f32) + rx) * u.cell_size_um;
                                let local_y_um =
                                    u.cell_grid_offset_y_um + ((ly as f32) + ry) * u.cell_size_um;
                                let chem_x_um =
                                    local_x_um + (u.grid_origin_x_um - u.chem_origin_x_um);
                                let chem_y_um =
                                    local_y_um + (u.grid_origin_y_um - u.chem_origin_y_um);
                                let inhib = sample_chem_bilinear(
                                    &chem_a,
                                    u.color_layer,
                                    u,
                                    chem_x_um,
                                    chem_y_um,
                                );
                                let local_mass = sample_chem_bilinear(
                                    &chem_a,
                                    3 + u.color_layer,
                                    u,
                                    chem_x_um,
                                    chem_y_um,
                                );
                                let dir_mod = 1.0 / (1.0 + u.exhaustion_strength * inhib);
                                let dep_mod =
                                    1.0 / (1.0 + u.coupler_depletion_strength * local_mass);
                                let d = (u.peak_density * dir_mod * dep_mod).min(MAX_PEAK_DENSITY);
                                let dir_r_scale = 0.85 + 0.15 * dir_mod.clamp(0.5, 1.5);
                                let dep_r_scale = 0.65 + 0.35 * dep_mod;
                                let r =
                                    radius * u.clump_radius_scale * dir_r_scale * dep_r_scale;
                                (d, r)
                            } else {
                                (u.peak_density, radius * u.clump_radius_scale)
                            };

                            let clump_r_norm = (eff_clump_r / u.cell_size_um).clamp(0.0, 1.0);
                            let raw_d = (eff_density / MAX_PEAK_DENSITY).clamp(0.0, 1.0);
                            let density_norm = if u.peak_density > 0.0 {
                                raw_d.max(1.0 / 65535.0)
                            } else {
                                0.0
                            };
                            crystal_slice[dev_count as usize] = [
                                pack_crystal_pos_and_r(rx, ry, r_norm),
                                pack_crystal_props(clump_r_norm, density_norm),
                            ];
                            dev_count += 1;
                        } else if u.unexposed_shielding_od > 0.0 {
                            crystal_slice[dev_count as usize] = [
                                pack_crystal_pos_and_r(rx, ry, r_norm),
                                pack_crystal_props(0.0, 0.0),
                            ];
                            dev_count += 1;
                        }
                    }

                    *count_out = dev_count;
                    total_crystals as u64
                })
                .collect();

            estimated_crystals += cell_crystal_counts.into_iter().sum::<u64>();

            let grid_w = u.grid_w;
            let cell_counts_ref = &cell_counts;
            let cell_crystals_ref = &cell_crystals;
            optical_density
                .par_iter_mut()
                .zip(screening_od.par_iter_mut())
                .enumerate()
                .for_each(|(texel_idx, (od, screen_od))| {
                    let tx = (texel_idx as u32) % grid_w;
                    let ty = (texel_idx as u32) / grid_w;
                    let tex_x_um = ((tx as f32) + 0.5) * u.texel_um;
                    let tex_y_um = ((ty as f32) + 0.5) * u.texel_um;

                    let home_cx = ((tex_x_um - u.cell_grid_offset_x_um) / u.cell_size_um).floor()
                        as i32
                        + u.cell_origin_x;
                    let home_cy = ((tex_y_um - u.cell_grid_offset_y_um) / u.cell_size_um).floor()
                        as i32
                        + u.cell_origin_y;

                    let mut added_d = 0.0f32;
                    let mut added_screen = 0.0f32;
                    for dy in -1i32..=1i32 {
                        for dx in -1i32..=1i32 {
                            let ncx = home_cx + dx;
                            let ncy = home_cy + dy;
                            let lx = ncx - u.cell_origin_x;
                            let ly = ncy - u.cell_origin_y;
                            if lx < 0
                                || ly < 0
                                || lx >= (u.cell_grid_w as i32)
                                || ly >= (u.cell_grid_h as i32)
                            {
                                continue;
                            }
                            let cell_idx = (ly as u32) * u.cell_grid_w + (lx as u32);
                            let count = cell_counts_ref[cell_idx as usize];
                            let base = (cell_idx as usize) * stride;
                            for c in 0..(count as usize) {
                                let packed = cell_crystals_ref[base + c];
                                let (rx, ry, unexposed_r_norm) =
                                    unpack_crystal_pos_and_r(packed[0]);
                                let (r_norm, d_norm) = unpack_crystal_props(packed[1]);
                                let cx_local_um =
                                    u.cell_grid_offset_x_um + ((lx as f32) + rx) * u.cell_size_um;
                                let cy_local_um =
                                    u.cell_grid_offset_y_um + ((ly as f32) + ry) * u.cell_size_um;
                                let clump_r = r_norm * u.cell_size_um;
                                let peak_d = d_norm * MAX_PEAK_DENSITY;
                                let dx_um = tex_x_um - cx_local_um;
                                let dy_um = tex_y_um - cy_local_um;
                                let dist2 = dx_um * dx_um + dy_um * dy_um;
                                if peak_d > 0.0 && clump_r > 1e-6 {
                                    let r2 = clump_r * clump_r;
                                    if dist2 < r2 {
                                        let t = 1.0 - dist2 / r2;
                                        added_d += peak_d * t * t;
                                    }
                                }
                                if u.unexposed_shielding_od > 0.0 {
                                    let base_r = unexposed_r_norm * u.cell_size_um;
                                    let screen_r = base_r.max(u.texel_um).min(u.cell_size_um);
                                    let sr2 = screen_r * screen_r;
                                    if sr2 > 1e-12 && dist2 < sr2 {
                                        let ts = 1.0 - dist2 / sr2;
                                        let od_eff =
                                            u.unexposed_shielding_od * (base_r * base_r) / sr2;
                                        added_screen += od_eff * ts * ts;
                                    }
                                }
                            }
                        }
                    }

                    if u.mask_enabled != 0 || u.readout_mode != 0 {
                        let c_idx = (u.color_layer as usize).min(2);
                        od[c_idx] += added_d;
                    } else {
                        od[0] += added_d * u.dye_r;
                        od[1] += added_d * u.dye_g;
                        od[2] += added_d * u.dye_b;
                    }
                    if u.unexposed_shielding_od > 0.0 {
                        *screen_od += added_screen;
                    }
                });
        }

        if u0.mask_enabled != 0 && u0.readout_mode == 0 {
            optical_density.par_iter_mut().for_each(|od| {
                let d_c = od[0];
                let d_m = od[1];
                let d_y = od[2];
                let mc = det_exp(-u0.mask_bleach_c * d_c);
                let mm = det_exp(-u0.mask_bleach_m * d_m);
                od[0] = u0.base_d_min_r + d_c * u0.dye_c_r + d_m * u0.dye_m_r + d_y * u0.dye_y_r;
                od[1] = u0.clear_base_g
                    + u0.mask_c_g * mc
                    + d_c * u0.dye_c_g
                    + d_m * u0.dye_m_g
                    + d_y * u0.dye_y_g;
                od[2] = u0.clear_base_b
                    + u0.mask_c_b * mc
                    + u0.mask_m_b * mm
                    + d_c * u0.dye_c_b
                    + d_m * u0.dye_m_b
                    + d_y * u0.dye_y_b;
            });
        }

        // Stage 3a: Convert RGB optical density (or raw [C,M,Y] dye concentrations) to Beer-Lambert + Callier transmittance.
        let callier_q = profile.scanner.callier_q;
        let callier_sat = profile.scanner.callier_saturation;
        let readout_mode = profile.scanner.readout_mode;
        let floor_r = u0.base_d_min_r;
        let floor_g = if raw_dye_mode {
            u0.clear_base_g
        } else {
            u0.base_d_min_g
        };
        let floor_b = if raw_dye_mode {
            u0.clear_base_b
        } else {
            u0.base_d_min_b
        };
        let micron_transmittance: Vec<[f32; 3]> = if readout_mode != ReadoutMode::Broadband {
            let mask_en = u0.mask_enabled != 0;
            let mask_bleach = [u0.mask_bleach_c, u0.mask_bleach_m];
            let mask_d = [u0.mask_c_g, u0.mask_c_b, u0.mask_m_b];
            optical_density
                .par_iter()
                .map(|&d| {
                    spectral_dye_transmittance_rgb(
                        d,
                        floor_r,
                        floor_g,
                        floor_b,
                        mask_en,
                        mask_bleach,
                        mask_d,
                        callier_q,
                        callier_sat,
                        readout_mode,
                    )
                })
                .collect()
        } else {
            optical_density
                .par_iter()
                .map(|d| {
                    [
                        (-LN_10 * callier_effective_density(d[0], floor_r, callier_q, callier_sat))
                            .exp(),
                        (-LN_10 * callier_effective_density(d[1], floor_g, callier_q, callier_sat))
                            .exp(),
                        (-LN_10 * callier_effective_density(d[2], floor_b, callier_q, callier_sat))
                            .exp(),
                    ]
                })
                .collect()
        };

        // Stage 3b: Virtual scanner/enlarger Gaussian PSF readout.
        let out_len = (tile.out_w as usize) * (tile.out_h as usize);
        let mut readout_transmittance = vec![[0.0f32; 3]; out_len];
        let psf_radius = 3.0 * profile.scanner.psf_sigma_um;
        let inv_2sigma2 = 0.5 / (profile.scanner.psf_sigma_um * profile.scanner.psf_sigma_um);
        let grid_w = tile.grid_w as i32;
        let grid_h = tile.grid_h as i32;

        readout_transmittance
            .par_iter_mut()
            .enumerate()
            .for_each(|(out_idx, out_t)| {
                let ox = (out_idx as u32) % tile.out_w;
                let oy = (out_idx as u32) / tile.out_w;
                let px_um = tile.out_origin_x_um + ((ox as f32) + 0.5) * tile.out_pixel_um;
                let py_um = tile.out_origin_y_um + ((oy as f32) + 0.5) * tile.out_pixel_um;

                let tx_min = (((px_um - psf_radius - tile.grid_origin_x_um) / tile.texel_um)
                    .floor() as i32)
                    .max(0);
                let tx_max = (((px_um + psf_radius - tile.grid_origin_x_um) / tile.texel_um)
                    .ceil() as i32)
                    .min(grid_w - 1);
                let ty_min = (((py_um - psf_radius - tile.grid_origin_y_um) / tile.texel_um)
                    .floor() as i32)
                    .max(0);
                let ty_max = (((py_um + psf_radius - tile.grid_origin_y_um) / tile.texel_um)
                    .ceil() as i32)
                    .min(grid_h - 1);

                let mut sum_wt = [0.0f32; 3];
                let mut sum_w = 0.0f32;
                let psf_r2 = psf_radius * psf_radius;

                for ty in ty_min..=ty_max {
                    let ty_um = tile.grid_origin_y_um + ((ty as f32) + 0.5) * tile.texel_um;
                    let dy = ty_um - py_um;
                    let dy2 = dy * dy;
                    let wy = (-dy2 * inv_2sigma2).exp();
                    let row_off = (ty as usize) * (tile.grid_w as usize);
                    for tx in tx_min..=tx_max {
                        let tx_um = tile.grid_origin_x_um + ((tx as f32) + 0.5) * tile.texel_um;
                        let dx = tx_um - px_um;
                        let d2 = dx * dx + dy2;
                        if d2 <= psf_r2 {
                            let w = wy * (-(dx * dx) * inv_2sigma2).exp();
                            let trans = micron_transmittance[row_off + (tx as usize)];
                            sum_wt[0] += w * trans[0];
                            sum_wt[1] += w * trans[1];
                            sum_wt[2] += w * trans[2];
                            sum_w += w;
                        }
                    }
                }

                *out_t = if sum_w > 0.0 {
                    let inv = 1.0 / sum_w;
                    [sum_wt[0] * inv, sum_wt[1] * inv, sum_wt[2] * inv]
                } else {
                    [1.0, 1.0, 1.0]
                };
            });

        Ok(ColorTileResult {
            readout_transmittance,
            micron_density: if tile.return_micron_density {
                Some(optical_density)
            } else {
                None
            },
            estimated_crystals,
        })
    }
}
