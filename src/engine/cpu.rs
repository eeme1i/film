use std::f32::consts::{LN_10, PI};

use anyhow::Result;
use rayon::prelude::*;

use crate::engine::{FilmTileEngine, MAX_CRYSTALS_PER_CELL, TileResult, TileSpec, TileUniforms};
use crate::profile::FilmProfile;
use crate::rng::{
    CellRng, MAX_PEAK_DENSITY, callier_effective_density, det_exp, pack_crystal_pos_and_r,
    pack_crystal_props, pow10_neg_screening, reciprocity_efficiency, sample_packed_crystal_count,
    sample_packed_crystal_pos, solarization_survival_prob, unpack_crystal_pos_and_r,
    unpack_crystal_props,
};
use crate::scene::IrradianceField;

/// Exact CPU reference tile engine using Rayon parallelism and deterministic 32-bit PCG RNG.
#[derive(Debug, Default)]
pub struct CpuTileEngine;

impl CpuTileEngine {
    /// Creates a new CPU reference engine.
    pub fn new() -> Self {
        Self
    }
}

#[inline]
fn sample_screening_bilinear(
    screening_od: &[f32],
    u: &TileUniforms,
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

#[inline]
fn sample_chem_bilinear(
    chem: &[f32],
    u: &TileUniforms,
    chem_x_um: f32,
    chem_y_um: f32,
) -> f32 {
    let cw = u.chem_w;
    let ch = u.chem_h;
    let cu = (chem_x_um / u.chem_bin_um - 0.5).clamp(0.0, (cw - 1) as f32);
    let cv = (chem_y_um / u.chem_bin_um - 0.5).clamp(0.0, (ch - 1) as f32);

    let x0 = cu.floor() as usize;
    let y0 = cv.floor() as usize;
    let x1 = (x0 + 1).min((cw as usize) - 1);
    let y1 = (y0 + 1).min((ch as usize) - 1);
    let fx = cu - (x0 as f32);
    let fy = cv - (y0 as f32);

    let w = cw as usize;
    let c00 = chem[y0 * w + x0];
    let c10 = chem[y0 * w + x1];
    let c01 = chem[y1 * w + x0];
    let c11 = chem[y1 * w + x1];
    let c0 = (c10 - c00).mul_add(fx, c00);
    let c1 = (c11 - c01).mul_add(fx, c01);
    (c1 - c0).mul_add(fy, c0).max(0.0)
}

#[inline]
fn sample_chem_screening_bilinear(
    screening_od: &[f32],
    u: &TileUniforms,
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

impl FilmTileEngine for CpuTileEngine {
    fn name(&self) -> &'static str {
        "cpu"
    }

    fn simulate_tile(
        &mut self,
        scene: &IrradianceField,
        profile: &FilmProfile,
        tile: &TileSpec,
        exposure_scale: f32,
        seed: u32,
    ) -> Result<TileResult> {
        let grid_len = (tile.grid_w as usize) * (tile.grid_h as usize);
        let mut optical_density = vec![profile.base_d_min; grid_len];
        let sublayer_uniforms: Vec<TileUniforms> = profile
            .sublayers
            .iter()
            .enumerate()
            .map(|(sub_idx, sub)| {
                TileUniforms::for_sublayer(
                    tile,
                    scene,
                    profile,
                    sub_idx as u32,
                    sub,
                    exposure_scale,
                    seed,
                )
            })
            .collect();
        let u0 = &sublayer_uniforms[0];
        let chem_plane_len = (u0.chem_w as usize) * (u0.chem_h as usize);
        let mut screening_od = vec![0.0f32; grid_len.max(chem_plane_len)];
        let mut chem_a = vec![0.0f32; chem_plane_len];
        let mut cell_counts: Vec<u32> = Vec::new();
        let mut cell_crystals: Vec<[u32; 2]> = Vec::new();
        let stride = MAX_CRYSTALS_PER_CELL as usize;
        let mut estimated_crystals = 0u64;

        // Pass 0 (optional): B&W local developer exhaustion chemistry grid
        if u0.chem_enabled != 0 {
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
                            let mut irrad = scene.sample_bilinear(x_um, y_um) * u.exposure_scale;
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
                            let lambda = irrad * area * u.quantum_efficiency * u.sensitivity_gain;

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
                                let raw_d = (u.peak_density / MAX_PEAK_DENSITY).clamp(0.0, 1.0);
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

                let cell_counts_ref = &cell_counts;
                let cell_crystals_ref = &cell_crystals;
                let bin_area = u.chem_bin_um * u.chem_bin_um;
                chem_a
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
                        let lx0 = (((x0 - cell_to_chem_x) / u.cell_size_um).floor() as i32 - 1)
                            .max(0);
                        let lx1 = (((x1 - cell_to_chem_x) / u.cell_size_um).floor() as i32 + 1)
                            .min((u.chem_cell_grid_w as i32) - 1);
                        let ly0 = (((y0 - cell_to_chem_y) / u.cell_size_um).floor() as i32 - 1)
                            .max(0);
                        let ly1 = (((y1 - cell_to_chem_y) / u.cell_size_um).floor() as i32 + 1)
                            .min((u.chem_cell_grid_h as i32) - 1);

                        let mut mass = 0.0f32;
                        let mut screen_mass = 0.0f32;
                        for ly in ly0..=ly1 {
                            for lx in lx0..=lx1 {
                                let cell_idx = (ly as u32) * u.chem_cell_grid_w + (lx as u32);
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
                                            let silver_area = (PI / 3.0) * clump_r * clump_r;
                                            mass += silver_area * peak_d;
                                        }
                                        if u.unexposed_shielding_od > 0.0 {
                                            let base_r = unexposed_r_norm * u.cell_size_um;
                                            let crystal_area = (PI / 3.0) * base_r * base_r;
                                            screen_mass += crystal_area * u.unexposed_shielding_od;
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

            let sigma_bins = u0.dir_diffusion_sigma_um / u0.chem_bin_um;
            let rad = (3.0 * sigma_bins).ceil() as i32;
            let inv_2s2 = 0.5 / (sigma_bins * sigma_bins);
            let cw = u0.chem_w as usize;
            let ch = u0.chem_h as usize;

            let mut chem_b = vec![0.0f32; chem_plane_len];
            chem_b
                .par_chunks_exact_mut(cw)
                .enumerate()
                .for_each(|(by, dst_row)| {
                    let src_row = &chem_a[by * cw..][..cw];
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

            chem_a
                .par_chunks_exact_mut(cw)
                .enumerate()
                .for_each(|(by, dst_row)| {
                    for (bx, dst) in dst_row.iter_mut().enumerate() {
                        let mut sum_wv = 0.0f32;
                        let mut sum_w = 0.0f32;
                        for dy in -rad..=rad {
                            let sy = ((by as i32) + dy).clamp(0, (ch as i32) - 1) as usize;
                            let w = det_exp(-((dy * dy) as f32) * inv_2s2);
                            sum_wv += w * chem_b[sy * cw + bx];
                            sum_w += w;
                        }
                        *dst = if sum_w > 0.0 { sum_wv / sum_w } else { 0.0 };
                    }
                });
        }

        for u in &sublayer_uniforms {
            let n_cells = (u.cell_grid_w as usize) * (u.cell_grid_h as usize);
            cell_counts.resize(n_cells, 0);
            cell_crystals.resize(n_cells * stride, [0, 0]);

            // Pass 1: Procedural crystal generation + Poisson activation threshold.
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
                        let mut irrad = scene.sample_bilinear(x_um, y_um) * u.exposure_scale;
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
                                let inhib = sample_chem_bilinear(&chem_a, u, chem_x_um, chem_y_um);
                                let dev_mod = 1.0 / (1.0 + u.exhaustion_strength * inhib);
                                let d = (u.peak_density * dev_mod).min(MAX_PEAK_DENSITY);
                                let r_scale = 0.88 + 0.12 * dev_mod.clamp(0.5, 1.5);
                                (d, radius * u.clump_radius_scale * r_scale)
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

            // Pass 2: 3x3 cell gather onto micron optical density & screening grids (zero atomics).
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
                                let (rx, ry, unexposed_r_norm) = unpack_crystal_pos_and_r(packed[0]);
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
                    *od += added_d;
                    if u.unexposed_shielding_od > 0.0 {
                        *screen_od += added_screen;
                    }
                });
        }

        // Pass 3a: Convert micron optical density to Callier Beer-Lambert transmittance once per texel.
        let base_d_min = profile.base_d_min;
        let callier_q = profile.scanner.callier_q;
        let callier_sat = profile.scanner.callier_saturation;
        let micron_transmittance: Vec<f32> = optical_density
            .par_iter()
            .map(|&d| {
                let d_eff = callier_effective_density(d, base_d_min, callier_q, callier_sat);
                (-LN_10 * d_eff).exp()
            })
            .collect();

        // Pass 3b: Virtual scanner/enlarger Gaussian PSF readout.
        let out_len = (tile.out_w as usize) * (tile.out_h as usize);
        let mut readout_transmittance = vec![0.0f32; out_len];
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

                let mut sum_wt = 0.0f32;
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
                            sum_wt += w * trans;
                            sum_w += w;
                        }
                    }
                }

                *out_t = if sum_w > 0.0 { sum_wt / sum_w } else { 1.0 };
            });

        Ok(TileResult {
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
