use film::engine::FilmTileEngine;
use film::engine::color::ColorFilmTileEngine;
use film::engine::color_cpu::ColorCpuTileEngine;
use film::engine::color_wgpu::ColorWgpuTileEngine;
use film::engine::cpu::CpuTileEngine;
use film::engine::wgpu_engine::WgpuTileEngine;
use film::profile::{BayerProfile, FilmProfile};
use film::raw_bayer::{
    merge_bracketed_mosaics, recover_clipped_highlights, simulate_bayer_mosaic,
    simulate_bracketed_bayer_mosaics, splat_bayer_to_irradiance,
};
use film::readout::{
    AutoMeterConfig, MeterMode, apply_print_paper, apply_print_paper_rgb_offsets,
    solve_auto_print_exposure_bw, solve_auto_print_exposure_rgb,
};
use film::scene::{IrradianceField, RgbIrradianceField};
use film::tiling::{CropRect, RenderConfig, plan_tiles, render_tiled, render_tiled_color};

#[test]
fn auto_print_metering_neutralizes_color_and_exposure() {
    let bw = FilmProfile::default_bw().expect("bw profile");
    let color = FilmProfile::default_color().expect("color profile");

    // 1. B&W: heavily under-exposed vs over-exposed uniform negatives should both meter to 0.18
    let w = 64u32;
    let h = 64u32;
    let n = (w as usize) * (h as usize);
    for t_val in [0.04f32, 0.48f32] {
        let neg = vec![t_val; n];
        for mode in [MeterMode::Center, MeterMode::Average, MeterMode::Spot] {
            let offset = solve_auto_print_exposure_bw(
                &neg,
                w,
                h,
                &bw.paper,
                AutoMeterConfig {
                    mode,
                    target_reflectance: 0.18,
                    color_head_strength: 1.0,
                    ..AutoMeterConfig::default()
                },
            );
            let print = apply_print_paper(&neg, &bw.paper, Some(offset));
            let mean: f32 = print.iter().sum::<f32>() / (print.len() as f32);
            assert!(
                (mean - 0.18).abs() < 0.02,
                "B&W auto meter ({mode:?}, t={t_val}) expected ~0.18, got {mean}"
            );
        }
    }

    // 2. Spot vs Average weighting: bright center subject (t=0.05) surrounded by dark border (t=0.55)
    let mut spot_neg = vec![0.55f32; n];
    for y in 22..42u32 {
        for x in 22..42u32 {
            spot_neg[(y * w + x) as usize] = 0.05;
        }
    }
    let off_spot = solve_auto_print_exposure_bw(
        &spot_neg,
        w,
        h,
        &bw.paper,
        AutoMeterConfig {
            mode: MeterMode::Spot,
            target_reflectance: 0.18,
            color_head_strength: 1.0,
            ..AutoMeterConfig::default()
        },
    );
    let print_spot = apply_print_paper(&spot_neg, &bw.paper, Some(off_spot));
    let center_r = print_spot[(32 * w + 32) as usize];
    assert!(
        (center_r - 0.18).abs() < 0.02,
        "Spot meter should place center patch near 0.18, got {center_r}"
    );

    // 3. Color negative with strong tungsten cast: head_strength=1.0 neutralizes, 0.0 preserves cast
    let mut rgb_neg = vec![[0.24f32, 0.11f32, 0.04f32]; n];
    // Add a tiny extreme beacon corner to confirm outlier rejection
    rgb_neg[0] = [0.001, 0.001, 0.001];

    let off_neutral = solve_auto_print_exposure_rgb(
        &rgb_neg,
        w,
        h,
        &color.paper,
        AutoMeterConfig {
            mode: MeterMode::Center,
            target_reflectance: 0.18,
            color_head_strength: 1.0,
            ..AutoMeterConfig::default()
        },
    );
    let print_neutral = apply_print_paper_rgb_offsets(&rgb_neg, &color.paper, off_neutral);
    let px_n = print_neutral[(32 * w + 32) as usize];
    assert!(
        (px_n[0] - 0.18).abs() < 0.02
            && (px_n[1] - 0.18).abs() < 0.02
            && (px_n[2] - 0.18).abs() < 0.02,
        "Color-head strength=1.0 should neutralize to [0.18, 0.18, 0.18], got {px_n:?}"
    );

    let off_nocast = solve_auto_print_exposure_rgb(
        &rgb_neg,
        w,
        h,
        &color.paper,
        AutoMeterConfig {
            mode: MeterMode::Center,
            target_reflectance: 0.18,
            color_head_strength: 0.0,
            ..AutoMeterConfig::default()
        },
    );
    let print_nocast = apply_print_paper_rgb_offsets(&rgb_neg, &color.paper, off_nocast);
    let px_u = print_nocast[(32 * w + 32) as usize];
    assert!(
        (px_u[0] - px_u[2]).abs() > 0.08,
        "Color-head strength=0.0 should preserve color cast imbalance, got {px_u:?}"
    );
}

#[test]
fn bracketed_hdr_raw_merge_measures_super_white() {
    let w = 160u32;
    let h = 160u32;
    let white = 128.0f32;
    let n = (w as usize) * (h as usize);
    let mut r = vec![0.0f32; n];
    let mut g = vec![0.0f32; n];
    let mut b = vec![0.0f32; n];

    // Background shadow (0.04 * white) + super-white 16x white orb at (104, 80)
    for y in 0..h {
        for x in 0..w {
            let idx = (y as usize) * (w as usize) + (x as usize);
            let dx = (x as f32) - 104.0;
            let dy = (y as f32) - 80.0;
            let d2 = (dx * dx + dy * dy) / (18.0 * 18.0);
            let orb = (16.0 * white) * (-d2).exp();
            let val = 0.04 * white + orb;
            r[idx] = val;
            g[idx] = val;
            b[idx] = val;
        }
    }

    let scene = RgbIrradianceField::new(w, h, 0.8, 0.8, r, g, b).expect("valid scene");
    let cfg = BayerProfile::default();
    let evs = [-4.5f32, 0.0, 3.0];
    let mosaics =
        simulate_bracketed_bayer_mosaics(&scene, white, cfg.clip_threshold, &evs, 42);

    // 1. Merge using EXIF EV metadata
    let (mut merged, resolved_evs) =
        merge_bracketed_mosaics(&mosaics, None, &cfg).expect("EXIF bracket merge");
    assert!((resolved_evs[0] + 4.5).abs() < 1e-4 && (resolved_evs[2] - 3.0).abs() < 1e-4);
    let residual_clipped = merged.clipped.iter().filter(|&&c| c == 1).count();
    assert_eq!(
        residual_clipped, 0,
        "16x highlight should still be below ~22x clip ceiling across -4.5/0/+3 EV bracket"
    );
    recover_clipped_highlights(&mut merged, &cfg);
    let splatted = splat_bayer_to_irradiance(&merged, &cfg).expect("PSF splat");

    let center_idx = 80 * (w as usize) + 104;
    let peak_g = splatted.g[center_idx];
    let expected_peak = 16.0 * white;
    let rel_err = (peak_g - expected_peak).abs() / expected_peak;
    eprintln!(
        "HDR bracket merge peak: expected={expected_peak:.1}, measured={peak_g:.1} (rel_err={rel_err:.4})"
    );
    assert!(
        rel_err < 0.10,
        "expected measured 16x super-white peak within 10%, got {peak_g} vs {expected_peak}"
    );

    // 2. Shadow noise comparison: merged HDR should have lower shadow std than the -3 EV frame alone
    let dark_only = splat_bayer_to_irradiance(&mosaics[0], &cfg).expect("dark splat");
    let patch_std = |plane: &[f32]| -> f32 {
        let mut vals = Vec::new();
        for y in 12..44usize {
            for x in 12..44usize {
                vals.push(plane[y * (w as usize) + x]);
            }
        }
        let mean = vals.iter().sum::<f32>() / (vals.len() as f32);
        let var = vals
            .iter()
            .map(|&v| (v - mean) * (v - mean))
            .sum::<f32>()
            / (vals.len() as f32);
        var.sqrt()
    };
    let std_merged = patch_std(&splatted.g);
    let std_dark = patch_std(&dark_only.g) * (4.5f32).exp2();
    eprintln!("HDR shadow noise std: merged={std_merged:.4} vs -4.5EV={std_dark:.4}");
    assert!(
        std_merged < std_dark * 0.5,
        "expected merged HDR shadow noise < 0.5x of -4.5EV frame alone ({std_merged} vs {std_dark})"
    );

    // 3. Automatic median-ratio EV estimation (when EXIF exposure_ev is None)
    let mut no_exif = mosaics.clone();
    for m in &mut no_exif {
        m.exposure_ev = None;
    }
    let (_, auto_evs) = merge_bracketed_mosaics(&no_exif, None, &cfg).expect("auto gain merge");
    eprintln!("Auto-estimated bracket EVs: {auto_evs:?}");
    assert!(
        (auto_evs[0] + 4.5).abs() < 0.20 && (auto_evs[2] - 3.0).abs() < 0.15,
        "auto EV estimation drifted: {auto_evs:?}"
    );

    // Ensure single-exposure simulate_bayer_mosaic still populates exposure_ev
    let single = simulate_bayer_mosaic(&scene, white, cfg.clip_threshold, 7);
    assert_eq!(single.exposure_ev, Some(0.0));
}

#[test]
fn vertical_self_shielding_and_yellow_filter_physics() {
    // 1. B&W vertical self-shielding: CPU/GPU parity, seamless tile boundary, and lower-layer attenuation
    let mut bw_shield = FilmProfile::default_bw().expect("bw profile");
    bw_shield.chemistry.enabled = false;
    bw_shield.sublayers[0].unexposed_shielding_od = 0.80;
    bw_shield.sublayers[1].unexposed_shielding_od = 0.50;
    bw_shield.sublayers[2].unexposed_shielding_od = 0.0;

    let mut bw_noshield = bw_shield.clone();
    for s in &mut bw_noshield.sublayers {
        s.unexposed_shielding_od = 0.0;
    }

    let w = 256u32;
    let h = 256u32;
    let mut data = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        let yn = (y as f32 + 0.5) / (h as f32);
        for x in 0..w {
            let xn = (x as f32 + 0.5) / (w as f32);
            let grad = 20.0 + 120.0 * xn;
            let spot = 80.0 * (-((xn - 0.5).powi(2) + (yn - 0.5).powi(2)) / 0.04).exp();
            data.push(grad + spot);
        }
    }
    let scene_bw = IrradianceField::new(w, h, 1.0, 1.0, data).expect("bw scene");

    let crop_parity = CropRect {
        x_mm: 0.2,
        y_mm: 0.2,
        w_mm: 0.128,
        h_mm: 0.128,
    };
    let (_, _, tiles) = plan_tiles(crop_parity, 250.0, 256.0, &bw_shield, true).expect("plan");
    let mut cpu_bw = CpuTileEngine::new();
    let mut gpu_bw = WgpuTileEngine::new().expect("wgpu bw");

    let cpu_res = cpu_bw
        .simulate_tile(&scene_bw, &bw_shield, &tiles[0], 1.0, 77)
        .expect("cpu shield");
    let gpu_res = gpu_bw
        .simulate_tile(&scene_bw, &bw_shield, &tiles[0], 1.0, 77)
        .expect("gpu shield");

    let cpu_od = cpu_res.micron_density.as_ref().expect("cpu od");
    let gpu_od = gpu_res.micron_density.as_ref().expect("gpu od");
    let mut od_max = 0.0f32;
    let mut od_sum = 0.0f64;
    for (a, b) in cpu_od.iter().zip(gpu_od.iter()) {
        let d = (a - b).abs();
        od_max = od_max.max(d);
        od_sum += d as f64;
    }
    let od_mean = od_sum / (cpu_od.len() as f64);
    let t_max = cpu_res
        .readout_transmittance
        .iter()
        .zip(gpu_res.readout_transmittance.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "B&W self-shielding CPU/GPU parity -> OD max={od_max:.6e}, mean={od_mean:.6e}, readout T max={t_max:.6e}"
    );
    assert!(od_max < 1e-3 && od_mean < 1e-5 && t_max < 1e-4);

    // Seamless tile boundary with shielding enabled
    let crop_split = CropRect {
        x_mm: 0.1,
        y_mm: 0.1,
        w_mm: 0.256,
        h_mm: 0.128,
    };
    let single = render_tiled(
        &mut gpu_bw,
        &scene_bw,
        &bw_shield,
        RenderConfig {
            crop: crop_split,
            px_per_mm: 250.0,
            tile_core_um: 512.0,
            exposure_scale: 1.0,
            seed: 42,
            verbose: false,
        },
    )
    .expect("single");
    let split = render_tiled(
        &mut gpu_bw,
        &scene_bw,
        &bw_shield,
        RenderConfig {
            crop: crop_split,
            px_per_mm: 250.0,
            tile_core_um: 128.0,
            exposure_scale: 1.0,
            seed: 42,
            verbose: false,
        },
    )
    .expect("split");
    let tile_diff = single
        .transmittance
        .iter()
        .zip(split.transmittance.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        tile_diff < 1e-5,
        "B&W self-shielding tile boundary mismatch: {tile_diff}"
    );

    // Shielding lowers exposure in deeper sublayers -> higher negative transmittance
    let no_shield_out = render_tiled(
        &mut gpu_bw,
        &scene_bw,
        &bw_noshield,
        RenderConfig {
            crop: crop_split,
            px_per_mm: 250.0,
            tile_core_um: 512.0,
            exposure_scale: 1.0,
            seed: 42,
            verbose: false,
        },
    )
    .expect("no shield");
    let mean_t = |buf: &[f32]| buf.iter().sum::<f32>() / (buf.len() as f32);
    let mean_d =
        |buf: &[f32]| buf.iter().map(|&t| -t.max(1e-6).log10()).sum::<f32>() / (buf.len() as f32);
    let t_shield = mean_t(&single.transmittance);
    let t_noshield = mean_t(&no_shield_out.transmittance);
    let d_shield = mean_d(&single.transmittance);
    let d_noshield = mean_d(&no_shield_out.transmittance);
    eprintln!(
        "B&W self-shielding -> T_shield={t_shield:.4} vs T_noshield={t_noshield:.4}, D_shield={d_shield:.4} vs D_noshield={d_noshield:.4}"
    );
    assert!(
        t_shield > t_noshield && (d_noshield - d_shield) > 0.015,
        "expected self-shielding to reduce negative density (raise transmittance)"
    );

    // 2. Explicit yellow filter layer in Color Negative: pure-blue light must not expose Green/Red layers
    let mut color_yf = FilmProfile::default_color().expect("color profile");
    color_yf.chemistry.enabled = false;
    let mut color_noyf = color_yf.clone();
    color_noyf.yellow_filter_od_rgb = [0.0, 0.0, 0.0];

    let cw = 128u32;
    let ch = 128u32;
    let cn = (cw as usize) * (ch as usize);
    let blue_scene = RgbIrradianceField::new(
        cw,
        ch,
        0.5,
        0.5,
        vec![0.0f32; cn],
        vec![0.0f32; cn],
        vec![120.0f32; cn],
    )
    .expect("pure blue scene");

    let c_crop = CropRect {
        x_mm: 0.1,
        y_mm: 0.1,
        w_mm: 0.128,
        h_mm: 0.128,
    };
    let (_, _, c_tiles) = plan_tiles(c_crop, 250.0, 256.0, &color_yf, true).expect("plan color");
    let mut gpu_c = ColorWgpuTileEngine::new().expect("wgpu color");
    let res_yf = gpu_c
        .simulate_tile(&blue_scene, &color_yf, &c_tiles[0], 1.0, 42)
        .expect("yf tile");
    let res_noyf = gpu_c
        .simulate_tile(&blue_scene, &color_noyf, &c_tiles[0], 1.0, 42)
        .expect("no-yf tile");

    let base_rgb = color_yf.effective_base_d_min_rgb();
    let mean_od = |od: &[[f32; 3]]| -> [f32; 3] {
        let mut s = [0.0f64; 3];
        for px in od {
            s[0] += (px[0] - base_rgb[0]) as f64;
            s[1] += (px[1] - base_rgb[1]) as f64;
            s[2] += (px[2] - base_rgb[2]) as f64;
        }
        let n = od.len() as f64;
        [(s[0] / n) as f32, (s[1] / n) as f32, (s[2] / n) as f32]
    };
    let od_yf = mean_od(res_yf.micron_density.as_ref().expect("od yf"));
    let od_noyf = mean_od(res_noyf.micron_density.as_ref().expect("od noyf"));
    eprintln!("Yellow filter pure-blue exposure net OD -> with_yf={od_yf:?}, no_yf={od_noyf:?}");
    assert!(
        od_yf[1] < od_noyf[1] * 0.25 && od_yf[0] < od_noyf[0] * 0.25,
        "expected yellow filter to suppress blue contamination of G/R layers: {od_yf:?} vs {od_noyf:?}"
    );
    assert!(
        od_yf[2] > od_noyf[2] * 0.85,
        "expected yellow filter to leave top Blue layer exposure intact: {od_yf:?} vs {od_noyf:?}"
    );
}

#[test]
fn discrete_crystal_chemistry_and_coupler_depletion() {
    let mut profile = FilmProfile::default_color().expect("color profile");
    profile.chemistry.enabled = true;
    profile.chemistry.discrete_crystals = true;
    profile.chemistry.exhaustion_strength = 0.65;
    profile.chemistry.coupler_depletion_strength = 0.35;

    // 1. Mackie edge enhancement + CPU/GPU parity with discrete crystal chemistry
    let w = 256u32;
    let h = 128u32;
    let n = (w as usize) * (h as usize);
    let mut r = vec![0.0f32; n];
    let mut g = vec![0.0f32; n];
    let mut b = vec![0.0f32; n];
    for y in 0..h {
        for x in 0..w {
            let v = if x < w / 2 { 4.0 } else { 150.0 };
            let idx = (y as usize) * (w as usize) + (x as usize);
            r[idx] = v;
            g[idx] = v;
            b[idx] = v;
        }
    }
    let scene = RgbIrradianceField::new(w, h, 0.512, 0.256, r, g, b).expect("step scene");
    let crop = CropRect {
        x_mm: 0.0,
        y_mm: 0.0,
        w_mm: 0.512,
        h_mm: 0.256,
    };
    let cfg = RenderConfig {
        crop,
        px_per_mm: 250.0,
        tile_core_um: 512.0,
        exposure_scale: 1.0,
        seed: 55,
        verbose: false,
    };

    let mut cpu = ColorCpuTileEngine::new();
    let mut gpu = ColorWgpuTileEngine::new().expect("wgpu color");
    let out_cpu = render_tiled_color(&mut cpu, &scene, &profile, cfg).expect("cpu render");
    let out_gpu = render_tiled_color(&mut gpu, &scene, &profile, cfg).expect("gpu render");

    let total_channels = out_cpu.transmittance.len() * 3;
    let mut t_sum = 0.0f64;
    let mut t_max = 0.0f32;
    let mut over_1e4 = 0usize;
    for (a, b) in out_cpu.transmittance.iter().zip(out_gpu.transmittance.iter()) {
        for c in 0..3 {
            let d = (a[c] - b[c]).abs();
            t_sum += d as f64;
            t_max = t_max.max(d);
            if d > 1e-4 {
                over_1e4 += 1;
            }
        }
    }
    let mean_err = (t_sum / total_channels as f64) as f32;
    eprintln!(
        "Discrete chemistry CPU/GPU readout T mean={mean_err:.6e}, over_1e4={over_1e4}/{total_channels}, max={t_max:.6e}"
    );
    assert!(
        mean_err < 5e-5 && over_1e4 * 15 <= total_channels && t_max < 5e-3,
        "discrete chemistry parity mismatch: mean={mean_err}, over_1e4={over_1e4}/{total_channels}, max={t_max}"
    );
    assert!(
        gpu.peak_gpu_memory_bytes() < 80 * 1024 * 1024,
        "peak GPU memory exceeded 80 MB: {}",
        gpu.peak_gpu_memory_bytes()
    );

    let col_mean_density = |trans: &[[f32; 3]], x: u32| -> f32 {
        let mut s = 0.0f64;
        for y in 6..(out_gpu.height - 6) {
            let t = trans[(y * out_gpu.width + x) as usize][1].max(1e-6);
            s += -(t.log10()) as f64;
        }
        (s / ((out_gpu.height - 12) as f64)) as f32
    };
    let d_bright_edge = (col_mean_density(&out_gpu.transmittance, 65)
        + col_mean_density(&out_gpu.transmittance, 66))
        * 0.5;
    let d_bright_int = (col_mean_density(&out_gpu.transmittance, 102)
        + col_mean_density(&out_gpu.transmittance, 106))
        * 0.5;
    assert!(
        d_bright_edge - d_bright_int > 0.02,
        "expected discrete Mackie crest > 0.02, got {}",
        d_bright_edge - d_bright_int
    );

    // 2. Seamless color tile boundary (1-tile vs 2-tile split)
    let split = render_tiled_color(
        &mut gpu,
        &scene,
        &profile,
        RenderConfig {
            tile_core_um: 256.0,
            ..cfg
        },
    )
    .expect("split color");
    let mut tile_sum = 0.0f64;
    let mut tile_max = 0.0f32;
    let mut tile_over_1e4 = 0usize;
    for (a, b) in out_gpu.transmittance.iter().zip(split.transmittance.iter()) {
        for c in 0..3 {
            let d = (a[c] - b[c]).abs();
            tile_sum += d as f64;
            tile_max = tile_max.max(d);
            if d > 1e-4 {
                tile_over_1e4 += 1;
            }
        }
    }
    let tile_mean = (tile_sum / (total_channels as f64)) as f32;
    let mut seam_sum = 0.0f64;
    let mut seam_count = 0usize;
    for y in 0..out_gpu.height {
        for x in 62..66 {
            let idx = (y * out_gpu.width + x) as usize;
            for c in 0..3 {
                seam_sum += (out_gpu.transmittance[idx][c] - split.transmittance[idx][c]).abs() as f64;
                seam_count += 1;
            }
        }
    }
    let seam_mean = (seam_sum / (seam_count as f64)) as f32;
    eprintln!(
        "Discrete chemistry tile boundary mean={tile_mean:.6e}, seam_mean={seam_mean:.6e}, over_1e4={tile_over_1e4}/{total_channels}, max={tile_max:.6e}"
    );
    assert!(
        tile_mean < 5e-5 && seam_mean < 5e-5 && tile_over_1e4 * 20 <= total_channels && tile_max < 1e-2,
        "color discrete chemistry tile boundary mismatch: mean={tile_mean}, seam_mean={seam_mean}, over_1e4={tile_over_1e4}/{total_channels}, max={tile_max}"
    );

    // 3. Localized coupler depletion compresses dense highlights more than shadows
    let mut profile_nodep = profile.clone();
    profile_nodep.chemistry.coupler_depletion_strength = 0.0;
    let out_nodep =
        render_tiled_color(&mut gpu, &scene, &profile_nodep, cfg).expect("nodep render");

    let d_shadow_dep = col_mean_density(&out_gpu.transmittance, 24);
    let d_shadow_nodep = col_mean_density(&out_nodep.transmittance, 24);
    let d_high_dep = col_mean_density(&out_gpu.transmittance, 104);
    let d_high_nodep = col_mean_density(&out_nodep.transmittance, 104);
    let shadow_drop = d_shadow_nodep - d_shadow_dep;
    let high_drop = d_high_nodep - d_high_dep;
    eprintln!(
        "Coupler depletion -> shadow drop={shadow_drop:.4}, highlight drop={high_drop:.4}"
    );
    assert!(
        high_drop > 0.05 && high_drop > shadow_drop * 4.0,
        "expected coupler depletion to compress highlights strongly vs shadows: high={high_drop}, shadow={shadow_drop}"
    );
}
