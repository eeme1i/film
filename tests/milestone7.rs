use film::engine::FilmTileEngine;
use film::engine::color::ColorFilmTileEngine;
use film::engine::color_cpu::ColorCpuTileEngine;
use film::engine::color_wgpu::ColorWgpuTileEngine;
use film::engine::cpu::CpuTileEngine;
use film::engine::wgpu_engine::WgpuTileEngine;
use film::optical::build_fresnel_halation_kernel_multibounce;
use film::profile::{FilmProfile, FilmStock};
use film::readout::{
    AutoMeterConfig, MeterMode, apply_print_paper, apply_print_paper_rgb_offsets,
    apply_veiling_flare_spatial, solve_auto_print_exposure_bw, solve_auto_print_exposure_rgb,
    williams_clapper_reflectance,
};
use film::scene::{IrradianceField, RgbIrradianceField};
use film::tiling::{CropRect, RenderConfig, plan_tiles, render_tiled, render_tiled_color};

#[test]
fn multibounce_2d_bessel_halation_physics() {
    let cine = FilmProfile::from_stock(FilmStock::Cinestill800t).expect("cinestill");
    let pixel_um = 5.0f32;
    let radius_px = 140usize;
    let side = 2 * radius_px + 1;

    let k_1 = build_fresnel_halation_kernel_multibounce(
        pixel_um,
        radius_px,
        cine.optics.base_thickness_um,
        cine.optics.base_ior,
        cine.optics.base_absorption_per_mm,
        cine.optics.emulsion_scatter_um,
        1,
        0.0,
    );
    let k_4 = build_fresnel_halation_kernel_multibounce(
        pixel_um,
        radius_px,
        cine.optics.base_thickness_um,
        cine.optics.base_ior,
        cine.optics.base_absorption_per_mm,
        cine.optics.emulsion_scatter_um,
        4,
        cine.optics.emulsion_return_reflectance,
    );

    let sum1: f32 = k_1.iter().sum();
    let sum4: f32 = k_4.iter().sum();
    assert!((sum1 - 1.0).abs() < 1e-4, "k_1 sum={sum1}");
    assert!((sum4 - 1.0).abs() < 1e-4, "k_4 sum={sum4}");

    // Radial symmetry check across +X, -X, +Y, -Y at dx=45 px
    let off = 45usize;
    let v_px = k_4[radius_px * side + (radius_px + off)];
    let v_nx = k_4[radius_px * side + (radius_px - off)];
    let v_py = k_4[(radius_px + off) * side + radius_px];
    let v_ny = k_4[(radius_px - off) * side + radius_px];
    assert!(
        (v_px - v_nx).abs() < 1e-7
            && (v_px - v_py).abs() < 1e-7
            && (v_px - v_ny).abs() < 1e-7,
        "expected radial symmetry: {v_px}, {v_nx}, {v_py}, {v_ny}"
    );

    // Primary TIR peak near r_c = 2 * h * tan(asin(1/n))
    let sin_c = 1.0 / cine.optics.base_ior;
    let r_c_um = 2.0 * cine.optics.base_thickness_um * sin_c / (1.0 - sin_c * sin_c).sqrt();
    let mut peak_r_um = 0.0f32;
    let mut peak_val = 0.0f32;
    for dx in 0..=radius_px {
        let v = k_4[radius_px * side + (radius_px + dx)];
        if v > peak_val {
            peak_val = v;
            peak_r_um = (dx as f32) * pixel_um;
        }
    }
    assert!(
        (peak_r_um - r_c_um).abs() <= 25.0,
        "expected primary TIR peak near {r_c_um:.1} um, got {peak_r_um:.1} um"
    );

    // Outer waveguide wing (~2 * r_c) receives substantially more energy with 4 bounces
    let outer_start = ((2.0 * r_c_um / pixel_um).round() as usize).saturating_sub(5);
    let outer_end = (outer_start + 35).min(radius_px);
    let wing_1: f32 = (outer_start..=outer_end)
        .map(|dx| k_1[radius_px * side + (radius_px + dx)])
        .sum();
    let wing_4: f32 = (outer_start..=outer_end)
        .map(|dx| k_4[radius_px * side + (radius_px + dx)])
        .sum();
    eprintln!("2D Bessel halation outer wing (~2*r_c): 1-bounce={wing_1:.6}, 4-bounce={wing_4:.6}");
    assert!(
        wing_4 > wing_1 * 1.15,
        "expected 4-bounce waveguide to enrich outer halo ring: 4-bounce={wing_4} vs 1-bounce={wing_1}"
    );
}

#[test]
fn reciprocity_law_failure_bw_and_color_parity() {
    // 1. B&W CPU/GPU parity + LIRF shadow steepening + HIRF loss
    let mut bw = FilmProfile::from_stock(FilmStock::TriX).expect("tri-x");
    bw.reciprocity.enabled = true;
    bw.reciprocity.exposure_time_s = Some(30.0);

    let w = 256u32;
    let h = 128u32;
    let mut data = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        let yn = (y as f32 + 0.5) / (h as f32);
        for x in 0..w {
            let xn = (x as f32 + 0.5) / (w as f32);
            // Left half: shadow (E=16), Right half: highlight (E=220) + subtle gradient
            let base = if xn < 0.5 { 16.0 } else { 220.0 };
            data.push(base * (0.9 + 0.2 * yn));
        }
    }
    let scene_bw = IrradianceField::new(w, h, 0.512, 0.256, data).expect("bw scene");

    let crop_p = CropRect {
        x_mm: 0.12,
        y_mm: 0.06,
        w_mm: 0.128,
        h_mm: 0.128,
    };
    let (_, _, tiles) = plan_tiles(crop_p, 250.0, 256.0, &bw, true).expect("plan");
    let mut cpu_bw = CpuTileEngine::new();
    let mut gpu_bw = WgpuTileEngine::new().expect("wgpu bw");

    let cpu_res = cpu_bw
        .simulate_tile(&scene_bw, &bw, &tiles[0], 1.0, 42)
        .expect("cpu lirf");
    let gpu_res = gpu_bw
        .simulate_tile(&scene_bw, &bw, &tiles[0], 1.0, 42)
        .expect("gpu lirf");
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
        "B&W reciprocity (30s) CPU/GPU parity -> OD max={od_max:.4e}, mean={od_mean:.4e}, T max={t_max:.4e}"
    );
    assert!(od_max < 1e-3 && od_mean < 1e-5 && t_max < 1e-4);

    let full_crop = CropRect {
        x_mm: 0.0,
        y_mm: 0.0,
        w_mm: 0.512,
        h_mm: 0.256,
    };
    let cfg = RenderConfig {
        crop: full_crop,
        px_per_mm: 250.0,
        tile_core_um: 512.0,
        exposure_scale: 1.0,
        seed: 42,
        verbose: false,
    };

    let mut bw_ideal = bw.clone();
    bw_ideal.reciprocity.enabled = false;
    let mut bw_hirf = bw.clone();
    bw_hirf.reciprocity.exposure_time_s = Some(2e-6);

    let out_ideal = render_tiled(&mut gpu_bw, &scene_bw, &bw_ideal, cfg).expect("ideal");
    let out_lirf = render_tiled(&mut gpu_bw, &scene_bw, &bw, cfg).expect("lirf");
    let out_hirf = render_tiled(&mut gpu_bw, &scene_bw, &bw_hirf, cfg).expect("hirf");

    let side_net_d = |trans: &[f32], left: bool| -> f32 {
        let x0 = if left { 8 } else { out_ideal.width / 2 + 8 };
        let x1 = if left {
            out_ideal.width / 2 - 8
        } else {
            out_ideal.width - 8
        };
        let mut s = 0.0f64;
        let mut cnt = 0usize;
        for y in 8..(out_ideal.height - 8) {
            for x in x0..x1 {
                let t = trans[(y * out_ideal.width + x) as usize].max(1e-6);
                s += (-(t.log10()) - bw.base_d_min) as f64;
                cnt += 1;
            }
        }
        (s / (cnt as f64)) as f32
    };

    let sh_ideal = side_net_d(&out_ideal.transmittance, true);
    let sh_lirf = side_net_d(&out_lirf.transmittance, true);
    let hi_ideal = side_net_d(&out_ideal.transmittance, false);
    let hi_lirf = side_net_d(&out_lirf.transmittance, false);
    let hi_hirf = side_net_d(&out_hirf.transmittance, false);

    let sh_frac_loss = (sh_ideal - sh_lirf) / sh_ideal.max(1e-4);
    let hi_frac_loss = (hi_ideal - hi_lirf) / hi_ideal.max(1e-4);
    eprintln!(
        "B&W reciprocity -> shadow D ideal={sh_ideal:.4} vs 30s={sh_lirf:.4} (loss={:.1}%); high ideal={hi_ideal:.4} vs 30s={hi_lirf:.4} (loss={:.1}%), 2e-6s={hi_hirf:.4}",
        sh_frac_loss * 100.0,
        hi_frac_loss * 100.0
    );
    assert!(sh_lirf < sh_ideal * 0.85 && hi_lirf < hi_ideal);
    assert!(
        sh_frac_loss > hi_frac_loss,
        "expected stronger fractional LIRF density loss in shadows ({sh_frac_loss}) than highlights ({hi_frac_loss})"
    );
    assert!(
        hi_hirf < hi_ideal * 0.95,
        "expected HIRF density loss at 2e-6s: hirf={hi_hirf} vs ideal={hi_ideal}"
    );

    // 2. Color negative long-exposure parity & differential R/B crossover shift
    let mut color = FilmProfile::from_stock(FilmStock::Portra400).expect("portra");
    color.reciprocity.enabled = true;
    color.reciprocity.exposure_time_s = Some(30.0);

    let cn = (w * h) as usize;
    let scene_rgb = RgbIrradianceField::new(
        w,
        h,
        0.512,
        0.256,
        vec![24.0; cn],
        vec![24.0; cn],
        vec![24.0; cn],
    )
    .expect("flat color");

    let mut cpu_c = ColorCpuTileEngine::new();
    let mut gpu_c = ColorWgpuTileEngine::new().expect("wgpu color");
    let out_c_cpu = render_tiled_color(&mut cpu_c, &scene_rgb, &color, cfg).expect("cpu color");
    let out_c_gpu = render_tiled_color(&mut gpu_c, &scene_rgb, &color, cfg).expect("gpu color");
    let mut c_sum = 0.0f64;
    for (a, b) in out_c_cpu.transmittance.iter().zip(out_c_gpu.transmittance.iter()) {
        for ch in 0..3 {
            c_sum += (a[ch] - b[ch]).abs() as f64;
        }
    }
    let c_mean = (c_sum / ((out_c_cpu.transmittance.len() * 3) as f64)) as f32;
    assert!(c_mean < 5e-5, "color reciprocity CPU/GPU mismatch: {c_mean}");
    assert!(gpu_c.peak_gpu_memory_bytes() < 80 * 1024 * 1024);

    let mut color_ideal = color.clone();
    color_ideal.reciprocity.enabled = false;
    let out_c_ideal =
        render_tiled_color(&mut gpu_c, &scene_rgb, &color_ideal, cfg).expect("gpu color ideal");

    let mean_rgb = |buf: &[[f32; 3]]| -> [f32; 3] {
        let mut s = [0.0f64; 3];
        for px in buf {
            s[0] += -px[0].max(1e-6).log10() as f64;
            s[1] += -px[1].max(1e-6).log10() as f64;
            s[2] += -px[2].max(1e-6).log10() as f64;
        }
        let n = buf.len() as f64;
        [(s[0] / n) as f32, (s[1] / n) as f32, (s[2] / n) as f32]
    };
    let d_ideal = mean_rgb(&out_c_ideal.transmittance);
    let d_long = mean_rgb(&out_c_gpu.transmittance);
    let drop_r = d_ideal[0] - d_long[0];
    let drop_b = d_ideal[2] - d_long[2];
    eprintln!(
        "Color 30s LIRF density drops -> R={drop_r:.4}, B={drop_b:.4} (ideal={d_ideal:?}, 30s={d_long:?})"
    );
    assert!(
        drop_b > drop_r + 0.015,
        "expected stronger blue LIRF loss than red (Portra R=0.18 vs B=0.25): R={drop_r}, B={drop_b}"
    );
}

#[test]
fn dynamic_c41_orange_mask_bleaching_and_callier_saturation() {
    // 1. Dynamic C-41 orange mask bleaching: parity + reduced G crosstalk under pure-red exposure
    let mut color_mask = FilmProfile::from_stock(FilmStock::Portra400).expect("portra");
    color_mask.chemistry.enabled = false;
    color_mask.mask.enabled = true;
    for sub in &mut color_mask.sublayers {
        if sub.color_layer == 1 {
            sub.spectral_sensitivity_rgb[0] = 0.0;
        }
    }

    let mut color_static = color_mask.clone();
    color_static.mask.enabled = false;

    let w = 128u32;
    let h = 64u32;
    let n = (w * h) as usize;
    let mut r = vec![0.0f32; n];
    let g = vec![0.0f32; n];
    let b = vec![0.0f32; n];
    // Left half unexposed, right half strong pure-red exposure (forms cyan dye)
    for y in 0..h {
        for x in 0..w {
            r[(y * w + x) as usize] = if x < w / 2 { 0.0 } else { 180.0 };
        }
    }
    let scene = RgbIrradianceField::new(w, h, 0.512, 0.256, r, g, b).expect("red step");
    let cfg = RenderConfig {
        crop: CropRect {
            x_mm: 0.0,
            y_mm: 0.0,
            w_mm: 0.512,
            h_mm: 0.256,
        },
        px_per_mm: 250.0,
        tile_core_um: 512.0,
        exposure_scale: 1.0,
        seed: 77,
        verbose: false,
    };

    let mut cpu = ColorCpuTileEngine::new();
    let mut gpu = ColorWgpuTileEngine::new().expect("wgpu color");
    let out_cpu = render_tiled_color(&mut cpu, &scene, &color_mask, cfg).expect("cpu mask");
    let out_gpu = render_tiled_color(&mut gpu, &scene, &color_mask, cfg).expect("gpu mask");
    let mut sum = 0.0f64;
    let mut max_e = 0.0f32;
    for (a, b) in out_cpu.transmittance.iter().zip(out_gpu.transmittance.iter()) {
        for c in 0..3 {
            let d = (a[c] - b[c]).abs();
            sum += d as f64;
            max_e = max_e.max(d);
        }
    }
    let mean_e = (sum / ((out_cpu.transmittance.len() * 3) as f64)) as f32;
    eprintln!("Dynamic C-41 mask CPU/GPU parity -> mean={mean_e:.4e}, max={max_e:.4e}");
    assert!(mean_e < 5e-5 && max_e < 5e-3);

    let out_static = render_tiled_color(&mut gpu, &scene, &color_static, cfg).expect("static mask");
    let side_dg = |buf: &[[f32; 3]], right: bool| -> f32 {
        let x0 = if right { w / 2 + 8 } else { 8 };
        let x1 = if right { w - 8 } else { w / 2 - 8 };
        let mut s = 0.0f64;
        let mut cnt = 0usize;
        for y in 6..(h - 6) {
            for x in x0..x1 {
                s += -buf[(y * w + x) as usize][1].max(1e-6).log10() as f64;
                cnt += 1;
            }
        }
        (s / (cnt as f64)) as f32
    };

    let dg_unexp_mask = side_dg(&out_gpu.transmittance, false);
    let dg_exp_mask = side_dg(&out_gpu.transmittance, true);
    let dg_unexp_static = side_dg(&out_static.transmittance, false);
    let dg_exp_static = side_dg(&out_static.transmittance, true);
    let clear_base_g = (color_mask.effective_base_d_min_rgb()[1] - color_mask.mask.cyan_mask_g).max(0.0);

    let drift_mask = (dg_exp_mask - dg_unexp_mask).abs();
    let drift_static = (dg_exp_static - dg_unexp_static).abs();
    eprintln!(
        "C-41 cyan mask bleaching -> static D_G drift={drift_static:.4}, dynamic D_G drift={drift_mask:.4}, floor={clear_base_g:.4}"
    );
    assert!(
        dg_exp_mask >= clear_base_g,
        "G density fell below clear_base_g: {dg_exp_mask} < {clear_base_g}"
    );
    assert!(
        drift_mask < drift_static * 0.35,
        "expected dynamic mask bleaching to cancel cyan unwanted G absorption: mask={drift_mask} vs static={drift_static}"
    );

    // 2. Callier Q(D) multiple-scattering saturation at high density
    let mut bw_lin = FilmProfile::from_stock(FilmStock::TriX).expect("tri-x");
    bw_lin.scanner.callier_q = 1.35;
    bw_lin.scanner.callier_saturation = 0.0;
    let mut bw_sat = bw_lin.clone();
    bw_sat.scanner.callier_saturation = 0.5;

    let mut bw_data = vec![0.0f32; n];
    for y in 0..h {
        for x in 0..w {
            bw_data[(y * w + x) as usize] = if x < w / 2 { 4.0 } else { 1200.0 };
        }
    }
    let bw_scene = IrradianceField::new(w, h, 0.512, 0.256, bw_data).expect("bw step");
    let mut bw_gpu = WgpuTileEngine::new().expect("wgpu bw");
    let res_lin = render_tiled(&mut bw_gpu, &bw_scene, &bw_lin, cfg).expect("lin");
    let res_sat = render_tiled(&mut bw_gpu, &bw_scene, &bw_sat, cfg).expect("sat");

    let bw_side_d = |buf: &[f32], right: bool| -> f32 {
        let x0 = if right { w / 2 + 8 } else { 8 };
        let x1 = if right { w - 8 } else { w / 2 - 8 };
        let mut s = 0.0f64;
        let mut cnt = 0usize;
        for y in 6..(h - 6) {
            for x in x0..x1 {
                s += -buf[(y * w + x) as usize].max(1e-6).log10() as f64;
                cnt += 1;
            }
        }
        (s / (cnt as f64)) as f32
    };
    let mid_drop = bw_side_d(&res_lin.transmittance, false) - bw_side_d(&res_sat.transmittance, false);
    let hi_drop = bw_side_d(&res_lin.transmittance, true) - bw_side_d(&res_sat.transmittance, true);
    eprintln!("Callier Q(D) saturation -> midtone D drop={mid_drop:.4}, highlight D drop={hi_drop:.4}");
    assert!(
        hi_drop > 0.025 && hi_drop > mid_drop * 3.0,
        "expected Callier saturation to curb highlight density far more than midtone: hi={hi_drop}, mid={mid_drop}"
    );
}

#[test]
fn williams_clapper_paper_and_spatial_veiling_flare() {
    // 1. Williams-Clapper reflectance is strictly darker than naive 10^(-D) in midtones/shadows
    for d in [0.25f32, 0.75, 1.50] {
        let t_one_way = (-0.5 * std::f32::consts::LN_10 * d).exp();
        let r_wc = williams_clapper_reflectance(t_one_way, 0.94, 1.53);
        let r_naive = (-std::f32::consts::LN_10 * d).exp();
        assert!(
            r_wc > 0.0 && r_wc < r_naive,
            "at D={d}, expected Williams-Clapper {r_wc} < naive {r_naive}"
        );
    }

    // Auto-print metering still converges accurately to 0.18 with williams_clapper = true
    let mut bw = FilmProfile::from_stock(FilmStock::Hp5).expect("hp5");
    bw.paper.williams_clapper = true;
    let bw_neg = vec![0.14f32; 32 * 32];
    let bw_off = solve_auto_print_exposure_bw(
        &bw_neg,
        32,
        32,
        &bw.paper,
        AutoMeterConfig {
            mode: MeterMode::Average,
            target_reflectance: 0.18,
            color_head_strength: 1.0,
            ..AutoMeterConfig::default()
        },
    );
    let bw_print = apply_print_paper(&bw_neg, &bw.paper, Some(bw_off));
    let bw_mean = bw_print.iter().sum::<f32>() / (bw_print.len() as f32);
    assert!(
        (bw_mean - 0.18).abs() < 0.01,
        "Williams-Clapper B&W auto-print drifted from 0.18: {bw_mean}"
    );

    let mut color = FilmProfile::from_stock(FilmStock::Portra400).expect("portra");
    color.paper.williams_clapper = true;
    let rgb_neg = vec![[0.24f32, 0.12f32, 0.06f32]; 32 * 32];
    let rgb_off = solve_auto_print_exposure_rgb(
        &rgb_neg,
        32,
        32,
        &color.paper,
        AutoMeterConfig {
            mode: MeterMode::Center,
            target_reflectance: 0.18,
            color_head_strength: 1.0,
            ..AutoMeterConfig::default()
        },
    );
    let rgb_print = apply_print_paper_rgb_offsets(&rgb_neg, &color.paper, rgb_off);
    let px = rgb_print[16 * 32 + 16];
    for c in 0..3 {
        assert!(
            (px[c] - 0.18).abs() < 0.01,
            "Williams-Clapper color auto-print drifted from 0.18: {px:?}"
        );
    }

    // 2. Spatially resolved Moffat flare lifts dark transmittance near bright clear border more than far away
    let fw = 200u32;
    let fh = 100u32;
    let mut neg = vec![0.02f32; (fw * fh) as usize];
    for y in 0..fh {
        for x in 0..50u32 {
            neg[(y * fw + x) as usize] = 0.85;
        }
    }
    let flared = apply_veiling_flare_spatial(&neg, fw, fh, 40.0, 0.05, 0.4);
    let near_edge = flared[(50 * fw + 53) as usize];
    let far_away = flared[(50 * fw + 190) as usize];
    eprintln!("Spatial Moffat flare -> near bright border={near_edge:.5}, far away={far_away:.5}");
    assert!(
        near_edge > far_away + 0.008 && near_edge > 0.028,
        "expected local flare spill near bright edge: near={near_edge}, far={far_away}"
    );
}
