use film::engine::FilmTileEngine;
use film::engine::color::ColorFilmTileEngine;
use film::engine::color_cpu::ColorCpuTileEngine;
use film::engine::color_wgpu::ColorWgpuTileEngine;
use film::engine::cpu::CpuTileEngine;
use film::engine::wgpu_engine::WgpuTileEngine;
use film::metrology::{
    measure_hd_curve, measure_knife_edge_mtf, measure_selwyn_rms_granularity,
};
use film::optical::{apply_spectral_optical_transport, build_fresnel_halation_kernel_full};
use film::profile::{FilmFormat, FilmProfile, FilmStock, ReadoutMode};
use film::readout::{
    AutoMeterConfig, MeterMode, apply_print_paper_rgb_offsets, apply_veiling_flare_rgb_spatial,
    paper_spectral_densities_to_srgb, solve_auto_print_exposure_rgb,
};
use film::scene::{IrradianceField, RgbIrradianceField};
use film::spectral::{NUM_SPECTRAL_BANDS, SpectralIrradianceField};
use film::tiling::{CropRect, RenderConfig, plan_tiles, render_tiled, render_tiled_color};

#[test]
fn depth_resolved_bottom_up_halation_and_pressure_plate() {
    let cine = FilmProfile::from_stock(FilmStock::Cinestill800t).expect("cinestill");

    // 1. Pressure-plate diffuse bounce enriches sub-critical-angle halo glow
    let pixel_um = 5.0f32;
    let radius_px = 140usize;
    let side = 2 * radius_px + 1;
    let k_nopp = build_fresnel_halation_kernel_full(
        pixel_um,
        radius_px,
        cine.optics.base_thickness_um,
        cine.optics.base_ior,
        cine.optics.base_absorption_per_mm,
        cine.optics.emulsion_scatter_um,
        cine.optics.base_bounces,
        cine.optics.emulsion_return_reflectance,
        0.0,
    );
    let k_pp = build_fresnel_halation_kernel_full(
        pixel_um,
        radius_px,
        cine.optics.base_thickness_um,
        cine.optics.base_ior,
        cine.optics.base_absorption_per_mm,
        cine.optics.emulsion_scatter_um,
        cine.optics.base_bounces,
        cine.optics.emulsion_return_reflectance,
        0.15,
    );
    let sub_crit_nopp: f32 = (0..25usize).map(|dx| k_nopp[radius_px * side + radius_px + dx]).sum();
    let sub_crit_pp: f32 = (0..25usize).map(|dx| k_pp[radius_px * side + radius_px + dx]).sum();
    eprintln!("Pressure plate sub-critical energy: off={sub_crit_nopp:.5}, on={sub_crit_pp:.5}");
    assert!(
        sub_crit_pp > sub_crit_nopp * 1.15,
        "expected pressure plate bounce to enrich sub-critical region: {sub_crit_pp} vs {sub_crit_nopp}"
    );

    // 2. Bottom-up halation hits bottom Red > middle Green > top Blue
    let w = 240u32;
    let h = 240u32;
    let mut bands: [Vec<f32>; NUM_SPECTRAL_BANDS] =
        std::array::from_fn(|_| vec![0.0f32; (w * h) as usize]);
    let cx = w / 2;
    let cy = h / 2;
    for y in (cy - 1)..=(cy + 1) {
        for x in (cx - 1)..=(cx + 1) {
            let idx = (y * w + x) as usize;
            for band in &mut bands {
                band[idx] = 6000.0;
            }
        }
    }
    let spec_in = SpectralIrradianceField {
        width: w,
        height: h,
        frame_w_um: 1200.0,
        frame_h_um: 1200.0,
        bands,
    };
    let mut spec_prof = cine.spectral.clone();
    // Uniform halation across all bands to isolate bottom-up upward attenuation geometry
    spec_prof.halation_strength_8 = [0.25; NUM_SPECTRAL_BANDS];
    let res = apply_spectral_optical_transport(&spec_in, &cine.optics, &spec_prof, 1.0);
    let depth_rgb = res.project_to_color_layers_depth_resolved(&spec_prof);

    // Sample on the TIR halo ring ~47 px away from beacon center
    let halo_idx = (cy as usize) * (w as usize) + (cx as usize) + 47;
    let hr = depth_rgb.r[halo_idx];
    let hg = depth_rgb.g[halo_idx];
    let hb = depth_rgb.b[halo_idx];
    eprintln!("Depth-resolved halation at ring -> R={hr:.4}, G={hg:.4}, B={hb:.4}");
    assert!(
        hr > hg * 1.3 && hg > hb * 2.5,
        "expected bottom-up halation ordering R > G > B: R={hr}, G={hg}, B={hb}"
    );
}

#[test]
fn bw_chemistry_eberhard_edge_mtf_and_push_pull() {
    let mut bw_chem = FilmProfile::from_stock(FilmStock::TriX).expect("tri-x");
    bw_chem.chemistry.enabled = true;
    bw_chem.chemistry.exhaustion_strength = 0.55;
    bw_chem.chemistry.dir_diffusion_sigma_um = 14.0;

    let mut bw_nochem = bw_chem.clone();
    bw_nochem.chemistry.enabled = false;

    // Sharp vertical step edge at x = w/2
    let w = 256u32;
    let h = 128u32;
    let mut data = Vec::with_capacity((w * h) as usize);
    for _y in 0..h {
        for x in 0..w {
            data.push(if x < w / 2 { 5.0 } else { 140.0 });
        }
    }
    let scene = IrradianceField::new(w, h, 0.512, 0.256, data).expect("step scene");

    // 1. CPU/GPU parity with B&W developer exhaustion chemistry
    let crop_p = CropRect {
        x_mm: 0.16,
        y_mm: 0.04,
        w_mm: 0.192,
        h_mm: 0.128,
    };
    let (_, _, tiles) = plan_tiles(crop_p, 250.0, 256.0, &bw_chem, true).expect("plan");
    let mut cpu = CpuTileEngine::new();
    let mut gpu = WgpuTileEngine::new().expect("wgpu bw");
    let cpu_res = cpu.simulate_tile(&scene, &bw_chem, &tiles[0], 1.0, 77).expect("cpu");
    let gpu_res = gpu.simulate_tile(&scene, &bw_chem, &tiles[0], 1.0, 77).expect("gpu");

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
    eprintln!("B&W chemistry CPU/GPU parity -> OD max={od_max:.4e}, mean={od_mean:.4e}, T max={t_max:.4e}");
    assert!(od_max < 1e-3 && od_mean < 1e-5 && t_max < 1e-4);

    // 2. Seamless tile boundary across edge with B&W chemistry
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
    let single = render_tiled(&mut gpu, &scene, &bw_chem, cfg).expect("single");
    let split = render_tiled(
        &mut gpu,
        &scene,
        &bw_chem,
        RenderConfig {
            tile_core_um: 256.0,
            ..cfg
        },
    )
    .expect("split");
    let mut tile_max = 0.0f32;
    let mut tile_sum = 0.0f64;
    let mut over_1e4 = 0usize;
    for (a, b) in single.transmittance.iter().zip(split.transmittance.iter()) {
        let d = (a - b).abs();
        tile_max = tile_max.max(d);
        tile_sum += d as f64;
        if d > 1e-4 {
            over_1e4 += 1;
        }
    }
    let tile_mean = (tile_sum / (single.transmittance.len() as f64)) as f32;
    let mut seam_sum = 0.0f64;
    let mut seam_count = 0usize;
    for y in 0..single.height {
        for x in 62..66 {
            let idx = (y * single.width + x) as usize;
            seam_sum += (single.transmittance[idx] - split.transmittance[idx]).abs() as f64;
            seam_count += 1;
        }
    }
    let seam_mean = (seam_sum / (seam_count as f64)) as f32;
    eprintln!(
        "B&W chemistry tile boundary -> mean={tile_mean:.6e}, seam_mean={seam_mean:.6e}, over_1e4={over_1e4}/{}, max={tile_max:.6e}",
        single.transmittance.len()
    );
    assert!(
        tile_mean < 5e-5
            && seam_mean < 5e-5
            && over_1e4 * 50 <= single.transmittance.len()
            && tile_max < 1e-2,
        "B&W chemistry tile boundary mismatch: mean={tile_mean}, seam_mean={seam_mean}, over_1e4={over_1e4}/{}, max={tile_max}",
        single.transmittance.len()
    );

    // 3. Eberhard edge crest + > 1.0 MTF overshoot vs no-chemistry
    let out_nochem = render_tiled(&mut gpu, &scene, &bw_nochem, cfg).expect("nochem");
    let col_d = |buf: &[f32], x: u32| -> f32 {
        let mut s = 0.0f64;
        for y in 6..(single.height - 6) {
            s += -buf[(y * single.width + x) as usize].max(1e-6).log10() as f64;
        }
        (s / ((single.height - 12) as f64)) as f32
    };
    let d_edge = 0.5 * (col_d(&single.transmittance, 65) + col_d(&single.transmittance, 66));
    let d_int = 0.5 * (col_d(&single.transmittance, 102) + col_d(&single.transmittance, 106));
    assert!(
        d_edge - d_int > 0.02,
        "expected Eberhard bright-edge crest > 0.02, got {}",
        d_edge - d_int
    );

    let mtf_chem = measure_knife_edge_mtf(&single.transmittance, single.width, single.height, 250.0);
    let mtf_nochem =
        measure_knife_edge_mtf(&out_nochem.transmittance, out_nochem.width, out_nochem.height, 250.0);
    let peak_chem = mtf_chem.iter().map(|&(_, m)| m).fold(0.0f32, f32::max);
    let peak_nochem = mtf_nochem.iter().map(|&(_, m)| m).fold(0.0f32, f32::max);
    eprintln!("B&W Eberhard MTF peak -> chem={peak_chem:.3}, nochem={peak_nochem:.3}");
    assert!(
        peak_chem > 1.02 && peak_chem > peak_nochem,
        "expected chemical adjacency overshoot MTF > 1.02: chem={peak_chem} vs nochem={peak_nochem}"
    );

    // 4. Push/pull development kinetics (+2 push vs -1 pull) on intrinsic silver cloud and with exhaustion
    let mut bw_nochem_pull = bw_nochem.clone();
    bw_nochem_pull.chemistry.push_stops = -1.0;
    let out_nochem_pull = render_tiled(&mut gpu, &scene, &bw_nochem_pull, cfg).expect("pull -1");

    let mut bw_nochem_push2 = bw_nochem.clone();
    bw_nochem_push2.chemistry.push_stops = 2.0;
    let out_nochem_push2 = render_tiled(&mut gpu, &scene, &bw_nochem_push2, cfg).expect("nochem push +2");

    let mut bw_chem_push2 = bw_chem.clone();
    bw_chem_push2.chemistry.push_stops = 2.0;
    let out_chem_push2 = render_tiled(&mut gpu, &scene, &bw_chem_push2, cfg).expect("chem push +2");

    let c_pull = col_d(&out_nochem_pull.transmittance, 104) - col_d(&out_nochem_pull.transmittance, 24);
    let c_nochem = col_d(&out_nochem.transmittance, 104) - col_d(&out_nochem.transmittance, 24);
    let c_push = col_d(&out_nochem_push2.transmittance, 104) - col_d(&out_nochem_push2.transmittance, 24);
    let c_chem_base = col_d(&single.transmittance, 104) - col_d(&single.transmittance, 24);
    let c_chem_push = col_d(&out_chem_push2.transmittance, 104) - col_d(&out_chem_push2.transmittance, 24);
    let high_push = col_d(&out_chem_push2.transmittance, 104);
    let high_base = col_d(&single.transmittance, 104);
    eprintln!(
        "Push/pull contrast -> pull(-1)={c_pull:.4}, base={c_nochem:.4}, push(+2)={c_push:.4}; chem push contrast={c_chem_push:.4} vs {c_chem_base:.4}, high D={high_push:.4} vs {high_base:.4}"
    );
    assert!(
        c_pull < c_nochem - 0.05 && c_push > c_nochem + 0.10,
        "expected pull/push kinetics monotonicity: pull={c_pull} < base={c_nochem} < push={c_push}"
    );
    assert!(
        c_chem_push > c_chem_base && high_push > high_base + 0.05,
        "expected +2 push under exhaustion to raise density & contrast: contrast {c_chem_push} vs {c_chem_base}, high D {high_push} vs {high_base}"
    );
}

#[test]
fn hard_core_packing_granularity_and_solarization() {
    // 1. Hard-core packing reduces Selwyn RMS granularity vs unconstrained Poisson (0.0)
    let mut bw_free = FilmProfile::from_stock(FilmStock::TriX).expect("tri-x");
    bw_free.chemistry.enabled = false;
    bw_free.packing_exclusion = 0.0;

    let mut bw_packed = bw_free.clone();
    bw_packed.packing_exclusion = 0.85;

    let w = 256u32;
    let h = 256u32;
    let flat = IrradianceField::new(w, h, 1.024, 1.024, vec![28.0f32; (w * h) as usize])
        .expect("flat field");
    let cfg = RenderConfig {
        crop: CropRect {
            x_mm: 0.0,
            y_mm: 0.0,
            w_mm: 1.024,
            h_mm: 1.024,
        },
        px_per_mm: 250.0,
        tile_core_um: 512.0,
        exposure_scale: 1.0,
        seed: 33,
        verbose: false,
    };

    let mut cpu = CpuTileEngine::new();
    let mut gpu = WgpuTileEngine::new().expect("wgpu bw");
    let out_packed_cpu = render_tiled(&mut cpu, &flat, &bw_packed, cfg).expect("cpu packed");
    let out_packed_gpu = render_tiled(&mut gpu, &flat, &bw_packed, cfg).expect("gpu packed");
    let parity_max = out_packed_cpu
        .transmittance
        .iter()
        .zip(out_packed_gpu.transmittance.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(parity_max < 1e-4, "hard-core packing CPU/GPU parity mismatch: {parity_max}");

    let out_free = render_tiled(&mut gpu, &flat, &bw_free, cfg).expect("gpu free");
    let selwyn_free =
        measure_selwyn_rms_granularity(&out_free.transmittance, out_free.width, out_free.height, 250.0, 24.0);
    let selwyn_packed = measure_selwyn_rms_granularity(
        &out_packed_gpu.transmittance,
        out_packed_gpu.width,
        out_packed_gpu.height,
        250.0,
        24.0,
    );
    eprintln!("Selwyn granularity (24 um ap) -> free={selwyn_free:.4}, packed={selwyn_packed:.4}");
    assert!(
        selwyn_packed < selwyn_free,
        "expected hard-core packing to reduce granularity: packed={selwyn_packed} vs free={selwyn_free}"
    );

    // 2. Solarization reversal at extreme overexposure
    let mut bw_sol = bw_packed.clone();
    bw_sol.reciprocity.solarization_threshold = 400.0;
    bw_sol.reciprocity.solarization_strength = 0.65;

    let mut step_data = vec![0.0f32; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            // Left: peak exposure (E=250), Right: extreme overexposure (E=40000)
            step_data[(y * w + x) as usize] = if x < w / 2 { 250.0 } else { 40_000.0 };
        }
    }
    let sol_scene = IrradianceField::new(w, h, 1.024, 1.024, step_data).expect("sol scene");
    let out_sol_cpu = render_tiled(&mut cpu, &sol_scene, &bw_sol, cfg).expect("cpu sol");
    let out_sol_gpu = render_tiled(&mut gpu, &sol_scene, &bw_sol, cfg).expect("gpu sol");
    let mut sol_parity_max = 0.0f32;
    let mut sol_parity_sum = 0.0f64;
    let mut sol_over_1e4 = 0usize;
    for (a, b) in out_sol_cpu.transmittance.iter().zip(out_sol_gpu.transmittance.iter()) {
        let d = (a - b).abs();
        sol_parity_max = sol_parity_max.max(d);
        sol_parity_sum += d as f64;
        if d > 1e-4 {
            sol_over_1e4 += 1;
        }
    }
    let sol_parity_mean = (sol_parity_sum / (out_sol_cpu.transmittance.len() as f64)) as f32;
    eprintln!(
        "Solarization CPU/GPU parity -> mean={sol_parity_mean:.4e}, over_1e4={sol_over_1e4}/{}, max={sol_parity_max:.4e}",
        out_sol_cpu.transmittance.len()
    );
    assert!(
        sol_parity_mean < 1e-5 && sol_over_1e4 <= 4 && sol_parity_max < 1e-3,
        "solarization parity mismatch: mean={sol_parity_mean}, over_1e4={sol_over_1e4}, max={sol_parity_max}"
    );

    let side_d = |right: bool| -> f32 {
        let x0 = if right { out_sol_gpu.width / 2 + 12 } else { 12 };
        let x1 = if right { out_sol_gpu.width - 12 } else { out_sol_gpu.width / 2 - 12 };
        let mut s = 0.0f64;
        let mut cnt = 0usize;
        for y in 12..(out_sol_gpu.height - 12) {
            for x in x0..x1 {
                s += -out_sol_gpu.transmittance[(y * out_sol_gpu.width + x) as usize]
                    .max(1e-6)
                    .log10() as f64;
                cnt += 1;
            }
        }
        (s / (cnt as f64)) as f32
    };
    let d_peak = side_d(false);
    let d_reversed = side_d(true);
    eprintln!("Solarization -> peak D={d_peak:.4} vs extreme-overexposure D={d_reversed:.4}");
    assert!(
        d_reversed < d_peak - 0.15,
        "expected solarization reversal at extreme exposure: reversed={d_reversed} vs peak={d_peak}"
    );
}

#[test]
fn polychromatic_spectral_readout_and_cie_paper_colorimetry() {
    // 1. CPU/GPU parity across StatusM, ScannerLed, and Enlarger readout modes
    let mut color = FilmProfile::from_stock(FilmStock::Portra400).expect("portra");
    let w = 128u32;
    let h = 128u32;
    let n = (w * h) as usize;
    let mut r = vec![0.0f32; n];
    let mut g = vec![0.0f32; n];
    let mut b = vec![0.0f32; n];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) as usize;
            if x < w / 2 && y < h / 2 {
                r[idx] = 120.0;
                g[idx] = 12.0;
                b[idx] = 12.0;
            } else if x >= w / 2 && y < h / 2 {
                r[idx] = 12.0;
                g[idx] = 120.0;
                b[idx] = 12.0;
            } else if x < w / 2 {
                r[idx] = 12.0;
                g[idx] = 12.0;
                b[idx] = 120.0;
            } else {
                r[idx] = 45.0;
                g[idx] = 45.0;
                b[idx] = 45.0;
            }
        }
    }
    let scene = RgbIrradianceField::new(w, h, 0.512, 0.512, r, g, b).expect("quadrant");
    let cfg = RenderConfig {
        crop: CropRect {
            x_mm: 0.0,
            y_mm: 0.0,
            w_mm: 0.512,
            h_mm: 0.512,
        },
        px_per_mm: 250.0,
        tile_core_um: 512.0,
        exposure_scale: 1.0,
        seed: 77,
        verbose: false,
    };

    let mut cpu = ColorCpuTileEngine::new();
    let mut gpu = ColorWgpuTileEngine::new().expect("wgpu color");

    let mut outputs = Vec::new();
    for mode in [ReadoutMode::StatusM, ReadoutMode::ScannerLed, ReadoutMode::Enlarger] {
        color.scanner.readout_mode = mode;
        let out_cpu = render_tiled_color(&mut cpu, &scene, &color, cfg).expect("cpu readout");
        let out_gpu = render_tiled_color(&mut gpu, &scene, &color, cfg).expect("gpu readout");
        let mut sum = 0.0f64;
        for (a, b) in out_cpu.transmittance.iter().zip(out_gpu.transmittance.iter()) {
            for c in 0..3 {
                sum += (a[c] - b[c]).abs() as f64;
            }
        }
        let mean_e = (sum / ((out_cpu.transmittance.len() * 3) as f64)) as f32;
        eprintln!("Spectral readout ({mode:?}) CPU/GPU mean={mean_e:.4e}");
        assert!(mean_e < 5e-5, "{mode:?} parity mismatch: {mean_e}");
        assert!(gpu.peak_gpu_memory_bytes() < 80 * 1024 * 1024);
        outputs.push((mode, out_gpu));
    }

    // Narrowband ScannerLed should yield cleaner red-patch R/G separation than wider Enlarger
    let red_rg_ratio = |buf: &[[f32; 3]]| -> f32 {
        let mut sr = 0.0f64;
        let mut sg = 0.0f64;
        for y in 16..48usize {
            for x in 16..48usize {
                let px = buf[y * (w as usize) + x];
                sr += -px[0].max(1e-6).log10() as f64;
                sg += -px[1].max(1e-6).log10() as f64;
            }
        }
        (sr / sg.max(1e-6)) as f32
    };
    let ratio_led = red_rg_ratio(&outputs[1].1.transmittance);
    let ratio_enl = red_rg_ratio(&outputs[2].1.transmittance);
    eprintln!("Red patch D_R / D_G separation -> ScannerLed={ratio_led:.3}, Enlarger={ratio_enl:.3}");
    assert!(
        ratio_led > ratio_enl,
        "expected narrowband ScannerLed to yield cleaner R/G separation than Enlarger: {ratio_led} vs {ratio_enl}"
    );

    // 2. CIE 1931 XYZ spectral paper colorimetry preserves D65 gray and produces distinct hues
    let mut paper = color.paper.clone();
    paper.spectral_colorimetry = true;
    let gray_srgb = paper_spectral_densities_to_srgb([0.90, 0.90, 0.90], &paper);
    assert!(
        (gray_srgb[0] - gray_srgb[1]).abs() < 1e-3 && (gray_srgb[1] - gray_srgb[2]).abs() < 1e-3,
        "expected D65 neutral gray on equal C/M/Y paper density, got {gray_srgb:?}"
    );

    let printed = apply_print_paper_rgb_offsets(
        &outputs[1].1.transmittance,
        &paper,
        paper.exposure_offset_rgb.unwrap_or([0.5, 0.8, 1.1]),
    );
    let red_px = printed[32 * (w as usize) + 32];
    let green_px = printed[32 * (w as usize) + 96];
    let blue_px = printed[96 * (w as usize) + 32];
    eprintln!("CIE paper colorimetry -> Red={red_px:?}, Green={green_px:?}, Blue={blue_px:?}");
    assert!(red_px[0] > red_px[1] && red_px[0] > red_px[2]);
    assert!(green_px[1] > green_px[0] && green_px[1] > green_px[2]);
    assert!(blue_px[2] > blue_px[0] && blue_px[2] > blue_px[1]);
}

#[test]
fn sensitometry_metrology_hd_curve() {
    let bw = FilmProfile::from_stock(FilmStock::TriX).expect("tri-x");
    let steps = 15usize;
    let w = 150u32;
    let h = 32u32;
    let mut data = vec![0.0f32; (w * h) as usize];
    let mut log_h = Vec::with_capacity(steps);
    for s in 0..steps {
        let e = (0.125f32) * ((s as f32) * 0.75).exp2();
        log_h.push(e.log10());
        for y in 0..h {
            for x in (s * 10)..((s + 1) * 10) {
                data[(y as usize) * (w as usize) + x] = e;
            }
        }
    }
    let scene = IrradianceField::new(w, h, 0.60, 0.128, data).expect("wedge");
    let mut gpu = WgpuTileEngine::new().expect("wgpu bw");
    let out = render_tiled(
        &mut gpu,
        &scene,
        &bw,
        RenderConfig {
            crop: CropRect {
                x_mm: 0.0,
                y_mm: 0.0,
                w_mm: 0.60,
                h_mm: 0.128,
            },
            px_per_mm: 250.0,
            tile_core_um: 512.0,
            exposure_scale: 1.0,
            seed: 42,
            verbose: false,
        },
    )
    .expect("wedge render");

    let mut densities = Vec::with_capacity(steps);
    for s in 0..steps {
        let mut sum_t = 0.0f64;
        let mut cnt = 0usize;
        for y in 6..(h - 6) {
            for x in (s * 10 + 2)..((s + 1) * 10 - 2) {
                sum_t += out.transmittance[(y as usize) * (w as usize) + x] as f64;
                cnt += 1;
            }
        }
        let mean_t = (sum_t / (cnt as f64)).max(1e-6);
        densities.push(-mean_t.log10() as f32);
    }

    let metrics = measure_hd_curve(&log_h, &densities);
    eprintln!("Tri-X sensitometry metrology -> {metrics:?}");
    assert!(metrics.d_min >= bw.base_d_min - 0.01 && metrics.d_min < 0.25);
    assert!(metrics.d_max > metrics.d_min + 0.50);
    assert!(metrics.log_h_speed_point.is_some());
    assert!(metrics.contrast_index > 0.25 && metrics.contrast_index < 1.5);
}

#[test]
fn sixteen_mm_format_and_low_key_auto_print_black_point() {
    let cine_base = FilmProfile::from_stock(FilmStock::Cinestill800t).expect("cinestill");

    // 1. FilmFormat geometry, scanner NA cap, and authentic 16mm vs 35mm grain scaling
    let mut prof_35 = cine_base.clone();
    FilmFormat::Mm35.apply_to_profile(&mut prof_35);
    prof_35.validate().expect("35mm validate");
    assert_eq!(FilmFormat::Mm35.gate_mm(), (36.0, 24.0));

    let mut prof_16 = cine_base.clone();
    FilmFormat::Mm16.apply_to_profile(&mut prof_16);
    prof_16.validate().expect("16mm validate");
    assert_eq!(FilmFormat::Mm16.gate_mm(), (10.26, 7.49));
    assert!(prof_16.scanner.psf_sigma_um <= 2.2);

    let mut prof_s16 = cine_base.clone();
    FilmFormat::Super16.apply_to_profile(&mut prof_s16);
    prof_s16.validate().expect("s16 validate");
    assert_eq!(FilmFormat::Super16.gate_mm(), (12.52, 7.41));

    // Compare frame-relative 96x96 patch spanning 1/50th of gate width
    let mut color_gpu = ColorWgpuTileEngine::new().expect("wgpu color");
    let measure_patch_rel_std = |engine: &mut ColorWgpuTileEngine, prof: &FilmProfile| -> f32 {
        let patch_w_mm = prof.frame_width_mm / 50.0;
        let px_per_mm = 96.0 / patch_w_mm;
        let scene = RgbIrradianceField::new(
            64,
            64,
            patch_w_mm,
            patch_w_mm,
            vec![24.0f32; 64 * 64],
            vec![24.0f32; 64 * 64],
            vec![24.0f32; 64 * 64],
        )
        .expect("flat");
        let neg = render_tiled_color(
            engine,
            &scene,
            prof,
            RenderConfig {
                crop: CropRect {
                    x_mm: 0.0,
                    y_mm: 0.0,
                    w_mm: patch_w_mm,
                    h_mm: patch_w_mm,
                },
                px_per_mm,
                tile_core_um: 512.0,
                exposure_scale: 1.0,
                seed: 19,
                verbose: false,
            },
        )
        .expect("patch render");
        let mut s = 0.0f64;
        let mut s2 = 0.0f64;
        let mut cnt = 0usize;
        for y in 8..(neg.height - 8) {
            for x in 8..(neg.width - 8) {
                let g = neg.transmittance[(y * neg.width + x) as usize][1] as f64;
                s += g;
                s2 += g * g;
                cnt += 1;
            }
        }
        let mean = s / (cnt as f64);
        let std = (s2 / (cnt as f64) - mean * mean).max(0.0).sqrt();
        (std / mean.max(1e-6)) as f32
    };
    let grain_35 = measure_patch_rel_std(&mut color_gpu, &prof_35);
    let grain_16 = measure_patch_rel_std(&mut color_gpu, &prof_16);
    eprintln!("Frame-relative grain rel_std -> 35mm={grain_35:.4}, 16mm={grain_16:.4}");
    assert!(
        grain_16 > grain_35 * 1.5,
        "expected 16mm gate to exhibit >1.5x frame-relative grain: 16mm={grain_16} vs 35mm={grain_35}"
    );

    // 2. Low-key scene auto-print black-point anchoring prevents lifted hazy shadows
    let mut low_key_prof = cine_base;
    low_key_prof.paper.williams_clapper = true;
    low_key_prof.paper.spectral_colorimetry = true;

    let lw = 128u32;
    let lh = 96u32;
    let mut r = vec![0.02f32; (lw * lh) as usize];
    let mut g = vec![0.02f32; (lw * lh) as usize];
    let mut b = vec![0.03f32; (lw * lh) as usize];
    for y in 0..24u32 {
        for x in 0..lw {
            let idx = (y * lw + x) as usize;
            r[idx] = 28.0;
            g[idx] = 36.0;
            b[idx] = 56.0;
        }
    }
    let scene_lk = RgbIrradianceField::new(lw, lh, 0.512, 0.384, r, g, b).expect("low key");
    let neg_lk = render_tiled_color(
        &mut color_gpu,
        &scene_lk,
        &low_key_prof,
        RenderConfig {
            crop: CropRect {
                x_mm: 0.0,
                y_mm: 0.0,
                w_mm: 0.512,
                h_mm: 0.384,
            },
            px_per_mm: 250.0,
            tile_core_um: 512.0,
            exposure_scale: 1.0,
            seed: 42,
            verbose: false,
        },
    )
    .expect("low key neg");
    let flared = apply_veiling_flare_rgb_spatial(
        &neg_lk.transmittance,
        neg_lk.width,
        neg_lk.height,
        250.0,
        low_key_prof.scanner.veiling_flare,
        low_key_prof.scanner.flare_sigma_mm,
    );

    let off_unanchored = solve_auto_print_exposure_rgb(
        &flared,
        neg_lk.width,
        neg_lk.height,
        &low_key_prof.paper,
        AutoMeterConfig {
            mode: MeterMode::Center,
            target_reflectance: 0.18,
            color_head_strength: 0.0,
            base_d_min_rgb: None,
            base_black_floor: 0.0,
        },
    );
    let off_anchored = solve_auto_print_exposure_rgb(
        &flared,
        neg_lk.width,
        neg_lk.height,
        &low_key_prof.paper,
        AutoMeterConfig {
            mode: MeterMode::Center,
            target_reflectance: 0.18,
            color_head_strength: 0.0,
            base_d_min_rgb: Some(low_key_prof.effective_base_d_min_rgb()),
            base_black_floor: 0.003,
        },
    );
    let print_unanchored =
        apply_print_paper_rgb_offsets(&flared, &low_key_prof.paper, off_unanchored);
    let print_anchored =
        apply_print_paper_rgb_offsets(&flared, &low_key_prof.paper, off_anchored);

    let box_mean_rgb = |buf: &[[f32; 3]], x0: u32, y0: u32, x1: u32, y1: u32| -> [f32; 3] {
        let mut sum = [0.0f64; 3];
        let mut cnt = 0usize;
        for y in y0..y1 {
            for x in x0..x1 {
                let px = buf[(y * neg_lk.width + x) as usize];
                for c in 0..3 {
                    sum[c] += px[c] as f64;
                }
                cnt += 1;
            }
        }
        [
            (sum[0] / cnt as f64) as f32,
            (sum[1] / cnt as f64) as f32,
            (sum[2] / cnt as f64) as f32,
        ]
    };

    let shadow_unanc = box_mean_rgb(&print_unanchored, 16, 48, 112, 88);
    let shadow_anc = box_mean_rgb(&print_anchored, 16, 48, 112, 88);
    let sky_anc = box_mean_rgb(&print_anchored, 16, 4, 112, 20);
    eprintln!(
        "Low-key shadow linear RGB -> unanchored={shadow_unanc:?}, anchored={shadow_anc:?}, sky={sky_anc:?}"
    );
    assert!(
        shadow_unanc[2] > 0.02,
        "expected unanchored center meter on dark scene to lift shadow haze: {shadow_unanc:?}"
    );
    assert!(
        shadow_anc[0] < 0.006 && shadow_anc[1] < 0.006 && shadow_anc[2] < 0.006,
        "expected film-base black-point anchor to keep deep blacks < 0.006 linear: {shadow_anc:?}"
    );
    assert!(
        sky_anc[2] > sky_anc[0] && sky_anc[1] > 0.05,
        "expected twilight sky to retain cool cast and separation: {sky_anc:?}"
    );

    // 3. Highlight dynamic range + Williams-Clapper latitude check:
    //    bright highlights reach luminous paper white (> 0.50 linear / > 0.73 sRGB) while unexposed shadows stay < 0.006.
    let mut hr = vec![0.0f32; (lw * lh) as usize];
    let mut hg = vec![0.0f32; (lw * lh) as usize];
    let mut hb = vec![0.0f32; (lw * lh) as usize];
    for y in 0..32u32 {
        for x in 0..lw {
            let idx = (y * lw + x) as usize;
            hr[idx] = 120.0;
            hg[idx] = 150.0;
            hb[idx] = 200.0;
        }
    }
    for y in 32..64u32 {
        for x in 0..lw {
            let idx = (y * lw + x) as usize;
            hr[idx] = 12.0;
            hg[idx] = 14.0;
            hb[idx] = 18.0;
        }
    }
    let scene_hl = RgbIrradianceField::new(lw, lh, 0.512, 0.384, hr, hg, hb).expect("highlight scene");
    let neg_hl = render_tiled_color(
        &mut color_gpu,
        &scene_hl,
        &low_key_prof,
        RenderConfig {
            crop: CropRect {
                x_mm: 0.0,
                y_mm: 0.0,
                w_mm: 0.512,
                h_mm: 0.384,
            },
            px_per_mm: 250.0,
            tile_core_um: 512.0,
            exposure_scale: 1.0,
            seed: 42,
            verbose: false,
        },
    )
    .expect("highlight neg");
    let flared_hl = apply_veiling_flare_rgb_spatial(
        &neg_hl.transmittance,
        neg_hl.width,
        neg_hl.height,
        250.0,
        low_key_prof.scanner.veiling_flare,
        low_key_prof.scanner.flare_sigma_mm,
    );
    let off_hl = solve_auto_print_exposure_rgb(
        &flared_hl,
        neg_hl.width,
        neg_hl.height,
        &low_key_prof.paper,
        AutoMeterConfig {
            mode: MeterMode::Center,
            target_reflectance: 0.18,
            color_head_strength: 0.0,
            base_d_min_rgb: Some(low_key_prof.effective_base_d_min_rgb()),
            base_black_floor: 0.003,
        },
    );
    let print_hl = apply_print_paper_rgb_offsets(&flared_hl, &low_key_prof.paper, off_hl);
    let hi_patch = box_mean_rgb(&print_hl, 16, 4, 112, 28);
    let sh_patch = box_mean_rgb(&print_hl, 16, 68, 112, 92);
    eprintln!("Highlight latitude (WC+spectral) -> shadow={sh_patch:?}, highlight={hi_patch:?}");
    assert!(
        sh_patch[0] < 0.006 && sh_patch[1] < 0.006 && sh_patch[2] < 0.006,
        "expected unexposed shadow < 0.006 linear: {sh_patch:?}"
    );
    assert!(
        hi_patch[0] > 0.50 && hi_patch[1] > 0.55 && hi_patch[2] > 0.60,
        "expected saturated highlight > [0.50, 0.55, 0.60] linear: {hi_patch:?}"
    );
}

#[test]
fn c41_asymmetric_dye_cloud_diffusion_parity_and_chroma_reduction() {
    let mut prof_diff = FilmProfile::from_stock(FilmStock::Portra400).expect("portra");
    FilmFormat::Mm16.apply_to_profile(&mut prof_diff);
    prof_diff.chemistry.grain_coupling = 0.0;
    prof_diff.chemistry.grain_clumping = 0.0;
    prof_diff.chemistry.dye_diffusion_sigma_um = [2.6, 1.05, 3.6];
    prof_diff.validate().expect("validate portra with dye diffusion");

    let mut prof_nodiff = prof_diff.clone();
    prof_nodiff.chemistry.dye_diffusion_sigma_um = [0.0, 0.0, 0.0];

    // 1. CPU/GPU parity & 2. Tile-boundary seamlessness on a stepped scene (0.512 x 0.256 mm)
    let w = 256u32;
    let h = 128u32;
    let n = (w * h) as usize;
    let mut r = vec![0.0f32; n];
    let mut g = vec![0.0f32; n];
    let mut b = vec![0.0f32; n];
    for y in 0..h {
        for x in 0..w {
            let v = if x < w / 2 { 6.0 } else { 80.0 };
            let idx = (y * w + x) as usize;
            r[idx] = v;
            g[idx] = v * 0.95;
            b[idx] = v * 1.05;
        }
    }
    let step_scene = RgbIrradianceField::new(w, h, 0.512, 0.256, r, g, b).expect("step scene");
    let step_cfg = RenderConfig {
        crop: CropRect {
            x_mm: 0.0,
            y_mm: 0.0,
            w_mm: 0.512,
            h_mm: 0.256,
        },
        px_per_mm: 250.0,
        tile_core_um: 512.0,
        exposure_scale: 1.0,
        seed: 73,
        verbose: false,
    };

    let mut cpu = ColorCpuTileEngine::new();
    let mut gpu = ColorWgpuTileEngine::new().expect("wgpu color");
    let out_cpu = render_tiled_color(&mut cpu, &step_scene, &prof_diff, step_cfg).expect("cpu");
    let out_gpu = render_tiled_color(&mut gpu, &step_scene, &prof_diff, step_cfg).expect("gpu");

    let total_ch = out_cpu.transmittance.len() * 3;
    let mut err_sum = 0.0f64;
    let mut err_max = 0.0f32;
    for (a, b) in out_cpu.transmittance.iter().zip(out_gpu.transmittance.iter()) {
        for c in 0..3 {
            let d = (a[c] - b[c]).abs();
            err_sum += d as f64;
            err_max = err_max.max(d);
        }
    }
    let mean_err = (err_sum / (total_ch as f64)) as f32;
    eprintln!(
        "Asymmetric dye diffusion CPU/GPU parity -> mean={mean_err:.6e}, max={err_max:.6e}, peak_gpu={} MB",
        gpu.peak_gpu_memory_bytes() / (1024 * 1024)
    );
    assert!(
        mean_err < 5e-5,
        "dye diffusion CPU/GPU parity mismatch: mean={mean_err}, max={err_max}"
    );
    assert!(
        gpu.peak_gpu_memory_bytes() < 80 * 1024 * 1024,
        "peak GPU memory exceeded 80 MB: {}",
        gpu.peak_gpu_memory_bytes()
    );

    let out_split = render_tiled_color(
        &mut gpu,
        &step_scene,
        &prof_diff,
        RenderConfig {
            tile_core_um: 256.0,
            ..step_cfg
        },
    )
    .expect("split render");
    let mut seam_sum = 0.0f64;
    let mut seam_cnt = 0usize;
    for y in 0..out_gpu.height {
        for x in 60..68 {
            let idx = (y * out_gpu.width + x) as usize;
            for c in 0..3 {
                seam_sum +=
                    (out_gpu.transmittance[idx][c] - out_split.transmittance[idx][c]).abs() as f64;
                seam_cnt += 1;
            }
        }
    }
    let seam_mean = (seam_sum / (seam_cnt as f64)) as f32;
    eprintln!("Asymmetric dye diffusion tile seam mean={seam_mean:.6e}");
    assert!(
        seam_mean < 5e-5,
        "dye diffusion tile boundary mismatch: seam_mean={seam_mean}"
    );

    // 3. Flat neutral mid-gray physics check (E = 24.0, 16mm PSF 2.2 um, 320 px/mm)
    let fw = 128u32;
    let fh = 128u32;
    let fn_px = (fw * fh) as usize;
    let flat = RgbIrradianceField::new(
        fw,
        fh,
        0.512,
        0.512,
        vec![24.0f32; fn_px],
        vec![24.0f32; fn_px],
        vec![24.0f32; fn_px],
    )
    .expect("flat mid-gray");
    let flat_cfg = RenderConfig {
        crop: CropRect {
            x_mm: 0.0,
            y_mm: 0.0,
            w_mm: 0.512,
            h_mm: 0.512,
        },
        px_per_mm: 320.0,
        tile_core_um: 512.0,
        exposure_scale: 1.0,
        seed: 31,
        verbose: false,
    };

    let neg_diff = render_tiled_color(&mut gpu, &flat, &prof_diff, flat_cfg).expect("flat diff");
    let neg_nodiff =
        render_tiled_color(&mut gpu, &flat, &prof_nodiff, flat_cfg).expect("flat nodiff");

    let analyze_neg = |trans: &[[f32; 3]], w_px: u32, h_px: u32| -> ([f32; 3], [f32; 3], f32) {
        let mut mean_t = [0.0f64; 3];
        let mut mean_d = [0.0f64; 3];
        let mut cnt = 0usize;
        for y in 8..(h_px - 8) {
            for x in 8..(w_px - 8) {
                let px = trans[(y * w_px + x) as usize];
                for c in 0..3 {
                    mean_t[c] += px[c] as f64;
                    mean_d[c] += -(px[c].max(1e-6).log10()) as f64;
                }
                cnt += 1;
            }
        }
        for c in 0..3 {
            mean_t[c] /= cnt as f64;
            mean_d[c] /= cnt as f64;
        }
        let mut var_d = [0.0f64; 3];
        let mut sum_y = 0.0f64;
        let mut sum_y2 = 0.0f64;
        let mut sum_cb = 0.0f64;
        let mut sum_cb2 = 0.0f64;
        for y in 8..(h_px - 8) {
            for x in 8..(w_px - 8) {
                let px = trans[(y * w_px + x) as usize];
                let mut d_ch = [0.0f64; 3];
                for c in 0..3 {
                    d_ch[c] = -(px[c].max(1e-6).log10()) as f64;
                    let dd = d_ch[c] - mean_d[c];
                    var_d[c] += dd * dd;
                }
                let yv = 0.2126 * d_ch[0] + 0.7152 * d_ch[1] + 0.0722 * d_ch[2];
                let cbv = d_ch[2] - yv;
                sum_y += yv;
                sum_y2 += yv * yv;
                sum_cb += cbv;
                sum_cb2 += cbv * cbv;
            }
        }
        let n_f = cnt as f64;
        let std_y = (sum_y2 / n_f - (sum_y / n_f).powi(2)).max(1e-12).sqrt();
        let std_cb = (sum_cb2 / n_f - (sum_cb / n_f).powi(2)).max(0.0).sqrt();
        (
            [mean_t[0] as f32, mean_t[1] as f32, mean_t[2] as f32],
            [
                (var_d[0] / n_f).sqrt() as f32,
                (var_d[1] / n_f).sqrt() as f32,
                (var_d[2] / n_f).sqrt() as f32,
            ],
            (std_cb / std_y) as f32,
        )
    };

    let (mt_diff, sd_diff, cb_y_diff) =
        analyze_neg(&neg_diff.transmittance, neg_diff.width, neg_diff.height);
    let (mt_nodiff, sd_nodiff, cb_y_nodiff) =
        analyze_neg(&neg_nodiff.transmittance, neg_nodiff.width, neg_nodiff.height);
    eprintln!(
        "Asymmetric dye diffusion -> meanT diff={mt_diff:?} vs nodiff={mt_nodiff:?}; stdD diff={sd_diff:?} (Cb/Y={cb_y_diff:.3}) vs nodiff={sd_nodiff:?} (Cb/Y={cb_y_nodiff:.3})"
    );
    for c in 0..3 {
        assert!(
            mt_diff[c] <= mt_nodiff[c] * 1.01 && mt_diff[c] > mt_nodiff[c] * 0.80,
            "channel {c} Jensen-shifted mean transmittance out of expected range: diff={}, nodiff={}",
            mt_diff[c],
            mt_nodiff[c]
        );
    }

    // Verify true dye-mass conservation on interior micron optical density (E[D] conserved)
    let (_, _, tiles_diff) =
        plan_tiles(flat_cfg.crop, 320.0, 512.0, &prof_diff, true).expect("plan diff tile");
    let (_, _, tiles_nodiff) =
        plan_tiles(flat_cfg.crop, 320.0, 512.0, &prof_nodiff, true).expect("plan nodiff tile");
    let res_diff = gpu
        .simulate_tile(&flat, &prof_diff, &tiles_diff[0], 1.0, 31)
        .expect("sim diff micron");
    let res_nodiff = gpu
        .simulate_tile(&flat, &prof_nodiff, &tiles_nodiff[0], 1.0, 31)
        .expect("sim nodiff micron");
    let mean_interior_od = |od: &[[f32; 3]], gw: u32, gh: u32| -> [f64; 3] {
        let mut s = [0.0f64; 3];
        let mut c_n = 0usize;
        for y in 24..(gh - 24) {
            for x in 24..(gw - 24) {
                let px = od[(y * gw + x) as usize];
                for c in 0..3 {
                    s[c] += px[c] as f64;
                }
                c_n += 1;
            }
        }
        [s[0] / c_n as f64, s[1] / c_n as f64, s[2] / c_n as f64]
    };
    let od_diff_m = mean_interior_od(
        res_diff.micron_density.as_ref().expect("micron diff"),
        tiles_diff[0].grid_w,
        tiles_diff[0].grid_h,
    );
    let od_nodiff_m = mean_interior_od(
        res_nodiff.micron_density.as_ref().expect("micron nodiff"),
        tiles_nodiff[0].grid_w,
        tiles_nodiff[0].grid_h,
    );
    eprintln!("Micron dye-mass conservation -> diff={od_diff_m:?} vs nodiff={od_nodiff_m:?}");
    for c in 0..3 {
        let rel_od = ((od_diff_m[c] - od_nodiff_m[c]) / od_nodiff_m[c].max(1e-6)).abs();
        assert!(
            rel_od < 0.005,
            "channel {c} micron dye mass drifted >0.5%: diff={}, nodiff={}",
            od_diff_m[c],
            od_nodiff_m[c]
        );
    }

    assert!(
        sd_diff[2] < sd_diff[1] * 0.80 && sd_diff[0] < sd_diff[1] * 0.90,
        "expected asymmetric dye diffusion B < 0.80*G and R < 0.90*G: {sd_diff:?}"
    );
    assert!(
        cb_y_diff < cb_y_nodiff,
        "expected asymmetric dye diffusion to lower Cb/Y ratio: diff={cb_y_diff} vs nodiff={cb_y_nodiff}"
    );
}

#[test]
fn c41_coupled_clumpy_grain_coherence_and_parity() {
    let mut prof = FilmProfile::from_stock(FilmStock::Portra400).expect("portra");
    FilmFormat::Mm16.apply_to_profile(&mut prof);
    prof.validate().expect("validate default portra400 16mm");

    let mut prof_uncoupled = prof.clone();
    prof_uncoupled.chemistry.grain_coupling = 0.0;
    prof_uncoupled.chemistry.grain_clumping = 0.0;

    // 1. CPU/GPU parity & tile-boundary seamlessness on a stepped scene (0.512 x 0.256 mm)
    let w = 256u32;
    let h = 128u32;
    let n = (w * h) as usize;
    let mut r = vec![0.0f32; n];
    let mut g = vec![0.0f32; n];
    let mut b = vec![0.0f32; n];
    for y in 0..h {
        for x in 0..w {
            let v = if x < w / 2 { 6.0 } else { 80.0 };
            let idx = (y * w + x) as usize;
            r[idx] = v;
            g[idx] = v * 0.96;
            b[idx] = v * 1.04;
        }
    }
    let step_scene = RgbIrradianceField::new(w, h, 0.512, 0.256, r, g, b).expect("step scene");
    let step_cfg = RenderConfig {
        crop: CropRect {
            x_mm: 0.0,
            y_mm: 0.0,
            w_mm: 0.512,
            h_mm: 0.256,
        },
        px_per_mm: 250.0,
        tile_core_um: 512.0,
        exposure_scale: 1.0,
        seed: 83,
        verbose: false,
    };

    let mut cpu = ColorCpuTileEngine::new();
    let mut gpu = ColorWgpuTileEngine::new().expect("wgpu color");
    let out_cpu = render_tiled_color(&mut cpu, &step_scene, &prof, step_cfg).expect("cpu");
    let out_gpu = render_tiled_color(&mut gpu, &step_scene, &prof, step_cfg).expect("gpu");

    let total_ch = out_cpu.transmittance.len() * 3;
    let mut err_sum = 0.0f64;
    let mut err_max = 0.0f32;
    for (a, b) in out_cpu.transmittance.iter().zip(out_gpu.transmittance.iter()) {
        for c in 0..3 {
            let d = (a[c] - b[c]).abs();
            err_sum += d as f64;
            err_max = err_max.max(d);
        }
    }
    let mean_err = (err_sum / (total_ch as f64)) as f32;
    eprintln!(
        "Coupled clumpy grain CPU/GPU parity -> mean={mean_err:.6e}, max={err_max:.6e}, peak_gpu={} MB",
        gpu.peak_gpu_memory_bytes() / (1024 * 1024)
    );
    assert!(
        mean_err < 5e-5,
        "coupled clumpy grain CPU/GPU parity mismatch: mean={mean_err}, max={err_max}"
    );
    assert!(
        gpu.peak_gpu_memory_bytes() < 80 * 1024 * 1024,
        "peak GPU memory exceeded 80 MB: {}",
        gpu.peak_gpu_memory_bytes()
    );

    let out_split = render_tiled_color(
        &mut gpu,
        &step_scene,
        &prof,
        RenderConfig {
            tile_core_um: 256.0,
            ..step_cfg
        },
    )
    .expect("split render");
    let mut seam_sum = 0.0f64;
    let mut seam_cnt = 0usize;
    for y in 0..out_gpu.height {
        for x in 60..68 {
            let idx = (y * out_gpu.width + x) as usize;
            for c in 0..3 {
                seam_sum +=
                    (out_gpu.transmittance[idx][c] - out_split.transmittance[idx][c]).abs() as f64;
                seam_cnt += 1;
            }
        }
    }
    let seam_mean = (seam_sum / (seam_cnt as f64)) as f32;
    eprintln!("Coupled clumpy grain tile seam mean={seam_mean:.6e}");
    assert!(
        seam_mean < 5e-5,
        "coupled clumpy grain tile boundary mismatch: seam_mean={seam_mean}"
    );

    // 2. Inter-layer RGB correlation and reduced green-magenta opponent noise on neutral mid-gray
    let fw = 128u32;
    let fh = 128u32;
    let fn_px = (fw * fh) as usize;
    let flat = RgbIrradianceField::new(
        fw,
        fh,
        0.512,
        0.512,
        vec![24.0f32; fn_px],
        vec![24.0f32; fn_px],
        vec![24.0f32; fn_px],
    )
    .expect("flat mid-gray");
    let flat_cfg = RenderConfig {
        crop: CropRect {
            x_mm: 0.0,
            y_mm: 0.0,
            w_mm: 0.512,
            h_mm: 0.512,
        },
        px_per_mm: 320.0,
        tile_core_um: 512.0,
        exposure_scale: 1.0,
        seed: 41,
        verbose: false,
    };

    let neg_coup = render_tiled_color(&mut gpu, &flat, &prof, flat_cfg).expect("coupled flat");
    let neg_uncoup =
        render_tiled_color(&mut gpu, &flat, &prof_uncoupled, flat_cfg).expect("uncoupled flat");

    let measure_coherence = |trans: &[[f32; 3]], w_px: u32, h_px: u32| -> (f32, f32, f32, f32) {
        let mut ds = Vec::new();
        let mut mean = [0.0f64; 3];
        for y in 8..(h_px - 8) {
            for x in 8..(w_px - 8) {
                let px = trans[(y * w_px + x) as usize];
                let d = [
                    -(px[0].max(1e-6).log10()) as f64,
                    -(px[1].max(1e-6).log10()) as f64,
                    -(px[2].max(1e-6).log10()) as f64,
                ];
                for c in 0..3 {
                    mean[c] += d[c];
                }
                ds.push(d);
            }
        }
        let n_f = ds.len() as f64;
        for m in &mut mean {
            *m /= n_f;
        }
        let mut cov = [[0.0f64; 3]; 3];
        let mut var_y = 0.0f64;
        let mut var_gm = 0.0f64;
        for d in &ds {
            let dr = d[0] - mean[0];
            let dg = d[1] - mean[1];
            let db = d[2] - mean[2];
            let arr = [dr, dg, db];
            for i in 0..3 {
                for j in 0..3 {
                    cov[i][j] += arr[i] * arr[j];
                }
            }
            let yv = 0.2126 * dr + 0.7152 * dg + 0.0722 * db;
            let gm = dg - 0.5 * (dr + db);
            var_y += yv * yv;
            var_gm += gm * gm;
        }
        let corr_rg = (cov[0][1] / (cov[0][0] * cov[1][1]).sqrt()) as f32;
        let corr_rb = (cov[0][2] / (cov[0][0] * cov[2][2]).sqrt()) as f32;
        let corr_gb = (cov[1][2] / (cov[1][1] * cov[2][2]).sqrt()) as f32;
        let gm_over_y = (var_gm / var_y.max(1e-12)).sqrt() as f32;
        (corr_rg, corr_rb, corr_gb, gm_over_y)
    };

    let (rg_c, rb_c, gb_c, gm_y_c) =
        measure_coherence(&neg_coup.transmittance, neg_coup.width, neg_coup.height);
    let (rg_u, rb_u, gb_u, gm_y_u) =
        measure_coherence(&neg_uncoup.transmittance, neg_uncoup.width, neg_uncoup.height);
    eprintln!(
        "Coupled clumpy coherence -> coupled=(RG={rg_c:.3}, RB={rb_c:.3}, GB={gb_c:.3}, GM/Y={gm_y_c:.3}) vs uncoupled=(RG={rg_u:.3}, RB={rb_u:.3}, GB={gb_u:.3}, GM/Y={gm_y_u:.3})"
    );
    assert!(
        rg_c > 0.65 && gb_c > 0.60 && rb_c > 0.55,
        "expected strong inter-channel density coherence: RG={rg_c}, RB={rb_c}, GB={gb_c}"
    );
    assert!(
        gm_y_c < 0.75 && gm_y_u > 1.1,
        "expected coupled GM/Y < 0.75 vs uncoupled > 1.1: coupled={gm_y_c}, uncoupled={gm_y_u}"
    );
}

#[test]
fn bw_micro_clumping_and_smoothstep_parity() {
    let mut cpu = CpuTileEngine::new();
    let mut gpu = WgpuTileEngine::new().expect("wgpu bw");

    let w = 256u32;
    let h = 128u32;
    let mut step_data = Vec::with_capacity((w * h) as usize);
    for _y in 0..h {
        for x in 0..w {
            step_data.push(if x < w / 2 { 6.0 } else { 110.0 });
        }
    }
    let step_scene = IrradianceField::new(w, h, 0.512, 0.256, step_data).expect("bw step scene");
    let parity_crop = CropRect {
        x_mm: 0.16,
        y_mm: 0.04,
        w_mm: 0.192,
        h_mm: 0.128,
    };

    for (label, stock) in [("Tri-X", FilmStock::TriX), ("HP5", FilmStock::Hp5)] {
        let prof = FilmProfile::from_stock(stock).expect("load bw stock");
        assert!(
            prof.chemistry.grain_clumping > 0.0,
            "{label} should enable micro-clumping"
        );
        let (_, _, tiles) =
            plan_tiles(parity_crop, 250.0, 256.0, &prof, true).expect("plan bw parity tile");
        let cpu_res = cpu
            .simulate_tile(&step_scene, &prof, &tiles[0], 1.0, 77)
            .expect("cpu bw tile");
        let gpu_res = gpu
            .simulate_tile(&step_scene, &prof, &tiles[0], 1.0, 77)
            .expect("gpu bw tile");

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
            "B&W {label} micro-clumping parity -> OD max={od_max:.4e}, mean={od_mean:.4e}, T max={t_max:.4e}"
        );
        assert!(
            od_max < 1e-3 && od_mean < 1e-5 && t_max < 1e-4,
            "B&W {label} CPU/GPU parity failed: od_max={od_max}, od_mean={od_mean}, t_max={t_max}"
        );
    }

    // Tile seam continuity & Selwyn RMS granularity boost from micro-clumping with preserved mean OD
    let tri_x = FilmProfile::from_stock(FilmStock::TriX).expect("tri-x");
    let mut tri_x_noclump = tri_x.clone();
    tri_x_noclump.chemistry.grain_clumping = 0.0;

    let seam_cfg = RenderConfig {
        crop: CropRect {
            x_mm: 0.0,
            y_mm: 0.0,
            w_mm: 0.512,
            h_mm: 0.256,
        },
        px_per_mm: 250.0,
        tile_core_um: 512.0,
        exposure_scale: 1.0,
        seed: 42,
        verbose: false,
    };
    let single = render_tiled(&mut gpu, &step_scene, &tri_x, seam_cfg).expect("single bw");
    let split = render_tiled(
        &mut gpu,
        &step_scene,
        &tri_x,
        RenderConfig {
            tile_core_um: 256.0,
            ..seam_cfg
        },
    )
    .expect("split bw");
    let mut seam_sum = 0.0f64;
    let mut seam_cnt = 0usize;
    for y in 0..single.height {
        for x in 60..68 {
            let idx = (y * single.width + x) as usize;
            seam_sum += (single.transmittance[idx] - split.transmittance[idx]).abs() as f64;
            seam_cnt += 1;
        }
    }
    let seam_mean = (seam_sum / (seam_cnt as f64)) as f32;
    eprintln!("B&W micro-clumping tile seam mean={seam_mean:.6e}");
    assert!(seam_mean < 5e-5, "B&W tile seam mismatch: {seam_mean}");

    let fw = 256u32;
    let fh = 256u32;
    let flat = IrradianceField::new(fw, fh, 1.024, 1.024, vec![28.0f32; (fw * fh) as usize])
        .expect("flat bw");
    let flat_cfg = RenderConfig {
        crop: CropRect {
            x_mm: 0.0,
            y_mm: 0.0,
            w_mm: 1.024,
            h_mm: 1.024,
        },
        px_per_mm: 250.0,
        tile_core_um: 512.0,
        exposure_scale: 1.0,
        seed: 19,
        verbose: false,
    };
    let out_clump = render_tiled(&mut gpu, &flat, &tri_x, flat_cfg).expect("clump bw");
    let out_noclump = render_tiled(&mut gpu, &flat, &tri_x_noclump, flat_cfg).expect("noclump bw");

    let mean_d = |buf: &[f32]| -> f64 {
        buf.iter().map(|&t| -t.max(1e-6).log10() as f64).sum::<f64>() / (buf.len() as f64)
    };
    let d_c = mean_d(&out_clump.transmittance);
    let d_nc = mean_d(&out_noclump.transmittance);
    let rel_d_drift = ((d_c - d_nc) / d_nc.max(1e-6)).abs();

    let selwyn_c = measure_selwyn_rms_granularity(
        &out_clump.transmittance,
        out_clump.width,
        out_clump.height,
        250.0,
        24.0,
    );
    let selwyn_nc = measure_selwyn_rms_granularity(
        &out_noclump.transmittance,
        out_noclump.width,
        out_noclump.height,
        250.0,
        24.0,
    );
    eprintln!(
        "B&W micro-clumping -> mean_D clump={d_c:.4} vs no_clump={d_nc:.4} (drift={rel_d_drift:.4}); Selwyn={selwyn_c:.4} vs {selwyn_nc:.4}"
    );
    assert!(
        rel_d_drift < 0.02,
        "micro-clumping drifted B&W mean density too much: {rel_d_drift}"
    );
    assert!(
        selwyn_c > selwyn_nc,
        "expected B&W micro-clumping to increase Selwyn granularity: {selwyn_c} vs {selwyn_nc}"
    );
}

#[test]
fn natura1600_low_light_speed_and_parity() {
    let natura = FilmProfile::from_stock(FilmStock::Natura1600).expect("natura 1600");
    let portra = FilmProfile::from_stock(FilmStock::Portra400).expect("portra 400");

    // 1. CPU/GPU parity & VRAM guard
    let w = 128u32;
    let h = 128u32;
    let n = (w * h) as usize;
    let mut r = vec![0.0f32; n];
    let mut g = vec![0.0f32; n];
    let mut b = vec![0.0f32; n];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) as usize;
            let e = if x < w / 2 { 3.0 } else { 60.0 };
            r[idx] = e;
            g[idx] = e * 0.95;
            b[idx] = e * 0.90;
        }
    }
    let scene = RgbIrradianceField::new(w, h, 0.512, 0.512, r, g, b).expect("natura step");
    let cfg = RenderConfig {
        crop: CropRect {
            x_mm: 0.0,
            y_mm: 0.0,
            w_mm: 0.512,
            h_mm: 0.512,
        },
        px_per_mm: 250.0,
        tile_core_um: 512.0,
        exposure_scale: 1.0,
        seed: 51,
        verbose: false,
    };

    let mut cpu = ColorCpuTileEngine::new();
    let mut gpu = ColorWgpuTileEngine::new().expect("wgpu color");
    let out_cpu = render_tiled_color(&mut cpu, &scene, &natura, cfg).expect("cpu natura");
    let out_gpu = render_tiled_color(&mut gpu, &scene, &natura, cfg).expect("gpu natura");
    let mut err_sum = 0.0f64;
    let mut err_max = 0.0f32;
    for (a, b_px) in out_cpu.transmittance.iter().zip(out_gpu.transmittance.iter()) {
        for c in 0..3 {
            let d = (a[c] - b_px[c]).abs();
            err_sum += d as f64;
            err_max = err_max.max(d);
        }
    }
    let mean_err = (err_sum / ((out_cpu.transmittance.len() * 3) as f64)) as f32;
    eprintln!(
        "Natura 1600 CPU/GPU parity -> mean={mean_err:.6e}, max={err_max:.6e}, peak_gpu={} MB",
        gpu.peak_gpu_memory_bytes() / (1024 * 1024)
    );
    assert!(
        mean_err < 5e-5,
        "Natura 1600 CPU/GPU parity mismatch: mean={mean_err}, max={err_max}"
    );
    assert!(
        gpu.peak_gpu_memory_bytes() < 80 * 1024 * 1024,
        "Natura 1600 peak GPU VRAM exceeded 80 MB: {}",
        gpu.peak_gpu_memory_bytes()
    );

    // 2. ISO 1600 low-light speed advantage over ISO 400 (Portra 400) above clear base D_min
    let low_light = RgbIrradianceField::new(
        w,
        h,
        0.512,
        0.512,
        vec![2.0f32; n],
        vec![2.0f32; n],
        vec![2.0f32; n],
    )
    .expect("low light scene");
    let neg_natura = render_tiled_color(&mut gpu, &low_light, &natura, cfg).expect("natura low");
    let neg_portra = render_tiled_color(&mut gpu, &low_light, &portra, cfg).expect("portra low");

    let net_green_od = |trans: &[[f32; 3]], base_g: f32| -> f32 {
        let mean_t = trans.iter().map(|px| px[1] as f64).sum::<f64>() / (trans.len() as f64);
        -(mean_t.max(1e-6) as f32).log10() - base_g
    };
    let d_natura = net_green_od(&neg_natura.transmittance, natura.effective_base_d_min_rgb()[1]);
    let d_portra = net_green_od(&neg_portra.transmittance, portra.effective_base_d_min_rgb()[1]);
    eprintln!("Low-light (E=2.0) net green OD -> Natura1600={d_natura:.4} vs Portra400={d_portra:.4}");
    assert!(
        d_natura > d_portra + 0.05,
        "expected Natura 1600 higher low-light net shadow density than Portra 400: {d_natura} vs {d_portra}"
    );
}
