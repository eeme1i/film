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
use film::profile::{FilmProfile, FilmStock, ReadoutMode};
use film::readout::{apply_print_paper_rgb_offsets, paper_spectral_densities_to_srgb};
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
