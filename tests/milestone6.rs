use film::engine::FilmTileEngine;
use film::engine::color::ColorFilmTileEngine;
use film::engine::color_cpu::ColorCpuTileEngine;
use film::engine::color_wgpu::ColorWgpuTileEngine;
use film::engine::wgpu_engine::WgpuTileEngine;
use film::optical::{apply_spectral_optical_transport, base_ior_for_wavelength};
use film::profile::{FilmMode, FilmProfile, FilmStock};
use film::readout::{
    AutoMeterConfig, MeterMode, TabulatedHdCurve, apply_print_paper, apply_print_paper_rgb,
    apply_print_paper_rgb_offsets, solve_auto_print_exposure_bw, solve_auto_print_exposure_rgb,
};
use film::scene::{IrradianceField, RgbIrradianceField};
use film::spectral::{
    NUM_SPECTRAL_BANDS, SPECTRAL_WAVELENGTHS_NM, SpectralIrradianceField,
    gaussian_emission_spectrum, prepare_profile_for_projected_spectral, rgb_to_spectrum_8,
    spectrum_8_to_rgb,
};
use film::tiling::{CropRect, RenderConfig, render_tiled, render_tiled_color};

#[test]
fn all_builtin_stocks_load_validate_and_render_distinctly() {
    let all_stocks = [
        FilmStock::TriX,
        FilmStock::Hp5,
        FilmStock::Portra400,
        FilmStock::Gold200,
        FilmStock::Cinestill800t,
        FilmStock::Ektar100,
        FilmStock::Natura1600,
    ];
    for stock in all_stocks {
        let profile = FilmProfile::from_stock(stock).expect("load built-in stock");
        profile.validate().expect("validate built-in stock");
    }

    // 1. B&W stock comparison: Tri-X has higher contrast slope than HP5 Plus 400
    let bw_tri_x = FilmProfile::from_stock(FilmStock::TriX).expect("tri-x");
    let bw_hp5 = FilmProfile::from_stock(FilmStock::Hp5).expect("hp5");
    assert_eq!(bw_tri_x.mode, FilmMode::Bw);
    assert_eq!(bw_hp5.mode, FilmMode::Bw);

    let bw_w = 128u32;
    let bw_h = 64u32;
    let mut bw_data = Vec::with_capacity((bw_w * bw_h) as usize);
    for _y in 0..bw_h {
        for x in 0..bw_w {
            bw_data.push(if x < bw_w / 2 { 6.0 } else { 80.0 });
        }
    }
    let bw_scene = IrradianceField::new(bw_w, bw_h, 0.512, 0.256, bw_data).expect("bw step");
    let bw_cfg = RenderConfig {
        crop: CropRect {
            x_mm: 0.0,
            y_mm: 0.0,
            w_mm: 0.512,
            h_mm: 0.256,
        },
        px_per_mm: 250.0,
        tile_core_um: 512.0,
        exposure_scale: 1.0,
        seed: 7,
        verbose: false,
    };

    let mut bw_gpu = WgpuTileEngine::new().expect("wgpu bw");
    let tx_neg = render_tiled(&mut bw_gpu, &bw_scene, &bw_tri_x, bw_cfg).expect("tri-x render");
    let hp5_neg = render_tiled(&mut bw_gpu, &bw_scene, &bw_hp5, bw_cfg).expect("hp5 render");
    assert!(
        bw_gpu.peak_gpu_memory_bytes() < 80 * 1024 * 1024,
        "B&W peak GPU VRAM exceeded 80 MB: {}",
        bw_gpu.peak_gpu_memory_bytes()
    );

    let tx_off = solve_auto_print_exposure_bw(
        &tx_neg.transmittance,
        bw_w,
        bw_h,
        &bw_tri_x.paper,
        AutoMeterConfig {
            mode: MeterMode::Average,
            target_reflectance: 0.18,
            color_head_strength: 1.0,
            ..AutoMeterConfig::default()
        },
    );
    let hp5_off = solve_auto_print_exposure_bw(
        &hp5_neg.transmittance,
        bw_w,
        bw_h,
        &bw_hp5.paper,
        AutoMeterConfig {
            mode: MeterMode::Average,
            target_reflectance: 0.18,
            color_head_strength: 1.0,
            ..AutoMeterConfig::default()
        },
    );
    let tx_print = apply_print_paper(&tx_neg.transmittance, &bw_tri_x.paper, Some(tx_off));
    let hp5_print = apply_print_paper(&hp5_neg.transmittance, &bw_hp5.paper, Some(hp5_off));
    let bw_side_contrast = |buf: &[f32]| -> f32 {
        let mut lo_s = 0.0f64;
        let mut hi_s = 0.0f64;
        let mut n = 0usize;
        for y in 4..(bw_h - 4) {
            for x in 4..(bw_w / 2 - 4) {
                lo_s += buf[(y * bw_w + x) as usize] as f64;
                hi_s += buf[(y * bw_w + (x + bw_w / 2)) as usize] as f64;
                n += 1;
            }
        }
        ((hi_s - lo_s) / (n as f64)) as f32
    };
    let tx_contrast = bw_side_contrast(&tx_print);
    let hp5_contrast = bw_side_contrast(&hp5_print);
    eprintln!("B&W print contrast (high-low) -> Tri-X={tx_contrast:.4}, HP5={hp5_contrast:.4}");
    assert!(
        tx_contrast > hp5_contrast + 0.03,
        "expected Tri-X to show higher print contrast than HP5: Tri-X={tx_contrast}, HP5={hp5_contrast}"
    );

    // 2. Color stock comparison: Grain (Ektar < Portra < Cinestill < Natura1600) and Balance (Gold warm vs Cinestill tungsten)
    let portra = FilmProfile::from_stock(FilmStock::Portra400).expect("portra");
    let gold = FilmProfile::from_stock(FilmStock::Gold200).expect("gold");
    let cinestill = FilmProfile::from_stock(FilmStock::Cinestill800t).expect("cinestill");
    let ektar = FilmProfile::from_stock(FilmStock::Ektar100).expect("ektar");
    let natura = FilmProfile::from_stock(FilmStock::Natura1600).expect("natura");

    let fw = 128u32;
    let fh = 128u32;
    let fn_px = (fw * fh) as usize;
    let flat_daylight = RgbIrradianceField::new(
        fw,
        fh,
        0.512,
        0.512,
        vec![20.0f32; fn_px],
        vec![20.0f32; fn_px],
        vec![20.0f32; fn_px],
    )
    .expect("flat daylight");
    let flat_cfg = RenderConfig {
        crop: CropRect {
            x_mm: 0.0,
            y_mm: 0.0,
            w_mm: 0.512,
            h_mm: 0.512,
        },
        px_per_mm: 250.0,
        tile_core_um: 512.0,
        exposure_scale: 1.0,
        seed: 21,
        verbose: false,
    };

    let mut color_gpu = ColorWgpuTileEngine::new().expect("wgpu color");
    let render_color_print = |engine: &mut ColorWgpuTileEngine,
                              prof: &FilmProfile|
     -> (Vec<[f32; 3]>, Vec<[f32; 3]>, usize) {
        let neg = render_tiled_color(engine, &flat_daylight, prof, flat_cfg).expect("color render");
        let raw_print = apply_print_paper_rgb(&neg.transmittance, &prof.paper, None);
        let auto_offsets = solve_auto_print_exposure_rgb(
            &neg.transmittance,
            fw,
            fh,
            &prof.paper,
            AutoMeterConfig {
                mode: MeterMode::Average,
                target_reflectance: 0.18,
                color_head_strength: 1.0,
            ..AutoMeterConfig::default()
            },
        );
        let norm_print = apply_print_paper_rgb_offsets(&neg.transmittance, &prof.paper, auto_offsets);
        (raw_print, norm_print, engine.peak_gpu_memory_bytes())
    };

    let (p_portra, n_portra, v_portra) = render_color_print(&mut color_gpu, &portra);
    let (p_gold, n_gold, v_gold) = render_color_print(&mut color_gpu, &gold);
    let (p_cine, n_cine, v_cine) = render_color_print(&mut color_gpu, &cinestill);
    let (p_ektar, n_ektar, v_ektar) = render_color_print(&mut color_gpu, &ektar);
    let (p_natura, n_natura, v_natura) = render_color_print(&mut color_gpu, &natura);

    for (name, vram) in [
        ("Portra 400", v_portra),
        ("Gold 200", v_gold),
        ("Cinestill 800T", v_cine),
        ("Ektar 100", v_ektar),
        ("Natura 1600", v_natura),
    ] {
        assert!(
            vram < 80 * 1024 * 1024,
            "{name} peak GPU VRAM exceeded 80 MB: {vram}"
        );
    }

    let stats = |buf: &[[f32; 3]]| -> ([f32; 3], f32) {
        let mut mean = [0.0f64; 3];
        for px in buf {
            mean[0] += px[0] as f64;
            mean[1] += px[1] as f64;
            mean[2] += px[2] as f64;
        }
        let n = buf.len() as f64;
        let m = [(mean[0] / n) as f32, (mean[1] / n) as f32, (mean[2] / n) as f32];
        let mut var = 0.0f64;
        for px in buf {
            let l = 0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2];
            let ml = 0.2126 * m[0] + 0.7152 * m[1] + 0.0722 * m[2];
            let d = (l - ml) as f64;
            var += d * d;
        }
        (m, (var / n).sqrt() as f32)
    };

    let (m_portra, _) = stats(&p_portra);
    let (m_gold, _) = stats(&p_gold);
    let (m_cine, _) = stats(&p_cine);
    let (m_ektar, _) = stats(&p_ektar);
    let (m_natura, _) = stats(&p_natura);

    for (name, m) in [
        ("Portra 400", m_portra),
        ("Gold 200", m_gold),
        ("Cinestill 800T", m_cine),
        ("Ektar 100", m_ektar),
        ("Natura 1600", m_natura),
    ] {
        assert!(
            m[1] > 0.05 && m[1] < 0.30,
            "{name} raw daylight midtone reflectance out of [0.05, 0.30]: {m:?}"
        );
    }

    let (_, std_portra) = stats(&n_portra);
    let (_, std_gold) = stats(&n_gold);
    let (_, std_cine) = stats(&n_cine);
    let (_, std_ektar) = stats(&n_ektar);
    let (_, std_natura) = stats(&n_natura);

    eprintln!(
        "Flat daylight print stats -> Portra={m_portra:?} norm_std={std_portra:.4}, Gold={m_gold:?} norm_std={std_gold:.4}, Cinestill={m_cine:?} norm_std={std_cine:.4}, Ektar={m_ektar:?} norm_std={std_ektar:.4}, Natura1600={m_natura:?} norm_std={std_natura:.4}"
    );
    assert!(
        std_ektar < std_portra && std_portra < std_cine && std_cine < std_natura,
        "expected Ektar ({std_ektar}) < Portra ({std_portra}) < Cinestill ({std_cine}) < Natura1600 ({std_natura}) normalized print grain"
    );

    let rb_gold = m_gold[0] / m_gold[2].max(1e-4);
    let rb_portra = m_portra[0] / m_portra[2].max(1e-4);
    let rb_cine = m_cine[0] / m_cine[2].max(1e-4);
    eprintln!("Daylight R/B print ratio -> Gold={rb_gold:.3}, Portra={rb_portra:.3}, Cinestill={rb_cine:.3}");
    assert!(
        rb_gold > rb_portra + 0.05 && rb_cine < rb_portra - 0.05,
        "expected Gold warm (R/B={rb_gold}) > Portra ({rb_portra}) > Cinestill cool tungsten ({rb_cine})"
    );
}

#[test]
fn tabulated_hd_paper_curve_and_auto_metering() {
    // 1. PCHIP spline knot accuracy & strict monotonicity
    let xs = [-1.20f32, -0.80, -0.40, 0.00, 0.40, 0.85, 1.30];
    let ys = [0.04f32, 0.07, 0.22, 0.78, 1.58, 2.12, 2.25];
    let pchip = TabulatedHdCurve::new(&xs, &ys);

    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let v = pchip.eval_density(x);
        assert!(
            (v - y).abs() < 1e-5,
            "PCHIP failed to interpolate knot ({x}, {y}): got {v}"
        );
    }
    assert!((pchip.eval_density(-2.5) - ys[0]).abs() < 1e-6);
    assert!((pchip.eval_density(3.0) - ys[ys.len() - 1]).abs() < 1e-6);

    let mut prev = -1.0f32;
    for i in 0..=400 {
        let h = -1.5 + 3.0 * (i as f32) / 400.0;
        let d = pchip.eval_density(h);
        assert!(
            d >= prev - 1e-6,
            "PCHIP non-monotonicity at h={h}: prev={prev}, d={d}"
        );
        prev = d;
    }

    // 2. Auto-print convergence on HP5 (tabulated B&W paper)
    let hp5 = FilmProfile::from_stock(FilmStock::Hp5).expect("hp5");
    assert!(hp5.paper.hd_density.is_some());
    let bw_neg = vec![0.14f32; 32 * 32];
    let solved_bw = solve_auto_print_exposure_bw(
        &bw_neg,
        32,
        32,
        &hp5.paper,
        AutoMeterConfig {
            mode: MeterMode::Average,
            target_reflectance: 0.18,
            color_head_strength: 1.0,
            ..AutoMeterConfig::default()
        },
    );
    let printed_bw = apply_print_paper(&bw_neg, &hp5.paper, Some(solved_bw));
    let mean_bw = printed_bw.iter().sum::<f32>() / (printed_bw.len() as f32);
    eprintln!("Tabulated HP5 auto-print mean reflectance={mean_bw:.4} (offset={solved_bw:.4})");
    assert!(
        (mean_bw - 0.18).abs() < 0.01,
        "HP5 tabulated auto-print drifted from 0.18: {mean_bw}"
    );

    // 3. Auto-print convergence on Ektar 100 (tabulated per-channel RA-4 paper)
    let ektar = FilmProfile::from_stock(FilmStock::Ektar100).expect("ektar");
    assert!(ektar.paper.hd_density_rgb.is_some());
    let color_neg = vec![[0.24f32, 0.12f32, 0.06f32]; 32 * 32];
    let offsets = solve_auto_print_exposure_rgb(
        &color_neg,
        32,
        32,
        &ektar.paper,
        AutoMeterConfig {
            mode: MeterMode::Center,
            target_reflectance: 0.18,
            color_head_strength: 1.0,
            ..AutoMeterConfig::default()
        },
    );
    let printed_color = apply_print_paper_rgb_offsets(&color_neg, &ektar.paper, offsets);
    let px = printed_color[16 * 32 + 16];
    eprintln!("Tabulated Ektar auto-print RGB={px:?} (offsets={offsets:?})");
    for c in 0..3 {
        assert!(
            (px[c] - 0.18).abs() < 0.01,
            "Ektar tabulated auto-print ch {c} drifted from 0.18: {px:?}"
        );
    }
}

#[test]
fn eight_band_spectral_transport_metamerism_and_dispersion() {
    // 1. White-preserving RGB <-> 8-band spectral round trip
    let spec_white = rgb_to_spectrum_8([24.0, 24.0, 24.0]);
    for &b in &spec_white {
        assert!((b - 24.0).abs() < 1e-4, "white not preserved: {spec_white:?}");
    }
    let rgb_rt = spectrum_8_to_rgb(spec_white);
    for &v in &rgb_rt {
        assert!((v - 24.0).abs() < 1e-3, "8->3 round trip drifted: {rgb_rt:?}");
    }

    // 2. Narrowband metamerism: 589 nm sodium emission vs its broadband RGB metamer
    let portra = FilmProfile::from_stock(FilmStock::Portra400).expect("portra");
    let spec_589 = gaussian_emission_spectrum(589.0, 14.0, 24.0);
    let metamer_rgb = spectrum_8_to_rgb(spec_589);
    let spec_broad = rgb_to_spectrum_8(metamer_rgb);

    let make_single = |s: [f32; NUM_SPECTRAL_BANDS]| -> SpectralIrradianceField {
        let bands: [Vec<f32>; NUM_SPECTRAL_BANDS] =
            std::array::from_fn(|b| vec![s[b]; 16]);
        SpectralIrradianceField {
            width: 4,
            height: 4,
            frame_w_um: 100.0,
            frame_h_um: 100.0,
            bands,
        }
    };
    let proj_589 = make_single(spec_589).project_to_color_layers(&portra.spectral);
    let proj_broad = make_single(spec_broad).project_to_color_layers(&portra.spectral);
    let rg_589 = proj_589.r[0] / proj_589.g[0].max(1e-6);
    let rg_broad = proj_broad.r[0] / proj_broad.g[0].max(1e-6);
    eprintln!("Metamerism at 589 nm -> narrowband R/G={rg_589:.3} vs broadband RGB metamer R/G={rg_broad:.3}");
    assert!(
        (rg_589 - rg_broad).abs() > 0.25,
        "expected distinct spectral metamer response at 589 nm: narrow={rg_589}, broad={rg_broad}"
    );

    // 3. Sharp 8-band yellow-filter cutoff (440 nm blue vs 532 nm green)
    let mut no_yf = portra.spectral.clone();
    no_yf.yellow_filter_od_8 = [0.0; NUM_SPECTRAL_BANDS];
    let f440 = make_single(gaussian_emission_spectrum(440.0, 16.0, 40.0));
    let f532 = make_single(gaussian_emission_spectrum(532.0, 16.0, 40.0));

    let p440_yf = f440.project_to_color_layers(&portra.spectral);
    let p440_no = f440.project_to_color_layers(&no_yf);
    let p532_yf = f532.project_to_color_layers(&portra.spectral);
    assert!(
        p440_yf.g[0] < p440_yf.b[0] * 0.04 && p440_yf.r[0] < p440_yf.b[0] * 0.04,
        "expected 8-band yellow filter to block 440 nm leakage: R={}, G={}, B={}",
        p440_yf.r[0],
        p440_yf.g[0],
        p440_yf.b[0]
    );
    assert!(
        p440_no.g[0] > p440_yf.g[0] * 10.0,
        "expected removing 8-band yellow filter to expose Green > 10x under 440 nm: yf={}, no_yf={}",
        p440_yf.g[0],
        p440_no.g[0]
    );
    assert!(
        p532_yf.g[0] > p440_yf.g[0] * 20.0,
        "expected 532 nm to pass yellow filter into Green layer"
    );

    // 4. Cauchy dispersion + Cinestill 680 nm vs 440 nm halation ratio
    let cine = FilmProfile::from_stock(FilmStock::Cinestill800t).expect("cinestill");
    let n440 = base_ior_for_wavelength(cine.optics.base_ior, cine.spectral.base_cauchy_b_nm2, 440.0);
    let n680 = base_ior_for_wavelength(cine.optics.base_ior, cine.spectral.base_cauchy_b_nm2, 680.0);
    let rc_440 = 2.0 * cine.optics.base_thickness_um * (1.0 / n440).asin().tan();
    let rc_680 = 2.0 * cine.optics.base_thickness_um * (1.0 / n680).asin().tan();
    eprintln!("Cauchy dispersion -> n(440)={n440:.4} (r_c={rc_440:.1} um), n(680)={n680:.4} (r_c={rc_680:.1} um)");
    assert!(rc_680 > rc_440 + 1.5);

    let pt_w = 256u32;
    let pt_h = 256u32;
    let mut pt_bands: [Vec<f32>; NUM_SPECTRAL_BANDS] =
        std::array::from_fn(|_| vec![0.0f32; (pt_w * pt_h) as usize]);
    let cx = pt_w / 2;
    let cy = pt_h / 2;
    for y in (cy - 1)..=(cy + 1) {
        for x in (cx - 1)..=(cx + 1) {
            let idx = (y * pt_w + x) as usize;
            for b in &mut pt_bands {
                b[idx] = 8000.0;
            }
        }
    }
    let pt_field = SpectralIrradianceField {
        width: pt_w,
        height: pt_h,
        frame_w_um: 1280.0, // 5 um/px -> ~233 um halo at dx=47 px
        frame_h_um: 1280.0,
        bands: pt_bands,
    };
    let transport_res =
        apply_spectral_optical_transport(&pt_field, &cine.optics, &cine.spectral, 1.0);
    let dx_ring = 47usize;
    let halo_idx = (cy as usize) * (pt_w as usize) + (cx as usize) + dx_ring;
    let h440 = transport_res.irradiance.bands[1][halo_idx];
    let h680 = transport_res.irradiance.bands[7][halo_idx];
    eprintln!(
        "Cinestill 8-band halo at ~235 um ({}..{} nm): h440={h440:.4}, h680={h680:.4} (ratio={:.1}x)",
        SPECTRAL_WAVELENGTHS_NM[1],
        SPECTRAL_WAVELENGTHS_NM[7],
        h680 / h440.max(1e-6)
    );
    assert!(
        h680 > h440 * 10.0 && h680 > 0.25,
        "expected strong Cinestill 680 nm vs 440 nm halation halo: h680={h680}, h440={h440}"
    );

    // 5. End-to-end 8-band spectral chart CPU vs GPU parity & VRAM check
    let spec_chart = SpectralIrradianceField::synthetic_spectral_chart(0.512, 0.512, 128, 128);
    let post = apply_spectral_optical_transport(&spec_chart, &cine.optics, &cine.spectral, 1.0);
    let projected_rgb = post.irradiance.project_to_color_layers(&cine.spectral);
    let prepared_profile = prepare_profile_for_projected_spectral(&cine);

    let cfg = RenderConfig {
        crop: CropRect {
            x_mm: 0.0,
            y_mm: 0.0,
            w_mm: 0.256,
            h_mm: 0.256,
        },
        px_per_mm: 250.0,
        tile_core_um: 256.0,
        exposure_scale: 1.0,
        seed: 77,
        verbose: false,
    };
    let mut cpu = ColorCpuTileEngine::new();
    let mut gpu = ColorWgpuTileEngine::new().expect("wgpu color");
    let out_cpu = render_tiled_color(&mut cpu, &projected_rgb, &prepared_profile, cfg).expect("cpu");
    let out_gpu = render_tiled_color(&mut gpu, &projected_rgb, &prepared_profile, cfg).expect("gpu");
    let total_ch = out_cpu.transmittance.len() * 3;
    let mut sum = 0.0f64;
    let mut max_e = 0.0f32;
    for (a, b) in out_cpu.transmittance.iter().zip(out_gpu.transmittance.iter()) {
        for c in 0..3 {
            let d = (a[c] - b[c]).abs();
            sum += d as f64;
            max_e = max_e.max(d);
        }
    }
    let mean_e = (sum / total_ch as f64) as f32;
    eprintln!(
        "8-band spectral Cinestill CPU/GPU parity -> mean={mean_e:.4e}, max={max_e:.4e}, peak_gpu={:.2} MB",
        (gpu.peak_gpu_memory_bytes() as f64) / (1024.0 * 1024.0)
    );
    assert!(mean_e < 5e-5 && max_e < 5e-3);
    assert!(gpu.peak_gpu_memory_bytes() < 80 * 1024 * 1024);
}
