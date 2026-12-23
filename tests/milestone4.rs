use film::engine::color::{ColorFilmTileEngine, ColorTileUniforms};
use film::engine::color_cpu::ColorCpuTileEngine;
use film::engine::color_wgpu::ColorWgpuTileEngine;
use film::optical::apply_optical_transport;
use film::profile::FilmProfile;
use film::readout::{apply_print_paper_rgb, apply_veiling_flare_rgb};
use film::scene::RgbIrradianceField;
use film::tiling::{CropRect, RenderConfig, plan_tiles, render_tiled_color};

#[test]
fn color_uniform_struct_layout() {
    assert_eq!(std::mem::size_of::<ColorTileUniforms>(), 432);
    assert_eq!(std::mem::size_of::<ColorTileUniforms>() % 16, 0);
    assert_eq!(std::mem::align_of::<ColorTileUniforms>(), 4);
}

#[test]
fn color_cpu_gpu_parity() {
    let profile = FilmProfile::default_color().expect("default color profile");
    let w = 128u32;
    let h = 128u32;
    let n = (w as usize) * (h as usize);
    let mut r = vec![0.0f32; n];
    let mut g = vec![0.0f32; n];
    let mut b = vec![0.0f32; n];

    for y in 0..h {
        let yn = (y as f32 + 0.5) / (h as f32);
        for x in 0..w {
            let xn = (x as f32 + 0.5) / (w as f32);
            let idx = (y as usize) * (w as usize) + (x as usize);
            let dx = xn - 0.65;
            let dy = yn - 0.50;
            let spot = 800.0 * (-(dx * dx + dy * dy) / 0.02).exp();
            r[idx] = 2.0 + 180.0 * xn + spot;
            g[idx] = 2.0 + 140.0 * yn + spot * 0.85;
            b[idx] = 2.0 + 160.0 * (1.0 - xn) + spot * 0.70;
        }
    }

    let scene = RgbIrradianceField::new(w, h, 0.5, 0.5, r, g, b).expect("valid color scene");
    let crop = CropRect {
        x_mm: 0.1,
        y_mm: 0.1,
        w_mm: 0.128,
        h_mm: 0.128,
    };
    let (_, _, tiles) = plan_tiles(crop, 250.0, 256.0, &profile, true).expect("plan color tile");
    assert_eq!(tiles.len(), 1);
    let tile = &tiles[0];

    let mut cpu = ColorCpuTileEngine::new();
    let mut gpu = ColorWgpuTileEngine::new().expect("wgpu adapter/device");
    eprintln!("Color parity GPU adapter: {}", gpu.adapter_info());

    let cpu_res = cpu
        .simulate_tile(&scene, &profile, tile, 1.0, 77)
        .expect("cpu color tile");
    let gpu_res = gpu
        .simulate_tile(&scene, &profile, tile, 1.0, 77)
        .expect("gpu color tile");

    let cpu_od = cpu_res.micron_density.as_ref().expect("cpu micron od");
    let gpu_od = gpu_res.micron_density.as_ref().expect("gpu micron od");
    assert_eq!(cpu_od.len(), gpu_od.len());

    let mut od_max = 0.0f32;
    let mut od_sum = 0.0f64;
    let mut od_over_1e3 = 0usize;
    for (a, b) in cpu_od.iter().zip(gpu_od.iter()) {
        for c in 0..3 {
            let diff = (a[c] - b[c]).abs();
            od_max = od_max.max(diff);
            od_sum += diff as f64;
            if diff > 1e-3 {
                od_over_1e3 += 1;
            }
        }
    }
    let total_od_channels = cpu_od.len() * 3;
    let od_mean = od_sum / (total_od_channels as f64);

    let mut t_max = 0.0f32;
    let mut t_sum = 0.0f64;
    let mut t_over_1e4 = 0usize;
    let total_t_channels = cpu_res.readout_transmittance.len() * 3;
    for (a, b) in cpu_res
        .readout_transmittance
        .iter()
        .zip(gpu_res.readout_transmittance.iter())
    {
        for c in 0..3 {
            let d = (a[c] - b[c]).abs();
            t_max = t_max.max(d);
            t_sum += d as f64;
            if d > 1e-4 {
                t_over_1e4 += 1;
            }
        }
    }
    let t_mean = (t_sum / (total_t_channels as f64)) as f32;

    let gpu_mb = (gpu.peak_gpu_memory_bytes() as f64) / (1024.0 * 1024.0);
    eprintln!(
        "Color CPU/GPU parity -> micron OD max={od_max:.6e}, mean={od_mean:.6e}, over_1e3={od_over_1e3}/{total_od_channels}; readout T mean={t_mean:.6e}, over_1e4={t_over_1e4}/{total_t_channels}, max={t_max:.6e}; peak_gpu={gpu_mb:.2} MB"
    );
    // Lateral CD-4 dye diffusion (sigma_Y = 3.6 um) spreads a single rare ULP Poisson
    // crystal flip over ~200-400 micron texels while lowering its peak (~4.8e-3).
    assert!(
        od_over_1e3 * 400 <= total_od_channels,
        "too many color micron OD texels exceed 1e-3: {od_over_1e3}/{total_od_channels} (max={od_max})"
    );
    assert!(
        od_max < 0.25,
        "color micron OD max err too high (expected at most a single rare ULP Poisson flip): {od_max}"
    );
    assert!(
        od_mean < 1e-5,
        "color micron OD mean err too high: {od_mean}"
    );
    assert!(
        t_mean < 1e-5 && t_over_1e4 * 200 <= total_t_channels && t_max < 2e-3,
        "color readout transmittance parity mismatch: mean={t_mean}, over_1e4={t_over_1e4}/{total_t_channels}, max={t_max}"
    );
    assert!(
        gpu.peak_gpu_memory_bytes() < 100 * 1024 * 1024,
        "color peak GPU bytes exceeded 100 MB: {}",
        gpu.peak_gpu_memory_bytes()
    );
}

#[test]
fn dir_mackie_line_edge_enhancement() {
    let mut profile_dir = FilmProfile::default_color().expect("default color profile");
    profile_dir.chemistry.enabled = true;
    profile_dir.chemistry.exhaustion_strength = 0.65;

    let mut profile_nodir = profile_dir.clone();
    profile_nodir.chemistry.enabled = false;

    // Sharp vertical step edge at x = 0.256 mm: left = 4.0, right = 150.0 across 0.512 x 0.256 mm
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

    let scene = RgbIrradianceField::new(w, h, 0.512, 0.256, r, g, b).expect("valid step scene");
    let crop = CropRect {
        x_mm: 0.0,
        y_mm: 0.0,
        w_mm: 0.512,
        h_mm: 0.256,
    };
    let cfg = RenderConfig {
        crop,
        px_per_mm: 250.0, // 4 um / px -> 128 x 64 px, edge at x = 64
        tile_core_um: 512.0,
        exposure_scale: 1.0,
        seed: 55,
        verbose: false,
    };

    let mut gpu = ColorWgpuTileEngine::new().expect("wgpu adapter");
    let out_dir = render_tiled_color(&mut gpu, &scene, &profile_dir, cfg).expect("dir render");
    let out_nodir =
        render_tiled_color(&mut gpu, &scene, &profile_nodir, cfg).expect("nodir render");

    let col_mean_density = |trans: &[[f32; 3]], x: u32| -> f32 {
        let mut s = 0.0f64;
        for y in 6..(out_dir.height - 6) {
            let t = trans[(y * out_dir.width + x) as usize][1].max(1e-6);
            s += -(t.log10()) as f64;
        }
        (s / ((out_dir.height - 12) as f64)) as f32
    };

    // Bright edge crest right inside x = 65..67 vs bright interior x = 100..110
    let d_bright_edge = (col_mean_density(&out_dir.transmittance, 65)
        + col_mean_density(&out_dir.transmittance, 66))
        * 0.5;
    let d_bright_int = (col_mean_density(&out_dir.transmittance, 102)
        + col_mean_density(&out_dir.transmittance, 106))
        * 0.5;

    // Dark side right outside edge x = 61..62: DIR inhibitor suppresses density vs no-DIR
    let d_dark_edge_dir = (col_mean_density(&out_dir.transmittance, 61)
        + col_mean_density(&out_dir.transmittance, 62))
        * 0.5;
    let d_dark_edge_nodir = (col_mean_density(&out_nodir.transmittance, 61)
        + col_mean_density(&out_nodir.transmittance, 62))
        * 0.5;

    eprintln!(
        "Mackie line test -> bright edge D={d_bright_edge:.4} vs interior D={d_bright_int:.4} (crest={:.4}); dark edge D dir={d_dark_edge_dir:.4} vs nodir={d_dark_edge_nodir:.4}",
        d_bright_edge - d_bright_int
    );
    assert!(
        d_bright_edge - d_bright_int > 0.02,
        "expected bright-side Mackie crest > 0.02, got {}",
        d_bright_edge - d_bright_int
    );
    assert!(
        d_dark_edge_dir < d_dark_edge_nodir,
        "expected DIR suppression on dark side of edge: dir={d_dark_edge_dir} vs nodir={d_dark_edge_nodir}"
    );
}

#[test]
fn color_negative_inversion_and_red_halation() {
    let profile = FilmProfile::default_color().expect("default color profile");

    // 4x2 mm scene with:
    // - Left half: Red, Green, Blue, Neutral Gray patches
    // - Right half: Dark E=1.5 backdrop with compact super-white E=9000 beacon at (3.0, 1.0) mm
    let w = 400u32;
    let h = 200u32; // 10 um / px
    let n = (w as usize) * (h as usize);
    let mut r = vec![0.0f32; n];
    let mut g = vec![0.0f32; n];
    let mut b = vec![0.0f32; n];

    for y in 0..h {
        let yn = (y as f32 + 0.5) / (h as f32);
        for x in 0..w {
            let xn = (x as f32 + 0.5) / (w as f32);
            let idx = (y as usize) * (w as usize) + (x as usize);
            let rgb = if xn < 0.5 {
                if yn < 0.25 {
                    [90.0, 10.0, 10.0] // Red
                } else if yn < 0.50 {
                    [10.0, 90.0, 10.0] // Green
                } else if yn < 0.75 {
                    [10.0, 10.0, 90.0] // Blue
                } else {
                    [36.0, 36.0, 36.0] // Neutral mid-gray
                }
            } else {
                let x_mm = xn * 4.0;
                let y_mm = yn * 2.0;
                let d2 = ((x_mm - 3.0).powi(2) + (y_mm - 1.0).powi(2)) / (0.045f32 * 0.045);
                let beacon = 9000.0 * (-d2 * d2).exp();
                [1.5 + beacon, 1.5 + beacon, 1.5 + beacon]
            };
            r[idx] = rgb[0];
            g[idx] = rgb[1];
            b[idx] = rgb[2];
        }
    }

    let pre = RgbIrradianceField::new(w, h, 4.0, 2.0, r, g, b).expect("valid scene");
    let optics = apply_optical_transport(&pre, &profile.optics, 1.0);

    let crop = CropRect {
        x_mm: 0.0,
        y_mm: 0.0,
        w_mm: 4.0,
        h_mm: 2.0,
    };
    let mut gpu = ColorWgpuTileEngine::new().expect("wgpu adapter");
    let render = render_tiled_color(
        &mut gpu,
        &optics.irradiance,
        &profile,
        RenderConfig {
            crop,
            px_per_mm: 100.0,
            tile_core_um: 512.0,
            exposure_scale: 1.0,
            seed: 42,
            verbose: false,
        },
    )
    .expect("color gpu render");

    let flared = apply_veiling_flare_rgb(&render.transmittance, profile.scanner.veiling_flare);
    let print = apply_print_paper_rgb(&flared, &profile.paper, None);

    let mean_rgb = |x0: u32, x1: u32, y0: u32, y1: u32| -> [f32; 3] {
        let mut s = [0.0f64; 3];
        let mut cnt = 0usize;
        for y in y0..y1 {
            for x in x0..x1 {
                let px = print[(y * render.width + x) as usize];
                s[0] += px[0] as f64;
                s[1] += px[1] as f64;
                s[2] += px[2] as f64;
                cnt += 1;
            }
        }
        [
            (s[0] / (cnt as f64)) as f32,
            (s[1] / (cnt as f64)) as f32,
            (s[2] / (cnt as f64)) as f32,
        ]
    };

    let red_p = mean_rgb(40, 140, 12, 38);
    let green_p = mean_rgb(40, 140, 62, 88);
    let blue_p = mean_rgb(40, 140, 112, 138);
    let gray_p = mean_rgb(40, 140, 162, 188);

    eprintln!(
        "Color inversion -> Red={red_p:?}, Green={green_p:?}, Blue={blue_p:?}, Gray={gray_p:?}"
    );
    assert!(
        red_p[0] > red_p[1] * 1.8 && red_p[0] > red_p[2] * 1.8,
        "Red patch failed to invert cleanly: {red_p:?}"
    );
    assert!(
        green_p[1] > green_p[0] * 1.6 && green_p[1] > green_p[2] * 1.6,
        "Green patch failed to invert cleanly: {green_p:?}"
    );
    assert!(
        blue_p[2] > blue_p[0] * 1.6 && blue_p[2] > blue_p[1] * 1.6,
        "Blue patch failed to invert cleanly: {blue_p:?}"
    );

    // Check halation ring ~233 um (~23 px at 100 px/mm) from beacon center (300, 100)
    let ring = mean_rgb(321, 326, 97, 103);
    eprintln!("Color print halation ring at ~235 um: {ring:?}");
    assert!(
        ring[0] > 0.05 && ring[0] > ring[1] * 2.0 && ring[1] > ring[2],
        "expected warm red-orange halation ring on color print, got {ring:?}"
    );
}

#[test]
fn color_high_megapixel_scene_under_100mb_vram() {
    // Matches a 20 MP full-frame 5472x3648 Sony ARW whose full RGB buffer is ~239.5 MB
    // (exceeding the 128 MB wgpu max_storage_buffer_binding_size limit without scene slicing).
    let profile = FilmProfile::default_color().expect("default color profile");
    let w = 5472u32;
    let h = 3648u32;
    let n = (w as usize) * (h as usize);
    let mut r = vec![24.0f32; n];
    let mut g = vec![18.0f32; n];
    let mut b = vec![14.0f32; n];

    // Add spatial variation near the center crop (17.5, 11.5) mm
    for y in 1680..1860usize {
        for x in 2600..2800usize {
            let idx = y * (w as usize) + x;
            let fx = ((x - 2600) as f32) / 200.0;
            let fy = ((y - 1680) as f32) / 180.0;
            r[idx] = 8.0 + 180.0 * fx;
            g[idx] = 10.0 + 140.0 * fy;
            b[idx] = 12.0 + 120.0 * (1.0 - fx);
        }
    }

    let scene = RgbIrradianceField::new(w, h, 36.0, 24.0, r, g, b).expect("20MP scene");
    let crop = CropRect {
        x_mm: 17.5,
        y_mm: 11.5,
        w_mm: 0.512,
        h_mm: 0.512,
    };
    let cfg = RenderConfig {
        crop,
        px_per_mm: 150.0,
        tile_core_um: 512.0,
        exposure_scale: 1.0,
        seed: 91,
        verbose: false,
    };

    let mut cpu = ColorCpuTileEngine::new();
    let cpu_out = render_tiled_color(&mut cpu, &scene, &profile, cfg).expect("cpu 20MP tile");

    let mut gpu = ColorWgpuTileEngine::new().expect("wgpu adapter");
    let gpu_out = render_tiled_color(&mut gpu, &scene, &profile, cfg).expect("gpu 20MP tile");

    let mut max_err = 0.0f32;
    let mut sum_err = 0.0f64;
    let mut over_1e4 = 0usize;
    for (a, b) in cpu_out
        .transmittance
        .iter()
        .zip(gpu_out.transmittance.iter())
    {
        for c in 0..3 {
            let d = (a[c] - b[c]).abs();
            max_err = max_err.max(d);
            sum_err += d as f64;
            if d > 1e-4 {
                over_1e4 += 1;
            }
        }
    }
    let total_channels = cpu_out.transmittance.len() * 3;
    let mean_err = sum_err / (total_channels as f64);
    let gpu_mb = (gpu_out.peak_gpu_bytes as f64) / (1024.0 * 1024.0);
    eprintln!(
        "20MP 5472x3648 interior slice parity: readout max_err={max_err:.6e}, mean_err={mean_err:.6e}, over_1e4={over_1e4}/{total_channels}, peak_gpu={gpu_mb:.2} MB"
    );
    assert!(
        mean_err < 5e-5 && over_1e4 * 15 <= total_channels && max_err < 0.02,
        "20MP interior slice CPU/GPU mismatch: mean={mean_err}, over_1e4={over_1e4}/{total_channels}, max={max_err}"
    );
    assert!(
        gpu_out.peak_gpu_bytes < 80 * 1024 * 1024,
        "peak GPU bytes too high for 20MP scene: {} bytes",
        gpu_out.peak_gpu_bytes
    );
}
