use std::time::Instant;

use anyhow::{Result, bail};
use clap::Parser;

use film::cli::{Backend, Cli};
use film::engine::FilmTileEngine;
use film::engine::color::ColorFilmTileEngine;
use film::engine::color_cpu::ColorCpuTileEngine;
use film::engine::color_wgpu::ColorWgpuTileEngine;
use film::engine::cpu::CpuTileEngine;
use film::engine::wgpu_engine::WgpuTileEngine;
use film::optical::{OpticalTransportResult, apply_optical_transport, apply_spectral_optical_transport};
use film::profile::{FilmMode, FilmProfile};
use film::raw_bayer::{
    is_raw_extension, load_raw_bayer, merge_bracketed_mosaics, recover_clipped_highlights,
    simulate_bayer_mosaic, simulate_bracketed_bayer_mosaics, splat_bayer_to_irradiance,
};
use film::readout::{
    AutoMeterConfig, ColorDebugDumpContext, DebugDumpContext, apply_print_paper,
    apply_print_paper_rgb, apply_print_paper_rgb_offsets, apply_veiling_flare_rgb_spatial,
    apply_veiling_flare_spatial, solve_auto_print_exposure_bw, solve_auto_print_exposure_rgb,
    write_debug_dumps, write_debug_dumps_color, write_output_image, write_output_image_rgb,
};
use film::scene::{IrradianceField, RgbIrradianceField};
use film::spectral::{SpectralIrradianceField, prepare_profile_for_projected_spectral};
use film::tiling::{CropRect, RenderConfig, render_tiled, render_tiled_color};

fn main() -> Result<()> {
    let t_total_start = Instant::now();
    let cli = Cli::parse();

    if !cli.synthetic
        && !cli.synthetic_bayer
        && !cli.synthetic_bracket
        && !cli.synthetic_spectral
        && cli.input.is_empty()
    {
        bail!(
            "must specify --synthetic, --synthetic-bayer, --synthetic-bracket, --synthetic-spectral, or --input <PATH...>"
        );
    }

    let mut profile = match (&cli.profile, cli.stock) {
        (Some(path), _) => FilmProfile::from_file(path)?,
        (None, Some(stock)) => FilmProfile::from_stock(stock)?,
        (None, None) if cli.color => FilmProfile::default_color()?,
        (None, None) => FilmProfile::default_bw()?,
    };
    if let Some(texel_um) = cli.texel_um {
        profile.texel_um = texel_um;
    }
    if cli.no_dir {
        profile.chemistry.enabled = false;
    }
    if cli.no_reciprocity {
        profile.reciprocity.enabled = false;
        profile.reciprocity.exposure_time_s = None;
    } else if let Some(s) = cli.shutter_s {
        profile.reciprocity.exposure_time_s = Some(s);
    }
    if cli.no_mask_bleach {
        profile.mask.enabled = false;
    }
    if cli.williams_clapper {
        profile.paper.williams_clapper = true;
    }
    if cli.push != 0.0 {
        profile.chemistry.push_stops = cli.push;
    }
    if let Some(mode) = cli.readout {
        profile.scanner.readout_mode = mode;
    }
    if cli.spectral_paper {
        profile.paper.spectral_colorimetry = true;
    }
    if cli.spectral {
        profile.spectral.enabled = true;
    } else if cli.no_spectral {
        profile.spectral.enabled = false;
    }
    profile.validate()?;

    // Stage 1: Continuous irradiance ingestion (8-band spectral chart, RAW Bayer PSF splat, or RGB image/chart)
    let t_ingest_start = Instant::now();
    let mut exif_shutter_s: Option<f32> = None;
    let (mut pre_spectral, mut pre_rgb, crop) = if cli.synthetic_spectral {
        let (spec, crop) = match cli.crop {
            Some(c) => (
                SpectralIrradianceField::synthetic_spectral_chart(
                    profile.frame_width_mm,
                    profile.frame_height_mm,
                    3600,
                    2400,
                ),
                c,
            ),
            None => (
                SpectralIrradianceField::synthetic_spectral_chart(4.0, 3.0, 1200, 900),
                CropRect {
                    x_mm: 0.0,
                    y_mm: 0.0,
                    w_mm: 4.0,
                    h_mm: 3.0,
                },
            ),
        };
        (Some(spec), None, crop)
    } else if cli.synthetic || cli.synthetic_bayer || cli.synthetic_bracket {
        let make_chart = |w_mm: f32, h_mm: f32, w_px: u32, h_px: u32| {
            if profile.mode == FilmMode::ColorNegative {
                RgbIrradianceField::synthetic_color_chart(w_mm, h_mm, w_px, h_px)
            } else {
                RgbIrradianceField::synthetic_chart(w_mm, h_mm, w_px, h_px)
            }
        };
        let (chart, crop) = match cli.crop {
            Some(c) => (
                make_chart(profile.frame_width_mm, profile.frame_height_mm, 3600, 2400),
                c,
            ),
            None => (
                make_chart(4.0, 3.0, 1200, 900),
                CropRect {
                    x_mm: 0.0,
                    y_mm: 0.0,
                    w_mm: 4.0,
                    h_mm: 3.0,
                },
            ),
        };

        if cli.synthetic_bracket {
            let mosaics = simulate_bracketed_bayer_mosaics(
                &chart,
                profile.bayer.white_irradiance,
                profile.bayer.clip_threshold,
                &[-3.0, 0.0, 3.0],
                cli.seed,
            );
            let (mut merged, resolved_evs) =
                merge_bracketed_mosaics(&mosaics, cli.bracket_ev.as_deref(), &profile.bayer)?;
            let clipped_count = merged.clipped.iter().filter(|&&c| c == 1).count();
            recover_clipped_highlights(&mut merged, &profile.bayer);
            let splatted = splat_bayer_to_irradiance(&merged, &profile.bayer)?;
            eprintln!(
                "Simulated 3-frame Bayer bracket {:?} -> merged HDR {}x{} ({} residual clipped sites) -> PSF splat in {:.2}s",
                resolved_evs,
                merged.width,
                merged.height,
                clipped_count,
                t_ingest_start.elapsed().as_secs_f64()
            );
            (None, Some(splatted), crop)
        } else if cli.synthetic_bayer {
            let mut mosaic = simulate_bayer_mosaic(
                &chart,
                profile.bayer.white_irradiance,
                profile.bayer.clip_threshold,
                cli.seed,
            );
            let clipped_count = mosaic.clipped.iter().filter(|&&c| c == 1).count();
            recover_clipped_highlights(&mut mosaic, &profile.bayer);
            let splatted = splat_bayer_to_irradiance(&mosaic, &profile.bayer)?;
            eprintln!(
                "Simulated Bayer CFA {}x{} ({} clipped sites recovered) -> PSF splat in {:.2}s",
                mosaic.width,
                mosaic.height,
                clipped_count,
                t_ingest_start.elapsed().as_secs_f64()
            );
            (None, Some(splatted), crop)
        } else {
            (None, Some(chart), crop)
        }
    } else {
        let loaded = if cli.input.len() > 1 {
            for p in &cli.input {
                if !is_raw_extension(p) {
                    bail!(
                        "multi-file bracketed --input requires RAW/DNG files (got {})",
                        p.display()
                    );
                }
            }
            let mut mosaics = Vec::with_capacity(cli.input.len());
            for p in &cli.input {
                mosaics.push(load_raw_bayer(p, profile.frame_width_mm, &profile.bayer)?);
            }
            let (mut merged, resolved_evs) =
                merge_bracketed_mosaics(&mosaics, cli.bracket_ev.as_deref(), &profile.bayer)?;
            let clipped_count = merged.clipped.iter().filter(|&&c| c == 1).count();
            recover_clipped_highlights(&mut merged, &profile.bayer);
            let splatted = splat_bayer_to_irradiance(&merged, &profile.bayer)?;
            eprintln!(
                "Merged {} RAW frames (EVs {:?}) -> HDR Bayer {}x{} ({} residual clipped sites) -> PSF splat in {:.2}s",
                mosaics.len(),
                resolved_evs,
                merged.width,
                merged.height,
                clipped_count,
                t_ingest_start.elapsed().as_secs_f64()
            );
            splatted
        } else {
            let input_path = &cli.input[0];
            if is_raw_extension(input_path) {
                let mut mosaic =
                    load_raw_bayer(input_path, profile.frame_width_mm, &profile.bayer)?;
                exif_shutter_s = mosaic.exposure_time_s;
                let clipped_count = mosaic.clipped.iter().filter(|&&c| c == 1).count();
                recover_clipped_highlights(&mut mosaic, &profile.bayer);
                let splatted = splat_bayer_to_irradiance(&mosaic, &profile.bayer)?;
                eprintln!(
                    "Loaded RAW Bayer {}x{} ({} clipped sites recovered) -> PSF splat in {:.2}s",
                    mosaic.width,
                    mosaic.height,
                    clipped_count,
                    t_ingest_start.elapsed().as_secs_f64()
                );
                splatted
            } else {
                RgbIrradianceField::from_image(
                    input_path,
                    profile.frame_width_mm,
                    profile.bayer.white_irradiance,
                )?
            }
        };

        let scene_w_mm = loaded.frame_w_um / 1000.0;
        let scene_h_mm = loaded.frame_h_um / 1000.0;
        let c = cli.crop.unwrap_or(CropRect {
            x_mm: 0.0,
            y_mm: 0.0,
            w_mm: scene_w_mm,
            h_mm: scene_h_mm,
        });
        (None, Some(loaded), c)
    };
    let t_ingest = t_ingest_start.elapsed().as_secs_f64();
    if !cli.no_reciprocity
        && cli.shutter_s.is_none()
        && let Some(s) = exif_shutter_s
    {
        profile.reciprocity.exposure_time_s = Some(s);
        profile.validate()?;
    }

    let (scene_w_mm, scene_h_mm) = match (&pre_spectral, &pre_rgb) {
        (Some(s), _) => (s.frame_w_um / 1000.0, s.frame_h_um / 1000.0),
        (_, Some(r)) => (r.frame_w_um / 1000.0, r.frame_h_um / 1000.0),
        (None, None) => bail!("internal error: missing scene irradiance"),
    };
    if crop.x_mm + crop.w_mm > scene_w_mm + 1e-3 || crop.y_mm + crop.h_mm > scene_h_mm + 1e-3 {
        bail!(
            "crop ({:.2},{:.2},{:.2},{:.2}) mm exceeds scene bounds ({:.2}x{:.2} mm)",
            crop.x_mm,
            crop.y_mm,
            crop.w_mm,
            crop.h_mm,
            scene_w_mm,
            scene_h_mm
        );
    }

    // Stage 2: Macro-scale full-frame optical transport (3-band or 8-band 400–680 nm)
    let t_optics_start = Instant::now();
    let use_spectral = profile.spectral.enabled || cli.synthetic_spectral;
    let (mut optics_result, mut projected_color, projected_bw): (
        Option<OpticalTransportResult>,
        Option<RgbIrradianceField>,
        Option<IrradianceField>,
    ) = if use_spectral {
        let spec_in = match pre_spectral.take() {
            Some(s) => s,
            None => {
                let r = pre_rgb.as_ref().expect("pre_rgb present");
                SpectralIrradianceField::from_rgb(r)
            }
        };
        if cli.debug_dumps.is_some() && pre_rgb.is_none() {
            pre_rgb = Some(spec_in.to_rgb());
        } else if cli.debug_dumps.is_none() {
            pre_rgb = None;
        }

        let (post_spec, depth_res, diag_res) = if profile.optics.enabled && !cli.no_optics {
            let res = apply_spectral_optical_transport(
                &spec_in,
                &profile.optics,
                &profile.spectral,
                cli.halation_strength,
            );
            eprintln!(
                "Optical transport (8-band 2D FFT, kernel R={} px) completed in {:.2}s",
                res.kernel_radius_px,
                t_optics_start.elapsed().as_secs_f64()
            );
            let diag = if cli.debug_dumps.is_some() {
                Some(OpticalTransportResult {
                    irradiance: res.irradiance.to_rgb(),
                    halation_kernel: res.halation_kernel.clone(),
                    kernel_radius_px: res.kernel_radius_px,
                })
            } else {
                None
            };
            let post_irrad = res.irradiance.clone();
            (post_irrad, Some(res), diag)
        } else {
            (spec_in, None, None)
        };

        profile = prepare_profile_for_projected_spectral(&profile);
        if profile.mode == FilmMode::ColorNegative {
            let proj = match &depth_res {
                Some(res) => res.project_to_color_layers_depth_resolved(&profile.spectral),
                None => post_spec.project_to_color_layers(&profile.spectral),
            };
            (diag_res, Some(proj), None)
        } else {
            let proj = post_spec.project_to_panchromatic(&profile.spectral);
            (diag_res, None, Some(proj))
        }
    } else if profile.optics.enabled && !cli.no_optics {
        let res = apply_optical_transport(
            pre_rgb.as_ref().expect("pre_rgb present"),
            &profile.optics,
            cli.halation_strength,
        );
        eprintln!(
            "Optical transport (2D FFT, kernel R={} px) completed in {:.2}s",
            res.kernel_radius_px,
            t_optics_start.elapsed().as_secs_f64()
        );
        (Some(res), None, None)
    } else {
        (None, None, None)
    };
    let t_optics = t_optics_start.elapsed().as_secs_f64();

    let exposure_scale = cli.exposure.exp2();
    let render_cfg = RenderConfig {
        crop,
        px_per_mm: cli.px_per_mm,
        tile_core_um: cli.tile_um,
        exposure_scale,
        seed: cli.seed,
        verbose: true,
    };

    if profile.mode == FilmMode::ColorNegative {
        let owned_rgb = if let Some(proj) = projected_color.take() {
            Some(proj)
        } else {
            match (&mut optics_result, &mut pre_rgb) {
                (Some(res), _) if cli.debug_dumps.is_none() => {
                    pre_rgb = None;
                    Some(res.irradiance.clone())
                }
                (None, Some(_)) if cli.debug_dumps.is_none() => pre_rgb.take(),
                _ => None,
            }
        };
        if cli.debug_dumps.is_none() {
            optics_result = None;
        }
        let active_rgb = owned_rgb.as_ref().unwrap_or_else(|| {
            optics_result
                .as_ref()
                .map(|r| &r.irradiance)
                .unwrap_or_else(|| pre_rgb.as_ref().expect("pre_rgb present"))
        });

        let mut engine: Box<dyn ColorFilmTileEngine> = match cli.backend {
            Backend::Gpu => {
                let gpu = ColorWgpuTileEngine::new()?;
                eprintln!("GPU adapter: {}", gpu.adapter_info());
                Box::new(gpu)
            }
            Backend::Cpu => Box::new(ColorCpuTileEngine::new()),
        };

        let render = render_tiled_color(engine.as_mut(), active_rgb, &profile, render_cfg)?;

        let t_export_start = Instant::now();
        let flared = apply_veiling_flare_rgb_spatial(
            &render.transmittance,
            render.width,
            render.height,
            cli.px_per_mm,
            profile.scanner.veiling_flare,
            profile.scanner.flare_sigma_mm,
        );
        let meter_cfg = AutoMeterConfig {
            mode: cli.meter_mode,
            target_reflectance: cli.meter_target,
            color_head_strength: cli.color_head_strength,
        };
        let linear_print = if cli.auto_print {
            let mut solved = solve_auto_print_exposure_rgb(
                &flared,
                render.width,
                render.height,
                &profile.paper,
                meter_cfg,
            );
            if let Some(trim) = cli.print_exposure {
                solved = [solved[0] + trim, solved[1] + trim, solved[2] + trim];
            }
            eprintln!(
                "Auto print metering ({:?}, target={:.2}, head={:.2}): offsets_rgb=[{:.3}, {:.3}, {:.3}]",
                cli.meter_mode,
                cli.meter_target,
                cli.color_head_strength,
                solved[0],
                solved[1],
                solved[2]
            );
            apply_print_paper_rgb_offsets(&flared, &profile.paper, solved)
        } else {
            apply_print_paper_rgb(&flared, &profile.paper, cli.print_exposure)
        };

        if let Some(debug_dir) = &cli.debug_dumps {
            let kernel_info = optics_result
                .as_ref()
                .map(|r| (r.halation_kernel.as_slice(), (2 * r.kernel_radius_px + 1) as u32));
            write_debug_dumps_color(
                debug_dir,
                &ColorDebugDumpContext {
                    pre_transport_rgb: pre_rgb.as_ref(),
                    post_transport_rgb: optics_result.as_ref().map(|r| &r.irradiance),
                    halation_kernel: kernel_info,
                    white_irradiance: profile.bayer.white_irradiance,
                    crop,
                    px_per_mm: cli.px_per_mm,
                    width: render.width,
                    height: render.height,
                    exposure_scale,
                    flared_transmittance: &flared,
                    linear_print: &linear_print,
                },
            )?;
            eprintln!("Wrote debug EXRs to {}", debug_dir.display());
        }

        write_output_image_rgb(&cli.output, render.width, render.height, &linear_print)?;
        let t_export = t_export_start.elapsed().as_secs_f64();
        let t_crystals = render.elapsed.as_secs_f64();
        let t_total = t_total_start.elapsed().as_secs_f64();
        let mcps = (render.total_crystals as f64) / 1e6 / t_crystals.max(1e-6);
        let tiles_per_s = (render.tiles_rendered as f64) / t_crystals.max(1e-6);
        let gpu_mb = (render.peak_gpu_bytes as f64) / (1024.0 * 1024.0);
        eprintln!(
            "Done in {:.2}s total (ingest {:.2}s | optics {:.2}s | crystals {:.2}s | export {:.2}s) | {}x{} px | {} tiles ({:.1}/s) | {:.2}M crystals ({:.2}M/s) | peak GPU {:.1} MB -> {}",
            t_total,
            t_ingest,
            t_optics,
            t_crystals,
            t_export,
            render.width,
            render.height,
            render.tiles_rendered,
            tiles_per_s,
            (render.total_crystals as f64) / 1e6,
            mcps,
            gpu_mb,
            cli.output.display()
        );
    } else {
        let scene = if let Some(bw) = projected_bw {
            bw
        } else {
            match &optics_result {
                Some(r) => r.irradiance.to_panchromatic(profile.optics.spectral_weights_rgb),
                None => pre_rgb
                    .as_ref()
                    .expect("pre_rgb present")
                    .to_panchromatic(profile.optics.spectral_weights_rgb),
            }
        };

        if cli.debug_dumps.is_none() {
            pre_rgb = None;
            optics_result = None;
        }

        let mut engine: Box<dyn FilmTileEngine> = match cli.backend {
            Backend::Gpu => {
                let gpu = WgpuTileEngine::new()?;
                eprintln!("GPU adapter: {}", gpu.adapter_info());
                Box::new(gpu)
            }
            Backend::Cpu => Box::new(CpuTileEngine::new()),
        };

        let render = render_tiled(engine.as_mut(), &scene, &profile, render_cfg)?;

        let t_export_start = Instant::now();
        let flared = apply_veiling_flare_spatial(
            &render.transmittance,
            render.width,
            render.height,
            cli.px_per_mm,
            profile.scanner.veiling_flare,
            profile.scanner.flare_sigma_mm,
        );
        let meter_cfg = AutoMeterConfig {
            mode: cli.meter_mode,
            target_reflectance: cli.meter_target,
            color_head_strength: cli.color_head_strength,
        };
        let linear_print = if cli.auto_print {
            let mut solved = solve_auto_print_exposure_bw(
                &flared,
                render.width,
                render.height,
                &profile.paper,
                meter_cfg,
            );
            if let Some(trim) = cli.print_exposure {
                solved += trim;
            }
            eprintln!(
                "Auto print metering ({:?}, target={:.2}): exposure_offset={:.3}",
                cli.meter_mode, cli.meter_target, solved
            );
            apply_print_paper(&flared, &profile.paper, Some(solved))
        } else {
            apply_print_paper(&flared, &profile.paper, cli.print_exposure)
        };

        if let Some(debug_dir) = &cli.debug_dumps {
            let kernel_info = optics_result
                .as_ref()
                .map(|r| (r.halation_kernel.as_slice(), (2 * r.kernel_radius_px + 1) as u32));
            write_debug_dumps(
                debug_dir,
                &DebugDumpContext {
                    scene: &scene,
                    pre_transport_rgb: pre_rgb.as_ref(),
                    post_transport_rgb: optics_result.as_ref().map(|r| &r.irradiance),
                    halation_kernel: kernel_info,
                    white_irradiance: profile.bayer.white_irradiance,
                    crop,
                    px_per_mm: cli.px_per_mm,
                    width: render.width,
                    height: render.height,
                    exposure_scale,
                    flared_transmittance: &flared,
                    linear_print: &linear_print,
                },
            )?;
            eprintln!("Wrote debug EXRs to {}", debug_dir.display());
        }

        write_output_image(&cli.output, render.width, render.height, &linear_print)?;
        let t_export = t_export_start.elapsed().as_secs_f64();
        let t_crystals = render.elapsed.as_secs_f64();
        let t_total = t_total_start.elapsed().as_secs_f64();
        let mcps = (render.total_crystals as f64) / 1e6 / t_crystals.max(1e-6);
        let tiles_per_s = (render.tiles_rendered as f64) / t_crystals.max(1e-6);
        let gpu_mb = (render.peak_gpu_bytes as f64) / (1024.0 * 1024.0);
        eprintln!(
            "Done in {:.2}s total (ingest {:.2}s | optics {:.2}s | crystals {:.2}s | export {:.2}s) | {}x{} px | {} tiles ({:.1}/s) | {:.2}M crystals ({:.2}M/s) | peak GPU {:.1} MB -> {}",
            t_total,
            t_ingest,
            t_optics,
            t_crystals,
            t_export,
            render.width,
            render.height,
            render.tiles_rendered,
            tiles_per_s,
            (render.total_crystals as f64) / 1e6,
            mcps,
            gpu_mb,
            cli.output.display()
        );
    }

    Ok(())
}
