# film

A physically grounded, discrete silver halide crystal cloud film simulator written in Rust + `wgpu` (WGSL compute shaders on Apple Metal) with an exact multi-core CPU reference backend.

Instead of applying grain and halation on top of a demosaiced Cartesian RGB grid, `film` reconstructs continuous irradiance directly from raw Bayer sensor sites, transports light through full-frame emulsion turbidity and annular Fresnel base-reflection halation, exposes billions of procedurally generated log-normal silver halide crystals against a discrete Poisson activation threshold ($k \ge T$), simulates local developer exhaustion and DIR coupler diffusion, and reads out the negative through a virtual scanner PSF and photographic print paper.

## Physical Pipeline

1. **Raw Bayer Ingestion, Bracketed HDR & Highlight Recovery** (`src/raw_bayer.rs`):
   - Decodes single or multi-exposure RAW/DNG stacks via `rawler` without standard demosaicing (keeping sensor shot noise intact).
   - Merges bracketed exposures (`merge_bracketed_mosaics`) using EXIF exposure metadata or `--bracket-ev` overrides to measure super-white highlights directly, with cross-channel & Chamfer-distance radial slope extrapolation (`recover_clipped_highlights`) on remaining saturated cores.
   - Reconstructs a continuous 3-band irradiance field via strip-based separable dual-Gaussian lens PSF splatting (`splat_bayer_to_irradiance`).
2. **Macro-Scale Optical Transport (3-Band RGB or 8-Band 400–680 nm)** (`src/optical.rs`, `src/spectral.rs`):
   - Runs separable 2D FFT convolution (`realfft` + `rustfft` + `rayon`) across the full frame prior to tiling.
   - Combines depth-dependent exponential intra-emulsion Mie turbidity with a physically traced multi-bounce unpolarized Fresnel base-interface halation kernel (`base_bounces`, `emulsion_return_reflectance`) + camera pressure-plate bounce (`pressure_plate_reflectance`) convolved via exact 2D radial Bessel-$I_0$ emulsion scattering (capturing the bright annular total-internal-reflection rim past $\theta_c = \arcsin(1/n_{\text{base}})$ and outer waveguide rings).
   - Optional 8-band spectral transport (`400–680 nm`, `--spectral` / `--synthetic-spectral`) models Cauchy base refractive-index dispersion, wavelength-dependent base absorption and turbidity, sharp yellow-filter short-wavelength cutoff, narrowband LED/sodium metamerism, and **depth-resolved bottom-up halation projection** (`project_to_color_layers_depth_resolved`, exposing the bottom Red layer before attenuating upward through Green and Blue).
3. **Tiled Silver Halide Crystal Cloud, Kinetics & Discrete Chemistry** (`src/engine/`, `src/shaders/`):
   - Partitions the frame into seamless overlapping tiles (`--tile-um`, default `512 µm`) with deterministic 32-bit PCG cell seeding (`src/rng.rs`), optional **hard-core spatial crystal packing** (`packing_exclusion`), and zero WGSL float atomics (`3×3` cell neighborhood gather).
   - **Kron–Halm Reciprocity Law Failure & Solarization (`--shutter-s` / RAW EXIF `ExposureTime`)**: Models deterministic low-intensity thermal speck decay (LIRF, including per-layer color crossover), high-intensity recombination (HIRF), and extreme-overexposure surface-rebromination solarization (`solarization_threshold`, `solarization_strength`).
   - **Vertical Self-Shielding & Yellow Filter**: Processes sublayers top-to-bottom so unexposed silver (`unexposed_shielding_od`) and active upper sublayers attenuate light reaching deeper layers, alongside explicit yellow-filter transmittance (`yellow_filter_od_rgb`) protecting green/red layers from blue leakage.
   - **B&W (`tri_x_bw.toml`, `ilford_hp5.toml`)**: 3 sublayers (`fast`, `medium`, `slow`), log-normal crystal sizes, discrete Poisson activation threshold ($k \ge T$), opaque silver clump splatting, **local developer exhaustion / Eberhard edge enhancement** (`[chemistry]`), and **push/pull development kinetics** (`--push`).
   - **Color Negative (`portra_400_color.toml`, etc.)**: 9 sublayers (`Blue/Green/Red × Fast/Medium/Slow`), C/M/Y dye clouds with secondary dye absorptions, dynamic C-41 colored-coupler (orange mask) bleaching (`[mask]`), `--push` kinetics, plus a `2 µm` discrete crystal-coupled reaction-diffusion DIR coupler & localized coupler depletion grid producing Mackie edge enhancement and highlight dye compression.
4. **Virtual Scanner Readout, Auto-Metering, Paper Colorimetry & Metrology** (`src/readout.rs`, `src/metrology.rs`):
   - Supports both broadband and **8-band polychromatic Beer–Lambert spectral readout** (`--readout status-m|scanner-led|enlarger`) with saturating Callier $Q(D)$, Gaussian scanner lens PSF, and spatially resolved heavy-tailed Moffat veiling flare (`flare_sigma_mm`).
   - Optional automatic negative densitometry and RA-4 color-head metering (`--auto-print`, `--meter-mode`, `--meter-target`, `--color-head-strength`), Williams–Clapper internal multiple-reflection print paper physics (`--williams-clapper`), and **D65 CIE 1931 XYZ paper spectral colorimetry** (`--spectral-paper`).
   - Built-in stock presets (`--stock`: `tri-x`, `hp5`, `portra400`, `gold200`, `cinestill800t`, `ektar100`, `natura1600`) with logistic or monotone PCHIP tabulated paper H&D curves, 16-bit sRGB PNG/TIFF or linear f32 OpenEXR export (`--debug-dumps`), and quantitative sensitometry, Selwyn RMS granularity, and knife-edge MTF metrology (`src/metrology.rs`).

## Quickstart

Build the release binary (on macOS with CommandLineTools):

```sh
DEVELOPER_DIR=/Library/Developer/CommandLineTools cargo build --release
```

### Examples

```sh
# 1. Built-in 14-stop synthetic B&W diagnostic chart (4x3 mm crop)
./target/release/film --synthetic --output out/bw_chart.png --debug-dumps debug_bw

# 2. Full-frame 35mm B&W render (36x24 mm, ~6.19B crystals)
./target/release/film --synthetic --crop 0,0,36,24 --px-per-mm 100 --output out/bw_35mm.png

# 3. 9-sublayer color negative + DIR couplers + RA-4 print
./target/release/film --color --synthetic --output out/color_chart.png --debug-dumps debug_color

# 4. Simulated clipped Bayer CFA -> PSF splat -> highlight recovery -> color print
./target/release/film --color --synthetic-bayer --output out/color_bayer.png

# 5. Built-in calibrated film stocks & 8-band spectral chart
./target/release/film --stock cinestill800t --synthetic-spectral --output out/cinestill_spectral.png
./target/release/film --stock ektar100 --synthetic --auto-print --output out/ektar.png

# 6. Real camera RAW / DNG (fast 4x3 mm crop first, then full frame)
./target/release/film --color --input photo.dng --crop 12,8,4,3 --output out/crop.png --debug-dumps debug_crop
./target/release/film --color --input photo.dng --px-per-mm 100 --output out/full.png
# 7. Simulate 16mm motion-picture film look (true 10.26x7.49 mm gate grain & halation)
./target/release/film --stock cinestill800t --format 16mm --gate-crop --input photo.dng --auto-print --williams-clapper --spectral-paper --output out/16mm.png
```

### Highest-Quality / Most Accurate Render

For maximum physical fidelity on a real camera photo, combine bracketed HDR RAW input, 8-band depth-resolved multi-bounce spectral transport, a `0.5 µm` hard-core packed emulsion grid, physical shutter reciprocity, narrowband spectral scanner readout, Williams–Clapper + CIE XYZ paper colorimetry with film-base black-point-anchored auto-metering, and lossless 16-bit TIFF (or linear `.exr`) output:

```sh
./target/release/film \
  --input shot_under.dng shot_mid.dng shot_over.dng \
  --stock portra400 \
  --format 35mm \
  --spectral \
  --shutter-s 0.008 \
  --texel-um 0.5 \
  --tile-um 384 \
  --px-per-mm 150 \
  --readout scanner-led \
  --williams-clapper --spectral-paper \
  --auto-print --meter-mode center --color-head-strength 0.85 \
  --output out/master.tif
```

To simulate a **16mm** or **Super 16mm** motion-picture frame from the same source, pass `--format 16mm --gate-crop` (or `--format super16 --gate-crop`); this scales emulsion gate geometry to `10.26×7.49 mm` (or `12.52×7.41 mm`) and raises default telecine scan density to `320` (`300`) `px/mm`, organically producing 3× larger silver/dye grain clouds and proportionally broader halation without artificial post-sharpening or grain overlays.

- **HDR RAW stack (`--input a.dng b.dng c.dng`)**: Measures super-white highlights directly rather than extrapolating clipped cores (for a single RAW file, pass `--input photo.dng`, which also auto-reads EXIF `ExposureTime` for reciprocity).
- **8-band depth-resolved spectral transport (`--spectral`)**: Runs Cauchy-dispersive multi-bounce Fresnel halation + pressure-plate bounce with exact 2D Bessel-$I_0$ emulsion scatter, bottom-up halation re-entry, wavelength-dependent base absorption, and sharp yellow-filter cutoff across 400–680 nm (already enabled by default on `gold200`, `cinestill800t`, `ektar100`, and `hp5`).
- **Physical reciprocity (`--shutter-s`)**: Enables Kron–Halm LIRF/HIRF kinetics (including per-layer color crossover on long exposures). Required explicitly on multi-exposure HDR brackets (omit on single RAW files to use EXIF `ExposureTime` automatically, or pass the nominal mid-frame shutter speed such as `0.008` for `1/125 s`, `30` for a 30-second night shot).
- **Fine micron grid (`--texel-um 0.5 --tile-um 384`)**: Resolves fine color dye/silver grain clouds (`Portra 400` defaults to `0.75 µm`) with default-on hard-core crystal packing (`packing_exclusion`), dynamic C-41 colored-coupler orange-mask bleaching, discrete DIR / B&W Eberhard exhaustion chemistry, saturating Callier $Q(D)$, and spatial Moffat veiling flare, while keeping per-tile Apple M1 VRAM well below 80 MB.
- **Full 35mm scan detail (`--px-per-mm 150`)**: Produces a `5400×3600` frame (test framing/look first on a small patch with `--crop 12,8,4,3`).
- **Spectral readout & CIE Williams–Clapper print (`--readout scanner-led --williams-clapper --spectral-paper --auto-print --meter-mode center --color-head-strength 0.85`)**: Evaluates 8-band polychromatic Beer–Lambert dye transmittance under narrowband Frontier/Noritsu-style RGB LEDs (or `--readout enlarger` for tungsten darkroom prints), converts RA-4 print dyes via Williams–Clapper multiple reflections + D65 CIE XYZ into sRGB, and auto-meters print exposure and color-head filtration (use `--color-head-strength 0.0` on stocks like `cinestill800t` to retain raw uncompensated tungsten cast; always pair `--williams-clapper` with `--auto-print` or `--print-exposure`, and add `--push 1.0` / `2.0` to simulate push processing).
- **Lossless master output (`.tif` / `.exr`)**: Exports 16-bit TIFF or linear float OpenEXR; for B&W, swap `--stock tri-x --spectral` or `--stock hp5` (omit `--readout` and `--spectral-paper` for B&W).

### Key Flags

- `--input <PATH...>`: One or more RAW/DNG (`rawler`), PNG, TIFF, or linear EXR inputs (multiple exposures trigger HDR Bayer merging).
- `--bracket-ev <EV...>`: Explicit exposure offsets in stops for multi-frame `--input` stacks (auto-estimated from EXIF / frame overlap if omitted).
- `--synthetic` / `--synthetic-bayer` / `--synthetic-bracket` / `--synthetic-spectral`: Built-in diagnostic targets (14-stop chart, clipped RGGB Bayer sensor, 3-frame bracketed HDR stack, or 8-band spectral chart with narrowband swatches).
- `--stock <tri-x|hp5|portra400|gold200|cinestill800t|ektar100>`: Built-in calibrated film stock preset (including B&W HP5+ and color Gold 200, CineStill 800T, Ektar 100 with tabulated H&D paper curves).
- `--color`: Use the built-in 9-sublayer color negative preset (`profiles/portra_400_color.toml`).
- `--spectral` / `--no-spectral`: Force-enable or disable 8-band (`400–680 nm`) optical transport & projection.
- `--profile <PATH>`: Custom TOML film profile (overrides `--stock` and built-in presets).
- `--crop x,y,w,h`: Physical crop rectangle on the film plane in millimeters.
- `--format <35mm|half-frame|super16|16mm|6x7>`: Physical film gate geometry (`16mm` = `10.26×7.49 mm`, `super16` = `12.52×7.41 mm`), scaling real crystal grain size and halation to the format and setting format-appropriate telecine scan density (`320 px/mm` for 16mm, `300 px/mm` for Super 16, `150 px/mm` for 35mm).
- `--gate-crop`: Center-crop the input image to the exact aspect ratio of `--format`.
- `--px-per-mm <F32>`: Output scan resolution override in pixels per millimeter (defaults by `--format`, `150.0` for 35mm).
- `--exposure <EV>`: Camera exposure adjustment in stops.
- `--print-exposure <LOG10>`: Override print paper exposure offset (or additive trim with `--auto-print`).
- `--auto-print`: Automatically meter negative transmittance and solve print exposure & RA-4 color-head filtration (anchored so clear film base `D_min` reaches deep paper black).
- `--meter-mode <center|average|spot>`: Metering weighting mode for `--auto-print` (default `center`).
- `--meter-target <F32>`: Target midtone print reflectance for `--auto-print` (default `0.18`).
- `--black-floor <F32>`: Maximum linear print reflectance allowed for clear unexposed film base `D_min` during `--auto-print` (default `0.003`; set `0.0` for unanchored metering).
- `--color-head-strength <F32>`: Blend between neutral gray color-head filtration (`1.0`, default) and stock base offset (`0.0`).
- `--halation-strength <F32>`: Multiplier on the Fresnel halation kernel (default `1.0`).
- `--shutter-s <F32>`: Physical shutter duration in seconds for Kron–Halm reciprocity law failure (overrides RAW EXIF `ExposureTime`).
- `--no-reciprocity` / `--no-mask-bleach`: Disable reciprocity failure or dynamic C-41 orange-mask bleaching for A/B inspection.
- `--williams-clapper`: Enable Williams–Clapper internal multiple-reflection paper physics.
- `--push <STOPS>`: Development push/pull stops (e.g., `+2.0` push, `-1.0` pull).
- `--readout <broadband|status-m|scanner-led|enlarger>`: Optical negative readout mode (broadband vs 8-band polychromatic Beer–Lambert).
- `--spectral-paper`: Convert RA-4 print dye densities through 8-band spectral reflectance and CIE XYZ (D65) into sRGB.
- `--no-optics` / `--no-dir`: Toggle macro optical transport or DIR/Eberhard chemistry for A/B inspection.
- `--backend <gpu|cpu>`: Select `wgpu` Metal compute (default) or multi-core Rayon CPU reference.
- `--debug-dumps <DIR>`: Export intermediate linear EXRs (`01_bayer_splat.exr`, `02_optical_transport.exr`, `02_optical_transport_preview.png`, `02_halation_kernel.exr`, `03_negative_transmittance.exr`, `03_negative_density.exr`, `04_print_linear.exr`).

## Verification & Apple M1 Performance

Run lints and tests (all 36 unit, CPU/GPU parity, FFT, multi-bounce Fresnel, Bayer, DIR/Eberhard, reciprocity/solarization, mask-bleaching, spectral readout, format/black-point, metrology, and Williams–Clapper/flare tests):

```sh
DEVELOPER_DIR=/Library/Developer/CommandLineTools cargo clippy --all-targets -- -D warnings
DEVELOPER_DIR=/Library/Developer/CommandLineTools cargo test -- --nocapture
```

Measured on an **Apple M1 (8 GB unified memory)**:
- **CPU/GPU Parity**: B&W micron OD `max = 1.14e-4`, readout `max = 4.17e-7`; 9-sublayer Color micron OD `max = 2.28e-4`, readout `max = 3.80e-6`.
- **Full-Frame 35mm (`36×24 mm`, `3600×2400 px`, `3,408` tiles, `6.19B` B&W crystals)**: `29.06s` total (`0.25s` 2D FFT optics, `28.49s` GPU crystal sim at `217.44M crystals/s`), `72.6 MB` peak GPU scratch, `396 MB` max RSS.
- **Color Negative (`4×3 mm`, `199.83M` crystals across 9 sublayers + DIR)**: `1.56s–1.99s` total (`157–168M crystals/s`), `63.8 MB` peak GPU scratch.

## Paths for Improvement

The current pipeline covers raw Bayer PSF splatting, bracketed HDR merging, 8-band multi-bounce 2D Bessel-$I_0$ optics with depth-resolved bottom-up halation and pressure-plate bounce, hard-core crystal packing, Kron–Halm reciprocity & solarization, B&W Eberhard exhaustion & push/pull kinetics, dynamic C-41 orange-mask bleaching, discrete DIR/coupler depletion, 8-band polychromatic Beer–Lambert readout, saturating Callier $Q(D)$, spatial Moffat flare, Williams–Clapper + CIE XYZ paper colorimetry, and sensitometric/granularity/MTF metrology. Remaining directions to push physical fidelity even further—while preserving CPU/GPU parity and `< 100 MB` per-tile VRAM on Apple M1—are:

### 1. Incident Radiance, Spectral Recovery & Lens-Film Coupling
- **Direct Camera-Native Spectral Upsampling (`380–720 nm`)** (`src/spectral.rs`, `src/raw_bayer.rs`): Replace the 8-band (`400–680 nm`) linear 3-basis sRGB upsampler (`rgb_to_spectrum_8`) with a finer `16–32` band grid (`380–720 nm`, covering silver halide's native UV tail and deep-red sensitizing cutoff) using smooth reflectance upsampling (e.g., Jakob–Hanika sigmoid polynomials) or camera-CFA spectral sensitivity functions directly from RAW camera space—avoiding pre-film sRGB gamut clipping and improving narrowband metamerism.
- **Spatially Varying Lens PSF & Oblique Chief-Ray Geometry** (`src/raw_bayer.rs`, `src/optical.rs`): Extend the spatially invariant achromatic dual-Gaussian lens PSF (`splat_bayer_to_irradiance`) with off-axis chief-ray angle ($\cos^4\theta$ falloff, radial shift of the Fresnel halation ring toward frame edges), lateral/longitudinal chromatic aberration, and aperture-dependent diffraction/aberration wings.
- **Handheld HDR Bracket Registration** (`src/raw_bayer.rs`): Add sub-pixel homography/tile alignment and motion ghost rejection to `merge_bracketed_mosaics`, which currently assumes tripod-exact pixel alignment across exposures.

### 2. Depth-Coupled Mie Scattering & Crystal Morphology
- **Depth-Coupled Intra-Emulsion Mie Turbidity** (`src/optical.rs`, `src/shaders/`): Currently downward intra-emulsion turbidity applies one pre-tiling 2D FFT kernel shared across sublayer depths. Computing depth-resolved forward Mie scattering by physical coating depth $z$ naturally captures why the top blue emulsion remains sharper than the deeper green and bottom red emulsions.
- **Wavelength-Dependent Mie Crystal Scattering & Spectral Self-Shielding** (`src/shaders/bw_tile.wgsl`, `src/shaders/color_tile.wgsl`): Upgrade the achromatic scalar `unexposed_shielding_od` to wavelength-resolved absorption and forward Mie scattering from high-index AgBr crystals ($n \approx 2.25$) suspended in gelatin ($n \approx 1.53$).
- **Full 3D Packing & Anisotropic Grain Morphology** (`src/shaders/`): Extend per-cell 2D hard-core packing (`packing_exclusion`) to cross-cell 3D sublayer $z$-slab coordinates, differentiate flat tabular T-Grains (Portra/Ektar/T-Max) from 3D cubic/octahedral crystals (Tri-X/HP5), and generalize circular parabolic `(1 - r^2/R^2)^2` splats to anisotropic filamentary silver and multi-center dye clouds.

### 3. Multi-Step Reaction-Diffusion & Photochemical Processes
- **Multi-Step Reaction-Diffusion & Distinct Diffusion Scales** (`src/shaders/color_tile.wgsl`, `src/shaders/bw_tile.wgsl`): Evolve the `2 µm` chemistry grid across multiple discrete development time steps instead of a single static pass, separating lateral developer exhaustion, timed diffusible DIR/DIAR inhibitor diffusion lengths, and vertical interlayer scavenger attenuation (rather than sharing a single `dir_diffusion_sigma_um` across all layers).
- **Additional Photochemical Processes**: Support **E-6 color reversal** (first B&W developer + reversal fogging + color developer producing positive transparencies), **ECN-2**, and **bleach-bypass** (retained metallic silver adding neutral $D_{\max}$, desaturation, and Callier scatter).

### 4. Illumination NA, Paper Optical Physics & Formats
- **Illumination NA & Grain-Size Callier $Q(D, \text{NA})$** (`src/shaders/`): Distinguish collimated condenser enlargers from diffused integrating-sphere scanners using grain-size- and numerical-aperture-dependent Callier curves.
- **Paper Turbidity, OBA Fluorescence & Split-Grade B&W Paper** (`src/readout.rs`): Complement Williams–Clapper internal reflection and CIE XYZ colorimetry with paper optical turbidity, optical brightener (OBA) UV fluorescence, and dual-emulsion split-grade variable-contrast (multigrade) B&W paper.
- **Inverse Datasheet Fitting, Large Formats & Mechanical Effects** (`src/metrology.rs`, `profiles/`): Add automated parameter optimization directly against published Kodak/Ilford sensitometry, RMS granularity, and MTF datasheets; extend format geometry to large format (`4×5`) and `120` 6×4.5/6×6 alongside camera film-plane curl/defocus, frame-edge rebate/sprocket halation, and thermal aging base fog.

### 5. Extended RAW & Backend Engineering
- **Extended RAW & Zero-Copy Metal Backend**: Add an optional `libraw` feature flag for proprietary compressed RAW formats not yet decoded by `rawler` (e.g., Nikon HE/HE*), and optionally an `objc2-metal` zero-copy shared-memory backend behind `FilmTileEngine` / `ColorFilmTileEngine` to further reduce per-tile readback latency.
