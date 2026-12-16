use std::path::Path;

use anyhow::{Context, Result, bail};
use exr::prelude as exr;

/// Continuous 2D monochromatic irradiance field (photons / um^2) across the film plane.
#[derive(Debug, Clone)]
pub struct IrradianceField {
    pub width: u32,
    pub height: u32,
    pub frame_w_um: f32,
    pub frame_h_um: f32,
    pub data: Vec<f32>,
}

/// Planar 3-band linear spectral irradiance field (`R`, `G`, `B` in photons / um^2).
#[derive(Debug, Clone)]
pub struct RgbIrradianceField {
    pub width: u32,
    pub height: u32,
    pub frame_w_um: f32,
    pub frame_h_um: f32,
    pub r: Vec<f32>,
    pub g: Vec<f32>,
    pub b: Vec<f32>,
}

#[inline]
fn sample_plane_bilinear(
    data: &[f32],
    width: u32,
    height: u32,
    frame_w_um: f32,
    frame_h_um: f32,
    x_um: f32,
    y_um: f32,
) -> f32 {
    let wf = width as f32;
    let hf = height as f32;
    let max_x = (width - 1) as f32;
    let max_y = (height - 1) as f32;

    let u = ((x_um / frame_w_um) * wf - 0.5).clamp(0.0, max_x);
    let v = ((y_um / frame_h_um) * hf - 0.5).clamp(0.0, max_y);

    let x0 = u.floor() as u32;
    let y0 = v.floor() as u32;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);

    let fx = u - (x0 as f32);
    let fy = v - (y0 as f32);

    let w = width as usize;
    let c00 = data[(y0 as usize) * w + (x0 as usize)];
    let c10 = data[(y0 as usize) * w + (x1 as usize)];
    let c01 = data[(y1 as usize) * w + (x0 as usize)];
    let c11 = data[(y1 as usize) * w + (x1 as usize)];

    let c0 = (c10 - c00).mul_add(fx, c00);
    let c1 = (c11 - c01).mul_add(fx, c01);
    (c1 - c0).mul_add(fy, c0).max(0.0)
}

impl IrradianceField {
    /// Creates an irradiance field from raw linear data with physical dimensions in mm.
    pub fn new(
        width: u32,
        height: u32,
        frame_w_mm: f32,
        frame_h_mm: f32,
        data: Vec<f32>,
    ) -> Result<Self> {
        if width == 0 || height == 0 {
            bail!("irradiance field dimensions must be non-zero");
        }
        if data.len() != (width as usize) * (height as usize) {
            bail!(
                "irradiance field length {} does not match {}x{}",
                data.len(),
                width,
                height
            );
        }
        Ok(Self {
            width,
            height,
            frame_w_um: frame_w_mm * 1000.0,
            frame_h_um: frame_h_mm * 1000.0,
            data,
        })
    }

    /// Bilinearly samples irradiance (photons / um^2) at physical coordinates `(x_um, y_um)`.
    /// Matches the WGSL `sample_scene` implementation exactly.
    #[inline]
    pub fn sample_bilinear(&self, x_um: f32, y_um: f32) -> f32 {
        sample_plane_bilinear(
            &self.data,
            self.width,
            self.height,
            self.frame_w_um,
            self.frame_h_um,
            x_um,
            y_um,
        )
    }

    /// Generates a 14-stop monochromatic diagnostic target spanning `frame_w_mm x frame_h_mm`.
    pub fn synthetic_chart(frame_w_mm: f32, frame_h_mm: f32, width: u32, height: u32) -> Self {
        RgbIrradianceField::synthetic_chart(frame_w_mm, frame_h_mm, width, height)
            .to_panchromatic([0.2126, 0.7152, 0.0722])
    }

    /// Loads an input PNG/TIFF/EXR image as a monochromatic linear irradiance field.
    pub fn from_image(path: &Path, frame_w_mm: f32, white_irradiance: f32) -> Result<Self> {
        let rgb = RgbIrradianceField::from_image(path, frame_w_mm, white_irradiance)?;
        Ok(rgb.to_panchromatic([0.2126, 0.7152, 0.0722]))
    }
}

impl RgbIrradianceField {
    /// Creates a 3-band RGB irradiance field with physical dimensions in mm.
    pub fn new(
        width: u32,
        height: u32,
        frame_w_mm: f32,
        frame_h_mm: f32,
        r: Vec<f32>,
        g: Vec<f32>,
        b: Vec<f32>,
    ) -> Result<Self> {
        if width == 0 || height == 0 {
            bail!("irradiance field dimensions must be non-zero");
        }
        let expected = (width as usize) * (height as usize);
        if r.len() != expected || g.len() != expected || b.len() != expected {
            bail!("RGB irradiance plane lengths do not match {}x{}", width, height);
        }
        Ok(Self {
            width,
            height,
            frame_w_um: frame_w_mm * 1000.0,
            frame_h_um: frame_h_mm * 1000.0,
            r,
            g,
            b,
        })
    }

    /// Bilinearly samples `[R, G, B]` irradiance at physical coordinates `(x_um, y_um)`.
    #[inline]
    pub fn sample_bilinear_rgb(&self, x_um: f32, y_um: f32) -> [f32; 3] {
        [
            sample_plane_bilinear(
                &self.r,
                self.width,
                self.height,
                self.frame_w_um,
                self.frame_h_um,
                x_um,
                y_um,
            ),
            sample_plane_bilinear(
                &self.g,
                self.width,
                self.height,
                self.frame_w_um,
                self.frame_h_um,
                x_um,
                y_um,
            ),
            sample_plane_bilinear(
                &self.b,
                self.width,
                self.height,
                self.frame_w_um,
                self.frame_h_um,
                x_um,
                y_um,
            ),
        ]
    }

    /// Projects `[R, G, B]` spectral irradiance to panchromatic exposure using `weights_rgb`.
    pub fn to_panchromatic(&self, weights_rgb: [f32; 3]) -> IrradianceField {
        let len = (self.width as usize) * (self.height as usize);
        let mut data = Vec::with_capacity(len);
        for i in 0..len {
            let v = weights_rgb[0] * self.r[i]
                + weights_rgb[1] * self.g[i]
                + weights_rgb[2] * self.b[i];
            data.push(v.max(0.0));
        }
        IrradianceField {
            width: self.width,
            height: self.height,
            frame_w_um: self.frame_w_um,
            frame_h_um: self.frame_h_um,
            data,
        }
    }

    /// Generates a 14-stop RGB diagnostic target with super-white point sources for halation testing.
    pub fn synthetic_chart(frame_w_mm: f32, frame_h_mm: f32, width: u32, height: u32) -> Self {
        let len = (width as usize) * (height as usize);
        let mut r = vec![0.0f32; len];
        let mut g = vec![0.0f32; len];
        let mut b = vec![0.0f32; len];

        for y in 0..height {
            let yn = (y as f32 + 0.5) / (height as f32);
            for x in 0..width {
                let xn = (x as f32 + 0.5) / (width as f32);
                let rgb = if yn < 0.25 {
                    let v = (-2.0 + xn * 14.0).exp2();
                    [v, v, v]
                } else if yn < 0.45 {
                    let step = (xn * 14.0).floor().clamp(0.0, 13.0);
                    let v = (-2.0 + step).exp2();
                    [v, v, v]
                } else {
                    let py = (yn - 0.45) / 0.55;
                    if xn < (1.0 / 3.0) {
                        // Left panel: Shadow torture test (E = 0.8 .. 8.0)
                        let px = xn * 3.0;
                        let dx = px - 0.5;
                        let dy = py - 0.5;
                        let rad = (dx * dx + dy * dy).sqrt();
                        let v = if py < 0.30 {
                            let bar = ((px * 10.0).floor() as i32) % 2 == 0;
                            let base = 0.8 + px * 5.0;
                            if bar { base * 1.45 } else { base * 0.72 }
                        } else {
                            let ring = (rad * 38.0).cos() * 0.5 + 0.5;
                            0.8 + ring * 7.2 * (1.0 - rad * 0.8).max(0.15)
                        };
                        [v, v, v]
                    } else if xn < (2.0 / 3.0) {
                        // Middle panel: Midtone sharp edges & radial zone plate (E = 15 .. 120)
                        let px = (xn - 1.0 / 3.0) * 3.0;
                        let dx = px - 0.5;
                        let dy = py - 0.5;
                        let r2 = dx * dx + dy * dy;
                        let v = if py < 0.35 {
                            let step_x = ((px * 6.0).floor() as i32) % 2 == 0;
                            let step_y = ((py * 8.0).floor() as i32) % 2 == 0;
                            if step_x ^ step_y { 95.0 } else { 22.0 }
                        } else {
                            let wave = (r2 * 220.0).cos() * 0.5 + 0.5;
                            18.0 + wave * 96.0
                        };
                        [v, v, v]
                    } else {
                        // Right panel: Highlight shoulder, warm orb, and super-white Fresnel halation beacon
                        let px = (xn - 2.0 / 3.0) * 3.0;
                        let mut col = [1.5f32, 1.5f32, 1.5f32];

                        // Soft E=250 orb
                        let d2_a = ((px - 0.30).powi(2) + (py - 0.28).powi(2)) / (0.12f32 * 0.12);
                        let orb_a = 250.0 * (-d2_a * d2_a).exp();
                        col[0] += orb_a;
                        col[1] += orb_a;
                        col[2] += orb_a;

                        // Bright warm E=1800 orb
                        let d2_b = ((px - 0.70).powi(2) + (py - 0.34).powi(2)) / (0.12f32 * 0.12);
                        let orb_b = 1800.0 * (-d2_b * d2_b).exp();
                        col[0] += orb_b;
                        col[1] += orb_b * 0.92;
                        col[2] += orb_b * 0.78;

                        // Compact super-white E=9000 point-like source to show annular Fresnel rim clearly
                        let d2_c = ((px - 0.50).powi(2) + (py - 0.72).powi(2)) / (0.05f32 * 0.05);
                        let orb_c = 9000.0 * (-d2_c * d2_c).exp();
                        col[0] += orb_c;
                        col[1] += orb_c;
                        col[2] += orb_c;

                        col
                    }
                };
                let idx = (y as usize) * (width as usize) + (x as usize);
                r[idx] = rgb[0];
                g[idx] = rgb[1];
                b[idx] = rgb[2];
            }
        }

        Self {
            width,
            height,
            frame_w_um: frame_w_mm * 1000.0,
            frame_h_um: frame_h_mm * 1000.0,
            r,
            g,
            b,
        }
    }

    /// Generates a 14-stop color negative diagnostic target with neutral ramp, color patches,
    /// sharp Mackie-line edges, and super-white halation beacons.
    pub fn synthetic_color_chart(frame_w_mm: f32, frame_h_mm: f32, width: u32, height: u32) -> Self {
        let len = (width as usize) * (height as usize);
        let mut r = vec![0.0f32; len];
        let mut g = vec![0.0f32; len];
        let mut b = vec![0.0f32; len];

        // 6 calibrated spectral swatches: Red, Foliage Green, Sky Blue, Warm Skin, Cyan, Gold
        const PATCHES: [[f32; 3]; 6] = [
            [72.0, 12.0, 9.0],
            [14.0, 56.0, 14.0],
            [14.0, 32.0, 86.0],
            [68.0, 44.0, 32.0],
            [12.0, 58.0, 74.0],
            [86.0, 62.0, 12.0],
        ];

        for y in 0..height {
            let yn = (y as f32 + 0.5) / (height as f32);
            for x in 0..width {
                let xn = (x as f32 + 0.5) / (width as f32);
                let rgb = if yn < 0.22 {
                    let v = (-2.0 + xn * 14.0).exp2();
                    [v, v, v]
                } else if yn < 0.38 {
                    let step = (xn * 14.0).floor().clamp(0.0, 13.0);
                    let v = (-2.0 + step).exp2();
                    [v, v, v]
                } else if yn < 0.52 {
                    let p_idx = ((xn * 6.0).floor() as usize).min(5);
                    PATCHES[p_idx]
                } else {
                    let py = (yn - 0.52) / 0.48;
                    if xn < (1.0 / 3.0) {
                        // Left panel: warm/cool dim shadow torture test (E = 0.8 .. 8.0)
                        let px = xn * 3.0;
                        let dx = px - 0.5;
                        let dy = py - 0.5;
                        let rad = (dx * dx + dy * dy).sqrt();
                        if py < 0.30 {
                            let bar = ((px * 10.0).floor() as i32) % 2 == 0;
                            let base = 0.8 + px * 5.0;
                            if bar {
                                [base * 1.6, base * 1.35, base * 1.1]
                            } else {
                                [base * 0.65, base * 0.75, base * 0.9]
                            }
                        } else {
                            let ring = (rad * 38.0).cos() * 0.5 + 0.5;
                            let v = 0.8 + ring * 7.2 * (1.0 - rad * 0.8).max(0.15);
                            [v * 1.1, v, v * 0.92]
                        }
                    } else if xn < (2.0 / 3.0) {
                        // Middle panel: sharp checkerboard & zone plate for DIR Mackie lines
                        let px = (xn - 1.0 / 3.0) * 3.0;
                        let dx = px - 0.5;
                        let dy = py - 0.5;
                        let r2 = dx * dx + dy * dy;
                        if py < 0.35 {
                            let step_x = ((px * 6.0).floor() as i32) % 2 == 0;
                            let step_y = ((py * 8.0).floor() as i32) % 2 == 0;
                            if step_x ^ step_y {
                                [110.0, 110.0, 110.0]
                            } else {
                                [10.0, 10.0, 10.0]
                            }
                        } else {
                            let wave = (r2 * 220.0).cos() * 0.5 + 0.5;
                            let v = 12.0 + wave * 98.0;
                            [v * 1.05, v, v * 0.95]
                        }
                    } else {
                        // Right panel: tungsten orb, cyan-blue neon bar, and super-white halation beacon
                        let px = (xn - 2.0 / 3.0) * 3.0;
                        let mut col = [1.5f32, 1.5f32, 1.5f32];

                        // Warm tungsten orb (E=1800)
                        let d2_a = ((px - 0.28).powi(2) + (py - 0.28).powi(2)) / (0.10f32 * 0.10);
                        let orb_a = 1800.0 * (-d2_a * d2_a).exp();
                        col[0] += orb_a * 1.0;
                        col[1] += orb_a * 0.82;
                        col[2] += orb_a * 0.55;

                        // Cyan-blue neon bar (E=600)
                        let bx = ((px - 0.70) / 0.14).abs();
                        let by = ((py - 0.30) / 0.05).abs();
                        let bar_mask = (-(bx * bx * bx * bx + by * by * by * by)).exp();
                        col[0] += 80.0 * bar_mask;
                        col[1] += 480.0 * bar_mask;
                        col[2] += 600.0 * bar_mask;

                        // Compact super-white beacon (E=9000) for red-orange Fresnel halation ring
                        let d2_c = ((px - 0.50).powi(2) + (py - 0.72).powi(2)) / (0.05f32 * 0.05);
                        let orb_c = 9000.0 * (-d2_c * d2_c).exp();
                        col[0] += orb_c;
                        col[1] += orb_c;
                        col[2] += orb_c;

                        col
                    }
                };
                let idx = (y as usize) * (width as usize) + (x as usize);
                r[idx] = rgb[0];
                g[idx] = rgb[1];
                b[idx] = rgb[2];
            }
        }

        Self {
            width,
            height,
            frame_w_um: frame_w_mm * 1000.0,
            frame_h_um: frame_h_mm * 1000.0,
            r,
            g,
            b,
        }
    }

    /// Loads an input PNG/TIFF/EXR image as a 3-band linear RGB irradiance field.
    pub fn from_image(path: &Path, frame_w_mm: f32, white_irradiance: f32) -> Result<Self> {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();

        let (width, height, r, g, b) = if ext == "exr" {
            load_exr_rgb(path, white_irradiance)?
        } else {
            let dyn_img = image::open(path)
                .with_context(|| format!("failed to open input image {}", path.display()))?;
            let rgb16 = dyn_img.to_rgb16();
            let (w, h) = rgb16.dimensions();
            let n = (w as usize) * (h as usize);
            let mut rp = Vec::with_capacity(n);
            let mut gp = Vec::with_capacity(n);
            let mut bp = Vec::with_capacity(n);
            for px in rgb16.pixels() {
                rp.push((srgb_to_linear((px[0] as f32) / 65535.0) * white_irradiance).max(0.0));
                gp.push((srgb_to_linear((px[1] as f32) / 65535.0) * white_irradiance).max(0.0));
                bp.push((srgb_to_linear((px[2] as f32) / 65535.0) * white_irradiance).max(0.0));
            }
            (w, h, rp, gp, bp)
        };

        let frame_h_mm = frame_w_mm * (height as f32) / (width as f32);
        Self::new(width, height, frame_w_mm, frame_h_mm, r, g, b)
    }
}

#[inline]
fn srgb_to_linear(v: f32) -> f32 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

type RgbPlanes = (u32, u32, Vec<f32>, Vec<f32>, Vec<f32>);

fn load_exr_rgb(path: &Path, white_irradiance: f32) -> Result<RgbPlanes> {
    let image = exr::read_first_flat_layer_from_file(path)
        .with_context(|| format!("failed to read EXR {}", path.display()))?;
    let size = image.layer_data.size;
    let width = size.width() as u32;
    let height = size.height() as u32;
    let n = (width as usize) * (height as usize);
    let channels = &image.layer_data.channel_data.list;

    let find_channel = |name: &str| {
        channels
            .iter()
            .find(|c| c.name.to_string().eq_ignore_ascii_case(name))
            .map(|c| &c.sample_data)
    };

    let sample_at = |samples: &exr::FlatSamples, idx: usize| -> f32 {
        match samples {
            exr::FlatSamples::F16(v) => v[idx].to_f32(),
            exr::FlatSamples::F32(v) => v[idx],
            exr::FlatSamples::U32(v) => v[idx] as f32,
        }
    };

    let mut r_out = Vec::with_capacity(n);
    let mut g_out = Vec::with_capacity(n);
    let mut b_out = Vec::with_capacity(n);

    if let (Some(r), Some(g), Some(b)) = (find_channel("R"), find_channel("G"), find_channel("B")) {
        for idx in 0..n {
            r_out.push((sample_at(r, idx) * white_irradiance).max(0.0));
            g_out.push((sample_at(g, idx) * white_irradiance).max(0.0));
            b_out.push((sample_at(b, idx) * white_irradiance).max(0.0));
        }
    } else if let Some(y) = find_channel("Y").or_else(|| channels.first().map(|c| &c.sample_data))
    {
        for idx in 0..n {
            let v = (sample_at(y, idx) * white_irradiance).max(0.0);
            r_out.push(v);
            g_out.push(v);
            b_out.push(v);
        }
    } else {
        bail!("EXR {} has no image channels", path.display());
    }

    Ok((width, height, r_out, g_out, b_out))
}
