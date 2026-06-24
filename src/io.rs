//! Image I/O: reading, writing, and file discovery.
//!
//! Port of cellpose/io.py

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use image::{DynamicImage, GenericImageView, ImageBuffer, Luma, Rgb};
use ndarray::{concatenate, s, Array2, ArrayD, Axis, IxDyn};
use zip::{write::SimpleFileOptions, CompressionMethod, ZipWriter};

use crate::error::{CellposeError, Result};
use crate::transforms;

/// Supported image extensions for reading.
const IMAGE_EXTS: &[&str] = &[
    ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".flex", ".dax", ".nd2", ".nrrd",
];

/// Mask filter suffixes to exclude when listing image files.
const MASK_FILTERS: &[&str] = &[
    "_cp_output",
    "_flows",
    "_flows_0",
    "_flows_1",
    "_flows_2",
    "_cellprob",
    "_masks",
];

/// Return value for `logger_setup`, matching Python's useful log-file result.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LoggerSetup {
    pub log_file: PathBuf,
    pub stdout_file_replacement: Option<PathBuf>,
}

/// Create Cellpose log files, matching Python `logger_setup` filesystem effects.
pub fn logger_setup(
    cp_path: Option<&Path>,
    logfile_name: Option<&str>,
    stdout_file_replacement: Option<&Path>,
) -> Result<LoggerSetup> {
    let cp_path = cp_path.unwrap_or_else(|| Path::new(".cellpose"));
    let logfile_name = logfile_name.unwrap_or("run.log");
    let cp_dir = if cp_path.is_absolute() {
        cp_path.to_path_buf()
    } else {
        home_dir().join(cp_path)
    };
    fs::create_dir_all(&cp_dir)?;

    let log_file = cp_dir.join(logfile_name);
    let _ = fs::remove_file(&log_file);
    let mut file = File::create(&log_file)?;
    writeln!(file, "WRITING LOG OUTPUT TO {}", log_file.display())?;
    writeln!(file, "cellpose-rs {}", env!("CARGO_PKG_VERSION"))?;

    if let Some(stdout_path) = stdout_file_replacement {
        let _ = File::create(stdout_path)?;
    }

    Ok(LoggerSetup {
        log_file,
        stdout_file_replacement: stdout_file_replacement.map(Path::to_path_buf),
    })
}

/// Read an image file into an f32 ndarray.
///
/// Supports PNG, JPEG, TIFF formats.
/// Returns array with shape depending on image:
/// - Grayscale: [H, W]
/// - RGB: [H, W, 3]
/// - Multi-page TIFF: [Z, H, W] or [Z, H, W, C]
pub fn imread(filename: &Path) -> Result<ArrayD<f32>> {
    let ext = filename
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_lowercase())
        .unwrap_or_default();

    match ext.as_str() {
        "tif" | "tiff" | "flex" => imread_tiff(filename),
        "dax" => load_dax(filename),
        _ => imread_standard(filename),
    }
}

/// Create a directory if it does not already exist, matching Python `check_dir`.
pub fn check_dir(path: &Path) -> Result<()> {
    if !path.is_dir() {
        fs::create_dir(path)?;
    }
    Ok(())
}

/// Remove a model name from Python's custom model list, optionally deleting it.
pub fn remove_model(filename: &Path, delete: bool) -> Result<()> {
    let fname = filename
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| CellposeError::Image("model filename has no file name".into()))?;
    let model_dir = crate::network::default_model_dir();
    fs::create_dir_all(&model_dir)?;
    let list_path = crate::models::model_list_path();
    let models = crate::models::get_user_models()?;
    let mut file = File::create(&list_path)?;
    for model in models {
        if model != fname {
            writeln!(file, "{}", model)?;
        }
    }
    if delete {
        let model_path = model_dir.join(fname);
        if model_path.exists() {
            fs::remove_file(model_path)?;
        }
    }
    Ok(())
}

/// Copy a model into Python's custom model directory and list it for GUI/CLI use.
pub fn add_model(filename: &Path) -> Result<()> {
    let fname = filename
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| CellposeError::Image("model filename has no file name".into()))?;
    let model_dir = crate::network::default_model_dir();
    fs::create_dir_all(&model_dir)?;
    let dest = model_dir.join(fname);
    if filename != dest {
        fs::copy(filename, &dest)?;
    }

    let mut models = crate::models::get_user_models()?;
    if !models.iter().any(|model| model == fname) {
        models.push(fname.to_owned());
        let mut file = File::create(crate::models::model_list_path())?;
        for model in models {
            writeln!(file, "{}", model)?;
        }
    }
    Ok(())
}

/// Write outlines to `base + "_cp_outlines.txt"` as comma-separated coordinates.
pub fn outlines_to_text<T: std::fmt::Display>(base: &Path, outlines: &[Array2<T>]) -> Result<()> {
    let parent = base.parent().unwrap_or(Path::new(""));
    let stem = base
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("outlines");
    let path = parent.join(format!("{}_cp_outlines.txt", stem));
    let mut file = File::create(path)?;
    for outline in outlines {
        let mut first = true;
        for value in outline.iter() {
            if !first {
                write!(file, ",")?;
            }
            write!(file, "{}", value)?;
            first = false;
        }
        writeln!(file)?;
    }
    Ok(())
}

/// Save masks to an ImageJ/Fiji ROI zip archive.
///
/// This is the Rust snake_case equivalent of Python `save_rois`. It writes one
/// polygon `.roi` entry per non-empty mask outline into
/// `stem + "_rois.zip"`. The `multiprocessing` flag is accepted for API parity
/// but ignored because Rust computes outlines in-process.
pub fn save_rois(
    masks: &Array2<i32>,
    file_name: &Path,
    multiprocessing: Option<bool>,
    prefix: &str,
    pad: bool,
) -> Result<PathBuf> {
    let outlines = crate::utils::outlines_list(masks, 1000, multiprocessing);
    let labels = sorted_nonzero_labels(masks);
    let max_label = labels.last().copied().unwrap_or(0);
    let n_digits = if pad && max_label > 0 {
        ((max_label as f64).log10().floor() as usize) + 1
    } else {
        0
    };

    let out_path = roi_zip_path(file_name);
    let file = File::create(&out_path)?;
    let mut zip = ZipWriter::new(file);
    let options = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);

    let mut saved = 0usize;
    for (label, outline) in labels.into_iter().zip(outlines.into_iter()) {
        if outline.is_empty() {
            continue;
        }
        let roi_name = if n_digits > 0 {
            format!("{}{:0width$}", prefix, label, width = n_digits)
        } else {
            format!("{}{}", prefix, label)
        };
        let roi_bytes = imagej_polygon_roi_bytes(&outline, &roi_name)?;
        zip.start_file(
            format!("{}.roi", sanitize_zip_entry_name(&roi_name)),
            options,
        )
        .map_err(|e| CellposeError::Io(std::io::Error::new(std::io::ErrorKind::Other, e)))?;
        zip.write_all(&roi_bytes)?;
        saved += 1;
    }
    zip.finish()
        .map_err(|e| CellposeError::Io(std::io::Error::new(std::io::ErrorKind::Other, e)))?;

    if saved != outlines_len_for_masks(masks) {
        log::info!(
            "empty outlines found, saving {} ImageJ ROIs to .zip archive.",
            saved
        );
    }

    Ok(out_path)
}

/// Load a ZhuangLab-style `.dax` movie using metadata from the sibling `.inf`.
pub fn load_dax(filename: &Path) -> Result<ArrayD<f32>> {
    let inf_filename = filename.with_extension("inf");
    if !inf_filename.exists() {
        return Err(CellposeError::Image(format!(
            "no inf file found for dax file {}, cannot load dax without it",
            filename.display()
        )));
    }

    let mut image_height = None;
    let mut image_width = None;
    let mut number_frames = None;
    let mut bigendian = false;
    let inf = fs::read_to_string(&inf_filename)?;
    for line in inf.lines() {
        if let Some(rest) = line.strip_prefix("frame dimensions = ") {
            if let Some((w, h)) = rest.split_once(" x ") {
                image_width = w.trim().parse::<usize>().ok();
                image_height = h.trim().parse::<usize>().ok();
            }
        }
        if let Some(rest) = line.strip_prefix("number of frames = ") {
            number_frames = rest.trim().parse::<usize>().ok();
        }
        if line.contains(" big endian") {
            bigendian = true;
        } else if line.contains(" little endian") {
            bigendian = false;
        }
    }

    let image_height = image_height.unwrap_or(256);
    let image_width = image_width.unwrap_or(256);
    let number_frames = number_frames.ok_or_else(|| {
        CellposeError::Image(format!(
            "could not determine number of frames from {}",
            inf_filename.display()
        ))
    })?;

    let mut bytes = Vec::new();
    File::open(filename)?.read_to_end(&mut bytes)?;
    let expected = number_frames * image_height * image_width * 2;
    if bytes.len() < expected {
        return Err(CellposeError::Image(format!(
            "dax file too short: expected {} bytes, got {}",
            expected,
            bytes.len()
        )));
    }

    let mut values = Vec::with_capacity(number_frames * image_height * image_width);
    for chunk in bytes[..expected].chunks_exact(2) {
        let value = if bigendian {
            u16::from_be_bytes([chunk[0], chunk[1]])
        } else {
            u16::from_le_bytes([chunk[0], chunk[1]])
        };
        values.push(value as f32);
    }
    ArrayD::from_shape_vec(IxDyn(&[number_frames, image_height, image_width]), values)
        .map_err(|e| CellposeError::Shape(e.to_string()))
}

/// Read standard image formats (PNG, JPEG, etc.) via the `image` crate.
fn imread_standard(filename: &Path) -> Result<ArrayD<f32>> {
    let img = image::open(filename)?;
    dynamic_image_to_array(&img)
}

/// Read TIFF files, including multi-page stacks.
fn imread_tiff(filename: &Path) -> Result<ArrayD<f32>> {
    use std::fs::File;
    use std::io::BufReader;
    use tiff::decoder::Decoder;

    let file = File::open(filename)?;
    let mut decoder = Decoder::new(BufReader::new(file))
        .map_err(|e| CellposeError::Image(format!("TIFF decode error: {}", e)))?;

    let mut pages: Vec<Array2<f32>> = Vec::new();

    loop {
        let (width, height) = decoder
            .dimensions()
            .map_err(|e| CellposeError::Image(format!("TIFF dimensions error: {}", e)))?;
        let w = width as usize;
        let h = height as usize;

        let result = decoder
            .read_image()
            .map_err(|e| CellposeError::Image(format!("TIFF read error: {}", e)))?;

        let float_data: Vec<f32> = match result {
            tiff::decoder::DecodingResult::U8(data) => data.iter().map(|&v| v as f32).collect(),
            tiff::decoder::DecodingResult::U16(data) => data.iter().map(|&v| v as f32).collect(),
            tiff::decoder::DecodingResult::U32(data) => data.iter().map(|&v| v as f32).collect(),
            tiff::decoder::DecodingResult::F32(data) => data,
            tiff::decoder::DecodingResult::F64(data) => data.iter().map(|&v| v as f32).collect(),
            _ => {
                return Err(CellposeError::Image("Unsupported TIFF pixel format".into()));
            }
        };

        // Determine if this page has multiple samples per pixel
        let pixels_per_page = w * h;
        let samples = float_data.len() / pixels_per_page;

        if samples == 1 {
            let page = Array2::from_shape_vec((h, w), float_data)
                .map_err(|e| CellposeError::Shape(e.to_string()))?;
            pages.push(page);
        } else {
            // Multi-sample (e.g., RGB): flatten to separate grayscale pages
            // or return as [H, W, C]
            if pages.is_empty() && samples <= 4 {
                // Single page, multi-channel
                let mut arr = ArrayD::<f32>::zeros(IxDyn(&[h, w, samples]));
                for y in 0..h {
                    for x in 0..w {
                        for c in 0..samples {
                            arr[IxDyn(&[y, x, c])] = float_data[y * w * samples + x * samples + c];
                        }
                    }
                }
                // Try to read more pages
                if decoder.next_image().is_err() {
                    return Ok(arr);
                }
                // If there are more pages, fall through to stack logic
                // For now, return the first multi-channel page
                return Ok(arr);
            } else {
                // Convert multi-sample page to grayscale (first channel)
                let page_data: Vec<f32> = (0..pixels_per_page)
                    .map(|i| float_data[i * samples])
                    .collect();
                let page = Array2::from_shape_vec((h, w), page_data)
                    .map_err(|e| CellposeError::Shape(e.to_string()))?;
                pages.push(page);
            }
        }

        if decoder.next_image().is_err() {
            break;
        }
    }

    match pages.len() {
        0 => Err(CellposeError::Image("Empty TIFF file".into())),
        1 => {
            let page = &pages[0];
            let (h, w) = page.dim();
            Ok(page
                .clone()
                .into_shape_with_order(IxDyn(&[h, w]))
                .map_err(|e| CellposeError::Shape(e.to_string()))?)
        }
        n => {
            let (h, w) = pages[0].dim();
            let mut stack = ArrayD::<f32>::zeros(IxDyn(&[n, h, w]));
            for (z, page) in pages.iter().enumerate() {
                stack.slice_mut(s![z, .., ..]).assign(page);
            }
            Ok(stack)
        }
    }
}

/// Convert a DynamicImage to an f32 ndarray.
fn dynamic_image_to_array(img: &DynamicImage) -> Result<ArrayD<f32>> {
    let (w, h) = img.dimensions();
    let w = w as usize;
    let h = h as usize;

    match img {
        DynamicImage::ImageLuma8(gray) => {
            let mut arr = ArrayD::<f32>::zeros(IxDyn(&[h, w]));
            for y in 0..h {
                for x in 0..w {
                    arr[IxDyn(&[y, x])] = gray.get_pixel(x as u32, y as u32).0[0] as f32;
                }
            }
            Ok(arr)
        }
        DynamicImage::ImageLuma16(gray) => {
            let mut arr = ArrayD::<f32>::zeros(IxDyn(&[h, w]));
            for y in 0..h {
                for x in 0..w {
                    arr[IxDyn(&[y, x])] = gray.get_pixel(x as u32, y as u32).0[0] as f32;
                }
            }
            Ok(arr)
        }
        DynamicImage::ImageLumaA8(gray) => {
            let mut arr = ArrayD::<f32>::zeros(IxDyn(&[h, w]));
            for y in 0..h {
                for x in 0..w {
                    arr[IxDyn(&[y, x])] = gray.get_pixel(x as u32, y as u32).0[0] as f32;
                }
            }
            Ok(arr)
        }
        DynamicImage::ImageLumaA16(gray) => {
            let mut arr = ArrayD::<f32>::zeros(IxDyn(&[h, w]));
            for y in 0..h {
                for x in 0..w {
                    arr[IxDyn(&[y, x])] = gray.get_pixel(x as u32, y as u32).0[0] as f32;
                }
            }
            Ok(arr)
        }
        DynamicImage::ImageRgb8(rgb) => {
            let mut arr = ArrayD::<f32>::zeros(IxDyn(&[h, w, 3]));
            for y in 0..h {
                for x in 0..w {
                    let pixel = rgb.get_pixel(x as u32, y as u32).0;
                    arr[IxDyn(&[y, x, 0])] = pixel[0] as f32;
                    arr[IxDyn(&[y, x, 1])] = pixel[1] as f32;
                    arr[IxDyn(&[y, x, 2])] = pixel[2] as f32;
                }
            }
            Ok(arr)
        }
        DynamicImage::ImageRgba8(rgba) => {
            let mut arr = ArrayD::<f32>::zeros(IxDyn(&[h, w, 3]));
            for y in 0..h {
                for x in 0..w {
                    let pixel = rgba.get_pixel(x as u32, y as u32).0;
                    arr[IxDyn(&[y, x, 0])] = pixel[0] as f32;
                    arr[IxDyn(&[y, x, 1])] = pixel[1] as f32;
                    arr[IxDyn(&[y, x, 2])] = pixel[2] as f32;
                }
            }
            Ok(arr)
        }
        DynamicImage::ImageRgb16(rgb) => {
            let mut arr = ArrayD::<f32>::zeros(IxDyn(&[h, w, 3]));
            for y in 0..h {
                for x in 0..w {
                    let pixel = rgb.get_pixel(x as u32, y as u32).0;
                    arr[IxDyn(&[y, x, 0])] = pixel[0] as f32;
                    arr[IxDyn(&[y, x, 1])] = pixel[1] as f32;
                    arr[IxDyn(&[y, x, 2])] = pixel[2] as f32;
                }
            }
            Ok(arr)
        }
        DynamicImage::ImageRgba16(rgba) => {
            let mut arr = ArrayD::<f32>::zeros(IxDyn(&[h, w, 3]));
            for y in 0..h {
                for x in 0..w {
                    let pixel = rgba.get_pixel(x as u32, y as u32).0;
                    arr[IxDyn(&[y, x, 0])] = pixel[0] as f32;
                    arr[IxDyn(&[y, x, 1])] = pixel[1] as f32;
                    arr[IxDyn(&[y, x, 2])] = pixel[2] as f32;
                }
            }
            Ok(arr)
        }
        DynamicImage::ImageRgb32F(rgb) => {
            let mut arr = ArrayD::<f32>::zeros(IxDyn(&[h, w, 3]));
            for y in 0..h {
                for x in 0..w {
                    let pixel = rgb.get_pixel(x as u32, y as u32).0;
                    arr[IxDyn(&[y, x, 0])] = pixel[0];
                    arr[IxDyn(&[y, x, 1])] = pixel[1];
                    arr[IxDyn(&[y, x, 2])] = pixel[2];
                }
            }
            Ok(arr)
        }
        DynamicImage::ImageRgba32F(rgba) => {
            let mut arr = ArrayD::<f32>::zeros(IxDyn(&[h, w, 3]));
            for y in 0..h {
                for x in 0..w {
                    let pixel = rgba.get_pixel(x as u32, y as u32).0;
                    arr[IxDyn(&[y, x, 0])] = pixel[0];
                    arr[IxDyn(&[y, x, 1])] = pixel[1];
                    arr[IxDyn(&[y, x, 2])] = pixel[2];
                }
            }
            Ok(arr)
        }
        _ => {
            let rgb = img.to_rgb8();
            let mut arr = ArrayD::<f32>::zeros(IxDyn(&[h, w, 3]));
            for y in 0..h {
                for x in 0..w {
                    let pixel = rgb.get_pixel(x as u32, y as u32).0;
                    arr[IxDyn(&[y, x, 0])] = pixel[0] as f32;
                    arr[IxDyn(&[y, x, 1])] = pixel[1] as f32;
                    arr[IxDyn(&[y, x, 2])] = pixel[2] as f32;
                }
            }
            Ok(arr)
        }
    }
}

/// Read a 2D image and convert to 3-channel format.
pub fn imread_2d(filename: &Path) -> Result<ArrayD<f32>> {
    let img = imread(filename)?;
    transforms::convert_image(&img, None, None, false)
}

/// Read a 3D image stack with auto-detected axes.
pub fn imread_3d(filename: &Path) -> Result<ArrayD<f32>> {
    let img = imread(filename)?;
    let ndim = img.ndim();

    match ndim {
        3 => {
            // Grayscale 3D: assume axis 0 is Z
            transforms::convert_image(&img, None, Some(0), true)
        }
        4 => {
            // Multi-channel 3D: guess channel as smallest dim
            let min_dim_idx = img
                .shape()
                .iter()
                .enumerate()
                .min_by_key(|(_, &s)| s)
                .map(|(i, _)| i)
                .unwrap();
            let mut dims: Vec<usize> = (0..4).collect();
            dims.retain(|&d| d != min_dim_idx);
            let z_axis = dims[0];
            transforms::convert_image(&img, Some(min_dim_idx), Some(z_axis), true)
        }
        _ => Err(CellposeError::Shape(format!(
            "3D image must have 3 or 4 dimensions, got {}",
            ndim
        ))),
    }
}

/// Save an image array to a file.
///
/// Supports PNG (u8/u16) and TIFF formats.
pub fn imsave(filename: &Path, arr: &ArrayD<f32>) -> Result<()> {
    let ext = filename
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_lowercase())
        .unwrap_or_default();

    match ext.as_str() {
        "tif" | "tiff" | "flex" => imsave_tiff(filename, arr),
        "png" => imsave_png(filename, arr),
        _ => imsave_png(filename, arr), // Default to PNG
    }
}

/// Save as TIFF.
fn imsave_tiff(filename: &Path, arr: &ArrayD<f32>) -> Result<()> {
    use std::fs::File;
    use std::io::BufWriter;
    use tiff::encoder::TiffEncoder;

    let file = File::create(filename)?;
    let writer = BufWriter::new(file);
    let mut encoder = TiffEncoder::new(writer)
        .map_err(|e| CellposeError::Image(format!("TIFF encode error: {}", e)))?;

    let shape = arr.shape();
    match shape.len() {
        2 => {
            let (h, w) = (shape[0], shape[1]);
            let data: Vec<f32> = arr.iter().copied().collect();
            encoder
                .write_image::<tiff::encoder::colortype::Gray32Float>(w as u32, h as u32, &data)
                .map_err(|e| CellposeError::Image(format!("TIFF write error: {}", e)))?;
        }
        3 if shape[2] == 3 => {
            // [H, W, 3] → write as RGB
            let (h, w) = (shape[0], shape[1]);
            // Convert to u8 for RGB TIFF
            let mut data = Vec::with_capacity(h * w * 3);
            for y in 0..h {
                for x in 0..w {
                    for c in 0..3 {
                        data.push(arr[IxDyn(&[y, x, c])].clamp(0.0, 255.0) as u8);
                    }
                }
            }
            encoder
                .write_image::<tiff::encoder::colortype::RGB8>(w as u32, h as u32, &data)
                .map_err(|e| CellposeError::Image(format!("TIFF write error: {}", e)))?;
        }
        _ => {
            // Multi-page TIFF: write each 2D slice
            let n_pages: usize = shape[..shape.len() - 2].iter().product();
            let h = shape[shape.len() - 2];
            let w = shape[shape.len() - 1];
            let flat = arr
                .view()
                .into_shape_with_order((n_pages, h, w))
                .map_err(|e| CellposeError::Shape(e.to_string()))?;
            for z in 0..n_pages {
                let page_data: Vec<f32> = flat.slice(s![z, .., ..]).iter().copied().collect();
                encoder
                    .write_image::<tiff::encoder::colortype::Gray32Float>(
                        w as u32, h as u32, &page_data,
                    )
                    .map_err(|e| CellposeError::Image(format!("TIFF write error: {}", e)))?;
            }
        }
    }

    Ok(())
}

/// Save as PNG (converts to u16 or u8).
fn imsave_png(filename: &Path, arr: &ArrayD<f32>) -> Result<()> {
    let shape = arr.shape();
    match shape.len() {
        2 => {
            let (h, w) = (shape[0], shape[1]);
            let max_val = arr.iter().copied().fold(0.0f32, f32::max);
            if max_val > 255.0 {
                // Save as 16-bit grayscale
                let buf: Vec<u16> = arr.iter().map(|&v| v.clamp(0.0, 65535.0) as u16).collect();
                let img: ImageBuffer<Luma<u16>, Vec<u16>> =
                    ImageBuffer::from_raw(w as u32, h as u32, buf).ok_or_else(|| {
                        CellposeError::Image("Failed to create image buffer".into())
                    })?;
                img.save(filename)?;
            } else {
                let buf: Vec<u8> = arr.iter().map(|&v| v.clamp(0.0, 255.0) as u8).collect();
                let img: ImageBuffer<Luma<u8>, Vec<u8>> =
                    ImageBuffer::from_raw(w as u32, h as u32, buf).ok_or_else(|| {
                        CellposeError::Image("Failed to create image buffer".into())
                    })?;
                img.save(filename)?;
            }
        }
        3 if shape[2] == 3 => {
            let (h, w) = (shape[0], shape[1]);
            let mut buf = Vec::with_capacity(h * w * 3);
            for y in 0..h {
                for x in 0..w {
                    for c in 0..3 {
                        buf.push(arr[IxDyn(&[y, x, c])].clamp(0.0, 255.0) as u8);
                    }
                }
            }
            let img: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_raw(w as u32, h as u32, buf)
                .ok_or_else(|| CellposeError::Image("Failed to create image buffer".into()))?;
            img.save(filename)?;
        }
        _ => {
            return Err(CellposeError::Image(format!(
                "Cannot save array with shape {:?} as PNG",
                shape
            )));
        }
    }
    Ok(())
}

/// Find all image files in a directory, excluding mask/flow files.
///
/// # Arguments
/// * `folder` - Directory to search
/// * `mask_filter` - Additional mask filter suffix (e.g., "_masks")
/// * `image_filter` - Optional filter that image filenames must end with
/// * `look_one_level_down` - Also search immediate subdirectories
pub fn get_image_files(
    folder: &Path,
    mask_filter: &str,
    image_filter: Option<&str>,
    look_one_level_down: bool,
) -> Result<Vec<PathBuf>> {
    let imf = image_filter.unwrap_or("");

    let mut folders = Vec::new();
    if look_one_level_down {
        if let Ok(entries) = std::fs::read_dir(folder) {
            for entry in entries.flatten() {
                if entry.path().is_dir() {
                    folders.push(entry.path());
                }
            }
        }
        folders.sort();
    }
    folders.push(folder.to_path_buf());

    let mut image_names: Vec<PathBuf> = Vec::new();
    let mut all_count = 0;

    for dir in &folders {
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                all_count += 1;
                if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
                    let ext_lower = format!(".{}", ext.to_lowercase());
                    if IMAGE_EXTS.contains(&ext_lower.as_str()) {
                        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
                        if imf.is_empty() || stem.ends_with(imf) {
                            image_names.push(path);
                        }
                    }
                }
            }
        }
    }

    if all_count == 0 {
        return Err(CellposeError::Image("No files in folder".into()));
    }
    if image_names.is_empty() {
        return Err(CellposeError::Image(
            "No images found with supported extensions".into(),
        ));
    }

    // Filter out mask/flow files
    let mut all_mask_filters: Vec<&str> = MASK_FILTERS.to_vec();
    if !mask_filter.is_empty() {
        all_mask_filters.push(mask_filter);
    }

    image_names.retain(|path| {
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
        all_mask_filters
            .iter()
            .all(|mf| stem.len() <= mf.len() || !stem.ends_with(mf))
    });

    // Natural sort
    image_names.sort_by(|a, b| {
        let sa = a.to_string_lossy();
        let sb = b.to_string_lossy();
        natord::compare(&sa, &sb)
    });

    // Deduplicate
    image_names.dedup();

    if image_names.is_empty() {
        return Err(CellposeError::Image(
            "No images found after filtering out mask/flow files".into(),
        ));
    }

    Ok(image_names)
}

/// Get label and flow files corresponding to image files.
///
/// Mirrors Python `get_label_files`: `image_filter` is removed from the image
/// stem before appending `mask_filter`, while flows may be tied either to the
/// filtered stem or to the unfiltered label stem.
pub fn get_label_files(
    image_names: &[PathBuf],
    mask_filter: &str,
    image_filter: Option<&str>,
) -> Result<(Option<Vec<PathBuf>>, Option<Vec<PathBuf>>)> {
    if image_names.is_empty() {
        return Ok((Some(Vec::new()), None));
    }

    let imf = image_filter.unwrap_or("");
    let label_names0: Vec<PathBuf> = image_names
        .iter()
        .map(|image_name| image_name.with_extension(""))
        .collect();
    let label_bases: Vec<PathBuf> = if !imf.is_empty() {
        label_names0
            .iter()
            .map(|label_name| strip_stem_suffix(label_name, imf))
            .collect::<Result<Vec<_>>>()?
    } else {
        label_names0.clone()
    };

    let flow_names0: Vec<PathBuf> = label_names0
        .iter()
        .map(|label_name| with_stem_suffix(label_name, "_flows.tif"))
        .collect();
    let flow_names: Option<Vec<PathBuf>> = if flow_names0[0].exists() {
        if flow_names0.iter().all(|flow| flow.exists()) {
            Some(flow_names0)
        } else {
            None
        }
    } else {
        let flow_names: Vec<PathBuf> = label_bases
            .iter()
            .map(|label_name| with_stem_suffix(label_name, "_flows.tif"))
            .collect();
        if flow_names.iter().all(|flow| flow.exists()) {
            Some(flow_names)
        } else {
            None
        }
    };

    if mask_filter == "_seg.npy" {
        let label_names = label_bases
            .iter()
            .map(|label_name| with_stem_suffix(label_name, mask_filter))
            .collect();
        return Ok((Some(label_names), None));
    }

    let first_base = &label_bases[0];
    let label_ext = [".tif", ".tiff", ".png"]
        .iter()
        .find(|&&ext| with_stem_suffix(first_base, &format!("{}{}", mask_filter, ext)).exists());

    let Some(ext) = label_ext else {
        if flow_names.is_some() {
            return Ok((None, flow_names));
        }
        return Err(CellposeError::Image(
            "labels not provided with correct --mask_filter".into(),
        ));
    };

    let label_names: Vec<PathBuf> = label_bases
        .iter()
        .map(|label_name| with_stem_suffix(label_name, &format!("{}{}", mask_filter, ext)))
        .collect();
    if !label_names.iter().all(|label| label.exists()) {
        if flow_names.is_some() {
            return Ok((None, flow_names));
        }
        return Err(CellposeError::Image(
            "labels not provided for all images in train and/or test set".into(),
        ));
    }

    Ok((Some(label_names), flow_names))
}

/// Load images and corresponding labels from a directory.
pub fn load_images_labels(
    train_dir: &Path,
    mask_filter: &str,
    image_filter: Option<&str>,
    look_one_level_down: bool,
) -> Result<(Vec<ArrayD<f32>>, Vec<ArrayD<f32>>, Vec<PathBuf>)> {
    let image_names = get_image_files(train_dir, mask_filter, image_filter, look_one_level_down)?;
    let (label_names, flow_names) = get_label_files(&image_names, mask_filter, image_filter)?;

    let mut images = Vec::new();
    let mut labels = Vec::new();

    for (n, image_name) in image_names.iter().enumerate() {
        let label_path = label_names.as_ref().and_then(|names| names.get(n));
        let flow_path = flow_names.as_ref().and_then(|names| names.get(n));
        if label_path.is_none() && flow_path.is_none() {
            continue;
        }

        let image = imread(image_name)?;
        let label = match (label_path, flow_path) {
            (Some(label_path), Some(flow_path)) => {
                let label = imread(label_path)?;
                let flow = imread(flow_path)?;
                if flow.shape().first().copied().unwrap_or(0) < 4 && label.ndim() == 2 {
                    concatenate(Axis(0), &[label.view().insert_axis(Axis(0)), flow.view()])
                        .map_err(|e| CellposeError::Shape(e.to_string()))?
                } else {
                    flow
                }
            }
            (Some(label_path), None) => imread(label_path)?,
            (None, Some(flow_path)) => imread(flow_path)?,
            (None, None) => continue,
        };

        images.push(image);
        labels.push(label);
    }

    Ok((images, labels, image_names))
}

/// Loaded train/test data matching Python `load_train_test_data` shape.
pub struct TrainTestData {
    pub images: Vec<ArrayD<f32>>,
    pub labels: Vec<ArrayD<f32>>,
    pub image_names: Vec<PathBuf>,
    pub test_images: Option<Vec<ArrayD<f32>>>,
    pub test_labels: Option<Vec<ArrayD<f32>>>,
    pub test_image_names: Option<Vec<PathBuf>>,
}

impl TrainTestData {
    /// Return the Python tuple-compatible train/test data shape.
    pub fn into_tuple(
        self,
    ) -> (
        Vec<ArrayD<f32>>,
        Vec<ArrayD<f32>>,
        Vec<PathBuf>,
        Option<Vec<ArrayD<f32>>>,
        Option<Vec<ArrayD<f32>>>,
        Option<Vec<PathBuf>>,
    ) {
        (
            self.images,
            self.labels,
            self.image_names,
            self.test_images,
            self.test_labels,
            self.test_image_names,
        )
    }
}

/// Load training data and optional test data.
pub fn load_train_test_data(
    train_dir: &Path,
    test_dir: Option<&Path>,
    image_filter: Option<&str>,
    mask_filter: &str,
    look_one_level_down: bool,
) -> Result<TrainTestData> {
    let (images, labels, image_names) =
        load_images_labels(train_dir, mask_filter, image_filter, look_one_level_down)?;

    let (test_images, test_labels, test_image_names) = if let Some(test_dir) = test_dir {
        let (images, labels, image_names) =
            load_images_labels(test_dir, mask_filter, image_filter, look_one_level_down)?;
        (Some(images), Some(labels), Some(image_names))
    } else {
        (None, None, None)
    };

    Ok(TrainTestData {
        images,
        labels,
        image_names,
        test_images,
        test_labels,
        test_image_names,
    })
}

fn strip_stem_suffix(path: &Path, suffix: &str) -> Result<PathBuf> {
    let stem = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    if !stem.ends_with(suffix) {
        return Ok(path.to_path_buf());
    }
    let mut out = path.to_path_buf();
    out.set_file_name(&stem[..stem.len() - suffix.len()]);
    Ok(out)
}

fn with_stem_suffix(path: &Path, suffix: &str) -> PathBuf {
    let stem = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    let mut out = path.to_path_buf();
    out.set_file_name(format!("{}{}", stem, suffix));
    out
}

fn roi_zip_path(file_name: &Path) -> PathBuf {
    let base = file_name.with_extension("");
    with_stem_suffix(&base, "_rois.zip")
}

fn sorted_nonzero_labels(masks: &Array2<i32>) -> Vec<i32> {
    let mut labels: Vec<i32> = masks.iter().copied().filter(|&v| v > 0).collect();
    labels.sort_unstable();
    labels.dedup();
    labels
}

fn outlines_len_for_masks(masks: &Array2<i32>) -> usize {
    sorted_nonzero_labels(masks).len()
}

fn sanitize_zip_entry_name(name: &str) -> String {
    let sanitized: String = name
        .chars()
        .map(|c| match c {
            '/' | '\\' | ':' | '\0' => '_',
            _ => c,
        })
        .collect();
    if sanitized.is_empty() {
        "roi".to_string()
    } else {
        sanitized
    }
}

fn imagej_polygon_roi_bytes(points: &[[i32; 2]], name: &str) -> Result<Vec<u8>> {
    if points.len() > u16::MAX as usize {
        return Err(CellposeError::Image(format!(
            "ImageJ ROI supports at most {} polygon points, got {}",
            u16::MAX,
            points.len()
        )));
    }

    let min_x = points.iter().map(|p| p[0]).min().unwrap_or(0);
    let max_x = points.iter().map(|p| p[0]).max().unwrap_or(0);
    let min_y = points.iter().map(|p| p[1]).min().unwrap_or(0);
    let max_y = points.iter().map(|p| p[1]).max().unwrap_or(0);
    for [x, y] in points {
        if *x < min_x || *y < min_y || *x - min_x > u16::MAX as i32 || *y - min_y > u16::MAX as i32
        {
            return Err(CellposeError::Image(
                "ImageJ ROI coordinate offsets exceed u16 range".into(),
            ));
        }
    }

    let name_utf16: Vec<u16> = name.encode_utf16().collect();
    let header2_offset = 64 + points.len() * 4;
    let name_offset = header2_offset + 64;
    let mut bytes = vec![0u8; name_offset + name_utf16.len() * 2];
    bytes[0..4].copy_from_slice(b"Iout");
    put_be_u16(&mut bytes, 4, 227);
    bytes[6] = 7; // polygon
    put_be_u16_checked(&mut bytes, 8, min_y)?;
    put_be_u16_checked(&mut bytes, 10, min_x)?;
    put_be_u16_checked(&mut bytes, 12, max_y + 1)?;
    put_be_u16_checked(&mut bytes, 14, max_x + 1)?;
    put_be_u16(&mut bytes, 16, points.len() as u16);

    let x_base = 64;
    let y_base = 64 + points.len() * 2;
    for (i, [x, y]) in points.iter().enumerate() {
        put_be_u16(&mut bytes, x_base + i * 2, (*x - min_x) as u16);
        put_be_u16(&mut bytes, y_base + i * 2, (*y - min_y) as u16);
    }

    put_be_u32(&mut bytes, 60, header2_offset as u32);
    put_be_u32(&mut bytes, header2_offset + 16, name_offset as u32);
    put_be_u32(&mut bytes, header2_offset + 20, name_utf16.len() as u32);
    for (i, ch) in name_utf16.into_iter().enumerate() {
        put_be_u16(&mut bytes, name_offset + i * 2, ch);
    }

    Ok(bytes)
}

fn put_be_u16_checked(bytes: &mut [u8], offset: usize, value: i32) -> Result<()> {
    if !(0..=u16::MAX as i32).contains(&value) {
        return Err(CellposeError::Image(format!(
            "ImageJ ROI header coordinate out of u16 range: {}",
            value
        )));
    }
    put_be_u16(bytes, offset, value as u16);
    Ok(())
}

fn put_be_u16(bytes: &mut [u8], offset: usize, value: u16) {
    bytes[offset..offset + 2].copy_from_slice(&value.to_be_bytes());
}

fn put_be_u32(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_be_bytes());
}

fn home_dir() -> PathBuf {
    std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("."))
}

/// Save segmentation masks in the specified format(s).
///
/// # Arguments
/// * `masks` - Label array (0=background, 1,2,...=cell labels)
/// * `filename` - Base filename for output
/// * `png` - Save as PNG
/// * `tif` - Save as TIFF
/// * `suffix` - Suffix to append before extension (default "_cp_masks")
/// * `savedir` - Output directory (defaults to same as input file)
#[cfg(test)]
fn save_masks_basic(
    masks: &ArrayD<f32>,
    filename: &Path,
    png: bool,
    tif: bool,
    suffix: &str,
    savedir: Option<&Path>,
) -> Result<()> {
    let options = SaveMasksOptions {
        png,
        tif,
        suffix,
        savedir,
        ..SaveMasksOptions::default()
    };
    save_masks(None, masks, &[], filename, &options)
}

/// Options matching Python `save_masks` keyword arguments.
#[derive(Clone, Debug)]
pub struct SaveMasksOptions<'a> {
    pub png: bool,
    pub tif: bool,
    pub channels: &'a [usize],
    pub suffix: &'a str,
    pub save_flows: bool,
    pub save_outlines: bool,
    pub dir_above: bool,
    pub in_folders: bool,
    pub savedir: Option<&'a Path>,
    pub save_txt: bool,
    pub save_mpl: bool,
}

impl Default for SaveMasksOptions<'_> {
    fn default() -> Self {
        Self {
            png: true,
            tif: false,
            channels: &[0, 0],
            suffix: "_cp_masks",
            save_flows: false,
            save_outlines: false,
            dir_above: false,
            in_folders: false,
            savedir: None,
            save_txt: false,
            save_mpl: false,
        }
    }
}

/// Save masks and optional companion outputs using Python `save_masks` layout.
pub fn save_masks(
    images: Option<&ArrayD<f32>>,
    masks: &ArrayD<f32>,
    flows: &[ArrayD<f32>],
    filename: &Path,
    options: &SaveMasksOptions<'_>,
) -> Result<()> {
    let mut png = options.png;
    let mut tif = options.tif;
    let mut save_flows = options.save_flows;
    let mut save_outlines = options.save_outlines;
    let mut save_txt = options.save_txt;

    let max_label = masks.iter().copied().fold(0.0f32, f32::max);
    if masks.ndim() > 2 && !tif {
        return Err(CellposeError::Image(
            "cannot save 3D outputs as PNG, use tif option instead".into(),
        ));
    }
    if max_label == 0.0 {
        if !tif {
            return Ok(());
        }
        png = false;
        save_outlines = false;
        save_flows = false;
        save_txt = false;
    }
    if masks.ndim() > 2 {
        png = false;
        tif = true;
    }
    if png && max_label >= 65536.0 {
        png = false;
        tif = true;
    }

    let save_dir = options.savedir.map(|p| p.to_path_buf()).unwrap_or_else(|| {
        if options.dir_above {
            filename
                .parent()
                .and_then(|p| p.parent())
                .unwrap_or(Path::new("."))
                .to_path_buf()
        } else {
            filename.parent().unwrap_or(Path::new(".")).to_path_buf()
        }
    });

    check_dir(&save_dir)?;

    let basename = filename
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let mask_dir = save_subdir_path(&save_dir, options.in_folders, "masks");
    let outline_dir = save_subdir_path(&save_dir, options.in_folders, "outlines");
    let txt_dir = save_subdir_path(&save_dir, options.in_folders, "txt_outlines");
    let flow_dir = save_subdir_path(&save_dir, options.in_folders, "flows");
    check_dir(&mask_dir)?;

    if png {
        let out_path = mask_dir.join(format!("{}{}.png", basename, options.suffix));
        imsave(&out_path, masks)?;
    }

    if tif {
        let out_path = mask_dir.join(format!("{}{}.tif", basename, options.suffix));
        imsave(&out_path, masks)?;
    }

    if masks.ndim() < 3 && save_txt {
        check_dir(&txt_dir)?;
        let masks_i32 = arrayd_to_i32_2d(masks)?;
        let outlines = crate::utils::outlines_list(&masks_i32, 1000, None);
        let outline_arrays: Vec<Array2<i32>> = outlines
            .into_iter()
            .map(|outline| {
                let mut arr = Array2::<i32>::zeros((outline.len(), 2));
                for (n, [x, y]) in outline.into_iter().enumerate() {
                    arr[[n, 0]] = x;
                    arr[[n, 1]] = y;
                }
                arr
            })
            .collect();
        outlines_to_text(&txt_dir.join(basename), &outline_arrays)?;
    }

    if masks.ndim() < 3 && save_outlines {
        check_dir(&outline_dir)?;
        let image = images.ok_or_else(|| {
            CellposeError::Image("save_outlines requires the original image array".into())
        })?;
        let out = outline_overlay(image, masks)?;
        imsave(
            &outline_dir.join(format!("{}_outlines{}.png", basename, options.suffix)),
            &out,
        )?;
    }

    if masks.ndim() < 3 && save_flows {
        check_dir(&flow_dir)?;
        if let Some(flow0) = flows.first() {
            imsave(
                &flow_dir.join(format!("{}_flows{}.tif", basename, options.suffix)),
                flow0,
            )?;
        }
        if let Some(flow1) = flows.get(1) {
            imsave(
                &flow_dir.join(format!("{}_dP{}.tif", basename, options.suffix)),
                flow1,
            )?;
        }
    }

    if options.save_mpl && png && save_mpl_shape_supported(images) {
        return Err(CellposeError::Image(
            "save_mpl requires matplotlib-style figure rendering; this Rust build has no plotting backend, so no *_cp_output*.png file was written".into(),
        ));
    }

    Ok(())
}

/// Deprecated Python-compatible alias for `save_masks(..., png=true)`.
pub fn save_to_png(
    images: &ArrayD<f32>,
    masks: &ArrayD<f32>,
    flows: &[ArrayD<f32>],
    file_name: &Path,
) -> Result<()> {
    let options = SaveMasksOptions {
        png: true,
        ..SaveMasksOptions::default()
    };
    save_masks(Some(images), masks, flows, file_name, &options)
}

/// Options matching Python `masks_flows_to_seg` keyword arguments.
#[derive(Clone, Debug)]
pub struct SegSaveOptions<'a> {
    pub channels: &'a [usize],
    pub img_restore: Option<&'a ArrayD<f32>>,
    pub restore_type: Option<&'a str>,
    pub ratio: f32,
}

impl Default for SegSaveOptions<'_> {
    fn default() -> Self {
        Self {
            channels: &[0, 0],
            img_restore: None,
            restore_type: None,
            ratio: 1.0,
        }
    }
}

/// Save model output to a Python-compatible `*_seg.npy` object dictionary.
pub fn masks_flows_to_seg(
    _images: &ArrayD<f32>,
    masks: &ArrayD<f32>,
    flows: &[ArrayD<f32>],
    file_name: &Path,
    channels: Option<&[usize]>,
) -> Result<()> {
    let options = SegSaveOptions {
        channels: channels.unwrap_or(&[0, 0]),
        ..SegSaveOptions::default()
    };
    masks_flows_to_seg_with_options(masks, flows, file_name, &options)
}

/// Save model output to `*_seg.npy`, including restoration fields when present.
fn masks_flows_to_seg_with_options(
    masks: &ArrayD<f32>,
    flows: &[ArrayD<f32>],
    file_name: &Path,
    options: &SegSaveOptions<'_>,
) -> Result<()> {
    if flows.len() < 3 {
        return Err(CellposeError::Image(
            "masks_flows_to_seg requires at least three flow arrays".into(),
        ));
    }
    if masks.ndim() < 2 {
        return Err(CellposeError::Shape(
            "masks_flows_to_seg requires at least 2D masks".into(),
        ));
    }

    let outlines = mask_outlines_label_array(masks)?;
    let outlines_max = outlines.iter().copied().fold(0.0f32, f32::max);
    let use_u16 = outlines_max < 65535.0;
    let masks_max = masks.iter().copied().fold(0.0f32, f32::max).max(0.0) as usize;
    let flowi = build_seg_flows(masks, flows)?;

    let base = file_name.with_extension("");
    let path = with_stem_suffix(&base, "_seg.npy");
    let mut pickle = PickleWriter::new();
    pickle.start_object_array_dict();
    pickle.dict_items_begin();
    pickle.key("outlines");
    if use_u16 {
        pickle.ndarray_u16(&outlines);
    } else {
        pickle.ndarray_u32(&outlines);
    }
    pickle.key("masks");
    if use_u16 {
        pickle.ndarray_u16(masks);
    } else {
        pickle.ndarray_u32(masks);
    }
    pickle.key("chan_choose");
    pickle.usize_list_or_scalar(options.channels);
    pickle.key("ismanual");
    pickle.ndarray_bool_zeros(&[masks_max]);
    pickle.key("filename");
    pickle.string(&file_name.to_string_lossy());
    pickle.key("flows");
    pickle.value_list(&flowi);
    pickle.key("diameter");
    pickle.float(f64::NAN);
    if let (Some(restore_type), Some(img_restore)) = (options.restore_type, options.img_restore) {
        pickle.key("restore");
        pickle.string(restore_type);
        pickle.key("ratio");
        pickle.float(options.ratio as f64);
        pickle.key("img_restore");
        pickle.ndarray_f32(img_restore);
    }
    pickle.finish_object_array_dict();
    write_object_npy(&path, &pickle.into_bytes())
}

#[derive(Clone, Debug)]
enum SegValue {
    EmptyList,
    F32(ArrayD<f32>),
    U8(ArrayD<f32>),
}

fn save_subdir_path(save_dir: &Path, in_folders: bool, name: &str) -> PathBuf {
    if in_folders {
        save_dir.join(name)
    } else {
        save_dir.to_path_buf()
    }
}

fn save_mpl_shape_supported(images: Option<&ArrayD<f32>>) -> bool {
    images
        .map(|image| image.shape().iter().copied().min().unwrap_or(0) <= 3)
        .unwrap_or(false)
}

fn build_seg_flows(masks: &ArrayD<f32>, flows: &[ArrayD<f32>]) -> Result<Vec<SegValue>> {
    let mut flowi = Vec::new();
    let flow0 = &flows[0];
    let (ly, lx) = mask_yx(masks)?;
    if flow0.ndim() == 3 {
        flowi.push(SegValue::F32(
            resize_nearest_yx(flow0, ly, lx)?
                .insert_axis(Axis(0))
                .into_dyn(),
        ));
        let cellprob = normalize_clip_255(&flows[2]);
        flowi.push(SegValue::U8(
            resize_nearest_yx(&cellprob, ly, lx)?
                .insert_axis(Axis(0))
                .into_dyn(),
        ));
        flowi.push(SegValue::U8(
            ArrayD::<f32>::zeros(flow0.raw_dim())
                .insert_axis(Axis(0))
                .into_dyn(),
        ));
    } else {
        flowi.push(SegValue::F32(flow0.clone()));
        flowi.push(SegValue::U8(normalize_clip_255(&flows[2])));
        let flow1 = flows[1].index_axis(Axis(0), 0).to_owned();
        flowi.push(SegValue::U8(
            flow1
                .mapv(|v| (v / 10.0 * 127.0 + 127.0).clamp(0.0, 255.0))
                .into_dyn(),
        ));
    }
    if flows.len() > 2 {
        if flows.len() > 3 {
            flowi.push(SegValue::F32(flows[3].clone()));
        } else {
            flowi.push(SegValue::EmptyList);
        }
        let cellprob = flows[2].view().insert_axis(Axis(0));
        let full = concatenate(Axis(0), &[flows[1].view(), cellprob])
            .map_err(|e| CellposeError::Shape(e.to_string()))?;
        flowi.push(SegValue::F32(full));
    }
    Ok(flowi)
}

fn write_object_npy(path: &Path, pickle_payload: &[u8]) -> Result<()> {
    let header = b"{'descr': '|O', 'fortran_order': False, 'shape': (), }";
    let header_len_without_padding = 10 + header.len() + 1;
    let padding = (16 - (header_len_without_padding % 16)) % 16;
    let header_len = header.len() + padding + 1;
    let mut file = File::create(path)?;
    file.write_all(b"\x93NUMPY\x01\x00")?;
    file.write_all(&(header_len as u16).to_le_bytes())?;
    file.write_all(header)?;
    file.write_all(&vec![b' '; padding])?;
    file.write_all(b"\n")?;
    file.write_all(pickle_payload)?;
    Ok(())
}

fn mask_yx(masks: &ArrayD<f32>) -> Result<(usize, usize)> {
    let shape = masks.shape();
    if shape.len() < 2 {
        return Err(CellposeError::Shape(
            "expected masks with at least 2 dimensions".into(),
        ));
    }
    Ok((shape[shape.len() - 2], shape[shape.len() - 1]))
}

fn arrayd_to_i32_2d(arr: &ArrayD<f32>) -> Result<Array2<i32>> {
    if arr.ndim() != 2 {
        return Err(CellposeError::Shape("expected a 2D mask array".into()));
    }
    let shape = arr.shape();
    let mut out = Array2::<i32>::zeros((shape[0], shape[1]));
    for y in 0..shape[0] {
        for x in 0..shape[1] {
            out[[y, x]] = arr[IxDyn(&[y, x])] as i32;
        }
    }
    Ok(out)
}

fn mask_outlines_label_array(masks: &ArrayD<f32>) -> Result<ArrayD<f32>> {
    let shape = masks.shape().to_vec();
    let mut out = ArrayD::<f32>::zeros(IxDyn(&shape));
    let (ly, lx) = mask_yx(masks)?;
    let planes = masks.len() / (ly * lx);
    let flat_masks = masks
        .view()
        .into_shape_with_order((planes, ly, lx))
        .map_err(|e| CellposeError::Shape(e.to_string()))?;
    let mut flat_out = out
        .view_mut()
        .into_shape_with_order((planes, ly, lx))
        .map_err(|e| CellposeError::Shape(e.to_string()))?;
    for z in 0..planes {
        for y in 0..ly {
            for x in 0..lx {
                let v = flat_masks[[z, y, x]];
                if v == 0.0 {
                    continue;
                }
                let edge = y == 0
                    || y + 1 == ly
                    || x == 0
                    || x + 1 == lx
                    || flat_masks[[z, y - 1, x]] != v
                    || flat_masks[[z, y + 1, x]] != v
                    || flat_masks[[z, y, x - 1]] != v
                    || flat_masks[[z, y, x + 1]] != v;
                if edge {
                    flat_out[[z, y, x]] = v;
                }
            }
        }
    }
    Ok(out)
}

fn normalize_clip_255(arr: &ArrayD<f32>) -> ArrayD<f32> {
    transforms::normalize99(arr, 1.0, 99.0).mapv(|v| v.clamp(0.0, 1.0) * 255.0)
}

fn resize_nearest_yx(arr: &ArrayD<f32>, out_y: usize, out_x: usize) -> Result<ArrayD<f32>> {
    let shape = arr.shape();
    if shape.len() < 2 {
        return Err(CellposeError::Shape(
            "expected at least 2D array for resize".into(),
        ));
    }
    let in_y = shape[0];
    let in_x = shape[1];
    if in_y == out_y && in_x == out_x {
        return Ok(arr.clone());
    }
    let trailing: Vec<usize> = shape[2..].to_vec();
    let trailing_len: usize = trailing.iter().product();
    let mut out_shape = vec![out_y, out_x];
    out_shape.extend(trailing.iter().copied());
    let mut out = ArrayD::<f32>::zeros(IxDyn(&out_shape));
    for y in 0..out_y {
        let sy = ((y * in_y) / out_y).min(in_y - 1);
        for x in 0..out_x {
            let sx = ((x * in_x) / out_x).min(in_x - 1);
            for t in 0..trailing_len {
                let mut in_idx = vec![sy, sx];
                let mut out_idx = vec![y, x];
                let mut rem = t;
                let mut coords = vec![0; trailing.len()];
                for i in (0..trailing.len()).rev() {
                    coords[i] = rem % trailing[i];
                    rem /= trailing[i];
                }
                in_idx.extend(coords.iter().copied());
                out_idx.extend(coords);
                out[IxDyn(&out_idx)] = arr[IxDyn(&in_idx)];
            }
        }
    }
    Ok(out)
}

fn outline_overlay(images: &ArrayD<f32>, masks: &ArrayD<f32>) -> Result<ArrayD<f32>> {
    let outlines = mask_outlines_label_array(masks)?;
    let (ly, lx) = mask_yx(masks)?;
    let mut img = transforms::normalize99(images, 1.0, 99.0);
    if img.ndim() == 2 {
        let mut rgb = ArrayD::<f32>::zeros(IxDyn(&[ly, lx, 3]));
        for y in 0..ly {
            for x in 0..lx {
                let v = (img[IxDyn(&[y, x])].clamp(0.0, 1.0) * 255.0).clamp(0.0, 255.0);
                for c in 0..3 {
                    rgb[IxDyn(&[y, x, c])] = v;
                }
            }
        }
        img = rgb;
    } else if img.ndim() == 3 && img.shape()[0] < 4 && img.shape()[2] != 3 {
        let shape = img.shape().to_vec();
        let mut rgb = ArrayD::<f32>::zeros(IxDyn(&[shape[1], shape[2], 3]));
        for c in 0..shape[0].min(3) {
            for y in 0..shape[1] {
                for x in 0..shape[2] {
                    rgb[IxDyn(&[y, x, c])] =
                        (img[IxDyn(&[c, y, x])].clamp(0.0, 1.0) * 255.0).clamp(0.0, 255.0);
                }
            }
        }
        img = rgb;
    } else if img.ndim() == 3 && img.shape()[2] >= 3 {
        img = img
            .slice_move(s![.., .., 0..3])
            .mapv(|v| if v <= 1.0 { v * 255.0 } else { v }.clamp(0.0, 255.0))
            .into_dyn();
    } else {
        return Err(CellposeError::Shape(
            "save_outlines expects a 2D image or a 3-channel image".into(),
        ));
    }
    for y in 0..ly {
        for x in 0..lx {
            if outlines[IxDyn(&[y, x])] > 0.0 {
                img[IxDyn(&[y, x, 0])] = 255.0;
                img[IxDyn(&[y, x, 1])] = 0.0;
                img[IxDyn(&[y, x, 2])] = 0.0;
            }
        }
    }
    Ok(img)
}

struct PickleWriter {
    bytes: Vec<u8>,
}

impl PickleWriter {
    fn new() -> Self {
        let mut this = Self { bytes: Vec::new() };
        this.bytes.extend_from_slice(&[0x80, 0x02]);
        this
    }

    fn into_bytes(mut self) -> Vec<u8> {
        self.bytes.push(b'.');
        self.bytes
    }

    fn start_object_array_dict(&mut self) {
        self.ndarray_reconstruct_prefix();
        self.mark();
        self.binint1(1);
        self.bytes.push(b')');
        self.dtype("O8", "|", 63);
        self.bytes.push(0x89);
        self.bytes.push(b']');
    }

    fn dict_items_begin(&mut self) {
        self.bytes.push(b'}');
        self.mark();
    }

    fn finish_object_array_dict(&mut self) {
        self.bytes.push(b'u');
        self.bytes.push(b'a');
        self.bytes.push(b't');
        self.bytes.push(b'b');
    }

    fn key(&mut self, key: &str) {
        self.string(key);
    }

    fn value_list(&mut self, values: &[SegValue]) {
        self.bytes.push(b']');
        self.mark();
        for value in values {
            match value {
                SegValue::EmptyList => self.bytes.push(b']'),
                SegValue::F32(arr) => self.ndarray_f32(arr),
                SegValue::U8(arr) => self.ndarray_u8(arr),
            }
        }
        self.bytes.push(b'e');
    }

    fn usize_list(&mut self, values: &[usize]) {
        self.bytes.push(b']');
        self.mark();
        for &value in values {
            self.binint(value as i32);
        }
        self.bytes.push(b'e');
    }

    fn usize_list_or_scalar(&mut self, values: &[usize]) {
        if values.len() == 1 {
            self.binint(values[0] as i32);
        } else {
            self.usize_list(values);
        }
    }

    fn ndarray_bool_zeros(&mut self, shape: &[usize]) {
        let len = shape.iter().product();
        self.ndarray_raw(shape, "b1", "|", 0, vec![0u8; len]);
    }

    fn ndarray_u8(&mut self, arr: &ArrayD<f32>) {
        let raw = arr.iter().map(|&v| v.clamp(0.0, 255.0) as u8).collect();
        self.ndarray_raw(arr.shape(), "u1", "|", 0, raw);
    }

    fn ndarray_u16(&mut self, arr: &ArrayD<f32>) {
        let mut raw = Vec::with_capacity(arr.len() * 2);
        for &v in arr.iter() {
            raw.extend_from_slice(&(v.clamp(0.0, 65535.0) as u16).to_le_bytes());
        }
        self.ndarray_raw(arr.shape(), "u2", "<", 0, raw);
    }

    fn ndarray_u32(&mut self, arr: &ArrayD<f32>) {
        let mut raw = Vec::with_capacity(arr.len() * 4);
        for &v in arr.iter() {
            raw.extend_from_slice(&(v.clamp(0.0, u32::MAX as f32) as u32).to_le_bytes());
        }
        self.ndarray_raw(arr.shape(), "u4", "<", 0, raw);
    }

    fn ndarray_f32(&mut self, arr: &ArrayD<f32>) {
        let mut raw = Vec::with_capacity(arr.len() * 4);
        for &v in arr.iter() {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.ndarray_raw(arr.shape(), "f4", "<", 0, raw);
    }

    fn ndarray_raw(&mut self, shape: &[usize], dtype: &str, endian: &str, flags: u8, raw: Vec<u8>) {
        self.ndarray_reconstruct_prefix();
        self.mark();
        self.binint1(1);
        self.shape_tuple(shape);
        self.dtype(dtype, endian, flags);
        self.bytes.push(0x89);
        self.bytes_encode(raw);
        self.bytes.push(b't');
        self.bytes.push(b'b');
    }

    fn ndarray_reconstruct_prefix(&mut self) {
        self.global("numpy._core.multiarray", "_reconstruct");
        self.global("numpy", "ndarray");
        self.binint1(0);
        self.bytes.push(0x85);
        self.bytes_encode(b"b".to_vec());
        self.bytes.push(0x87);
        self.bytes.push(b'R');
    }

    fn dtype(&mut self, name: &str, endian: &str, flags: u8) {
        self.global("numpy", "dtype");
        self.string(name);
        self.bytes.push(0x89);
        self.bytes.push(0x88);
        self.bytes.push(0x87);
        self.bytes.push(b'R');
        self.mark();
        self.binint1(3);
        self.string(endian);
        self.bytes.push(b'N');
        self.bytes.push(b'N');
        self.bytes.push(b'N');
        self.binint(-1);
        self.binint(-1);
        self.binint1(flags);
        self.bytes.push(b't');
        self.bytes.push(b'b');
    }

    fn shape_tuple(&mut self, shape: &[usize]) {
        match shape.len() {
            0 => self.bytes.push(b')'),
            1 => {
                self.binint(shape[0] as i32);
                self.bytes.push(0x85);
            }
            2 => {
                self.binint(shape[0] as i32);
                self.binint(shape[1] as i32);
                self.bytes.push(0x86);
            }
            3 => {
                self.binint(shape[0] as i32);
                self.binint(shape[1] as i32);
                self.binint(shape[2] as i32);
                self.bytes.push(0x87);
            }
            _ => {
                self.mark();
                for &dim in shape {
                    self.binint(dim as i32);
                }
                self.bytes.push(b't');
            }
        }
    }

    fn bytes_encode(&mut self, raw: Vec<u8>) {
        self.global("_codecs", "encode");
        self.latin1_string_bytes(&raw);
        self.string("latin1");
        self.bytes.push(0x86);
        self.bytes.push(b'R');
    }

    fn string(&mut self, value: &str) {
        self.bytes.push(b'X');
        self.bytes
            .extend_from_slice(&(value.len() as u32).to_le_bytes());
        self.bytes.extend_from_slice(value.as_bytes());
    }

    fn latin1_string_bytes(&mut self, raw: &[u8]) {
        let mut s = String::with_capacity(raw.len());
        for &byte in raw {
            s.push(char::from(byte));
        }
        self.string(&s);
    }

    fn float(&mut self, value: f64) {
        self.bytes.push(b'G');
        self.bytes.extend_from_slice(&value.to_be_bytes());
    }

    fn global(&mut self, module: &str, name: &str) {
        self.bytes.push(b'c');
        self.bytes.extend_from_slice(module.as_bytes());
        self.bytes.push(b'\n');
        self.bytes.extend_from_slice(name.as_bytes());
        self.bytes.push(b'\n');
    }

    fn mark(&mut self) {
        self.bytes.push(b'(');
    }

    fn binint1(&mut self, value: u8) {
        self.bytes.push(b'K');
        self.bytes.push(value);
    }

    fn binint(&mut self, value: i32) {
        if (0..=255).contains(&value) {
            self.binint1(value as u8);
        } else {
            self.bytes.push(b'J');
            self.bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::ArrayD;
    use std::fs;

    #[test]
    fn test_get_image_files_empty_dir() {
        let dir = std::env::temp_dir().join("cellpose_test_empty");
        let _ = fs::create_dir_all(&dir);
        // Should error since no image files
        let result = get_image_files(&dir, "_masks", None, false);
        assert!(result.is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_roundtrip_png() {
        let dir = std::env::temp_dir().join("cellpose_test_png");
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("test.png");

        // Create a small grayscale image
        let arr =
            ArrayD::from_shape_vec(IxDyn(&[4, 4]), (0..16).map(|i| (i * 16) as f32).collect())
                .unwrap();

        imsave(&path, &arr).unwrap();
        let loaded = imread(&path).unwrap();
        assert_eq!(loaded.shape()[0], 4);
        assert_eq!(loaded.shape()[1], 4);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_roundtrip_png_preserves_u16_range() {
        let dir = std::env::temp_dir().join("cellpose_test_png_u16");
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("test.png");

        let arr = ArrayD::from_shape_vec(IxDyn(&[2, 2]), vec![0.0, 255.0, 1024.0, 4095.0]).unwrap();

        imsave(&path, &arr).unwrap();
        let loaded = imread(&path).unwrap();
        assert_eq!(loaded.shape(), &[2, 2]);
        assert_eq!(loaded[IxDyn(&[0, 0])], 0.0);
        assert_eq!(loaded[IxDyn(&[0, 1])], 255.0);
        assert_eq!(loaded[IxDyn(&[1, 0])], 1024.0);
        assert_eq!(loaded[IxDyn(&[1, 1])], 4095.0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_roundtrip_tiff() {
        let dir = std::env::temp_dir().join("cellpose_test_tiff");
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("test.tif");

        let arr =
            ArrayD::from_shape_vec(IxDyn(&[4, 4]), (0..16).map(|i| i as f32).collect()).unwrap();

        imsave(&path, &arr).unwrap();
        let loaded = imread(&path).unwrap();
        assert_eq!(loaded.shape(), &[4, 4]);

        // Values should match (f32 roundtrip)
        for (a, b) in arr.iter().zip(loaded.iter()) {
            assert!((a - b).abs() < 0.01, "mismatch: {} vs {}", a, b);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_get_image_files_matches_python_extension_set_and_filters_masks() {
        let dir = std::env::temp_dir().join("cellpose_test_image_files");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("img.flex"), b"").unwrap();
        fs::write(dir.join("stack.DAX"), b"").unwrap();
        fs::write(dir.join("volume.nd2"), b"").unwrap();
        fs::write(dir.join("labels.nrrd"), b"").unwrap();
        fs::write(dir.join("img_masks.png"), b"").unwrap();
        fs::write(dir.join("img_flows.tif"), b"").unwrap();

        let files = get_image_files(&dir, "_masks", None, false).unwrap();
        assert_eq!(
            files,
            vec![
                dir.join("img.flex"),
                dir.join("labels.nrrd"),
                dir.join("stack.DAX"),
                dir.join("volume.nd2"),
            ]
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_get_label_files_strips_image_filter_like_python() {
        let dir = std::env::temp_dir().join("cellpose_test_label_files");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let image = dir.join("sample_img.png");
        let label = dir.join("sample_masks.tif");
        fs::write(&image, b"").unwrap();
        fs::write(&label, b"").unwrap();

        let (labels, flows) = get_label_files(&[image], "_masks", Some("_img")).unwrap();
        assert_eq!(labels.unwrap(), vec![label]);
        assert!(flows.is_none());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_save_masks_skips_empty_png_like_cellpose() {
        let dir = std::env::temp_dir().join("cellpose_test_empty_masks");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let image_path = dir.join("img.png");
        let masks = ArrayD::from_elem(IxDyn(&[4, 4]), 0.0f32);

        save_masks_basic(&masks, &image_path, true, false, "_cp_masks", Some(&dir)).unwrap();
        assert!(!dir.join("img_cp_masks.png").exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_save_masks_writes_3d_as_tiff_even_when_png_requested() {
        let dir = std::env::temp_dir().join("cellpose_test_3d_masks");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let image_path = dir.join("img.png");
        let masks = ArrayD::from_shape_vec(IxDyn(&[2, 3, 3]), vec![1.0; 18]).unwrap();

        assert!(
            save_masks_basic(&masks, &image_path, true, false, "_cp_masks", Some(&dir)).is_err()
        );
        save_masks_basic(&masks, &image_path, true, true, "_cp_masks", Some(&dir)).unwrap();
        assert!(!dir.join("img_cp_masks.png").exists());
        assert!(dir.join("img_cp_masks.tif").exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_save_masks_empty_3d_still_requires_tif_like_cellpose() {
        let dir = std::env::temp_dir().join("cellpose_test_empty_3d_masks");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let image_path = dir.join("img.png");
        let masks = ArrayD::from_elem(IxDyn(&[2, 3, 3]), 0.0f32);

        let err = save_masks_basic(&masks, &image_path, true, false, "_cp_masks", Some(&dir))
            .expect_err("empty 3D masks should follow Python's 3D PNG error");
        assert!(err.to_string().contains("cannot save 3D outputs as PNG"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_save_masks_in_folders_only_creates_requested_output_dirs() {
        let dir = std::env::temp_dir().join("cellpose_test_lazy_save_dirs");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let image_path = dir.join("img.png");
        let masks = ArrayD::from_elem(IxDyn(&[2, 2]), 1.0f32);
        let options = SaveMasksOptions {
            in_folders: true,
            savedir: Some(&dir),
            ..SaveMasksOptions::default()
        };

        save_masks(None, &masks, &[], &image_path, &options).unwrap();
        assert!(dir.join("masks").is_dir());
        assert!(!dir.join("outlines").exists());
        assert!(!dir.join("txt_outlines").exists());
        assert!(!dir.join("flows").exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_save_masks_save_mpl_reports_unsupported_when_python_would_plot() {
        let dir = std::env::temp_dir().join("cellpose_test_save_mpl");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let image_path = dir.join("img.png");
        let image = ArrayD::from_elem(IxDyn(&[2, 2]), 1.0f32);
        let masks = ArrayD::from_elem(IxDyn(&[2, 2]), 1.0f32);
        let flow0 = ArrayD::from_elem(IxDyn(&[2, 2, 3]), 0.0f32);
        let options = SaveMasksOptions {
            save_mpl: true,
            savedir: Some(&dir),
            ..SaveMasksOptions::default()
        };

        let err = save_masks(Some(&image), &masks, &[flow0], &image_path, &options)
            .expect_err("save_mpl should fail explicitly without a plotting backend");
        assert!(err
            .to_string()
            .contains("save_mpl requires matplotlib-style"));
        assert!(dir.join("img_cp_masks.png").exists());
        assert!(!dir.join("img_cp_output_cp_masks.png").exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_check_dir_and_outlines_to_text() {
        let dir = std::env::temp_dir().join("cellpose_test_outlines");
        let _ = fs::remove_dir_all(&dir);
        check_dir(&dir).unwrap();
        let outline = Array2::from_shape_vec((2, 2), vec![1, 2, 3, 4]).unwrap();
        outlines_to_text(&dir.join("sample"), &[outline]).unwrap();
        let text = fs::read_to_string(dir.join("sample_cp_outlines.txt")).unwrap();
        assert_eq!(text, "1,2,3,4\n");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_load_dax_little_endian_with_inf_metadata() {
        let dir = std::env::temp_dir().join("cellpose_test_dax");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let dax = dir.join("movie.dax");
        let inf = dir.join("movie.inf");
        fs::write(
            &inf,
            "frame dimensions = 3 x 2\nnumber of frames = 2\n little endian\n",
        )
        .unwrap();
        let values: Vec<u16> = (0..12).collect();
        let mut bytes = Vec::new();
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        fs::write(&dax, bytes).unwrap();
        let img = load_dax(&dax).unwrap();
        assert_eq!(img.shape(), &[2, 2, 3]);
        assert_eq!(img[IxDyn(&[1, 1, 2])], 11.0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_save_to_png_alias_writes_masks() {
        let dir = std::env::temp_dir().join("cellpose_test_save_to_png");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let image_path = dir.join("img.png");
        let image = ArrayD::from_elem(IxDyn(&[2, 2]), 0.0f32);
        let masks = ArrayD::from_elem(IxDyn(&[2, 2]), 1.0f32);
        save_to_png(&image, &masks, &[], &image_path).unwrap();
        assert!(dir.join("img_cp_masks.png").exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_save_rois_writes_imagej_zip_entries() {
        let dir = std::env::temp_dir().join("cellpose_test_save_rois");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let image_path = dir.join("img.png");
        #[rustfmt::skip]
        let masks = Array2::from_shape_vec((7, 7), vec![
            0, 0, 0, 0, 0, 0, 0,
            0, 1, 1, 1, 0, 0, 0,
            0, 1, 1, 1, 0, 2, 0,
            0, 1, 1, 1, 0, 2, 0,
            0, 0, 0, 0, 0, 2, 0,
            0, 0, 0, 0, 0, 2, 0,
            0, 0, 0, 0, 0, 0, 0,
        ]).unwrap();

        let zip_path = save_rois(&masks, &image_path, None, "cell", true).unwrap();
        assert_eq!(zip_path, dir.join("img_rois.zip"));
        let file = File::open(&zip_path).unwrap();
        let mut archive = zip::ZipArchive::new(file).unwrap();
        assert_eq!(archive.len(), 2);
        let mut roi = archive.by_name("cell1.roi").unwrap();
        let mut bytes = Vec::new();
        roi.read_to_end(&mut bytes).unwrap();
        assert_eq!(&bytes[0..4], b"Iout");
        assert_eq!(bytes[6], 7);
        drop(roi);
        assert!(archive.by_name("cell2.roi").is_ok());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_masks_flows_to_seg_writes_object_npy_fixture() {
        let dir = std::env::temp_dir().join("cellpose_test_seg_npy");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let image_path = dir.join("img.png");
        let image = ArrayD::from_elem(IxDyn(&[2, 2]), 0.0f32);
        let masks = ArrayD::from_shape_vec(IxDyn(&[2, 2]), vec![0.0, 1.0, 1.0, 0.0]).unwrap();
        let flow0 = ArrayD::from_elem(IxDyn(&[2, 2, 3]), 1.0f32);
        let flow1 = ArrayD::from_elem(IxDyn(&[2, 2, 2]), 0.5f32);
        let flow2 = ArrayD::from_elem(IxDyn(&[2, 2]), 0.25f32);
        masks_flows_to_seg(&image, &masks, &[flow0, flow1, flow2], &image_path, None).unwrap();
        assert!(dir.join("img_seg.npy").exists());
    }
}
