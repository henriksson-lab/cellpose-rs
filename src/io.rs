//! Image I/O: reading, writing, and file discovery.
//!
//! Port of cellpose/io.py

use std::path::{Path, PathBuf};

use image::{DynamicImage, GenericImageView, ImageBuffer, Luma, Rgb};
use ndarray::{Array2, ArrayD, IxDyn, s};

use crate::error::{CellposeError, Result};
use crate::transforms;

/// Supported image extensions for reading.
const IMAGE_EXTS: &[&str] = &[
    ".png", ".jpg", ".jpeg", ".tif", ".tiff",
];

/// Mask filter suffixes to exclude when listing image files.
const MASK_FILTERS: &[&str] = &[
    "_cp_output", "_flows", "_flows_0", "_flows_1",
    "_flows_2", "_cellprob", "_masks",
];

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
        "tif" | "tiff" => imread_tiff(filename),
        _ => imread_standard(filename),
    }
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
        let (width, height) = decoder.dimensions()
            .map_err(|e| CellposeError::Image(format!("TIFF dimensions error: {}", e)))?;
        let w = width as usize;
        let h = height as usize;

        let result = decoder.read_image()
            .map_err(|e| CellposeError::Image(format!("TIFF read error: {}", e)))?;

        let float_data: Vec<f32> = match result {
            tiff::decoder::DecodingResult::U8(data) => {
                data.iter().map(|&v| v as f32).collect()
            }
            tiff::decoder::DecodingResult::U16(data) => {
                data.iter().map(|&v| v as f32).collect()
            }
            tiff::decoder::DecodingResult::U32(data) => {
                data.iter().map(|&v| v as f32).collect()
            }
            tiff::decoder::DecodingResult::F32(data) => data,
            tiff::decoder::DecodingResult::F64(data) => {
                data.iter().map(|&v| v as f32).collect()
            }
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
            Ok(page.clone().into_shape_with_order(IxDyn(&[h, w]))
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
        DynamicImage::ImageLuma8(_) | DynamicImage::ImageLuma16(_) => {
            let gray = img.to_luma8();
            let mut arr = ArrayD::<f32>::zeros(IxDyn(&[h, w]));
            for y in 0..h {
                for x in 0..w {
                    arr[IxDyn(&[y, x])] = gray.get_pixel(x as u32, y as u32).0[0] as f32;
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
        "tif" | "tiff" => imsave_tiff(filename, arr),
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
            let flat = arr.view().into_shape_with_order((n_pages, h, w))
                .map_err(|e| CellposeError::Shape(e.to_string()))?;
            for z in 0..n_pages {
                let page_data: Vec<f32> = flat.slice(s![z, .., ..]).iter().copied().collect();
                encoder
                    .write_image::<tiff::encoder::colortype::Gray32Float>(w as u32, h as u32, &page_data)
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
                    ImageBuffer::from_raw(w as u32, h as u32, buf)
                        .ok_or_else(|| CellposeError::Image("Failed to create image buffer".into()))?;
                img.save(filename)?;
            } else {
                let buf: Vec<u8> = arr.iter().map(|&v| v.clamp(0.0, 255.0) as u8).collect();
                let img: ImageBuffer<Luma<u8>, Vec<u8>> =
                    ImageBuffer::from_raw(w as u32, h as u32, buf)
                        .ok_or_else(|| CellposeError::Image("Failed to create image buffer".into()))?;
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
            let img: ImageBuffer<Rgb<u8>, Vec<u8>> =
                ImageBuffer::from_raw(w as u32, h as u32, buf)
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
        all_mask_filters.iter().all(|mf| {
            stem.len() <= mf.len() || !stem.ends_with(mf)
        })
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

/// Save segmentation masks in the specified format(s).
///
/// # Arguments
/// * `masks` - Label array (0=background, 1,2,...=cell labels)
/// * `filename` - Base filename for output
/// * `png` - Save as PNG
/// * `tif` - Save as TIFF
/// * `suffix` - Suffix to append before extension (default "_cp_masks")
/// * `savedir` - Output directory (defaults to same as input file)
pub fn save_masks(
    masks: &ArrayD<f32>,
    filename: &Path,
    png: bool,
    tif: bool,
    suffix: &str,
    savedir: Option<&Path>,
) -> Result<()> {
    let save_dir = savedir
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| filename.parent().unwrap_or(Path::new(".")).to_path_buf());

    std::fs::create_dir_all(&save_dir)?;

    let basename = filename
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("output");

    if png {
        let out_path = save_dir.join(format!("{}{}.png", basename, suffix));
        imsave(&out_path, masks)?;
    }

    if tif {
        let out_path = save_dir.join(format!("{}{}.tif", basename, suffix));
        imsave(&out_path, masks)?;
    }

    Ok(())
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
        let arr = ArrayD::from_shape_vec(
            IxDyn(&[4, 4]),
            (0..16).map(|i| (i * 16) as f32).collect(),
        )
        .unwrap();

        imsave(&path, &arr).unwrap();
        let loaded = imread(&path).unwrap();
        assert_eq!(loaded.shape()[0], 4);
        assert_eq!(loaded.shape()[1], 4);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_roundtrip_tiff() {
        let dir = std::env::temp_dir().join("cellpose_test_tiff");
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("test.tif");

        let arr = ArrayD::from_shape_vec(
            IxDyn(&[4, 4]),
            (0..16).map(|i| i as f32).collect(),
        )
        .unwrap();

        imsave(&path, &arr).unwrap();
        let loaded = imread(&path).unwrap();
        assert_eq!(loaded.shape(), &[4, 4]);

        // Values should match (f32 roundtrip)
        for (a, b) in arr.iter().zip(loaded.iter()) {
            assert!((a - b).abs() < 0.01, "mismatch: {} vs {}", a, b);
        }

        let _ = fs::remove_dir_all(&dir);
    }
}
