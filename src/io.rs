//! Image I/O: reading, writing, and file discovery.
//!
//! Port of cellpose/io.py

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use image::{DynamicImage, GenericImageView, ImageBuffer, Luma, Rgb};
use ndarray::{concatenate, s, Array2, Array3, ArrayD, Axis, IxDyn};
use zip::{write::SimpleFileOptions, CompressionMethod, ZipWriter};

use crate::error::{CellposeError, Result};
use crate::plot;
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
    pub logger_name: &'static str,
    pub log_file: PathBuf,
    pub stdout_file_replacement: Option<PathBuf>,
}

impl LoggerSetup {
    /// Borrow the Python tuple-compatible `logger_setup` return shape.
    ///
    /// Python returns `(logger, log_file)`. Rust exposes the logger identity and
    /// created log file path because logger instances are configured globally.
    pub fn as_python_tuple(&self) -> (&'static str, &Path) {
        (self.logger_name, &self.log_file)
    }

    /// Return the Python tuple-compatible `logger_setup` data.
    pub fn into_tuple(self) -> (&'static str, PathBuf) {
        (self.logger_name, self.log_file)
    }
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
        logger_name: "cellpose",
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
        "nd2" => Err(CellposeError::Image(
            "ERROR: need to 'pip install nd2' to load in .nd2 file".into(),
        )),
        "nrrd" => Err(CellposeError::Image(
            "ERROR: need to 'pip install pynrrd' to load in .nrrd file".into(),
        )),
        "npy" => imread_npy_masks(filename),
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
    let filename = filename
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| CellposeError::Image("model filename has no file name".into()))?;
    let model_dir = crate::network::default_model_dir();
    fs::create_dir_all(&model_dir)?;
    let list_path = crate::models::model_list_path();
    let mut models = crate::models::get_user_models()?;
    let Some(index) = models.iter().position(|model| model == filename) else {
        return Err(CellposeError::Image(format!(
            "filename not found: {filename}"
        )));
    };
    models.remove(index);
    let mut file = File::create(&list_path)?;
    for model in &models {
        writeln!(file, "{}", model)?;
    }
    if delete {
        fs::remove_file(model_dir.join(filename))?;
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
/// freehand `.roi` entry per non-empty mask outline into
/// `stem + "_rois.zip"`. The `multiprocessing` flag is accepted for API parity
/// but ignored because Rust computes outlines in-process.
pub fn save_rois(
    masks: &Array2<i32>,
    file_name: &Path,
    multiprocessing: Option<bool>,
    prefix: &str,
    pad: bool,
) -> Result<PathBuf> {
    let out_path = roi_zip_path(file_name);
    if masks.iter().all(|&label| label <= 0) {
        log::warn!("no masks found, will not save ImageJ ROIs to .zip archive");
        return Ok(out_path);
    }

    let outlines = crate::utils::outlines_list(masks, 1000, multiprocessing);
    let labels = sorted_nonzero_labels(masks);
    let max_label = labels.last().copied().unwrap_or(0);
    let n_digits = if pad && max_label > 0 {
        ((max_label as f64).log10().floor() as usize) + 1
    } else {
        0
    };

    let file = File::create(&out_path)?;
    let mut zip = ZipWriter::new(file);
    let options = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);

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
        zip.start_file(format!("{}.roi", roi_name), options)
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

    let mut pages: Vec<Vec<f32>> = Vec::new();
    let mut page_shape: Option<(usize, usize, usize)> = None;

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

        let pixels_per_page = w * h;
        let samples = float_data.len() / pixels_per_page;

        match page_shape {
            Some((ph, pw, ps)) if ph != h || pw != w || ps != samples => {
                return Err(CellposeError::Image(format!(
                    "TIFF pages have inconsistent shapes: expected ({ph}, {pw}, {ps}), got ({h}, {w}, {samples})"
                )));
            }
            None => page_shape = Some((h, w, samples)),
            _ => {}
        }
        pages.push(float_data);

        if decoder.next_image().is_err() {
            break;
        }
    }

    let Some((h, w, samples)) = page_shape else {
        return Err(CellposeError::Image("Empty TIFF file".into()));
    };
    match (pages.len(), samples) {
        (1, 1) => ArrayD::from_shape_vec(IxDyn(&[h, w]), pages.remove(0))
            .map_err(|e| CellposeError::Shape(e.to_string())),
        (1, _) => ArrayD::from_shape_vec(IxDyn(&[h, w, samples]), pages.remove(0))
            .map_err(|e| CellposeError::Shape(e.to_string())),
        (n, 1) => {
            let data = pages.into_iter().flatten().collect();
            ArrayD::from_shape_vec(IxDyn(&[n, h, w]), data)
                .map_err(|e| CellposeError::Shape(e.to_string()))
        }
        (n, _) => {
            let data = pages.into_iter().flatten().collect();
            ArrayD::from_shape_vec(IxDyn(&[n, h, w, samples]), data)
                .map_err(|e| CellposeError::Shape(e.to_string()))
        }
    }
}

/// Read masks from a Cellpose `*_seg.npy` object dictionary.
///
/// Python's `imread` treats `.npy` specially: it loads the object dictionary
/// with pickle enabled and returns `dat["masks"]`, not a generic ndarray.
fn imread_npy_masks(filename: &Path) -> Result<ArrayD<f32>> {
    let mut bytes = Vec::new();
    File::open(filename)?.read_to_end(&mut bytes)?;
    let payload = npy_pickle_payload(&bytes)?;
    read_masks_from_pickle(payload)
}

fn npy_pickle_payload(bytes: &[u8]) -> Result<&[u8]> {
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        return Err(CellposeError::Image(
            "ERROR: could not read masks from file, invalid .npy header".into(),
        ));
    }
    let major = bytes[6];
    let header_len;
    let payload_start;
    match major {
        1 => {
            header_len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
            payload_start = 10usize
                .checked_add(header_len)
                .ok_or_else(|| CellposeError::Image("invalid .npy header length".into()))?;
        }
        2 | 3 => {
            if bytes.len() < 12 {
                return Err(CellposeError::Image(
                    "ERROR: could not read masks from file, truncated .npy header".into(),
                ));
            }
            header_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
            payload_start = 12usize
                .checked_add(header_len)
                .ok_or_else(|| CellposeError::Image("invalid .npy header length".into()))?;
        }
        _ => {
            return Err(CellposeError::Image(format!(
                "ERROR: could not read masks from file, unsupported .npy version {major}"
            )));
        }
    }
    if payload_start > bytes.len() {
        return Err(CellposeError::Image(
            "ERROR: could not read masks from file, truncated .npy payload".into(),
        ));
    }
    Ok(&bytes[payload_start..])
}

fn read_masks_from_pickle(payload: &[u8]) -> Result<ArrayD<f32>> {
    let key_end = find_pickle_string(payload, "masks").ok_or_else(|| {
        CellposeError::Image("ERROR: could not read masks from file, missing masks key".into())
    })?;
    parse_pickle_ndarray(&payload[key_end..])
        .map_err(|e| CellposeError::Image(format!("ERROR: could not read masks from file, {e}")))
}

fn find_pickle_string(payload: &[u8], needle: &str) -> Option<usize> {
    let mut pos = 0usize;
    while pos < payload.len() {
        if let Some((value, end)) = parse_pickle_string(payload, pos) {
            if value == needle {
                return Some(end);
            }
            pos = end;
            continue;
        }
        pos += 1;
    }
    None
}

fn parse_pickle_ndarray(payload: &[u8]) -> std::result::Result<ArrayD<f32>, String> {
    let shape_pos = find_subslice(payload, b"(K\x01").ok_or("missing ndarray shape")? + 3;
    let (shape, shape_end) = parse_shape_tuple(payload, shape_pos)?;

    let dtype = parse_pickle_ndarray_dtype(payload, shape_end);
    let raw = parse_ndarray_raw_bytes(payload, shape_end).ok_or("missing ndarray data")?;

    let len = shape
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim));
    let len = len.ok_or("ndarray shape is too large")?;
    let dtype = dtype.unwrap_or_else(|| infer_mask_dtype(raw.len(), len));
    let item_size = match dtype.as_str() {
        "b1" | "u1" => 1,
        "u2" => 2,
        "u4" | "f4" => 4,
        other => return Err(format!("unsupported masks dtype {other}")),
    };
    if raw.len() != len * item_size {
        return Err(format!(
            "masks data length {} does not match shape {:?} and dtype {}",
            raw.len(),
            shape,
            dtype
        ));
    }

    let mut values = Vec::with_capacity(len);
    match dtype.as_str() {
        "b1" | "u1" => values.extend(raw.iter().map(|&v| v as f32)),
        "u2" => {
            for chunk in raw.chunks_exact(2) {
                values.push(u16::from_le_bytes([chunk[0], chunk[1]]) as f32);
            }
        }
        "u4" => {
            for chunk in raw.chunks_exact(4) {
                values.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f32);
            }
        }
        "f4" => {
            for chunk in raw.chunks_exact(4) {
                values.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
        }
        _ => unreachable!(),
    }

    ArrayD::from_shape_vec(IxDyn(&shape), values).map_err(|e| e.to_string())
}

fn parse_pickle_ndarray_dtype(payload: &[u8], start: usize) -> Option<String> {
    let dtype_marker = b"cnumpy\ndtype\n";
    if let Some(dtype_pos) = find_subslice(&payload[start..], dtype_marker) {
        let dtype_pos = start + dtype_pos + dtype_marker.len();
        if let Some((dtype, _)) = parse_pickle_string(payload, dtype_pos) {
            return Some(dtype);
        }
    }

    let mut pos = start;
    while pos < payload.len() {
        if let Some((value, end)) = parse_pickle_string(payload, pos) {
            if matches!(value.as_str(), "b1" | "u1" | "u2" | "u4" | "f4") {
                return Some(value);
            }
            pos = end;
            continue;
        }
        if matches!(payload[pos], b'C' | b'B' | 0x8e | 0x96) {
            break;
        }
        pos += 1;
    }
    None
}

fn infer_mask_dtype(raw_len: usize, len: usize) -> String {
    if len > 0 && raw_len == len * 2 {
        "u2".to_owned()
    } else if len > 0 && raw_len == len * 4 {
        "u4".to_owned()
    } else {
        "u1".to_owned()
    }
}

fn parse_ndarray_raw_bytes(payload: &[u8], start: usize) -> Option<Vec<u8>> {
    let raw_marker = b"c_codecs\nencode\n";
    if let Some(raw_pos) = find_subslice(&payload[start..], raw_marker) {
        let raw_pos = start + raw_pos + raw_marker.len();
        return parse_latin1_binunicode_bytes(payload, raw_pos).map(|(raw, _)| raw);
    }

    let mut pos = start;
    while pos < payload.len() {
        if let Some((raw, end)) = parse_pickle_bytes(payload, pos) {
            if !raw.is_empty() {
                return Some(raw);
            }
            pos = end;
            continue;
        }
        pos += 1;
    }
    None
}

fn parse_shape_tuple(
    payload: &[u8],
    mut pos: usize,
) -> std::result::Result<(Vec<usize>, usize), String> {
    if pos >= payload.len() {
        return Err("truncated ndarray shape".into());
    }
    if payload[pos] == b')' {
        return Ok((Vec::new(), pos + 1));
    }
    let mut shape = Vec::new();
    if payload[pos] == b'(' {
        pos += 1;
        while pos < payload.len() && payload[pos] != b't' {
            let (value, next) = parse_pickle_int(payload, pos)?;
            shape.push(usize::try_from(value).map_err(|_| "negative ndarray dimension")?);
            pos = next;
        }
        if pos >= payload.len() {
            return Err("unterminated ndarray shape tuple".into());
        }
        return Ok((shape, pos + 1));
    }

    let (first, next) = parse_pickle_int(payload, pos)?;
    shape.push(usize::try_from(first).map_err(|_| "negative ndarray dimension")?);
    pos = next;
    match payload.get(pos).copied() {
        Some(0x85) => Ok((shape, pos + 1)),
        _ => {
            let (second, next) = parse_pickle_int(payload, pos)?;
            shape.push(usize::try_from(second).map_err(|_| "negative ndarray dimension")?);
            pos = next;
            match payload.get(pos).copied() {
                Some(0x86) => Ok((shape, pos + 1)),
                _ => {
                    let (third, next) = parse_pickle_int(payload, pos)?;
                    shape.push(usize::try_from(third).map_err(|_| "negative ndarray dimension")?);
                    pos = next;
                    if payload.get(pos).copied() == Some(0x87) {
                        Ok((shape, pos + 1))
                    } else {
                        Err("unsupported ndarray shape tuple".into())
                    }
                }
            }
        }
    }
}

fn parse_pickle_int(payload: &[u8], pos: usize) -> std::result::Result<(i32, usize), String> {
    match payload.get(pos).copied() {
        Some(b'K') => {
            let value = *payload.get(pos + 1).ok_or("truncated BININT1")? as i32;
            Ok((value, pos + 2))
        }
        Some(b'J') => {
            if pos + 5 > payload.len() {
                return Err("truncated BININT".into());
            }
            Ok((
                i32::from_le_bytes([
                    payload[pos + 1],
                    payload[pos + 2],
                    payload[pos + 3],
                    payload[pos + 4],
                ]),
                pos + 5,
            ))
        }
        Some(op) => Err(format!("expected pickle integer opcode, got 0x{op:02x}")),
        None => Err("truncated pickle integer".into()),
    }
}

fn parse_pickle_string(payload: &[u8], pos: usize) -> Option<(String, usize)> {
    match payload.get(pos).copied()? {
        b'X' => parse_binunicode(payload, pos),
        0x8c => parse_short_binunicode(payload, pos),
        b'U' => parse_short_binstring(payload, pos),
        _ => None,
    }
}

fn parse_binunicode(payload: &[u8], pos: usize) -> Option<(String, usize)> {
    if pos + 5 > payload.len() {
        return None;
    }
    debug_assert_eq!(payload.get(pos).copied(), Some(b'X'));
    let len = u32::from_le_bytes([
        payload[pos + 1],
        payload[pos + 2],
        payload[pos + 3],
        payload[pos + 4],
    ]) as usize;
    let start = pos + 5;
    let end = start.checked_add(len)?;
    let raw = payload.get(start..end)?;
    Some((std::str::from_utf8(raw).ok()?.to_owned(), end))
}

fn parse_short_binunicode(payload: &[u8], pos: usize) -> Option<(String, usize)> {
    if pos + 2 > payload.len() {
        return None;
    }
    debug_assert_eq!(payload.get(pos).copied(), Some(0x8c));
    let len = payload[pos + 1] as usize;
    let start = pos + 2;
    let end = start.checked_add(len)?;
    let raw = payload.get(start..end)?;
    Some((std::str::from_utf8(raw).ok()?.to_owned(), end))
}

fn parse_short_binstring(payload: &[u8], pos: usize) -> Option<(String, usize)> {
    if pos + 2 > payload.len() {
        return None;
    }
    debug_assert_eq!(payload.get(pos).copied(), Some(b'U'));
    let len = payload[pos + 1] as usize;
    let start = pos + 2;
    let end = start.checked_add(len)?;
    let raw = payload.get(start..end)?;
    Some(String::from_utf8_lossy(raw).into_owned()).map(|value| (value, end))
}

fn parse_pickle_bytes(payload: &[u8], pos: usize) -> Option<(Vec<u8>, usize)> {
    match payload.get(pos).copied()? {
        b'C' => {
            let len = *payload.get(pos + 1)? as usize;
            let start = pos + 2;
            let end = start.checked_add(len)?;
            Some((payload.get(start..end)?.to_vec(), end))
        }
        b'B' => {
            if pos + 5 > payload.len() {
                return None;
            }
            let len = u32::from_le_bytes([
                payload[pos + 1],
                payload[pos + 2],
                payload[pos + 3],
                payload[pos + 4],
            ]) as usize;
            let start = pos + 5;
            let end = start.checked_add(len)?;
            Some((payload.get(start..end)?.to_vec(), end))
        }
        0x8e | 0x96 => {
            if pos + 9 > payload.len() {
                return None;
            }
            let len = u64::from_le_bytes([
                payload[pos + 1],
                payload[pos + 2],
                payload[pos + 3],
                payload[pos + 4],
                payload[pos + 5],
                payload[pos + 6],
                payload[pos + 7],
                payload[pos + 8],
            ]) as usize;
            let start = pos + 9;
            let end = start.checked_add(len)?;
            Some((payload.get(start..end)?.to_vec(), end))
        }
        _ => None,
    }
}

fn parse_latin1_binunicode_bytes(payload: &[u8], pos: usize) -> Option<(Vec<u8>, usize)> {
    let (value, end) = parse_pickle_string(payload, pos)?;
    let mut bytes = Vec::with_capacity(value.len());
    for ch in value.chars() {
        let code = ch as u32;
        if code > u8::MAX as u32 {
            return None;
        }
        bytes.push(code as u8);
    }
    Some((bytes, end))
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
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
        "jpg" | "jpeg" => imsave_standard(filename, arr),
        _ => imsave_png(filename, arr), // Default to PNG
    }
}

/// Save standard 8-bit image formats through the `image` crate.
fn imsave_standard(filename: &Path, arr: &ArrayD<f32>) -> Result<()> {
    let shape = arr.shape();
    match shape.len() {
        2 => {
            let (h, w) = (shape[0], shape[1]);
            let buf: Vec<u8> = arr.iter().map(|&v| v.clamp(0.0, 255.0) as u8).collect();
            let img: ImageBuffer<Luma<u8>, Vec<u8>> =
                ImageBuffer::from_raw(w as u32, h as u32, buf)
                    .ok_or_else(|| CellposeError::Image("Failed to create image buffer".into()))?;
            img.save(filename)?;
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
                "Cannot save array with shape {:?} as standard image",
                shape
            )));
        }
    }
    Ok(())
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
        folders.sort_by(|a, b| natord::compare(&a.to_string_lossy(), &b.to_string_lossy()));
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
                    let ext = format!(".{}", ext);
                    if matches_python_image_ext(&ext) {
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

fn matches_python_image_ext(ext: &str) -> bool {
    IMAGE_EXTS
        .iter()
        .any(|python_ext| ext == *python_ext || ext == python_ext.to_uppercase())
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
    /// Borrow the Python tuple-compatible train/test data shape.
    pub fn as_python_tuple(
        &self,
    ) -> (
        &[ArrayD<f32>],
        &[ArrayD<f32>],
        &[PathBuf],
        Option<&[ArrayD<f32>]>,
        Option<&[ArrayD<f32>]>,
        Option<&[PathBuf]>,
    ) {
        (
            &self.images,
            &self.labels,
            &self.image_names,
            self.test_images.as_deref(),
            self.test_labels.as_deref(),
            self.test_image_names.as_deref(),
        )
    }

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
    let name_len = name.chars().count();
    let header2_offset = 64 + points.len() * 4;
    let name_offset = header2_offset + 64;
    let mut bytes = vec![0u8; name_offset + name_utf16.len() * 2];
    bytes[0..4].copy_from_slice(b"Iout");
    // roifile.ImagejRoi.frompoints writes ImageJ ROI format version 229.
    put_be_u16(&mut bytes, 4, 229);
    bytes[6] = 7; // freehand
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

    put_be_u16(&mut bytes, 50, 40); // overlay backgrounds + overlay labels
    put_be_u32(&mut bytes, 60, header2_offset as u32);
    put_be_u32(&mut bytes, header2_offset + 16, name_offset as u32);
    put_be_u32(&mut bytes, header2_offset + 20, name_len as u32);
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
        if let Some(flow2) = flows.get(2) {
            imsave(
                &flow_dir.join(format!("{}_cellprob{}.tif", basename, options.suffix)),
                flow2,
            )?;
        }
    }

    if options.save_mpl && png && save_mpl_shape_supported(images) {
        let image = images.ok_or_else(|| {
            CellposeError::Image("save_mpl requires the original image array".into())
        })?;
        let flow0 = flows.first().ok_or_else(|| {
            CellposeError::Image("save_mpl requires flows[0] RGB flow output".into())
        })?;
        save_mpl_figure(
            image,
            masks,
            flow0,
            options.channels,
            &save_dir.join(format!("{}_cp_output{}.png", basename, options.suffix)),
        )?;
    }

    Ok(())
}

/// Batch/list-input equivalent of Python `save_masks`.
///
/// Python dispatches list inputs by zipping `images`, `masks`, `flows`, and
/// `file_names`, then recursively calling `save_masks` for each item. This
/// wrapper keeps that behavior for Rust's typed API, including `zip` truncation
/// to the shortest input and Python's recursive default channel handling.
pub fn save_masks_batch(
    images: Option<&[ArrayD<f32>]>,
    masks: &[ArrayD<f32>],
    flows: &[Vec<ArrayD<f32>>],
    file_names: &[PathBuf],
    options: &SaveMasksOptions<'_>,
) -> Result<()> {
    let item_options = SaveMasksOptions {
        channels: &[0, 0],
        ..options.clone()
    };
    let mut n = masks.len().min(flows.len()).min(file_names.len());
    if let Some(images) = images {
        n = n.min(images.len());
    }
    for k in 0..n {
        let image = images.map(|images| &images[k]);
        save_masks(image, &masks[k], &flows[k], &file_names[k], &item_options)?;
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

/// Save model output to `*_seg.npy`, including Python restoration fields when present.
pub fn masks_flows_to_seg_with_options(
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

/// Batch/list-input equivalent of Python `masks_flows_to_seg`.
///
/// Python handles list `masks` by zipping images, masks, flows, file names, and
/// optional restored images, then recursively saving one `_seg.npy` per item.
/// `channels_per_image` maps the Python branch where `len(channels) > 2`.
pub fn masks_flows_to_seg_batch_with_options(
    images: &[ArrayD<f32>],
    masks: &[ArrayD<f32>],
    flows: &[Vec<ArrayD<f32>>],
    file_names: &[PathBuf],
    options: &SegSaveOptions<'_>,
    imgs_restore: Option<&[Option<ArrayD<f32>>]>,
    channels_per_image: Option<&[&[usize]]>,
) -> Result<()> {
    let mut n = images
        .len()
        .min(masks.len())
        .min(flows.len())
        .min(file_names.len());
    if let Some(imgs_restore) = imgs_restore {
        n = n.min(imgs_restore.len());
    }
    for k in 0..n {
        let channels = channels_per_image
            .and_then(|channels| channels.get(k).copied())
            .unwrap_or(options.channels);
        let img_restore = imgs_restore
            .and_then(|restored| restored.get(k))
            .and_then(|restored| restored.as_ref());
        let item_options = SegSaveOptions {
            channels,
            img_restore,
            restore_type: options.restore_type,
            ratio: options.ratio,
        };
        masks_flows_to_seg_with_options(&masks[k], &flows[k], &file_names[k], &item_options)?;
    }
    Ok(())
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

fn save_mpl_figure(
    images: &ArrayD<f32>,
    masks: &ArrayD<f32>,
    flow0: &ArrayD<f32>,
    channels: &[usize],
    out_path: &Path,
) -> Result<()> {
    let img_rgb = show_segmentation_image(images, channels)?;
    let masks_i32 = arrayd_to_i32_2d(masks)?;
    let outlines = crate::utils::masks_to_outlines(&masks_i32);
    let outline_rgb = predicted_outlines_image(&img_rgb, &outlines);
    let overlay_rgb = plot::mask_overlay(&img_rgb.mapv(|v| v as f32).into_dyn(), &masks_i32, None);
    let flow_rgb = flow_panel(flow0, img_rgb.dim().0, img_rgb.dim().1)?;
    let figure = concatenate_panels(&[img_rgb, outline_rgb, overlay_rgb, flow_rgb]);
    imsave(out_path, &figure.mapv(|v| v as f32).into_dyn())
}

fn show_segmentation_image(images: &ArrayD<f32>, channels: &[usize]) -> Result<Array3<u8>> {
    let mut img0 = images.clone();
    if img0.ndim() == 3 && img0.shape()[0] < 4 {
        let shape = img0.shape().to_vec();
        let mut moved = ArrayD::<f32>::zeros(IxDyn(&[shape[1], shape[2], shape[0]]));
        for c in 0..shape[0] {
            for y in 0..shape[1] {
                for x in 0..shape[2] {
                    moved[IxDyn(&[y, x, c])] = img0[IxDyn(&[c, y, x])];
                }
            }
        }
        img0 = moved;
    }

    if img0.ndim() < 3 || img0.shape()[img0.ndim() - 1] < 3 {
        return plot::image_to_rgb(&img0, channels);
    }

    if img0.ndim() != 3 {
        return Err(CellposeError::Shape(format!(
            "show_segmentation expects a 2D or 3D image, got {:?}",
            img0.shape()
        )));
    }
    let shape = img0.shape().to_vec();
    let (ly, lx) = (shape[0], shape[1]);
    let max_val = img0.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut rgb = Array3::<u8>::zeros((ly, lx, 3));
    for y in 0..ly {
        for x in 0..lx {
            for c in 0..3 {
                let v = img0[IxDyn(&[y, x, c])];
                let scaled = if max_val <= 50.0 {
                    (v.clamp(0.0, 1.0) * 255.0).clamp(0.0, 255.0)
                } else {
                    v.clamp(0.0, 255.0)
                };
                rgb[[y, x, c]] = scaled as u8;
            }
        }
    }
    Ok(rgb)
}

fn predicted_outlines_image(img_rgb: &Array3<u8>, outlines: &Array2<bool>) -> Array3<u8> {
    let mut out = img_rgb.clone();
    let (ly, lx) = outlines.dim();
    for y in 0..ly {
        for x in 0..lx {
            if outlines[[y, x]] {
                out[[y, x, 0]] = 255;
                out[[y, x, 1]] = 0;
                out[[y, x, 2]] = 0;
            }
        }
    }
    out
}

fn flow_panel(flow0: &ArrayD<f32>, out_y: usize, out_x: usize) -> Result<Array3<u8>> {
    let mut flow = flow0.clone();
    if flow.ndim() != 3 || !matches!(flow.shape()[2], 3 | 4) {
        return Err(CellposeError::Shape(format!(
            "save_mpl expects flows[0] to be channel-last RGB-like, got {:?}",
            flow.shape()
        )));
    }
    if flow.shape()[0] != out_y || flow.shape()[1] != out_x {
        flow = resize_nearest_yx(&flow, out_y, out_x)?;
    }
    let mut rgb = Array3::<u8>::zeros((out_y, out_x, 3));
    for y in 0..out_y {
        for x in 0..out_x {
            for c in 0..3 {
                rgb[[y, x, c]] = flow[IxDyn(&[y, x, c])].clamp(0.0, 255.0) as u8;
            }
        }
    }
    Ok(rgb)
}

fn concatenate_panels(panels: &[Array3<u8>; 4]) -> Array3<u8> {
    let (ly, lx, _) = panels[0].dim();
    let gap = 4usize;
    let mut out = Array3::<u8>::from_elem((ly, lx * 4 + gap * 3, 3), 255);
    for (panel_index, panel) in panels.iter().enumerate() {
        let x0 = panel_index * (lx + gap);
        for y in 0..ly {
            for x in 0..lx {
                for c in 0..3 {
                    out[[y, x0 + x, c]] = panel[[y, x, c]];
                }
            }
        }
    }
    out
}

fn build_seg_flows(masks: &ArrayD<f32>, flows: &[ArrayD<f32>]) -> Result<Vec<SegValue>> {
    let mut flowi = Vec::new();
    let flow0 = &flows[0];
    let (ly, lx) = mask_yx(masks)?;
    if flow0.ndim() == 3 {
        flowi.push(SegValue::U8(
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

fn arrayd_to_i32_3d(arr: &ArrayD<f32>) -> Result<Array3<i32>> {
    if arr.ndim() != 3 {
        return Err(CellposeError::Shape("expected a 3D mask array".into()));
    }
    let shape = arr.shape();
    let mut out = Array3::<i32>::zeros((shape[0], shape[1], shape[2]));
    for z in 0..shape[0] {
        for y in 0..shape[1] {
            for x in 0..shape[2] {
                out[[z, y, x]] = arr[IxDyn(&[z, y, x])] as i32;
            }
        }
    }
    Ok(out)
}

fn mask_outlines_label_array(masks: &ArrayD<f32>) -> Result<ArrayD<f32>> {
    let shape = masks.shape().to_vec();
    match shape.len() {
        2 => {
            let masks_i32 = arrayd_to_i32_2d(masks)?;
            let outlines = crate::utils::masks_to_outlines(&masks_i32);
            let mut out = ArrayD::<f32>::zeros(IxDyn(&shape));
            for y in 0..shape[0] {
                for x in 0..shape[1] {
                    if outlines[[y, x]] {
                        out[IxDyn(&[y, x])] = masks[IxDyn(&[y, x])];
                    }
                }
            }
            Ok(out)
        }
        3 => {
            let masks_i32 = arrayd_to_i32_3d(masks)?;
            let outlines = crate::utils::masks_to_outlines_3d(&masks_i32);
            let mut out = ArrayD::<f32>::zeros(IxDyn(&shape));
            for z in 0..shape[0] {
                for y in 0..shape[1] {
                    for x in 0..shape[2] {
                        if outlines[[z, y, x]] {
                            out[IxDyn(&[z, y, x])] = masks[IxDyn(&[z, y, x])];
                        }
                    }
                }
            }
            Ok(out)
        }
        ndim => Err(CellposeError::Shape(format!(
            "masks_to_outlines takes 2D or 3D array, not {}D array",
            ndim
        ))),
    }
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
                    rgb[IxDyn(&[y, x, c])] = (img[IxDyn(&[c, y, x])] * 255.0).clamp(0.0, 1.0);
                }
            }
        }
        img = rgb;
    } else if img.ndim() == 3 && img.shape()[2] >= 3 {
        img = img
            .slice_move(s![.., .., 0..3])
            .mapv(|v| (v * 255.0).clamp(0.0, 1.0))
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
    fn test_imsave_jpeg_writes_jpeg_not_png() {
        let dir = std::env::temp_dir().join("cellpose_test_jpeg");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.jpg");
        let arr = ArrayD::from_shape_vec(
            IxDyn(&[2, 2, 3]),
            vec![
                255.0, 0.0, 0.0, 0.0, 255.0, 0.0, 0.0, 0.0, 255.0, 255.0, 255.0, 0.0,
            ],
        )
        .unwrap();

        imsave(&path, &arr).unwrap();

        let bytes = fs::read(&path).unwrap();
        assert_eq!(&bytes[..2], &[0xff, 0xd8]);
        assert_ne!(&bytes[..8], b"\x89PNG\r\n\x1a\n");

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
    fn test_imread_multipage_rgb_tiff_keeps_zyxc_shape() {
        use std::io::BufWriter;
        use tiff::encoder::{colortype, TiffEncoder};

        let dir = std::env::temp_dir().join("cellpose_test_rgb_tiff_stack");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("rgb_stack.tif");
        let file = File::create(&path).unwrap();
        let writer = BufWriter::new(file);
        let mut encoder = TiffEncoder::new(writer).unwrap();
        encoder
            .write_image::<colortype::RGB8>(2, 2, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
            .unwrap();
        encoder
            .write_image::<colortype::RGB8>(2, 2, &[13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24])
            .unwrap();
        drop(encoder);

        let loaded = imread(&path).unwrap();

        assert_eq!(loaded.shape(), &[2, 2, 2, 3]);
        assert_eq!(loaded[IxDyn(&[0, 0, 0, 0])], 1.0);
        assert_eq!(loaded[IxDyn(&[0, 1, 1, 2])], 12.0);
        assert_eq!(loaded[IxDyn(&[1, 0, 0, 0])], 13.0);
        assert_eq!(loaded[IxDyn(&[1, 1, 1, 2])], 24.0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_imread_npy_returns_masks_from_cellpose_seg_dict() {
        let dir = std::env::temp_dir().join("cellpose_test_imread_seg_npy");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let image_path = dir.join("img.png");
        let image = ArrayD::from_elem(IxDyn(&[2, 3]), 0.0f32);
        let masks =
            ArrayD::from_shape_vec(IxDyn(&[2, 3]), vec![0.0, 1.0, 2.0, 2.0, 0.0, 1.0]).unwrap();
        let flow0 = ArrayD::from_elem(IxDyn(&[2, 3, 3]), 1.0f32);
        let flow1 = ArrayD::from_elem(IxDyn(&[2, 2, 3]), 0.5f32);
        let flow2 = ArrayD::from_elem(IxDyn(&[2, 3]), 0.25f32);

        masks_flows_to_seg(&image, &masks, &[flow0, flow1, flow2], &image_path, None).unwrap();
        let loaded = imread(&dir.join("img_seg.npy")).unwrap();

        assert_eq!(loaded.shape(), &[2, 3]);
        assert_eq!(loaded[IxDyn(&[0, 1])], 1.0);
        assert_eq!(loaded[IxDyn(&[1, 0])], 2.0);

        let converted = imread_2d(&dir.join("img_seg.npy")).unwrap();
        assert_eq!(converted.shape(), &[2, 3, 1]);
        assert_eq!(converted[IxDyn(&[0, 1, 0])], 1.0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_imread_npy_reads_numpy_protocol4_seg_dict() {
        let dir = std::env::temp_dir().join("cellpose_test_imread_numpy_protocol4_seg_npy");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("img_seg.npy");
        fs::write(&path, numpy_protocol4_seg_npy_bytes()).unwrap();

        let loaded = imread(&path).unwrap();

        assert_eq!(loaded.shape(), &[2, 3]);
        assert_eq!(loaded[IxDyn(&[0, 0])], 0.0);
        assert_eq!(loaded[IxDyn(&[0, 1])], 1.0);
        assert_eq!(loaded[IxDyn(&[0, 2])], 2.0);
        assert_eq!(loaded[IxDyn(&[1, 0])], 2.0);
        assert_eq!(loaded[IxDyn(&[1, 2])], 1.0);

        let _ = fs::remove_dir_all(&dir);
    }

    fn numpy_protocol4_seg_npy_bytes() -> &'static [u8] {
        &[
            0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 0x01, 0x00, 0x76, 0x00, 0x7b, 0x27, 0x64, 0x65,
            0x73, 0x63, 0x72, 0x27, 0x3a, 0x20, 0x27, 0x7c, 0x4f, 0x27, 0x2c, 0x20, 0x27, 0x66,
            0x6f, 0x72, 0x74, 0x72, 0x61, 0x6e, 0x5f, 0x6f, 0x72, 0x64, 0x65, 0x72, 0x27, 0x3a,
            0x20, 0x46, 0x61, 0x6c, 0x73, 0x65, 0x2c, 0x20, 0x27, 0x73, 0x68, 0x61, 0x70, 0x65,
            0x27, 0x3a, 0x20, 0x28, 0x29, 0x2c, 0x20, 0x7d, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
            0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
            0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
            0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
            0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x0a, 0x80,
            0x04, 0x95, 0xaf, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x8c, 0x16, 0x6e, 0x75,
            0x6d, 0x70, 0x79, 0x2e, 0x5f, 0x63, 0x6f, 0x72, 0x65, 0x2e, 0x6d, 0x75, 0x6c, 0x74,
            0x69, 0x61, 0x72, 0x72, 0x61, 0x79, 0x94, 0x8c, 0x0c, 0x5f, 0x72, 0x65, 0x63, 0x6f,
            0x6e, 0x73, 0x74, 0x72, 0x75, 0x63, 0x74, 0x94, 0x93, 0x94, 0x8c, 0x05, 0x6e, 0x75,
            0x6d, 0x70, 0x79, 0x94, 0x8c, 0x07, 0x6e, 0x64, 0x61, 0x72, 0x72, 0x61, 0x79, 0x94,
            0x93, 0x94, 0x4b, 0x00, 0x85, 0x94, 0x43, 0x01, 0x62, 0x94, 0x87, 0x94, 0x52, 0x94,
            0x28, 0x4b, 0x01, 0x29, 0x68, 0x03, 0x8c, 0x05, 0x64, 0x74, 0x79, 0x70, 0x65, 0x94,
            0x93, 0x94, 0x8c, 0x02, 0x4f, 0x38, 0x94, 0x89, 0x88, 0x87, 0x94, 0x52, 0x94, 0x28,
            0x4b, 0x03, 0x8c, 0x01, 0x7c, 0x94, 0x4e, 0x4e, 0x4e, 0x4a, 0xff, 0xff, 0xff, 0xff,
            0x4a, 0xff, 0xff, 0xff, 0xff, 0x4b, 0x3f, 0x74, 0x94, 0x62, 0x89, 0x5d, 0x94, 0x7d,
            0x94, 0x28, 0x8c, 0x05, 0x6d, 0x61, 0x73, 0x6b, 0x73, 0x94, 0x68, 0x02, 0x68, 0x05,
            0x4b, 0x00, 0x85, 0x94, 0x68, 0x07, 0x87, 0x94, 0x52, 0x94, 0x28, 0x4b, 0x01, 0x4b,
            0x02, 0x4b, 0x03, 0x86, 0x94, 0x68, 0x0b, 0x8c, 0x02, 0x75, 0x32, 0x94, 0x89, 0x88,
            0x87, 0x94, 0x52, 0x94, 0x28, 0x4b, 0x03, 0x8c, 0x01, 0x3c, 0x94, 0x4e, 0x4e, 0x4e,
            0x4a, 0xff, 0xff, 0xff, 0xff, 0x4a, 0xff, 0xff, 0xff, 0xff, 0x4b, 0x00, 0x74, 0x94,
            0x62, 0x89, 0x43, 0x0c, 0x00, 0x00, 0x01, 0x00, 0x02, 0x00, 0x02, 0x00, 0x00, 0x00,
            0x01, 0x00, 0x94, 0x74, 0x94, 0x62, 0x8c, 0x08, 0x6f, 0x75, 0x74, 0x6c, 0x69, 0x6e,
            0x65, 0x73, 0x94, 0x68, 0x02, 0x68, 0x05, 0x4b, 0x00, 0x85, 0x94, 0x68, 0x07, 0x87,
            0x94, 0x52, 0x94, 0x28, 0x4b, 0x01, 0x4b, 0x02, 0x4b, 0x03, 0x86, 0x94, 0x68, 0x1a,
            0x89, 0x43, 0x0c, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x01,
            0x00, 0x94, 0x74, 0x94, 0x62, 0x8c, 0x0b, 0x63, 0x68, 0x61, 0x6e, 0x5f, 0x63, 0x68,
            0x6f, 0x6f, 0x73, 0x65, 0x94, 0x5d, 0x94, 0x28, 0x4b, 0x00, 0x4b, 0x00, 0x65, 0x8c,
            0x08, 0x69, 0x73, 0x6d, 0x61, 0x6e, 0x75, 0x61, 0x6c, 0x94, 0x68, 0x02, 0x68, 0x05,
            0x4b, 0x00, 0x85, 0x94, 0x68, 0x07, 0x87, 0x94, 0x52, 0x94, 0x28, 0x4b, 0x01, 0x4b,
            0x02, 0x85, 0x94, 0x68, 0x0b, 0x8c, 0x02, 0x62, 0x31, 0x94, 0x89, 0x88, 0x87, 0x94,
            0x52, 0x94, 0x28, 0x4b, 0x03, 0x68, 0x0f, 0x4e, 0x4e, 0x4e, 0x4a, 0xff, 0xff, 0xff,
            0xff, 0x4a, 0xff, 0xff, 0xff, 0xff, 0x4b, 0x00, 0x74, 0x94, 0x62, 0x89, 0x43, 0x02,
            0x00, 0x00, 0x94, 0x74, 0x94, 0x62, 0x8c, 0x08, 0x66, 0x69, 0x6c, 0x65, 0x6e, 0x61,
            0x6d, 0x65, 0x94, 0x8c, 0x07, 0x69, 0x6d, 0x67, 0x2e, 0x70, 0x6e, 0x67, 0x94, 0x8c,
            0x05, 0x66, 0x6c, 0x6f, 0x77, 0x73, 0x94, 0x5d, 0x94, 0x8c, 0x08, 0x64, 0x69, 0x61,
            0x6d, 0x65, 0x74, 0x65, 0x72, 0x94, 0x47, 0x7f, 0xf8, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x75, 0x61, 0x74, 0x94, 0x62, 0x2e,
        ]
    }

    #[test]
    fn test_imread_nd2_reports_missing_optional_backend() {
        let dir = std::env::temp_dir().join("cellpose_test_imread_nd2");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("sample.nd2");
        fs::write(&path, b"not an nd2").unwrap();

        let err = imread(&path).expect_err("nd2 requires an optional backend");
        assert!(err.to_string().contains("pip install nd2"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_imread_nrrd_reports_missing_optional_backend() {
        let dir = std::env::temp_dir().join("cellpose_test_imread_nrrd");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("sample.nrrd");
        fs::write(&path, b"not a nrrd").unwrap();

        let err = imread(&path).expect_err("nrrd requires an optional backend");
        assert!(err.to_string().contains("pip install pynrrd"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_logger_setup_exposes_python_tuple_data() {
        let dir = std::env::temp_dir().join("cellpose_test_logger_setup");
        let stdout = dir.join("stdout.log");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let setup = logger_setup(Some(&dir), Some("run.log"), Some(&stdout)).unwrap();
        assert_eq!(
            setup.stdout_file_replacement.as_deref(),
            Some(stdout.as_path())
        );
        let (logger_name, log_file) = setup.as_python_tuple();
        assert_eq!(logger_name, "cellpose");
        assert_eq!(log_file, dir.join("run.log").as_path());

        let (logger_name, log_file) = setup.into_tuple();
        assert_eq!(logger_name, "cellpose");
        assert_eq!(log_file, dir.join("run.log"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_train_test_data_exposes_python_tuple_shape() {
        let train_image = ArrayD::from_elem(IxDyn(&[1, 2]), 1.0);
        let train_label = ArrayD::from_elem(IxDyn(&[1, 2]), 2.0);
        let test_image = ArrayD::from_elem(IxDyn(&[1, 2]), 3.0);
        let test_label = ArrayD::from_elem(IxDyn(&[1, 2]), 4.0);
        let data = TrainTestData {
            images: vec![train_image],
            labels: vec![train_label],
            image_names: vec![PathBuf::from("train.png")],
            test_images: Some(vec![test_image]),
            test_labels: Some(vec![test_label]),
            test_image_names: Some(vec![PathBuf::from("test.png")]),
        };

        let (images, labels, image_names, test_images, test_labels, test_image_names) =
            data.as_python_tuple();
        assert_eq!(images.len(), 1);
        assert_eq!(labels.len(), 1);
        assert_eq!(image_names, &[PathBuf::from("train.png")]);
        assert_eq!(test_images.unwrap().len(), 1);
        assert_eq!(test_labels.unwrap().len(), 1);
        assert_eq!(test_image_names.unwrap(), &[PathBuf::from("test.png")]);

        let (images, labels, image_names, test_images, test_labels, test_image_names) =
            data.into_tuple();
        assert_eq!(images.len(), 1);
        assert_eq!(labels.len(), 1);
        assert_eq!(image_names, vec![PathBuf::from("train.png")]);
        assert_eq!(test_images.unwrap().len(), 1);
        assert_eq!(test_labels.unwrap().len(), 1);
        assert_eq!(test_image_names.unwrap(), vec![PathBuf::from("test.png")]);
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
    fn test_get_image_files_rejects_mixed_case_extensions_like_python_glob() {
        let dir = std::env::temp_dir().join("cellpose_test_image_files_mixed_case_ext");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("lower.png"), b"").unwrap();
        fs::write(dir.join("upper.PNG"), b"").unwrap();
        fs::write(dir.join("mixed.PnG"), b"").unwrap();

        let files = get_image_files(&dir, "_masks", None, false).unwrap();

        assert_eq!(files, vec![dir.join("lower.png"), dir.join("upper.PNG")]);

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
    fn test_remove_model_removes_requested_filename_like_python() {
        let dir = std::env::temp_dir().join("cellpose_test_remove_model_python_behavior");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let previous = std::env::var_os("CELLPOSE_LOCAL_MODELS_PATH");
        std::env::set_var("CELLPOSE_LOCAL_MODELS_PATH", &dir);
        fs::write(
            dir.join(crate::models::MODEL_LIST_FILENAME),
            "alpha\nbeta\n",
        )
        .unwrap();

        remove_model(Path::new("alpha"), false).unwrap();

        let contents = fs::read_to_string(dir.join(crate::models::MODEL_LIST_FILENAME)).unwrap();
        assert_eq!(contents, "beta\n");
        let err = remove_model(Path::new("gamma"), false).unwrap_err();
        assert!(err.to_string().contains("filename not found: gamma"));
        match previous {
            Some(value) => std::env::set_var("CELLPOSE_LOCAL_MODELS_PATH", value),
            None => std::env::remove_var("CELLPOSE_LOCAL_MODELS_PATH"),
        }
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
    fn test_save_masks_batch_matches_python_list_zip_side_effects() {
        let dir = std::env::temp_dir().join("cellpose_test_save_masks_batch_zip");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let images = vec![ArrayD::from_elem(IxDyn(&[2, 2]), 0.0f32)];
        let masks = vec![
            ArrayD::from_elem(IxDyn(&[2, 2]), 1.0f32),
            ArrayD::from_elem(IxDyn(&[2, 2]), 1.0f32),
        ];
        let flows = vec![Vec::<ArrayD<f32>>::new(), Vec::<ArrayD<f32>>::new()];
        let file_names = vec![dir.join("img0.png"), dir.join("img1.png")];
        let options = SaveMasksOptions {
            savedir: Some(&dir),
            ..SaveMasksOptions::default()
        };

        save_masks_batch(Some(&images), &masks, &flows, &file_names, &options).unwrap();

        assert!(dir.join("img0_cp_masks.png").exists());
        assert!(!dir.join("img1_cp_masks.png").exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_save_masks_save_flows_writes_cellprob_tiff_like_python() {
        let dir = std::env::temp_dir().join("cellpose_test_save_flows_cellprob");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let image_path = dir.join("img.png");
        let masks = ArrayD::from_elem(IxDyn(&[3, 3]), 1.0f32);
        let flows = vec![
            ArrayD::from_elem(IxDyn(&[3, 3, 3]), 2.0f32),
            ArrayD::from_elem(IxDyn(&[2, 3, 3]), 0.5f32),
            ArrayD::from_elem(IxDyn(&[3, 3]), 0.25f32),
        ];
        let options = SaveMasksOptions {
            save_flows: true,
            savedir: Some(&dir),
            ..SaveMasksOptions::default()
        };

        save_masks(None, &masks, &flows, &image_path, &options).unwrap();

        assert!(dir.join("img_flows_cp_masks.tif").exists());
        assert!(dir.join("img_dP_cp_masks.tif").exists());
        assert!(dir.join("img_cellprob_cp_masks.tif").exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_save_outlines_rgb_path_clips_after_scaling_like_python() {
        let mut image = ArrayD::<f32>::zeros(IxDyn(&[4, 4, 3]));
        image[IxDyn(&[0, 0, 0])] = 10.0;
        image[IxDyn(&[0, 0, 1])] = 20.0;
        image[IxDyn(&[0, 0, 2])] = 30.0;
        let mut masks = ArrayD::<f32>::zeros(IxDyn(&[4, 4]));
        for y in 1..3 {
            for x in 1..3 {
                masks[IxDyn(&[y, x])] = 1.0;
            }
        }

        let out = outline_overlay(&image, &masks).unwrap();

        assert_eq!(out[IxDyn(&[0, 0, 0])], 1.0);
        assert_eq!(out[IxDyn(&[0, 0, 1])], 1.0);
        assert_eq!(out[IxDyn(&[0, 0, 2])], 1.0);
        assert_eq!(out[IxDyn(&[1, 1, 0])], 255.0);
        assert_eq!(out[IxDyn(&[1, 1, 1])], 0.0);
        assert_eq!(out[IxDyn(&[1, 1, 2])], 0.0);
    }

    #[test]
    fn test_save_masks_save_mpl_writes_summary_figure() {
        let dir = std::env::temp_dir().join("cellpose_test_save_mpl");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let image_path = dir.join("img.png");
        let image =
            ArrayD::from_shape_vec(IxDyn(&[6, 6, 1]), (0..36).map(|v| v as f32).collect()).unwrap();
        let mut masks = ArrayD::from_elem(IxDyn(&[6, 6]), 0.0f32);
        for y in 2..4 {
            for x in 2..4 {
                masks[IxDyn(&[y, x])] = 1.0;
            }
        }
        let flow0 = ArrayD::from_elem(IxDyn(&[6, 6, 3]), 0.5f32);
        let options = SaveMasksOptions {
            save_mpl: true,
            savedir: Some(&dir),
            ..SaveMasksOptions::default()
        };

        save_masks(Some(&image), &masks, &[flow0], &image_path, &options).unwrap();
        assert!(dir.join("img_cp_masks.png").exists());
        let figure_path = dir.join("img_cp_output_cp_masks.png");
        assert!(figure_path.exists());
        let figure = image::open(&figure_path).unwrap().to_rgb8();
        assert_eq!(figure.dimensions(), (36, 6));
        assert_eq!(figure.get_pixel(30, 0).0, [0, 0, 0]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_save_masks_save_mpl_uses_savedir_not_masks_subdir() {
        let dir = std::env::temp_dir().join("cellpose_test_save_mpl_in_folders");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let image_path = dir.join("img.png");
        let image = ArrayD::from_elem(IxDyn(&[6, 6, 1]), 1.0f32);
        let masks = ArrayD::from_elem(IxDyn(&[6, 6]), 1.0f32);
        let flow0 = ArrayD::from_elem(IxDyn(&[6, 6, 3]), 0.25f32);
        let options = SaveMasksOptions {
            save_mpl: true,
            in_folders: true,
            savedir: Some(&dir),
            ..SaveMasksOptions::default()
        };

        save_masks(Some(&image), &masks, &[flow0], &image_path, &options).unwrap();
        assert!(dir.join("masks").join("img_cp_masks.png").exists());
        assert!(dir.join("img_cp_output_cp_masks.png").exists());
        assert!(!dir
            .join("masks")
            .join("img_cp_output_cp_masks.png")
            .exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_save_masks_save_mpl_rejects_channel_first_flow_like_python() {
        let dir = std::env::temp_dir().join("cellpose_test_save_mpl_channel_first_flow");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let image_path = dir.join("img.png");
        let image = ArrayD::from_elem(IxDyn(&[6, 6, 1]), 1.0f32);
        let masks = ArrayD::from_elem(IxDyn(&[6, 6]), 1.0f32);
        let flow0 = ArrayD::from_elem(IxDyn(&[3, 6, 6]), 1.0f32);
        let options = SaveMasksOptions {
            save_mpl: true,
            savedir: Some(&dir),
            ..SaveMasksOptions::default()
        };

        let err = save_masks(Some(&image), &masks, &[flow0], &image_path, &options).unwrap_err();

        assert!(err.to_string().contains("channel-last"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_save_mpl_image_to_rgb_scales_constant_grayscale_like_python() {
        let image = ArrayD::from_elem(IxDyn(&[6, 6]), 1.0f32);
        let rgb = plot::image_to_rgb(&image, &[0, 0]).unwrap();

        assert_eq!(rgb.dim(), (6, 6, 3));
        for value in rgb.iter() {
            assert_eq!(*value, 255);
        }
    }

    #[test]
    fn test_save_mpl_image_to_rgb_maps_channels_like_python() {
        let mut image = ArrayD::from_elem(IxDyn(&[2, 4, 4]), 0.0f32);
        for y in 0..4 {
            for x in 0..4 {
                image[IxDyn(&[0, y, x])] = y as f32;
                image[IxDyn(&[1, y, x])] = x as f32;
            }
        }

        let rgb = plot::image_to_rgb(&image, &[2, 3]).unwrap();

        assert_eq!(rgb.dim(), (4, 4, 3));
        assert_eq!(rgb[[0, 0, 0]], 0);
        assert!(rgb[[3, 0, 1]] > 200);
        assert!(rgb[[0, 3, 2]] > 200);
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
        assert_eq!(roi.compression(), CompressionMethod::Stored);
        let mut bytes = Vec::new();
        roi.read_to_end(&mut bytes).unwrap();
        assert_eq!(&bytes[0..4], b"Iout");
        assert_eq!(u16::from_be_bytes([bytes[4], bytes[5]]), 229);
        assert_eq!(bytes[6], 7);
        assert_eq!(u16::from_be_bytes([bytes[50], bytes[51]]), 40);
        drop(roi);
        assert!(archive.by_name("cell2.roi").is_ok());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_imagej_roi_bytes_match_roifile_frompoints_fields() {
        let bytes = imagej_polygon_roi_bytes(&[[1, 2], [3, 4]], "cell1").unwrap();
        assert_eq!(&bytes[0..4], b"Iout");
        assert_eq!(u16::from_be_bytes([bytes[4], bytes[5]]), 229);
        assert_eq!(bytes[6], 7);
        assert_eq!(u16::from_be_bytes([bytes[8], bytes[9]]), 2);
        assert_eq!(u16::from_be_bytes([bytes[10], bytes[11]]), 1);
        assert_eq!(u16::from_be_bytes([bytes[12], bytes[13]]), 5);
        assert_eq!(u16::from_be_bytes([bytes[14], bytes[15]]), 4);
        assert_eq!(u16::from_be_bytes([bytes[16], bytes[17]]), 2);
        assert_eq!(u16::from_be_bytes([bytes[50], bytes[51]]), 40);
        assert_eq!(
            u32::from_be_bytes([bytes[60], bytes[61], bytes[62], bytes[63]]),
            72
        );
        assert_eq!(u16::from_be_bytes([bytes[64], bytes[65]]), 0);
        assert_eq!(u16::from_be_bytes([bytes[66], bytes[67]]), 2);
        assert_eq!(u16::from_be_bytes([bytes[68], bytes[69]]), 0);
        assert_eq!(u16::from_be_bytes([bytes[70], bytes[71]]), 2);
        assert_eq!(
            u32::from_be_bytes([bytes[88], bytes[89], bytes[90], bytes[91]]),
            136
        );
        assert_eq!(
            u32::from_be_bytes([bytes[92], bytes[93], bytes[94], bytes[95]]),
            5
        );
        assert_eq!(
            &bytes[136..146],
            &[0, b'c', 0, b'e', 0, b'l', 0, b'l', 0, b'1']
        );
    }

    #[test]
    fn test_save_rois_preserves_roifile_zip_member_name() {
        let dir = std::env::temp_dir().join("cellpose_test_save_rois_names");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let image_path = dir.join("img.png");
        #[rustfmt::skip]
        let masks = Array2::from_shape_vec((5, 5), vec![
            0, 0, 0, 0, 0,
            0, 1, 1, 1, 0,
            0, 1, 1, 1, 0,
            0, 1, 1, 1, 0,
            0, 0, 0, 0, 0,
        ]).unwrap();

        let zip_path = save_rois(&masks, &image_path, None, "group/", false).unwrap();
        let file = File::open(&zip_path).unwrap();
        let mut archive = zip::ZipArchive::new(file).unwrap();
        assert!(archive.by_name("group/1.roi").is_ok());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_save_rois_uses_python_pad_width_from_max_label() {
        let dir = std::env::temp_dir().join("cellpose_test_save_rois_pad");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let image_path = dir.join("img.png");
        let mut masks = Array2::<i32>::zeros((10, 12));
        for y in 1..5 {
            for x in 1..5 {
                masks[[y, x]] = 1;
            }
        }
        for y in 4..8 {
            for x in 7..11 {
                masks[[y, x]] = 12;
            }
        }

        let zip_path = save_rois(&masks, &image_path, None, "cell", true).unwrap();
        let file = File::open(&zip_path).unwrap();
        let mut archive = zip::ZipArchive::new(file).unwrap();
        assert!(archive.by_name("cell01.roi").is_ok());
        assert!(archive.by_name("cell12.roi").is_ok());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_save_rois_empty_mask_skips_zip_like_python() {
        let dir = std::env::temp_dir().join("cellpose_test_save_rois_empty_pad");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let image_path = dir.join("img.png");
        let masks = Array2::<i32>::zeros((4, 4));

        let zip_path = save_rois(&masks, &image_path, None, "", true).unwrap();
        assert_eq!(zip_path, dir.join("img_rois.zip"));
        assert!(!dir.join("img_rois.zip").exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_seg_outlines_use_cellpose_contours_not_hole_boundaries() {
        #[rustfmt::skip]
        let masks = ArrayD::from_shape_vec(IxDyn(&[5, 5]), vec![
            0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 1.0, 1.0, 0.0,
            0.0, 1.0, 0.0, 1.0, 0.0,
            0.0, 1.0, 1.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0,
        ]).unwrap();

        let outlines = mask_outlines_label_array(&masks).unwrap();
        let masks_i32 = arrayd_to_i32_2d(&masks).unwrap();
        let expected = crate::utils::masks_to_outlines(&masks_i32);

        for y in 0..5 {
            for x in 0..5 {
                let expected_value = if expected[[y, x]] {
                    masks[IxDyn(&[y, x])]
                } else {
                    0.0
                };
                assert_eq!(outlines[IxDyn(&[y, x])], expected_value);
            }
        }
    }

    #[test]
    fn test_build_seg_flows_matches_python_rgb_flow_list_shapes() {
        let masks = ArrayD::from_elem(IxDyn(&[5, 6]), 1.0f32);
        let flow0 = ArrayD::from_elem(IxDyn(&[3, 4, 3]), 1.0f32);
        let flow1 = ArrayD::from_elem(IxDyn(&[2, 3, 4]), 0.5f32);
        let flow2 = ArrayD::from_elem(IxDyn(&[3, 4]), 0.25f32);

        let flowi = build_seg_flows(&masks, &[flow0, flow1, flow2]).unwrap();

        assert_eq!(flowi.len(), 5);
        match &flowi[0] {
            SegValue::U8(arr) => assert_eq!(arr.shape(), &[1, 5, 6, 3]),
            other => panic!("expected resized uint8 RGB flow, got {other:?}"),
        }
        match &flowi[1] {
            SegValue::U8(arr) => assert_eq!(arr.shape(), &[1, 5, 6]),
            other => panic!("expected resized cellprob, got {other:?}"),
        }
        match &flowi[2] {
            SegValue::U8(arr) => assert_eq!(arr.shape(), &[1, 3, 4, 3]),
            other => panic!("expected zero RGB flow placeholder, got {other:?}"),
        }
        assert!(matches!(flowi[3], SegValue::EmptyList));
        match &flowi[4] {
            SegValue::F32(arr) => assert_eq!(arr.shape(), &[3, 3, 4]),
            other => panic!("expected concatenated dP/cellprob payload, got {other:?}"),
        }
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

    #[test]
    fn test_masks_flows_to_seg_with_options_writes_restore_fields_like_python() {
        let dir = std::env::temp_dir().join("cellpose_test_seg_npy_restore");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let image_path = dir.join("img.png");
        let masks = ArrayD::from_shape_vec(IxDyn(&[2, 2]), vec![0.0, 1.0, 1.0, 0.0]).unwrap();
        let flow0 = ArrayD::from_elem(IxDyn(&[2, 2, 3]), 1.0f32);
        let flow1 = ArrayD::from_elem(IxDyn(&[2, 2, 2]), 0.5f32);
        let flow2 = ArrayD::from_elem(IxDyn(&[2, 2]), 0.25f32);
        let img_restore = ArrayD::from_elem(IxDyn(&[2, 2]), 7.0f32);
        let options = SegSaveOptions {
            channels: &[1],
            img_restore: Some(&img_restore),
            restore_type: Some("denoise"),
            ratio: 0.5,
        };

        masks_flows_to_seg_with_options(&masks, &[flow0, flow1, flow2], &image_path, &options)
            .unwrap();

        let payload = fs::read(dir.join("img_seg.npy")).unwrap();
        let text = String::from_utf8_lossy(&payload);
        assert!(text.contains("restore"));
        assert!(text.contains("denoise"));
        assert!(text.contains("ratio"));
        assert!(text.contains("img_restore"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_masks_flows_to_seg_batch_writes_per_item_outputs_like_python_list_branch() {
        let dir = std::env::temp_dir().join("cellpose_test_seg_batch");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let images = vec![
            ArrayD::from_elem(IxDyn(&[2, 2]), 0.0f32),
            ArrayD::from_elem(IxDyn(&[2, 2]), 0.0f32),
        ];
        let masks = vec![
            ArrayD::from_shape_vec(IxDyn(&[2, 2]), vec![0.0, 1.0, 1.0, 0.0]).unwrap(),
            ArrayD::from_shape_vec(IxDyn(&[2, 2]), vec![2.0, 0.0, 0.0, 2.0]).unwrap(),
        ];
        let flows = (0..2)
            .map(|_| {
                vec![
                    ArrayD::from_elem(IxDyn(&[2, 2, 3]), 1.0f32),
                    ArrayD::from_elem(IxDyn(&[2, 2, 2]), 0.5f32),
                    ArrayD::from_elem(IxDyn(&[2, 2]), 0.25f32),
                ]
            })
            .collect::<Vec<_>>();
        let file_names = vec![dir.join("img0.png"), dir.join("img1.png")];
        let restored = vec![
            Some(ArrayD::from_elem(IxDyn(&[2, 2]), 3.0f32)),
            Some(ArrayD::from_elem(IxDyn(&[2, 2]), 4.0f32)),
        ];
        let channel0: &[usize] = &[1, 2];
        let channel1: &[usize] = &[2, 1];
        let options = SegSaveOptions {
            channels: &[0, 0],
            img_restore: None,
            restore_type: Some("restore"),
            ratio: 2.0,
        };

        masks_flows_to_seg_batch_with_options(
            &images,
            &masks,
            &flows,
            &file_names,
            &options,
            Some(&restored),
            Some(&[channel0, channel1]),
        )
        .unwrap();

        assert!(dir.join("img0_seg.npy").exists());
        assert!(dir.join("img1_seg.npy").exists());
        let payload = fs::read(dir.join("img1_seg.npy")).unwrap();
        let text = String::from_utf8_lossy(&payload);
        assert!(text.contains("restore"));
        assert!(text.contains("ratio"));
        assert!(text.contains("img_restore"));

        let _ = fs::remove_dir_all(&dir);
    }
}
