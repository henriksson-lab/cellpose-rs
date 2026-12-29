//! End-to-end inference benchmark for backend work.
//!
//! This intentionally uses the public library API and emits JSON so results can
//! be compared with `tools/bench_inference.py`.

use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use cellpose::core::Device;
use cellpose::io;
use cellpose::models::{
    CellposeModel, EvalParams, EvalTiming, InferenceBackend, DEFAULT_MODEL_NAME,
};
use serde::Serialize;

#[derive(Debug)]
struct Args {
    image_path: Option<PathBuf>,
    dir: Option<PathBuf>,
    image_list: Option<PathBuf>,
    pretrained_model: PathBuf,
    backend: InferenceBackend,
    device: Device,
    diameter: Option<f32>,
    batch_size: usize,
    flow_threshold: f32,
    cellprob_threshold: f32,
    min_size: i32,
    warmup: usize,
    runs: usize,
    compute_masks: bool,
    collect_timing: bool,
    output: Option<PathBuf>,
    mask_output_dir: Option<PathBuf>,
    load_only: bool,
}

#[derive(Serialize)]
struct BenchmarkSummary {
    implementation: &'static str,
    backend: &'static str,
    timestamp_unix_s: u64,
    device: String,
    actual_model_device: String,
    requested_dtype: String,
    execution_dtype: String,
    cuda_compute_capability: Option<usize>,
    model_path: String,
    diameter: Option<f32>,
    batch_size: usize,
    flow_threshold: f32,
    cellprob_threshold: f32,
    min_size: i32,
    compute_masks: bool,
    warmup_runs: usize,
    measured_runs: usize,
    collect_timing: bool,
    model_load_s: f64,
    images: Vec<ImageSummary>,
    total_eval_s: f64,
    rss_current_kb: Option<u64>,
    rss_peak_kb: Option<u64>,
}

#[derive(Serialize)]
struct ImageSummary {
    path: String,
    run_index: usize,
    read_s: f64,
    eval_s: f64,
    cells: i32,
    mask_shape: Vec<usize>,
    flow_shape: Vec<usize>,
    cellprob_shape: Vec<usize>,
    mask_path: Option<String>,
    timing: Option<EvalTiming>,
    rss_current_kb: Option<u64>,
    rss_peak_kb: Option<u64>,
}

fn main() {
    cellpose::core::configure_cpu_runtime();
    let args = parse_args().unwrap_or_else(|e| {
        eprintln!("error: {e}");
        print_usage();
        std::process::exit(2);
    });

    let image_paths = collect_images(&args).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(2);
    });
    if image_paths.is_empty() {
        eprintln!("error: no images found");
        std::process::exit(2);
    }

    let load_start = std::time::Instant::now();
    let model = CellposeModel::new_with_backend(
        &args.pretrained_model,
        args.device.clone(),
        None,
        true,
        args.backend,
    )
    .unwrap_or_else(|e| {
        eprintln!("error loading model: {e}");
        std::process::exit(1);
    });
    let model_load_s = load_start.elapsed().as_secs_f64();

    if args.load_only {
        let summary = summary_from_parts(&args, &model, model_load_s, Vec::new(), 0.0);
        write_summary(&summary, args.output.as_ref());
        return;
    }

    let params = EvalParams {
        diameter: args.diameter,
        batch_size: args.batch_size,
        flow_threshold: args.flow_threshold,
        cellprob_threshold: args.cellprob_threshold,
        min_size: args.min_size,
        compute_masks: args.compute_masks,
        ..Default::default()
    };

    for _ in 0..args.warmup {
        for path in &image_paths {
            let img = io::imread(path).unwrap_or_else(|e| {
                eprintln!("error reading {}: {e}", path.display());
                std::process::exit(1);
            });
            let _ = model.eval(&img, &params).unwrap_or_else(|e| {
                eprintln!("error evaluating {}: {e}", path.display());
                std::process::exit(1);
            });
        }
    }

    let mut images = Vec::new();
    let total_start = std::time::Instant::now();
    for run_index in 0..args.runs {
        for path in &image_paths {
            let read_start = std::time::Instant::now();
            let img = io::imread(path).unwrap_or_else(|e| {
                eprintln!("error reading {}: {e}", path.display());
                std::process::exit(1);
            });
            let read_s = read_start.elapsed().as_secs_f64();

            let eval_start = std::time::Instant::now();
            let mut timing = EvalTiming::default();
            let out = if args.collect_timing {
                model
                    .eval_with_timing(&img, &params, Some(&mut timing))
                    .unwrap_or_else(|e| {
                        eprintln!("error evaluating {}: {e}", path.display());
                        std::process::exit(1);
                    })
            } else {
                model.eval(&img, &params).unwrap_or_else(|e| {
                    eprintln!("error evaluating {}: {e}", path.display());
                    std::process::exit(1);
                })
            };
            let eval_s = eval_start.elapsed().as_secs_f64();

            let cells = if args.compute_masks {
                out.masks.iter().copied().max().unwrap_or(0)
            } else {
                0
            };
            let mask_path = if args.compute_masks {
                write_mask_artifact(args.mask_output_dir.as_ref(), path, run_index, &out.masks)
                    .unwrap_or_else(|e| {
                        eprintln!("error writing mask artifact for {}: {e}", path.display());
                        std::process::exit(1);
                    })
            } else {
                None
            };
            let (rss_current_kb, rss_peak_kb) = proc_status_rss();
            images.push(ImageSummary {
                path: path.display().to_string(),
                run_index,
                read_s,
                eval_s,
                cells,
                mask_shape: out.masks.shape().to_vec(),
                flow_shape: out.flows.shape().to_vec(),
                cellprob_shape: out.cellprob.shape().to_vec(),
                mask_path,
                timing: args.collect_timing.then_some(timing),
                rss_current_kb,
                rss_peak_kb,
            });
        }
    }
    let total_eval_s = total_start.elapsed().as_secs_f64();

    let summary = summary_from_parts(&args, &model, model_load_s, images, total_eval_s);
    write_summary(&summary, args.output.as_ref());
}

fn summary_from_parts(
    args: &Args,
    model: &CellposeModel,
    model_load_s: f64,
    images: Vec<ImageSummary>,
    total_eval_s: f64,
) -> BenchmarkSummary {
    let timestamp_unix_s = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let (rss_current_kb, rss_peak_kb) = proc_status_rss();
    BenchmarkSummary {
        implementation: "cellpose-rs",
        backend: match args.backend {
            InferenceBackend::Auto => "auto",
            InferenceBackend::Candle => "candle",
            InferenceBackend::Burn => "burn",
        },
        timestamp_unix_s,
        device: args.device.to_string(),
        actual_model_device: model.net.actual_device_debug(),
        requested_dtype: format!("{:?}", model.dtype()),
        execution_dtype: format!("{:?}", model.execution_dtype()),
        cuda_compute_capability: match args.device {
            Device::Cuda(ordinal) => Device::cuda_compute_capability(ordinal),
            _ => None,
        },
        model_path: args.pretrained_model.display().to_string(),
        diameter: args.diameter,
        batch_size: args.batch_size,
        flow_threshold: args.flow_threshold,
        cellprob_threshold: args.cellprob_threshold,
        min_size: args.min_size,
        compute_masks: args.compute_masks,
        warmup_runs: args.warmup,
        measured_runs: args.runs,
        collect_timing: args.collect_timing,
        model_load_s,
        images,
        total_eval_s,
        rss_current_kb,
        rss_peak_kb,
    }
}

fn write_summary(summary: &BenchmarkSummary, output: Option<&PathBuf>) {
    let json = serde_json::to_string_pretty(summary).expect("serialize benchmark summary");
    if let Some(path) = output {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).unwrap_or_else(|e| {
                    eprintln!("error creating {}: {e}", parent.display());
                    std::process::exit(1);
                });
            }
        }
        std::fs::write(path, json).unwrap_or_else(|e| {
            eprintln!("error writing {}: {e}", path.display());
            std::process::exit(1);
        });
    } else {
        println!("{json}");
    }
}

fn collect_images(args: &Args) -> Result<Vec<PathBuf>, String> {
    if let Some(path) = &args.image_path {
        if !path.exists() {
            return Err(format!("image not found: {}", path.display()));
        }
        return Ok(vec![path.clone()]);
    }

    if let Some(path) = &args.image_list {
        let contents = std::fs::read_to_string(path)
            .map_err(|e| format!("error reading image list {}: {e}", path.display()))?;
        let mut paths = Vec::new();
        for (line_idx, line) in contents.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let image_path = PathBuf::from(line);
            if !image_path.exists() {
                return Err(format!(
                    "image list {} line {} not found: {}",
                    path.display(),
                    line_idx + 1,
                    image_path.display()
                ));
            }
            paths.push(image_path);
        }
        return Ok(paths);
    }

    let dir = args
        .dir
        .as_ref()
        .ok_or_else(|| "provide --image-path, --image-list, or --dir".to_string())?;
    io::get_image_files(dir, "_masks", None, false).map_err(|e| e.to_string())
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args {
        image_path: None,
        dir: None,
        image_list: None,
        pretrained_model: PathBuf::from(DEFAULT_MODEL_NAME),
        backend: InferenceBackend::Candle,
        device: Device::Cpu,
        diameter: None,
        batch_size: 8,
        flow_threshold: 0.4,
        cellprob_threshold: 0.0,
        min_size: 15,
        warmup: 0,
        runs: 1,
        compute_masks: true,
        collect_timing: true,
        output: None,
        mask_output_dir: None,
        load_only: false,
    };

    let mut iter = std::env::args().skip(1);
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--image-path" | "--image_path" => {
                args.image_path = Some(PathBuf::from(next_value(&mut iter, &arg)?));
            }
            "--dir" => {
                args.dir = Some(PathBuf::from(next_value(&mut iter, &arg)?));
            }
            "--image-list" | "--image_list" => {
                args.image_list = Some(PathBuf::from(next_value(&mut iter, &arg)?));
            }
            "--pretrained-model" | "--pretrained_model" => {
                args.pretrained_model = PathBuf::from(next_value(&mut iter, &arg)?);
            }
            "--backend" => {
                args.backend = parse_backend(&next_value(&mut iter, &arg)?)?;
            }
            "--device" => {
                args.device = parse_device(&next_value(&mut iter, &arg)?)?;
            }
            "--use-gpu" | "--use_gpu" => {
                args.device = Device::Cuda(0);
            }
            "--diameter" => {
                args.diameter = Some(parse_value(&next_value(&mut iter, &arg)?, &arg)?);
            }
            "--batch-size" | "--batch_size" => {
                args.batch_size = parse_value(&next_value(&mut iter, &arg)?, &arg)?;
            }
            "--flow-threshold" | "--flow_threshold" => {
                args.flow_threshold = parse_value(&next_value(&mut iter, &arg)?, &arg)?;
            }
            "--cellprob-threshold" | "--cellprob_threshold" => {
                args.cellprob_threshold = parse_value(&next_value(&mut iter, &arg)?, &arg)?;
            }
            "--min-size" | "--min_size" => {
                args.min_size = parse_value(&next_value(&mut iter, &arg)?, &arg)?;
            }
            "--warmup" => {
                args.warmup = parse_value(&next_value(&mut iter, &arg)?, &arg)?;
            }
            "--runs" => {
                args.runs = parse_value(&next_value(&mut iter, &arg)?, &arg)?;
            }
            "--flows-only" => {
                args.compute_masks = false;
            }
            "--compute-masks" | "--compute_masks" => {
                args.compute_masks = true;
            }
            "--no-timing" | "--no_timing" => {
                args.collect_timing = false;
            }
            "--output" => {
                args.output = Some(PathBuf::from(next_value(&mut iter, &arg)?));
            }
            "--mask-output-dir" | "--mask_output_dir" => {
                args.mask_output_dir = Some(PathBuf::from(next_value(&mut iter, &arg)?));
            }
            "--load-only" | "--load_only" => {
                args.load_only = true;
            }
            "--help" | "-h" => {
                print_usage();
                std::process::exit(0);
            }
            _ => return Err(format!("unknown argument: {arg}")),
        }
    }

    let input_count = args.image_path.is_some() as usize
        + args.dir.is_some() as usize
        + args.image_list.is_some() as usize;
    if input_count > 1 {
        return Err("use only one of --image-path, --image-list, or --dir".to_string());
    }
    if args.runs == 0 {
        return Err("--runs must be greater than zero".to_string());
    }
    Ok(args)
}

fn write_mask_artifact(
    output_dir: Option<&PathBuf>,
    image_path: &std::path::Path,
    run_index: usize,
    masks: &ndarray::ArrayD<i32>,
) -> Result<Option<String>, String> {
    let Some(output_dir) = output_dir else {
        return Ok(None);
    };
    std::fs::create_dir_all(output_dir)
        .map_err(|e| format!("create {}: {e}", output_dir.display()))?;
    let stem = image_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("image");
    let output_path = output_dir.join(format!("{stem}-run{run_index}-masks.npy"));
    write_npy_i32_2d(&output_path, masks)?;
    Ok(Some(output_path.display().to_string()))
}

fn write_npy_i32_2d(path: &std::path::Path, array: &ndarray::ArrayD<i32>) -> Result<(), String> {
    use std::io::Write;

    let shape = array.shape();
    if shape.len() != 2 {
        return Err(format!(
            "mask artifact writer expects a 2D array, got shape {:?}",
            shape
        ));
    }
    let (rows, cols) = (shape[0], shape[1]);
    let mut header =
        format!("{{'descr': '<i4', 'fortran_order': False, 'shape': ({rows}, {cols}), }}");
    let preamble_len = 10;
    let header_len_with_newline = header.len() + 1;
    let padding = (16 - ((preamble_len + header_len_with_newline) % 16)) % 16;
    header.extend(std::iter::repeat(' ').take(padding));
    header.push('\n');
    if header.len() > u16::MAX as usize {
        return Err(format!("npy header too large for {}", path.display()));
    }

    let mut file =
        std::fs::File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    file.write_all(b"\x93NUMPY")
        .map_err(|e| format!("write {}: {e}", path.display()))?;
    file.write_all(&[1, 0])
        .map_err(|e| format!("write {}: {e}", path.display()))?;
    file.write_all(&(header.len() as u16).to_le_bytes())
        .map_err(|e| format!("write {}: {e}", path.display()))?;
    file.write_all(header.as_bytes())
        .map_err(|e| format!("write {}: {e}", path.display()))?;
    for value in array.iter().copied() {
        file.write_all(&value.to_le_bytes())
            .map_err(|e| format!("write {}: {e}", path.display()))?;
    }
    Ok(())
}

fn next_value(iter: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, String> {
    iter.next()
        .ok_or_else(|| format!("{flag} requires a value"))
}

fn parse_value<T: std::str::FromStr>(value: &str, flag: &str) -> Result<T, String> {
    value
        .parse::<T>()
        .map_err(|_| format!("invalid value for {flag}: {value}"))
}

fn parse_backend(value: &str) -> Result<InferenceBackend, String> {
    match value {
        "auto" => Ok(InferenceBackend::Auto),
        "candle" => Ok(InferenceBackend::Candle),
        "burn" => Ok(InferenceBackend::Burn),
        _ => Err(format!("unknown backend: {value}")),
    }
}

fn parse_device(value: &str) -> Result<Device, String> {
    match value {
        "cpu" => Ok(Device::Cpu),
        "cuda" | "cuda:0" => Ok(Device::Cuda(0)),
        "metal" => Ok(Device::Metal),
        v if v.starts_with("cuda:") => {
            let ordinal = v["cuda:".len()..]
                .parse::<usize>()
                .map_err(|_| format!("invalid CUDA device: {value}"))?;
            Ok(Device::Cuda(ordinal))
        }
        _ => Err(format!("unknown device: {value}")),
    }
}

fn proc_status_rss() -> (Option<u64>, Option<u64>) {
    let status = std::fs::read_to_string("/proc/self/status").ok();
    let current = status.as_deref().and_then(|s| parse_status_kb(s, "VmRSS:"));
    let peak = status.as_deref().and_then(|s| parse_status_kb(s, "VmHWM:"));
    (current, peak)
}

fn parse_status_kb(status: &str, key: &str) -> Option<u64> {
    status.lines().find_map(|line| {
        line.strip_prefix(key)?
            .split_whitespace()
            .next()?
            .parse::<u64>()
            .ok()
    })
}

fn print_usage() {
    eprintln!(
        "usage: cargo run --release --features cuda --example inference_benchmark -- \\
         --image-path demodata/demo_images/img00.png --use-gpu --backend candle --diameter 30 \\
         --output benchmark-results/rust-candle-img00.json"
    );
    eprintln!("  optional: --no-timing to avoid profiling synchronization overhead");
}
