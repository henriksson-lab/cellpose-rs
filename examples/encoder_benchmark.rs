//! Isolated Cellpose-SAM encoder/forward benchmark for Candle.

use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use candle_core::{DType, Tensor};
use candle_transformers::models::segment_anything::image_encoder::{
    AttentionTiming, BlockTiming, ImageEncoderViTTiming,
};
use cellpose::core::Device;
use cellpose::{network, TransformerConfig};
use serde::Serialize;

#[derive(Debug)]
struct Args {
    device: Device,
    pretrained_model: PathBuf,
    batch: usize,
    warmup: usize,
    runs: usize,
    output: Option<PathBuf>,
}

#[derive(Serialize)]
struct EncoderBenchmarkSummary {
    implementation: &'static str,
    backend: &'static str,
    timestamp_unix_s: u64,
    device: String,
    actual_device: String,
    requested_dtype: String,
    execution_dtype: String,
    cuda_compute_capability: Option<usize>,
    model_path: String,
    batch: usize,
    bsize: usize,
    warmup_runs: usize,
    measured_runs: usize,
    model_load_s: f64,
    encoder_runs: Vec<f64>,
    forward_runs: Vec<f64>,
    encoder_sum_s: f64,
    forward_sum_s: f64,
    detailed_encoder_timing: EncoderTimingSummary,
    rss_current_kb: Option<u64>,
    rss_peak_kb: Option<u64>,
}

#[derive(Default, Serialize)]
struct EncoderTimingSummary {
    patch_embed_s: f64,
    pos_embed_s: f64,
    blocks_s: f64,
    neck_s: f64,
    total_s: f64,
    block_count: usize,
    block_total_s: f64,
    block_attention_s: f64,
    block_norm2_mlp_s: f64,
    block_norm2_s: f64,
    block_mlp_lin1_s: f64,
    block_mlp_lin1_matmul_s: f64,
    block_mlp_lin1_bias_s: f64,
    block_mlp_activation_s: f64,
    block_mlp_lin2_s: f64,
    block_mlp_lin2_matmul_s: f64,
    block_mlp_lin2_bias_s: f64,
    block_mlp_residual_s: f64,
    attention_qkv_s: f64,
    attention_qkv_matmul_s: f64,
    attention_qkv_bias_s: f64,
    attention_qk_matmul_s: f64,
    attention_rel_pos_s: f64,
    attention_softmax_s: f64,
    attention_av_matmul_s: f64,
    attention_proj_s: f64,
    attention_proj_matmul_s: f64,
    attention_proj_bias_s: f64,
    slowest_blocks: Vec<BlockTimingSummary>,
}

#[derive(Default, Serialize)]
struct BlockTimingSummary {
    block_index: usize,
    total_s: f64,
    attention_s: f64,
    norm2_mlp_s: f64,
    norm2_s: f64,
    mlp_lin1_s: f64,
    mlp_lin1_matmul_s: f64,
    mlp_lin1_bias_s: f64,
    mlp_activation_s: f64,
    mlp_lin2_s: f64,
    mlp_lin2_matmul_s: f64,
    mlp_lin2_bias_s: f64,
    mlp_residual_s: f64,
    rel_pos_s: f64,
    softmax_s: f64,
}

fn main() {
    let args = parse_args().unwrap_or_else(|e| {
        eprintln!("error: {e}");
        print_usage();
        std::process::exit(2);
    });

    let candle_device = args.device.try_to_candle().unwrap_or_else(|e| {
        eprintln!("error initializing device: {e}");
        std::process::exit(1);
    });
    let config = TransformerConfig::default();
    let model_path = if args.pretrained_model.exists() {
        args.pretrained_model.clone()
    } else {
        network::default_model_dir().join(&args.pretrained_model)
    };

    let load_start = std::time::Instant::now();
    let model = network::load_model_with_dtype(&model_path, &config, &candle_device, DType::F32)
        .unwrap_or_else(|e| {
            eprintln!("error loading model: {e}");
            std::process::exit(1);
        });
    let model_load_s = load_start.elapsed().as_secs_f64();

    let input = Tensor::zeros(
        (args.batch, 3, config.bsize, config.bsize),
        model.execution_dtype(),
        model.device(),
    )
    .unwrap_or_else(|e| {
        eprintln!("error creating input: {e}");
        std::process::exit(1);
    });

    for _ in 0..args.warmup {
        let enc = model
            .probe_batched_encoder_forward(&input)
            .unwrap_or_else(|e| {
                eprintln!("error running encoder warmup: {e}");
                std::process::exit(1);
            });
        enc.device().synchronize().unwrap_or_else(|e| {
            eprintln!("error synchronizing encoder warmup: {e}");
            std::process::exit(1);
        });
        let (pred, style) = model.forward(&input).unwrap_or_else(|e| {
            eprintln!("error running forward warmup: {e}");
            std::process::exit(1);
        });
        pred.device().synchronize().unwrap_or_else(|e| {
            eprintln!("error synchronizing forward warmup: {e}");
            std::process::exit(1);
        });
        style.device().synchronize().unwrap_or_else(|e| {
            eprintln!("error synchronizing style warmup: {e}");
            std::process::exit(1);
        });
    }

    let mut encoder_runs = Vec::with_capacity(args.runs);
    let mut forward_runs = Vec::with_capacity(args.runs);
    for _ in 0..args.runs {
        let t0 = std::time::Instant::now();
        let enc = model
            .probe_batched_encoder_forward(&input)
            .unwrap_or_else(|e| {
                eprintln!("error running encoder: {e}");
                std::process::exit(1);
            });
        enc.device().synchronize().unwrap_or_else(|e| {
            eprintln!("error synchronizing encoder: {e}");
            std::process::exit(1);
        });
        encoder_runs.push(t0.elapsed().as_secs_f64());

        let t0 = std::time::Instant::now();
        let (pred, style) = model.forward(&input).unwrap_or_else(|e| {
            eprintln!("error running forward: {e}");
            std::process::exit(1);
        });
        pred.device().synchronize().unwrap_or_else(|e| {
            eprintln!("error synchronizing forward: {e}");
            std::process::exit(1);
        });
        style.device().synchronize().unwrap_or_else(|e| {
            eprintln!("error synchronizing style: {e}");
            std::process::exit(1);
        });
        forward_runs.push(t0.elapsed().as_secs_f64());
    }

    let mut detailed = ImageEncoderViTTiming::default();
    let enc = model
        .probe_batched_encoder_forward_with_timing(&input, &mut detailed)
        .unwrap_or_else(|e| {
            eprintln!("error running detailed encoder benchmark: {e}");
            std::process::exit(1);
        });
    enc.device().synchronize().unwrap_or_else(|e| {
        eprintln!("error synchronizing detailed encoder benchmark: {e}");
        std::process::exit(1);
    });

    let (rss_current_kb, rss_peak_kb) = proc_status_rss();
    let summary = EncoderBenchmarkSummary {
        implementation: "cellpose-rs",
        backend: "candle",
        timestamp_unix_s: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0),
        device: args.device.to_string(),
        actual_device: format!("{:?}", model.device()),
        requested_dtype: "F32".to_string(),
        execution_dtype: format!("{:?}", model.execution_dtype()),
        cuda_compute_capability: match args.device {
            Device::Cuda(ordinal) => Device::cuda_compute_capability(ordinal),
            _ => None,
        },
        model_path: model_path.display().to_string(),
        batch: args.batch,
        bsize: config.bsize,
        warmup_runs: args.warmup,
        measured_runs: args.runs,
        model_load_s,
        encoder_sum_s: encoder_runs.iter().sum(),
        forward_sum_s: forward_runs.iter().sum(),
        encoder_runs,
        forward_runs,
        detailed_encoder_timing: summarize_encoder_timing(&detailed),
        rss_current_kb,
        rss_peak_kb,
    };
    write_summary(&summary, args.output.as_ref());
}

fn summarize_encoder_timing(timing: &ImageEncoderViTTiming) -> EncoderTimingSummary {
    let block_total_s = timing.blocks.iter().map(|b| b.total_s).sum();
    let block_attention_s = timing.blocks.iter().map(|b| b.attention_s).sum();
    let block_norm2_mlp_s = timing.blocks.iter().map(|b| b.norm2_mlp_s).sum();
    let block_norm2_s = timing.blocks.iter().map(|b| b.norm2_s).sum();
    let block_mlp_lin1_s = timing.blocks.iter().map(|b| b.mlp_lin1_s).sum();
    let block_mlp_lin1_matmul_s = timing.blocks.iter().map(|b| b.mlp_lin1_matmul_s).sum();
    let block_mlp_lin1_bias_s = timing.blocks.iter().map(|b| b.mlp_lin1_bias_s).sum();
    let block_mlp_activation_s = timing.blocks.iter().map(|b| b.mlp_activation_s).sum();
    let block_mlp_lin2_s = timing.blocks.iter().map(|b| b.mlp_lin2_s).sum();
    let block_mlp_lin2_matmul_s = timing.blocks.iter().map(|b| b.mlp_lin2_matmul_s).sum();
    let block_mlp_lin2_bias_s = timing.blocks.iter().map(|b| b.mlp_lin2_bias_s).sum();
    let block_mlp_residual_s = timing.blocks.iter().map(|b| b.mlp_residual_s).sum();
    let attention_qkv_s = timing.blocks.iter().map(|b| b.attention.qkv_s).sum();
    let attention_qkv_matmul_s = timing.blocks.iter().map(|b| b.attention.qkv_matmul_s).sum();
    let attention_qkv_bias_s = timing.blocks.iter().map(|b| b.attention.qkv_bias_s).sum();
    let attention_qk_matmul_s = timing.blocks.iter().map(|b| b.attention.qk_matmul_s).sum();
    let attention_rel_pos_s = timing.blocks.iter().map(|b| b.attention.rel_pos_s).sum();
    let attention_softmax_s = timing.blocks.iter().map(|b| b.attention.softmax_s).sum();
    let attention_av_matmul_s = timing.blocks.iter().map(|b| b.attention.av_matmul_s).sum();
    let attention_proj_s = timing.blocks.iter().map(|b| b.attention.proj_s).sum();
    let attention_proj_matmul_s = timing
        .blocks
        .iter()
        .map(|b| b.attention.proj_matmul_s)
        .sum();
    let attention_proj_bias_s = timing.blocks.iter().map(|b| b.attention.proj_bias_s).sum();
    let mut slowest_blocks: Vec<_> = timing
        .blocks
        .iter()
        .enumerate()
        .map(|(block_index, block)| summarize_block_timing(block_index, block))
        .collect();
    slowest_blocks.sort_by(|a, b| {
        b.total_s
            .partial_cmp(&a.total_s)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    slowest_blocks.truncate(5);

    EncoderTimingSummary {
        patch_embed_s: timing.patch_embed_s,
        pos_embed_s: timing.pos_embed_s,
        blocks_s: timing.blocks_s,
        neck_s: timing.neck_s,
        total_s: timing.total_s,
        block_count: timing.blocks.len(),
        block_total_s,
        block_attention_s,
        block_norm2_mlp_s,
        block_norm2_s,
        block_mlp_lin1_s,
        block_mlp_lin1_matmul_s,
        block_mlp_lin1_bias_s,
        block_mlp_activation_s,
        block_mlp_lin2_s,
        block_mlp_lin2_matmul_s,
        block_mlp_lin2_bias_s,
        block_mlp_residual_s,
        attention_qkv_s,
        attention_qkv_matmul_s,
        attention_qkv_bias_s,
        attention_qk_matmul_s,
        attention_rel_pos_s,
        attention_softmax_s,
        attention_av_matmul_s,
        attention_proj_s,
        attention_proj_matmul_s,
        attention_proj_bias_s,
        slowest_blocks,
    }
}

fn summarize_block_timing(block_index: usize, block: &BlockTiming) -> BlockTimingSummary {
    let AttentionTiming {
        rel_pos_s,
        softmax_s,
        ..
    } = block.attention;
    BlockTimingSummary {
        block_index,
        total_s: block.total_s,
        attention_s: block.attention_s,
        norm2_mlp_s: block.norm2_mlp_s,
        norm2_s: block.norm2_s,
        mlp_lin1_s: block.mlp_lin1_s,
        mlp_lin1_matmul_s: block.mlp_lin1_matmul_s,
        mlp_lin1_bias_s: block.mlp_lin1_bias_s,
        mlp_activation_s: block.mlp_activation_s,
        mlp_lin2_s: block.mlp_lin2_s,
        mlp_lin2_matmul_s: block.mlp_lin2_matmul_s,
        mlp_lin2_bias_s: block.mlp_lin2_bias_s,
        mlp_residual_s: block.mlp_residual_s,
        rel_pos_s,
        softmax_s,
    }
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args {
        device: Device::Cpu,
        pretrained_model: PathBuf::from("cpsam"),
        batch: 8,
        warmup: 1,
        runs: 5,
        output: None,
    };

    let mut iter = std::env::args().skip(1);
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--device" => args.device = parse_device(&next_value(&mut iter, &arg)?)?,
            "--use-gpu" | "--use_gpu" => args.device = Device::Cuda(0),
            "--pretrained-model" | "--pretrained_model" => {
                args.pretrained_model = PathBuf::from(next_value(&mut iter, &arg)?);
            }
            "--batch" => args.batch = parse_value(&next_value(&mut iter, &arg)?, &arg)?,
            "--warmup" => args.warmup = parse_value(&next_value(&mut iter, &arg)?, &arg)?,
            "--runs" => args.runs = parse_value(&next_value(&mut iter, &arg)?, &arg)?,
            "--output" => args.output = Some(PathBuf::from(next_value(&mut iter, &arg)?)),
            "--help" | "-h" => {
                print_usage();
                std::process::exit(0);
            }
            _ => return Err(format!("unknown argument: {arg}")),
        }
    }

    if args.batch == 0 {
        return Err("--batch must be greater than zero".to_string());
    }
    if args.runs == 0 {
        return Err("--runs must be greater than zero".to_string());
    }
    Ok(args)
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

fn write_summary(summary: &EncoderBenchmarkSummary, output: Option<&PathBuf>) {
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
        "usage: cargo run --release --features cuda --example encoder_benchmark -- --use-gpu --batch 8 --warmup 2 --runs 5"
    );
}
