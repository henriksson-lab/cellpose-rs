//! Probe Candle SAM batching blockers on the active device.
//!
//! This is not an inference benchmark. It isolates the operations that decide
//! whether `Transformer::forward` can stop looping over samples.

use std::path::PathBuf;

use candle_core::{DType, Device as CandleDevice, Tensor};
use cellpose::core::Device;
use cellpose::{network, TransformerConfig};
use serde::Serialize;

#[derive(Debug)]
struct Args {
    device: Device,
    pretrained_model: PathBuf,
    batch: usize,
}

#[derive(Serialize)]
struct ProbeSummary {
    device: String,
    candle_device: String,
    batch: usize,
    abs_pos_plain_add: ProbeResult,
    abs_pos_broadcast_add: ProbeResult,
    encoder_batch_forward: ProbeResult,
}

#[derive(Serialize)]
struct ProbeResult {
    ok: bool,
    shape: Option<Vec<usize>>,
    error: Option<String>,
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

    let abs_pos_plain_add = probe_abs_pos_plain_add(&candle_device, &config, args.batch);
    let abs_pos_broadcast_add = probe_abs_pos_broadcast_add(&candle_device, &config, args.batch);
    let encoder_batch_forward =
        probe_encoder_batch_forward(&candle_device, &config, &args.pretrained_model, args.batch);

    let summary = ProbeSummary {
        device: args.device.to_string(),
        candle_device: format!("{candle_device:?}"),
        batch: args.batch,
        abs_pos_plain_add,
        abs_pos_broadcast_add,
        encoder_batch_forward,
    };

    println!(
        "{}",
        serde_json::to_string_pretty(&summary).expect("serialize probe summary")
    );
}

fn probe_abs_pos_plain_add(
    device: &CandleDevice,
    config: &TransformerConfig,
    batch: usize,
) -> ProbeResult {
    let grid = config.bsize / config.ps;
    let embed_dim = config.backbone.embed_dim();
    let xs = Tensor::zeros((batch, grid, grid, embed_dim), DType::F32, device);
    let pos = Tensor::zeros((1, grid, grid, embed_dim), DType::F32, device);
    match (xs, pos) {
        (Ok(xs), Ok(pos)) => (&xs + &pos)
            .and_then(|out| {
                out.device().synchronize()?;
                Ok(out.dims().to_vec())
            })
            .into(),
        (Err(err), _) | (_, Err(err)) => err.into(),
    }
}

fn probe_abs_pos_broadcast_add(
    device: &CandleDevice,
    config: &TransformerConfig,
    batch: usize,
) -> ProbeResult {
    let grid = config.bsize / config.ps;
    let embed_dim = config.backbone.embed_dim();
    let xs = Tensor::zeros((batch, grid, grid, embed_dim), DType::F32, device);
    let pos = Tensor::zeros((1, grid, grid, embed_dim), DType::F32, device);
    match (xs, pos) {
        (Ok(xs), Ok(pos)) => xs
            .broadcast_add(&pos)
            .and_then(|out| {
                out.device().synchronize()?;
                Ok(out.dims().to_vec())
            })
            .into(),
        (Err(err), _) | (_, Err(err)) => err.into(),
    }
}

fn probe_encoder_batch_forward(
    device: &CandleDevice,
    config: &TransformerConfig,
    pretrained_model: &PathBuf,
    batch: usize,
) -> ProbeResult {
    let model_path = if pretrained_model.exists() {
        pretrained_model.clone()
    } else {
        network::default_model_dir().join(pretrained_model)
    };
    let model = match network::load_model_with_dtype(&model_path, config, device, DType::F32) {
        Ok(model) => model,
        Err(err) => return err.into(),
    };
    let input = match Tensor::zeros((batch, 3, config.bsize, config.bsize), DType::F32, device) {
        Ok(input) => input,
        Err(err) => return err.into(),
    };
    model
        .probe_batched_encoder_forward(&input)
        .and_then(|out| {
            out.device().synchronize()?;
            Ok(out.dims().to_vec())
        })
        .into()
}

impl From<candle_core::Result<Vec<usize>>> for ProbeResult {
    fn from(result: candle_core::Result<Vec<usize>>) -> Self {
        match result {
            Ok(shape) => Self {
                ok: true,
                shape: Some(shape),
                error: None,
            },
            Err(err) => err.into(),
        }
    }
}

impl From<candle_core::Error> for ProbeResult {
    fn from(err: candle_core::Error) -> Self {
        Self {
            ok: false,
            shape: None,
            error: Some(err.to_string()),
        }
    }
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args {
        device: Device::Cpu,
        pretrained_model: PathBuf::from("cpsam"),
        batch: 2,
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

fn print_usage() {
    eprintln!(
        "usage: cargo run --release --features cuda --example candle_batch_probe -- --use-gpu --batch 2"
    );
}
