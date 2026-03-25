use clap::Parser;

#[derive(Parser, Debug)]
#[command(name = "cellpose", version, about = "Cell and nucleus segmentation")]
struct Cli {
    /// Use GPU if available
    #[arg(long)]
    use_gpu: bool,

    /// Which GPU device to use
    #[arg(long, default_value_t = 0)]
    gpu_device: usize,

    /// Folder containing data to run or train on
    #[arg(long)]
    dir: Option<String>,

    /// Single image path
    #[arg(long)]
    image_path: Option<String>,

    /// Pretrained model to use
    #[arg(long, default_value = "cpsam")]
    pretrained_model: String,

    /// Cell diameter (pixels). 0 = auto-estimate
    #[arg(long)]
    diameter: Option<f32>,

    /// Disable image normalization
    #[arg(long)]
    no_norm: bool,

    /// Process as 3D stack
    #[arg(long)]
    do_3d: bool,

    /// Flow error threshold (default 0.4)
    #[arg(long, default_value_t = 0.4)]
    flow_threshold: f32,

    /// Cell probability threshold (default 0.0)
    #[arg(long, default_value_t = 0.0)]
    cellprob_threshold: f32,

    /// Minimum mask size in pixels
    #[arg(long, default_value_t = 15)]
    min_size: i32,

    /// Save masks as PNG
    #[arg(long)]
    save_png: bool,

    /// Save masks as TIF
    #[arg(long)]
    save_tif: bool,

    /// Output directory
    #[arg(long)]
    savedir: Option<String>,

    /// Train mode
    #[arg(long)]
    train: bool,

    /// Show verbose output
    #[arg(long)]
    verbose: bool,
}

fn main() {
    let cli = Cli::parse();
    env_logger::init();
    log::info!("cellpose-rs v{}", env!("CARGO_PKG_VERSION"));

    if cli.dir.is_none() && cli.image_path.is_none() {
        eprintln!("Error: provide --dir or --image_path");
        std::process::exit(1);
    }

    // TODO: implement inference and training pipelines
    eprintln!("cellpose-rs: inference pipeline not yet implemented");
}
