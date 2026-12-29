//! CellposeModel — main public API for cell segmentation.
//!
//! Port of cellpose/models.py

use std::path::{Path, PathBuf};
use std::time::Instant;

use ndarray::{s, Array2, Array3, Array4, ArrayD, IxDyn};
use serde::Serialize;

#[cfg(feature = "burn")]
use crate::burn_backend::{BurnCpdinoModel, BurnCpsamModel};
use crate::core::{self, InferenceBatchOutput, InferenceNetwork, ProgressFn, RunNetTiming};
use crate::cpdino::CpDinoTransformer;
use crate::dynamics;
use crate::error::{CellposeError, Result};
use crate::network::{ModelFamily, Transformer, TransformerConfig};
use crate::plot;
use crate::transforms::{self, NormalizeParams};
use crate::utils;

/// Built-in CP4 model names accepted by the Python API.
pub const MODEL_NAMES: &[&str] = &["cpsam_v2", "cpdino", "cpdino-vitb", "cpsam"];

/// Default built-in Cellpose model name.
pub const DEFAULT_MODEL_NAME: &str = "cpsam_v2";

/// Name of the GUI/CLI user-model list file in the Cellpose model directory.
pub const MODEL_LIST_FILENAME: &str = "gui_models.txt";

/// Python `CellposeModel` defaults to `use_bfloat16=True`.
pub const DEFAULT_USE_BFLOAT16: bool = true;

/// Inference backend selection.
///
/// `Auto` currently resolves to Candle. `Burn` selects the feature-gated Burn
/// prototype when compiled with an executable Burn backend feature.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum InferenceBackend {
    Auto,
    Candle,
    Burn,
}

impl Default for InferenceBackend {
    fn default() -> Self {
        Self::Auto
    }
}

impl InferenceBackend {
    pub fn resolve(self) -> Result<Self> {
        match self {
            Self::Auto | Self::Candle => Ok(Self::Candle),
            Self::Burn => {
                #[cfg(feature = "burn")]
                {
                    Ok(Self::Burn)
                }
                #[cfg(not(feature = "burn"))]
                {
                    Err(burn_backend_unavailable())
                }
            }
        }
    }
}

#[cfg(not(feature = "burn"))]
fn burn_backend_unavailable() -> CellposeError {
    #[cfg(feature = "burn")]
    {
        crate::burn_backend::unsupported_backend_error()
    }
    #[cfg(not(feature = "burn"))]
    {
        CellposeError::Model(
            "Burn backend was not compiled; rebuild with --features burn".to_string(),
        )
    }
}

/// Constructor options mirroring Python `CellposeModel.__init__` kwargs.
#[derive(Clone, Debug)]
pub struct CellposeModelOptions {
    /// Python `gpu`; ignored when `device` is set.
    pub gpu: bool,
    /// Python `pretrained_model`; `None` matches Python's error for scratch training.
    pub pretrained_model: Option<PathBuf>,
    /// Deprecated Python kwarg accepted for parity and ignored in Cellpose v4.
    pub model_type: Option<String>,
    /// Deprecated Python kwarg accepted for parity and ignored in Cellpose v4.
    pub diam_mean: Option<f32>,
    /// Python `device`; overrides `gpu` when present.
    pub device: Option<core::Device>,
    /// Deprecated Python kwarg accepted for parity and ignored in Cellpose v4.
    pub nchan: Option<usize>,
    /// Python `use_bfloat16`; requests BF16 weights by default.
    pub use_bfloat16: bool,
    /// Rust backend selector. `Auto` currently resolves to Candle.
    pub backend: InferenceBackend,
    /// Rust-only override for the transformer shape defaults.
    pub config: Option<TransformerConfig>,
}

impl Default for CellposeModelOptions {
    fn default() -> Self {
        Self {
            gpu: false,
            pretrained_model: Some(PathBuf::from(DEFAULT_MODEL_NAME)),
            model_type: None,
            diam_mean: None,
            device: None,
            nchan: None,
            use_bfloat16: DEFAULT_USE_BFLOAT16,
            backend: InferenceBackend::Auto,
            config: None,
        }
    }
}

/// Output from segmentation: masks, flows, and styles.
pub struct EvalOutput {
    /// Labeled segmentation masks. 0 = background, 1+ = cell labels.
    /// Shape: (Ly, Lx) for 2D, (Lz, Ly, Lx) for 3D.
    pub masks: ArrayD<i32>,
    /// Flow field: (2, Ly, Lx) for 2D, (3, Lz, Ly, Lx) for 3D.
    pub flows: ArrayD<f32>,
    /// RGB/HSV flow visualization corresponding to Python `flows[0]`.
    pub flow_rgb: ArrayD<u8>,
    /// Cell probability map.
    pub cellprob: ArrayD<f32>,
    /// Style vector after Python-style `squeeze`.
    pub styles: ArrayD<f32>,
}

/// Optional timing counters for 2D `CellposeModel::eval`.
#[derive(Clone, Debug, Default, Serialize)]
pub struct EvalTiming {
    pub total_s: f64,
    pub convert_s: f64,
    pub normalize_s: f64,
    pub stack_s: f64,
    pub run_net_s: f64,
    pub extract_output_s: f64,
    pub resample_s: f64,
    pub dynamics_s: f64,
    pub dynamics_detail: dynamics::ComputeMasksTiming,
    pub cleanup_s: f64,
    pub flow_rgb_s: f64,
    pub run_net: core::RunNetTiming,
}

/// Borrowed view of the Python `flows` return value.
///
/// Python `CellposeModel.eval` returns `(masks, flows, styles)`, where
/// `flows[0]` is flow RGB, `flows[1]` is dP, `flows[2]` is cell probability,
/// matching the current Python return structure.
pub struct PythonEvalFlows<'a> {
    pub flow_rgb: &'a ArrayD<u8>,
    pub d_p: &'a ArrayD<f32>,
    pub cellprob: &'a ArrayD<f32>,
}

/// One entry from Python's `flows` list returned by `CellposeModel.eval`.
pub enum PythonEvalFlow<'a> {
    FlowRgb(&'a ArrayD<u8>),
    Dp(&'a ArrayD<f32>),
    Cellprob(&'a ArrayD<f32>),
}

impl<'a> PythonEvalFlows<'a> {
    /// Borrow the Python-compatible `flows` list shape:
    /// `[flow_rgb, dP, cellprob]`.
    pub fn as_python_list(&self) -> [PythonEvalFlow<'a>; 3] {
        [
            PythonEvalFlow::FlowRgb(self.flow_rgb),
            PythonEvalFlow::Dp(self.d_p),
            PythonEvalFlow::Cellprob(self.cellprob),
        ]
    }
}

/// Borrowed view of Python's list-input `eval` return:
/// `(masks, flows, styles)`, where each field is a list ordered by image.
pub struct PythonEvalBatch<'a> {
    pub masks: Vec<&'a ArrayD<i32>>,
    pub flows: Vec<PythonEvalFlows<'a>>,
    pub styles: Vec<&'a ArrayD<f32>>,
}

impl EvalOutput {
    /// Return data in the same logical grouping as Python `eval`:
    /// `(masks, flows, styles)`.
    pub fn as_python_eval(&self) -> (&ArrayD<i32>, PythonEvalFlows<'_>, &ArrayD<f32>) {
        (
            &self.masks,
            PythonEvalFlows {
                flow_rgb: &self.flow_rgb,
                d_p: &self.flows,
                cellprob: &self.cellprob,
            },
            &self.styles,
        )
    }
}

/// Return a batch of `EvalOutput` values in Python's list-input grouping:
/// `(masks, flows, styles)` with one list entry per image.
pub fn as_python_eval_batch(outputs: &[EvalOutput]) -> PythonEvalBatch<'_> {
    PythonEvalBatch {
        masks: outputs.iter().map(|out| &out.masks).collect(),
        flows: outputs
            .iter()
            .map(|out| PythonEvalFlows {
                flow_rgb: &out.flow_rgb,
                d_p: &out.flows,
                cellprob: &out.cellprob,
            })
            .collect(),
        styles: outputs.iter().map(|out| &out.styles).collect(),
    }
}

/// Rust snake_case equivalent of Python `model_path`.
pub fn model_path(model_type: &str, _model_index: usize) -> Result<PathBuf> {
    cache_model_path(model_type)
}

/// Rust snake_case equivalent of Python `cache_CPSAM_model_path`.
pub fn cache_cpsam_model_path() -> Result<PathBuf> {
    cache_model_path("cpsam")
}

/// Cache the current default built-in model.
pub fn cache_default_model_path() -> Result<PathBuf> {
    cache_model_path(DEFAULT_MODEL_NAME)
}

/// Rust snake_case equivalent of upstream Python `cache_model_path`.
pub fn cache_model_path(model_name: &str) -> Result<PathBuf> {
    let family = ModelFamily::from_model_name(model_name)
        .ok_or_else(|| CellposeError::Model(format!("model file not recognized: {model_name}")))?;
    let canonical = family.canonical_model_name();
    let model_dir = crate::network::default_model_dir();
    std::fs::create_dir_all(&model_dir)?;
    let cached_file = crate::network::model_path_for_name(canonical);
    if cached_file.exists() {
        return Ok(cached_file);
    }

    crate::network::download_model_named(canonical, false).map_err(|e| {
        CellposeError::Io(std::io::Error::new(
            std::io::ErrorKind::Other,
            e.to_string(),
        ))
    })
}

/// Return the path to Python's `MODEL_LIST_PATH` equivalent.
pub fn model_list_path() -> PathBuf {
    crate::network::default_model_dir().join(MODEL_LIST_FILENAME)
}

/// Rust snake_case equivalent of Python `get_user_models`.
pub fn get_user_models() -> Result<Vec<String>> {
    let path = model_list_path();
    if !path.exists() {
        return Ok(Vec::new());
    }

    let contents = std::fs::read_to_string(path)?;
    Ok(contents
        .lines()
        .map(str::trim_end)
        .map(ToOwned::to_owned)
        .collect())
}

fn resolve_pretrained_model_path(pretrained_model: &Path) -> Result<PathBuf> {
    if pretrained_model.exists() {
        return Ok(pretrained_model.to_path_buf());
    }

    let model_name = pretrained_model.to_string_lossy();
    let model_name = model_name.as_ref();
    let model_family = ModelFamily::from_model_name(model_name);
    let user_models = get_user_models()?;

    if model_family.is_some() {
        return cache_model_path(model_name);
    } else if user_models.iter().any(|name| name == model_name) {
        let resolved = crate::network::default_model_dir().join(model_name);
        if resolved.exists() {
            Ok(resolved)
        } else {
            Err(CellposeError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("model file not recognized: {}", resolved.display()),
            )))
        }
    } else {
        log::warn!(
            "pretrained model {} not found, using default model {DEFAULT_MODEL_NAME}",
            pretrained_model.display()
        );
        cache_model_path(DEFAULT_MODEL_NAME)
    }
}

/// Concrete network implementation selected for inference.
pub enum CellposeNetwork {
    Candle(Transformer),
    CandleDino(CpDinoTransformer),
    #[cfg(feature = "burn")]
    Burn(BurnCpsamModel),
    #[cfg(feature = "burn")]
    BurnDino(BurnCpdinoModel),
}

impl CellposeNetwork {
    fn dtype(&self) -> candle_core::DType {
        match self {
            Self::Candle(net) => net.dtype(),
            Self::CandleDino(net) => net.dtype(),
            #[cfg(feature = "burn")]
            Self::Burn(_) | Self::BurnDino(_) => candle_core::DType::F32,
        }
    }

    fn execution_dtype(&self) -> candle_core::DType {
        match self {
            Self::Candle(net) => net.execution_dtype(),
            Self::CandleDino(net) => net.dtype(),
            #[cfg(feature = "burn")]
            Self::Burn(_) | Self::BurnDino(_) => candle_core::DType::F32,
        }
    }

    pub fn actual_device_debug(&self) -> String {
        match self {
            Self::Candle(net) => format!("{:?}", net.device()),
            Self::CandleDino(net) => format!("{:?}", net.device()),
            #[cfg(feature = "burn")]
            Self::Burn(_) | Self::BurnDino(_) => {
                #[cfg(feature = "burn-cuda")]
                {
                    let ordinal = match self {
                        Self::Burn(net) => net.device_ordinal,
                        Self::BurnDino(net) => net.device_ordinal,
                        Self::Candle(_) | Self::CandleDino(_) => 0,
                    };
                    format!("BurnCuda({ordinal})")
                }
                #[cfg(all(feature = "burn-flex", not(feature = "burn-cuda")))]
                {
                    "BurnFlex(Cpu)".to_string()
                }
                #[cfg(not(any(feature = "burn-flex", feature = "burn-cuda")))]
                {
                    "Burn(unsupported-forward)".to_string()
                }
            }
        }
    }

    pub fn device(&self) -> &candle_core::Device {
        match self {
            Self::Candle(net) => net.device(),
            Self::CandleDino(net) => net.device(),
            #[cfg(feature = "burn")]
            Self::Burn(_) | Self::BurnDino(_) => {
                panic!("Burn backend does not expose a Candle device")
            }
        }
    }

    fn as_candle(&self) -> Result<&Transformer> {
        match self {
            Self::Candle(net) => Ok(net),
            Self::CandleDino(_) => Err(CellposeError::Model(
                "this evaluation mode does not support CPDINO models".to_string(),
            )),
            #[cfg(feature = "burn")]
            Self::Burn(_) | Self::BurnDino(_) => Err(CellposeError::Model(
                "this evaluation mode still requires the Candle backend".to_string(),
            )),
        }
    }
}

impl InferenceNetwork for CellposeNetwork {
    fn output_channels(&self) -> usize {
        match self {
            Self::Candle(net) => net.output_channels(),
            Self::CandleDino(net) => net.output_channels(),
            #[cfg(feature = "burn")]
            Self::Burn(net) => net.output_channels(),
            #[cfg(feature = "burn")]
            Self::BurnDino(net) => net.output_channels(),
        }
    }

    fn forward_tiles(
        &self,
        tiles: &Array4<f32>,
        timing: Option<&mut RunNetTiming>,
    ) -> Result<InferenceBatchOutput> {
        match self {
            Self::Candle(net) => net.forward_tiles(tiles, timing),
            Self::CandleDino(net) => net.forward_tiles(tiles, timing),
            #[cfg(feature = "burn")]
            Self::Burn(net) => net.forward_tiles(tiles, timing),
            #[cfg(feature = "burn")]
            Self::BurnDino(net) => net.forward_tiles(tiles, timing),
        }
    }

    fn forward_tile_predictions(
        &self,
        tiles: &Array4<f32>,
        timing: Option<&mut RunNetTiming>,
    ) -> Result<Array4<f32>> {
        match self {
            Self::Candle(net) => net.forward_tile_predictions(tiles, timing),
            Self::CandleDino(net) => net.forward_tile_predictions(tiles, timing),
            #[cfg(feature = "burn")]
            Self::Burn(net) => net.forward_tile_predictions(tiles, timing),
            #[cfg(feature = "burn")]
            Self::BurnDino(net) => net.forward_tile_predictions(tiles, timing),
        }
    }
}

/// Main Cellpose model for cell/nucleus segmentation.
pub struct CellposeModel {
    /// The underlying CP4 transformer-family network.
    pub net: CellposeNetwork,
    /// Compute device.
    pub device: core::Device,
    /// Whether the selected device is an accelerator, matching Python `self.gpu`.
    pub gpu: bool,
    /// Resolved pretrained model path/name, matching Python `self.pretrained_model`.
    pub pretrained_model: PathBuf,
    /// CP4 model family inferred from the checkpoint.
    pub model_family: ModelFamily,
    /// Default cell diameter for rescaling.
    pub diam_mean: f32,
    /// Whether bfloat16 inference was requested, matching Python's constructor flag.
    pub use_bfloat16: bool,
    /// Resolved inference backend.
    pub backend: InferenceBackend,
}

impl CellposeModel {
    /// Create a new CellposeModel from Python-style constructor options.
    pub fn from_options(options: CellposeModelOptions) -> Result<Self> {
        let pretrained_model = options.pretrained_model.ok_or_else(|| {
            CellposeError::Model(
                "Must specify a pretrained model, training from scratch is not implemented"
                    .to_string(),
            )
        })?;
        let device = options.device.unwrap_or_else(|| {
            if options.gpu {
                core::Device::auto()
            } else {
                core::Device::Cpu
            }
        });

        Self::new_with_backend(
            &pretrained_model,
            device,
            options.config,
            options.use_bfloat16,
            options.backend,
        )
    }

    /// Create a new CellposeModel with Python's default pretrained model.
    pub fn new_default(device: core::Device, config: Option<TransformerConfig>) -> Result<Self> {
        Self::new(Path::new(DEFAULT_MODEL_NAME), device, config)
    }

    /// Create a new CellposeModel from a pretrained safetensors file.
    ///
    /// # Arguments
    /// * `model_path` - Path to safetensors weight file
    /// * `device` - Compute device (CPU, CUDA, Metal)
    /// * `config` - Optional transformer config (defaults to ViT-L, ps=8, nout=3)
    pub fn new(
        model_path: &Path,
        device: core::Device,
        config: Option<TransformerConfig>,
    ) -> Result<Self> {
        Self::new_with_dtype(model_path, device, config, DEFAULT_USE_BFLOAT16)
    }

    /// Create a new CellposeModel with Python-compatible optional bfloat16 inference.
    pub fn new_with_dtype(
        model_path: &Path,
        device: core::Device,
        config: Option<TransformerConfig>,
        use_bfloat16: bool,
    ) -> Result<Self> {
        Self::new_with_backend(
            model_path,
            device,
            config,
            use_bfloat16,
            InferenceBackend::Candle,
        )
    }

    /// Create a CellposeModel with explicit backend selection.
    pub fn new_with_backend(
        model_path: &Path,
        device: core::Device,
        config: Option<TransformerConfig>,
        use_bfloat16: bool,
        backend: InferenceBackend,
    ) -> Result<Self> {
        let backend = backend.resolve()?;
        let config = config.unwrap_or_default();
        let model_path = resolve_pretrained_model_path(model_path)?;
        let model_family = crate::network::inspect_checkpoint_model_family(&model_path)
            .map_err(|e| CellposeError::Model(format!("Failed to inspect model family: {}", e)))?;

        let (net, diam_mean) = match backend {
            InferenceBackend::Candle => {
                let candle_device = device.try_to_candle()?;
                if model_family.is_dino() {
                    let net =
                        CpDinoTransformer::load(&model_path, model_family, config, &candle_device)
                            .map_err(|e| {
                                CellposeError::Model(format!("Failed to load model: {}", e))
                            })?;
                    let diam_mean = net.diam_mean;
                    (CellposeNetwork::CandleDino(net), diam_mean)
                } else {
                    let dtype = if use_bfloat16 && device.supports_bfloat16() {
                        candle_core::DType::BF16
                    } else {
                        candle_core::DType::F32
                    };
                    let net = crate::network::load_model_with_dtype(
                        &model_path,
                        &config,
                        &candle_device,
                        dtype,
                    )
                    .map_err(|e| CellposeError::Model(format!("Failed to load model: {}", e)))?;
                    let diam_mean = net.diam_mean;
                    (CellposeNetwork::Candle(net), diam_mean)
                }
            }
            InferenceBackend::Burn => {
                #[cfg(feature = "burn")]
                {
                    if model_family.is_dino() {
                        let mut net =
                            BurnCpdinoModel::new(&model_path, model_family, config.clone())
                                .map_err(|e| {
                                    CellposeError::Model(format!(
                                        "Failed to load Burn CPDINO model: {}",
                                        e
                                    ))
                                })?;
                        if let core::Device::Cuda(ordinal) = device {
                            net.device_ordinal = ordinal;
                        }
                        let diam_mean = net
                            .weights
                            .tensor("diam_mean")
                            .and_then(|tensor| tensor.data.first().copied())
                            .unwrap_or(30.0);
                        (CellposeNetwork::BurnDino(net), diam_mean)
                    } else {
                        let mut net =
                            crate::burn_backend::load_cpsam_model(&model_path, config.clone())
                                .map_err(|e| {
                                    CellposeError::Model(format!(
                                        "Failed to load Burn model: {}",
                                        e
                                    ))
                                })?;
                        if let core::Device::Cuda(ordinal) = device {
                            net.device_ordinal = ordinal;
                        }
                        let diam_mean = net
                            .weights
                            .tensor("diam_mean")
                            .and_then(|tensor| tensor.data.first().copied())
                            .unwrap_or(30.0);
                        (CellposeNetwork::Burn(net), diam_mean)
                    }
                }
                #[cfg(not(feature = "burn"))]
                {
                    return Err(burn_backend_unavailable());
                }
            }
            InferenceBackend::Auto => unreachable!("backend.resolve() should remove Auto"),
        };

        Ok(Self {
            net,
            gpu: device != core::Device::Cpu,
            device,
            pretrained_model: model_path,
            model_family,
            diam_mean,
            use_bfloat16,
            backend,
        })
    }

    /// Dtype requested by the constructor, before backend-specific fallback.
    pub fn dtype(&self) -> candle_core::DType {
        self.net.dtype()
    }

    /// Dtype Candle actually uses for inference.
    pub fn execution_dtype(&self) -> candle_core::DType {
        self.net.execution_dtype()
    }

    /// Create a CellposeModel from an already-loaded Transformer.
    pub fn from_transformer(net: Transformer, device: core::Device) -> Self {
        let diam_mean = net.diam_mean;
        let use_bfloat16 = net.dtype() == candle_core::DType::BF16;
        Self {
            net: CellposeNetwork::Candle(net),
            gpu: device != core::Device::Cpu,
            device,
            pretrained_model: PathBuf::new(),
            model_family: ModelFamily::Cpsam,
            diam_mean,
            use_bfloat16,
            backend: InferenceBackend::Candle,
        }
    }

    /// Run segmentation on a single 2D image.
    ///
    /// # Arguments
    /// * `img` - Input image as dynamic array (H,W), (H,W,C), or (C,H,W)
    /// * `params` - Segmentation parameters
    ///
    /// # Returns
    /// * `EvalOutput` with masks, flows, cellprob, and styles.
    pub fn eval(&self, img: &ArrayD<f32>, params: &EvalParams) -> Result<EvalOutput> {
        self.eval_with_timing(img, params, None)
    }

    /// Evaluate an image and return only the instance masks.
    ///
    /// The 2-D path avoids style downloads and flow visualization, which are
    /// unused by segmentation-only callers. Other evaluation modes retain the
    /// full compatibility path and discard its auxiliary output.
    pub fn eval_masks(&self, img: &ArrayD<f32>, params: &EvalParams) -> Result<ArrayD<i32>> {
        self.eval_masks_with_timing(img, params, None)
    }

    /// Like [`Self::eval_masks`], with optional 2-D stage timings.
    pub fn eval_masks_with_timing(
        &self,
        img: &ArrayD<f32>,
        params: &EvalParams,
        timing: Option<&mut EvalTiming>,
    ) -> Result<ArrayD<i32>> {
        Ok(self.eval_impl(img, params, timing, true)?.masks)
    }

    /// Like `eval`, with optional 2D stage timing for backend profiling.
    pub fn eval_with_timing(
        &self,
        img: &ArrayD<f32>,
        params: &EvalParams,
        timing: Option<&mut EvalTiming>,
    ) -> Result<EvalOutput> {
        self.eval_impl(img, params, timing, false)
    }

    fn eval_impl(
        &self,
        img: &ArrayD<f32>,
        params: &EvalParams,
        mut timing: Option<&mut EvalTiming>,
        masks_only: bool,
    ) -> Result<EvalOutput> {
        let total_start = Instant::now();
        validate_eval_params(params)?;
        match eval_mode(params) {
            EvalMode::TwoD => {}
            EvalMode::StitchStack => return self.eval_stitch_stack(img, params),
            EvalMode::ThreeD => return self.eval_3d(img, params),
        }

        // Convert image to standard format (H, W, 3)
        let t0 = Instant::now();
        let mut img_conv = transforms::convert_image(img, params.channel_axis, None, false)?;
        if let Some(t) = timing.as_deref_mut() {
            t.convert_s += t0.elapsed().as_secs_f64();
        }

        ensure_not_empty(&img_conv)?;
        if img_conv.ndim() == 4 {
            return self.eval_planes(&img_conv, params, timing, masks_only);
        }

        // Get image dimensions
        let shape = img_conv.shape();
        let (ly, lx) = (shape[0], shape[1]);

        // Compute rescale factor from diameter
        let rescale = image_scaling(params.diameter);

        // Normalize while the image is still channel-last, matching Cellpose.
        let norm_params = eval_normalize_params(params.normalize_params.as_ref(), 1, false);
        if should_apply_normalization(&norm_params) {
            let t0 = Instant::now();
            img_conv = transforms::normalize_img(&img_conv, &norm_params)?;
            if let Some(t) = timing.as_deref_mut() {
                t.normalize_s += t0.elapsed().as_secs_f64();
            }
        }

        // Stack dimension: Python core.run_net expects (Lz, Ly, Lx, nchan).
        let t0 = Instant::now();
        let mut img_stack = Array4::<f32>::zeros((1, ly, lx, 3));
        let nchan = img_conv.shape()[2].min(3);
        for yi in 0..ly {
            for xi in 0..lx {
                for c in 0..nchan {
                    img_stack[[0, yi, xi, c]] = img_conv[IxDyn(&[yi, xi, c])];
                }
            }
        }
        if let Some(t) = timing.as_deref_mut() {
            t.stack_s += t0.elapsed().as_secs_f64();
        }

        // Python `_run_net` passes `rescale` to `core.run_net(..., rsz=...)`.
        let rsz = if (rescale - 1.0).abs() > 1e-4 {
            Some([rescale, rescale])
        } else {
            None
        };
        let t0 = Instant::now();
        let (yf, styles) = if masks_only {
            let yf = core::run_net_predictions_with_resize_progress_and_timing(
                &self.net,
                &img_stack,
                params.batch_size,
                params.augment,
                params.tile_overlap,
                effective_bsize(params, self.model_family),
                rsz,
                params.progress.as_ref(),
                timing.as_deref_mut().map(|t| &mut t.run_net),
            )?;
            (yf, Array2::zeros((0, 0)))
        } else {
            core::run_net_with_resize_progress_and_timing(
                &self.net,
                &img_stack,
                params.batch_size,
                params.augment,
                params.tile_overlap,
                effective_bsize(params, self.model_family),
                rsz,
                params.progress.as_ref(),
                timing.as_deref_mut().map(|t| &mut t.run_net),
            )?
        };
        if let Some(t) = timing.as_deref_mut() {
            t.run_net_s += t0.elapsed().as_secs_f64();
        }

        // Extract dP and cellprob from network output.
        // Python uses yf[..., -3:-1] for dP and yf[..., -1] for cellprob.
        let t0 = Instant::now();
        let (_, ly_s, lx_s, nout) = yf.dim();
        let (flow_y_channel, flow_x_channel, cellprob_channel) = output_channels(nout)?;

        let mut dp = Array3::<f32>::zeros((2, ly_s, lx_s));
        let mut cellprob = Array2::<f32>::zeros((ly_s, lx_s));

        for yi in 0..ly_s {
            for xi in 0..lx_s {
                dp[[0, yi, xi]] = yf[[0, yi, xi, flow_y_channel]];
                dp[[1, yi, xi]] = yf[[0, yi, xi, flow_x_channel]];
                cellprob[[yi, xi]] = yf[[0, yi, xi, cellprob_channel]];
            }
        }
        if let Some(t) = timing.as_deref_mut() {
            t.extract_output_s += t0.elapsed().as_secs_f64();
        }

        // Resample flows back to original size if rescaled
        let t0 = Instant::now();
        let (dp_out, cellprob_out) = if (rescale - 1.0).abs() > 1e-4 {
            let mut dp_resized = Array3::<f32>::zeros((2, ly, lx));
            for c in 0..2 {
                let slice = dp.slice(s![c, .., ..]).to_owned();
                let resized = transforms::resize_image_2d(&slice, ly, lx);
                dp_resized.slice_mut(s![c, .., ..]).assign(&resized);
            }
            let cp_resized = transforms::resize_image_2d(&cellprob, ly, lx);
            (dp_resized, cp_resized)
        } else {
            (dp.clone(), cellprob.clone())
        };
        if let Some(t) = timing.as_deref_mut() {
            t.resample_s += t0.elapsed().as_secs_f64();
        }

        // Compute masks. Python's default resample=True runs dynamics at
        // original size; --no_resample computes masks at network scale.
        let niter = auto_niter(params, rescale);

        let masks = if params.compute_masks {
            let candle_device = self.device.try_to_candle()?;
            let t0 = Instant::now();
            let masks = if params.resample {
                let result = dynamics::compute_masks_with_final_pixels_gpu_and_timing(
                    &dp_out,
                    &cellprob_out,
                    niter,
                    params.cellprob_threshold,
                    params.flow_threshold,
                    -1,
                    params.max_size_fraction,
                    &candle_device,
                    timing.as_deref_mut().map(|t| &mut t.dynamics_detail),
                )?;
                result.masks
            } else {
                let result = dynamics::compute_masks_with_final_pixels_gpu_and_timing(
                    &dp,
                    &cellprob,
                    niter,
                    params.cellprob_threshold,
                    params.flow_threshold,
                    -1,
                    params.max_size_fraction,
                    &candle_device,
                    timing.as_deref_mut().map(|t| &mut t.dynamics_detail),
                )?;
                resize_labels_2d(&result.masks, ly, lx)
            };
            if let Some(t) = timing.as_deref_mut() {
                t.dynamics_s += t0.elapsed().as_secs_f64();
            }
            let t0 = Instant::now();
            let masks =
                utils::fill_holes_and_remove_small_masks(&masks, params.min_size).into_dyn();
            if let Some(t) = timing.as_deref_mut() {
                t.cleanup_s += t0.elapsed().as_secs_f64();
            }
            masks
        } else {
            ArrayD::<i32>::zeros(IxDyn(&[0]))
        };

        let (flows, cellprob_return) = if params.resample {
            (dp_out, cellprob_out)
        } else {
            (dp, cellprob)
        };
        let t0 = Instant::now();
        let flow_rgb = if masks_only {
            Array3::<u8>::zeros((0, 0, 0))
        } else {
            plot::dx_to_circ(&flows)
        };
        if let Some(t) = timing.as_deref_mut() {
            t.flow_rgb_s += t0.elapsed().as_secs_f64();
            t.total_s += total_start.elapsed().as_secs_f64();
        }

        Ok(EvalOutput {
            masks,
            flows: if masks_only {
                ArrayD::zeros(IxDyn(&[0]))
            } else {
                flows.into_dyn()
            },
            flow_rgb: flow_rgb.into_dyn(),
            cellprob: if masks_only {
                ArrayD::zeros(IxDyn(&[0]))
            } else {
                cellprob_return.into_dyn()
            },
            styles: if masks_only {
                ArrayD::zeros(IxDyn(&[0]))
            } else {
                squeeze_styles(styles)
            },
        })
    }

    /// Segment every plane of a `[N, Y, X, C]` stack independently.
    ///
    /// Like Python, a stack without `do_3d` or stitching gets labels per plane.
    fn eval_planes(
        &self,
        planes: &ArrayD<f32>,
        params: &EvalParams,
        mut timing: Option<&mut EvalTiming>,
        masks_only: bool,
    ) -> Result<EvalOutput> {
        if planes.shape()[0] > 1 {
            log::warn!("3D stack used, but stitch_threshold=0 and do_3D=False, so masks are made per plane only");
        }
        let params = EvalParams {
            channel_axis: Some(2),
            ..params.clone()
        };
        let mut outputs = Vec::with_capacity(planes.shape()[0]);
        for plane in planes.outer_iter() {
            outputs.push(self.eval_impl(
                &plane.to_owned(),
                &params,
                timing.as_deref_mut(),
                masks_only,
            )?);
        }
        if outputs.len() == 1 {
            return Ok(outputs.remove(0));
        }
        // Flows keep their component axis first: [2, N, Y, X].
        let flow_axis = usize::from(!masks_only);
        Ok(EvalOutput {
            masks: stack_planes(&outputs, 0, |o| &o.masks)?,
            flow_rgb: stack_planes(&outputs, 0, |o| &o.flow_rgb)?,
            flows: stack_planes(&outputs, flow_axis, |o| &o.flows)?,
            cellprob: stack_planes(&outputs, 0, |o| &o.cellprob)?,
            styles: stack_planes(&outputs, 0, |o| &o.styles)?,
        })
    }

    /// Run segmentation on a batch of 2D images simultaneously.
    ///
    /// All images must be the same size. Runs a single batched GPU forward pass,
    /// then computes masks for each image (in parallel via rayon).
    ///
    /// # Arguments
    /// * `imgs` - Vec of input images, each as dynamic array (H,W,C) or (H,W)
    /// * `params` - Segmentation parameters
    ///
    /// # Returns
    /// * Vec of `EvalOutput`, one per image.
    pub fn eval_batch(&self, imgs: &[ArrayD<f32>], params: &EvalParams) -> Result<Vec<EvalOutput>> {
        use rayon::prelude::*;

        if imgs.is_empty() {
            return Ok(Vec::new());
        }
        validate_eval_params(params)?;
        if eval_mode(params) != EvalMode::TwoD {
            return imgs.iter().map(|img| self.eval(img, params)).collect();
        }
        if eval_batch_should_recurse_for_python_list_branch(params) {
            return imgs.iter().map(|img| self.eval(img, params)).collect();
        }
        if !eval_batch_has_uniform_yx(imgs, params.channel_axis)? {
            return imgs.iter().map(|img| self.eval(img, params)).collect();
        }

        let n_imgs = imgs.len();
        let norm_params = params.normalize_params.clone().unwrap_or_default();
        let rescale = image_scaling(params.diameter);

        // Convert and preprocess all images
        let mut preprocessed: Vec<ndarray::Array3<f32>> = Vec::with_capacity(n_imgs);
        let mut ly = 0usize;
        let mut lx = 0usize;
        for img in imgs {
            let mut img_conv = transforms::convert_image(img, params.channel_axis, None, false)?;
            if ly == 0 {
                ly = img_conv.shape()[0];
                lx = img_conv.shape()[1];
            } else if img_conv.shape()[0] != ly || img_conv.shape()[1] != lx {
                return imgs.iter().map(|img| self.eval(img, params)).collect();
            }
            if should_apply_normalization(&norm_params) {
                img_conv = transforms::normalize_img(&img_conv, &norm_params)?;
            }
            let mut single = ndarray::Array3::<f32>::zeros((ly, lx, 3));
            let nchan = img_conv.shape()[2].min(3);
            for yi in 0..ly {
                for xi in 0..lx {
                    for c in 0..nchan {
                        single[[yi, xi, c]] = img_conv[IxDyn(&[yi, xi, c])];
                    }
                }
            }
            if (rescale - 1.0).abs() > 1e-4 {
                let ly_s = scaled_len(ly, rescale);
                let lx_s = scaled_len(lx, rescale);
                let mut resized = ndarray::Array3::<f32>::zeros((ly_s, lx_s, 3));
                for c in 0..3 {
                    let slice = single.slice(s![.., .., c]).to_owned();
                    let r = transforms::resize_image_2d(&slice, ly_s, lx_s);
                    resized.slice_mut(s![.., .., c]).assign(&r);
                }
                preprocessed.push(resized);
            } else {
                preprocessed.push(single);
            }
        }

        let (ly_s, lx_s) = (preprocessed[0].shape()[0], preprocessed[0].shape()[1]);
        let bsize = effective_bsize(params, self.model_family);
        let candle_net = self.net.as_candle()?;
        let nout = candle_net.config.nout;
        let device = candle_net.device();
        let model_dtype = candle_net.w2_dtype();

        // Create internal tiles for each image and collect them all. Match
        // Python core.run_net by padding before tiling and cropping after
        // averaging tile outputs.
        struct ImageTiling {
            ysub: Vec<[usize; 2]>,
            xsub: Vec<[usize; 2]>,
            tile_ly: usize,
            tile_lx: usize,
            ntiles: usize,
            ny: usize,
            nx: usize,
            ypad1: usize,
            xpad1: usize,
        }

        let mut all_tiles: Vec<f32> = Vec::new();
        let mut image_tilings: Vec<ImageTiling> = Vec::with_capacity(n_imgs);
        let mut tile_h = 0usize;
        let mut tile_w = 0usize;

        for img in &preprocessed {
            let (img_ly, img_lx, _) = img.dim();
            let (ypad1, ypad2, xpad1, xpad2) =
                transforms::get_pad_yx(img_ly, img_lx, 16, 1, Some([bsize, bsize]));
            let padded = pad_channel_last_image_for_tiling(img, ypad1, ypad2, xpad1, xpad2);

            let tiles = transforms::make_tiles(&padded, bsize, params.augment, params.tile_overlap);
            let (ny, nx, nchan, th, tw) = tiles.img.dim();
            tile_h = th;
            tile_w = tw;
            let ntiles = ny * nx;
            let flat = tiles
                .img
                .into_shape_with_order((ntiles, nchan, th, tw))
                .map_err(|e| CellposeError::Shape(e.to_string()))?;
            all_tiles.extend(flat.iter());
            image_tilings.push(ImageTiling {
                ysub: tiles.ysub,
                xsub: tiles.xsub,
                tile_ly: tiles.ly,
                tile_lx: tiles.lx,
                ntiles,
                ny,
                nx,
                ypad1,
                xpad1,
            });
        }

        let total_tiles = all_tiles.len() / (3 * tile_h * tile_w);

        // Batched forward pass over the tiles of all images
        let tile_len = 3 * tile_h * tile_w;
        let model_err = |e: candle_core::Error| CellposeError::Inference(e.to_string());
        let mut pred_data: Vec<f32> = Vec::with_capacity(total_tiles * nout * tile_h * tile_w);
        for chunk in all_tiles.chunks(params.batch_size.saturating_mul(tile_len)) {
            let n = chunk.len() / tile_len;
            let batch = candle_core::Tensor::from_slice(chunk, (n, 3, tile_h, tile_w), device)
                .and_then(|t| t.to_dtype(model_dtype))
                .map_err(model_err)?;
            let (pred, _style) = candle_net.forward(&batch).map_err(model_err)?;
            let pred = pred
                .to_dtype(candle_core::DType::F32)
                .and_then(|t| t.flatten_all()?.to_vec1::<f32>())
                .map_err(model_err)?;
            pred_data.extend(pred);
            if let Some(progress) = &params.progress {
                progress(pred_data.len() / (nout * tile_h * tile_w), total_tiles);
            }
        }
        let pred_arr =
            ndarray::Array4::from_shape_vec((total_tiles, nout, tile_h, tile_w), pred_data)
                .map_err(|e| CellposeError::Shape(e.to_string()))?;

        // Scatter tile outputs back per image and average_tiles
        let niter = auto_niter(params, rescale);
        let candle_device = self.device.try_to_candle()?;

        let mut tile_offset = 0usize;
        let mut per_image: Vec<(Array3<f32>, Array2<f32>, Option<Array2<i32>>)> =
            Vec::with_capacity(n_imgs);

        for tiling in &image_tilings {
            let nt = tiling.ntiles;
            // Extract this image's tile outputs
            let mut tile_outputs = pred_arr
                .slice(s![tile_offset..tile_offset + nt, .., .., ..])
                .to_owned();
            tile_offset += nt;

            if params.augment {
                let mut augmented = tile_outputs
                    .into_shape_with_order((tiling.ny, tiling.nx, nout, tile_h, tile_w))
                    .map_err(|e| CellposeError::Shape(e.to_string()))?;
                transforms::unaugment_tiles(&mut augmented);
                tile_outputs = augmented
                    .into_shape_with_order((nt, nout, tile_h, tile_w))
                    .map_err(|e| CellposeError::Shape(e.to_string()))?;
            }

            // Average tiles back to image size
            let yf = transforms::average_tiles(
                &tile_outputs,
                &tiling.ysub,
                &tiling.xsub,
                tiling.tile_ly,
                tiling.tile_lx,
            );

            // Extract dp and cellprob (crop away Python-style pre-padding).
            // Python uses yf[..., -3:-1] for dP and yf[..., -1] for cellprob.
            let (flow_y_channel, flow_x_channel, cellprob_channel) = output_channels(nout)?;
            let mut dp = Array3::<f32>::zeros((2, ly_s, lx_s));
            let mut cellprob = Array2::<f32>::zeros((ly_s, lx_s));
            for yi in 0..ly_s {
                for xi in 0..lx_s {
                    let py = tiling.ypad1 + yi;
                    let px = tiling.xpad1 + xi;
                    dp[[0, yi, xi]] = yf[[flow_y_channel, py, px]];
                    dp[[1, yi, xi]] = yf[[flow_x_channel, py, px]];
                    cellprob[[yi, xi]] = yf[[cellprob_channel, py, px]];
                }
            }

            let (dp_out, cellprob_out) = if (rescale - 1.0).abs() > 1e-4 {
                let mut dp_resized = Array3::<f32>::zeros((2, ly, lx));
                for c in 0..2 {
                    let slice = dp.slice(s![c, .., ..]).to_owned();
                    let resized = transforms::resize_image_2d(&slice, ly, lx);
                    dp_resized.slice_mut(s![c, .., ..]).assign(&resized);
                }
                let cp_resized = transforms::resize_image_2d(&cellprob, ly, lx);
                (dp_resized, cp_resized)
            } else {
                (dp.clone(), cellprob.clone())
            };

            let masks = if params.compute_masks {
                if params.resample {
                    let result = dynamics::compute_masks_with_final_pixels_gpu(
                        &dp_out,
                        &cellprob_out,
                        niter,
                        params.cellprob_threshold,
                        params.flow_threshold,
                        -1,
                        params.max_size_fraction,
                        &candle_device,
                    )?;
                    Some(result.masks)
                } else {
                    let result = dynamics::compute_masks_with_final_pixels_gpu(
                        &dp,
                        &cellprob,
                        niter,
                        params.cellprob_threshold,
                        params.flow_threshold,
                        -1,
                        params.max_size_fraction,
                        &candle_device,
                    )?;
                    Some(resize_labels_2d(&result.masks, ly, lx))
                }
            } else {
                None
            };
            let (flows, cellprob_return) = if params.resample {
                (dp_out, cellprob_out)
            } else {
                (dp, cellprob)
            };
            per_image.push((flows, cellprob_return, masks));
        }

        // Post-process in parallel
        let results: Vec<Result<EvalOutput>> = per_image
            .into_par_iter()
            .map(|(dp_out, cellprob_out, masks)| {
                let masks = if let Some(masks) = masks {
                    utils::fill_holes_and_remove_small_masks(&masks, params.min_size).into_dyn()
                } else {
                    ArrayD::<i32>::zeros(IxDyn(&[0]))
                };

                Ok(EvalOutput {
                    masks,
                    flow_rgb: plot::dx_to_circ(&dp_out).into_dyn(),
                    flows: dp_out.into_dyn(),
                    cellprob: cellprob_out.into_dyn(),
                    styles: squeeze_styles(ndarray::Array2::zeros((1, 256))),
                })
            })
            .collect();

        results.into_iter().collect()
    }

    /// Run segmentation on a 3D z-stack.
    ///
    /// This mirrors Python Cellpose's `stitch_threshold > 0` path when
    /// `do_3D=False`: run the 2D network independently on each z-plane, then
    /// stitch 2D masks across planes.
    pub fn eval_stitch_stack(&self, img: &ArrayD<f32>, params: &EvalParams) -> Result<EvalOutput> {
        validate_eval_params(params)?;
        let mut img_conv =
            transforms::convert_image(img, params.channel_axis, params.z_axis, true)?;
        ensure_not_empty(&img_conv)?;
        let shape = img_conv.shape();
        let (lz, ly, lx) = (shape[0], shape[1], shape[2]);

        let norm_params = eval_normalize_params(params.normalize_params.as_ref(), lz, false);
        if should_apply_normalization(&norm_params) {
            img_conv = transforms::normalize_img(&img_conv, &norm_params)?;
        }

        let rescale = image_scaling(params.diameter);

        let mut img_stack = Array4::<f32>::zeros((lz, ly, lx, 3));
        let nchan = img_conv.shape()[3].min(3);
        for z in 0..lz {
            for c in 0..nchan {
                let mut plane = Array2::<f32>::zeros((ly, lx));
                for yi in 0..ly {
                    for xi in 0..lx {
                        plane[[yi, xi]] = img_conv[IxDyn(&[z, yi, xi, c])];
                    }
                }
                img_stack.slice_mut(s![z, .., .., c]).assign(&plane);
            }
        }

        let rsz = if (rescale - 1.0).abs() > 1e-4 {
            Some([rescale, rescale])
        } else {
            None
        };
        let (yf, styles) = core::run_net_with_resize_and_progress(
            &self.net,
            &img_stack,
            params.batch_size,
            params.augment,
            params.tile_overlap,
            effective_bsize(params, self.model_family),
            rsz,
            params.progress.as_ref(),
        )?;

        let (_, ly_s, lx_s, nout) = yf.dim();
        let (flow_y_channel, flow_x_channel, cellprob_channel) = output_channels(nout)?;
        let mut dp = ndarray::Array4::<f32>::zeros((2, lz, ly_s, lx_s));
        let mut cellprob = Array3::<f32>::zeros((lz, ly_s, lx_s));
        for z in 0..lz {
            for yi in 0..ly_s {
                for xi in 0..lx_s {
                    dp[[0, z, yi, xi]] = yf[[z, yi, xi, flow_y_channel]];
                    dp[[1, z, yi, xi]] = yf[[z, yi, xi, flow_x_channel]];
                    cellprob[[z, yi, xi]] = yf[[z, yi, xi, cellprob_channel]];
                }
            }
        }

        let (dp_out, cellprob_out) = if (rescale - 1.0).abs() > 1e-4 {
            let mut dp_resized = ndarray::Array4::<f32>::zeros((2, lz, ly, lx));
            for c in 0..2 {
                for z in 0..lz {
                    let slice = dp.slice(s![c, z, .., ..]).to_owned();
                    let resized = transforms::resize_image_2d(&slice, ly, lx);
                    dp_resized.slice_mut(s![c, z, .., ..]).assign(&resized);
                }
            }
            let mut cp_resized = Array3::<f32>::zeros((lz, ly, lx));
            for z in 0..lz {
                let slice = cellprob.slice(s![z, .., ..]).to_owned();
                let resized = transforms::resize_image_2d(&slice, ly, lx);
                cp_resized.slice_mut(s![z, .., ..]).assign(&resized);
            }
            (dp_resized, cp_resized)
        } else {
            (dp.clone(), cellprob.clone())
        };

        let niter = auto_niter(params, rescale);
        let masks = if params.compute_masks {
            let (mask_dp, mask_cellprob, mask_ly, mask_lx) = if params.resample {
                (&dp_out, &cellprob_out, ly, lx)
            } else {
                (&dp, &cellprob, ly_s, lx_s)
            };

            let mut masks_3d = ndarray::Array3::<i32>::zeros((lz, ly, lx));
            for z in 0..lz {
                let dp_slice =
                    Array3::<f32>::from_shape_fn((2, mask_ly, mask_lx), |(c, yi, xi)| {
                        mask_dp[[c, z, yi, xi]]
                    });
                let cp_slice = mask_cellprob.slice(s![z, .., ..]).to_owned();
                let min_size0 = stitch_plane_min_size(params.stitch_threshold, lz, params.min_size);
                let result = dynamics::compute_masks_with_final_pixels(
                    &dp_slice,
                    &cp_slice,
                    niter,
                    params.cellprob_threshold,
                    params.flow_threshold,
                    -1,
                    params.max_size_fraction,
                )?;
                // Python fills holes in every plane before stitching.
                let plane = resize_labels_2d(&result.masks, ly, lx);
                let plane = utils::fill_holes_and_remove_small_masks(&plane, min_size0);
                masks_3d.slice_mut(s![z, .., ..]).assign(&plane);
            }
            finish_stitch_masks(&masks_3d, params.stitch_threshold, params.min_size).into_dyn()
        } else {
            ArrayD::<i32>::zeros(IxDyn(&[0]))
        };

        let (flows, cellprob_return) = if params.resample {
            (dp_out, cellprob_out)
        } else {
            (dp, cellprob)
        };
        let flow_rgb = dx_to_circ_stack(&flows);

        Ok(EvalOutput {
            masks,
            flows: flows.into_dyn(),
            flow_rgb: flow_rgb.into_dyn(),
            cellprob: cellprob_return.into_dyn(),
            styles: squeeze_styles(styles),
        })
    }

    /// Run segmentation on a 3D z-stack.
    pub fn eval_3d(&self, img: &ArrayD<f32>, params: &EvalParams) -> Result<EvalOutput> {
        validate_eval_params(params)?;
        // Convert to Python's core/run_3D shape: (Lz, Ly, Lx, nchan).
        let mut img_conv =
            transforms::convert_image(img, params.channel_axis, params.z_axis, true)?;
        ensure_not_empty(&img_conv)?;
        let shape = img_conv.shape();
        let (lz, ly, lx) = (shape[0], shape[1], shape[2]);

        let norm_params = eval_normalize_params(params.normalize_params.as_ref(), lz, true);
        if should_apply_normalization(&norm_params) {
            img_conv = transforms::normalize_img(&img_conv, &norm_params)?;
        }

        let rescale = image_scaling(params.diameter);
        let anisotropy = params.anisotropy.unwrap_or(1.0);
        let ly_s = if (rescale - 1.0).abs() > 1e-4 {
            scaled_len(ly, rescale)
        } else {
            ly
        };
        let lx_s = if (rescale - 1.0).abs() > 1e-4 {
            scaled_len(lx, rescale)
        } else {
            lx
        };
        let lz_s = if (anisotropy - 1.0).abs() > 1e-4 || (rescale - 1.0).abs() > 1e-4 {
            scaled_len(lz, anisotropy * rescale)
        } else {
            lz
        };

        let mut img_stack = Array4::<f32>::zeros((lz, ly, lx, 3));
        let nchan = img_conv.shape()[3].min(3);
        for z in 0..lz {
            for yi in 0..ly {
                for xi in 0..lx {
                    for c in 0..nchan {
                        img_stack[[z, yi, xi, c]] = img_conv[IxDyn(&[z, yi, xi, c])];
                    }
                }
            }
        }
        if ly_s != ly || lx_s != lx {
            img_stack = resize_stack_xy_channel_last(&img_stack, ly_s, lx_s);
        }
        if lz_s != lz {
            img_stack = resize_axis_linear(&img_stack, 0, lz_s);
        }

        // Run 3D inference
        let (yf, styles) = core::run_3d_with_progress(
            &self.net,
            &img_stack,
            params.batch_size,
            params.augment,
            params.tile_overlap,
            effective_bsize(params, self.model_family),
            params.progress.as_ref(),
        )?;

        // yf is (Lz, Ly, Lx, 4) with [dZ, dY, dX, cellprob]
        let mut dp = ndarray::Array4::<f32>::zeros((3, lz_s, ly_s, lx_s));
        let mut cellprob = Array3::<f32>::zeros((lz_s, ly_s, lx_s));

        for z in 0..lz_s {
            for yi in 0..ly_s {
                for xi in 0..lx_s {
                    dp[[0, z, yi, xi]] = yf[[z, yi, xi, 0]]; // dZ
                    dp[[1, z, yi, xi]] = yf[[z, yi, xi, 1]]; // dY
                    dp[[2, z, yi, xi]] = yf[[z, yi, xi, 2]]; // dX
                    cellprob[[z, yi, xi]] = yf[[z, yi, xi, 3]];
                }
            }
        }

        let (mut dp_out, cellprob_out) =
            if params.resample && (lz_s != lz || ly_s != ly || lx_s != lx) {
                (
                    resize_flows_3d_to_shape(&dp, lz, ly, lx),
                    resize_cellprob_3d_to_shape(&cellprob, lz, ly, lx),
                )
            } else {
                (dp, cellprob)
            };
        // Python smooths after resampling, so sigma is in output pixels.
        if let Some(sigma) = params.flow3d_smooth {
            if sigma.iter().any(|v| *v > 0.0) {
                dp_out = gaussian_smooth_flows_3d(&dp_out, sigma);
            }
        }
        let masks = if params.compute_masks {
            let niter = auto_niter(params, rescale);
            let result = dynamics::compute_masks_3d(
                &dp_out,
                &cellprob_out,
                niter,
                params.cellprob_threshold,
                -1,
                params.max_size_fraction,
            )?;
            let masks = resize_labels_3d(&result.masks, lz, ly, lx);
            utils::fill_holes_and_remove_small_masks_3d(&masks, params.min_size).into_dyn()
        } else {
            ArrayD::<i32>::zeros(IxDyn(&[0]))
        };

        let flow_rgb = dx_to_circ_stack(&dp_out.slice(s![1..3, .., .., ..]).to_owned());

        Ok(EvalOutput {
            masks,
            flows: dp_out.into_dyn(),
            flow_rgb: flow_rgb.into_dyn(),
            cellprob: cellprob_out.into_dyn(),
            styles: squeeze_styles(styles),
        })
    }
}

/// Parameters for segmentation.
#[derive(Clone)]
pub struct EvalParams {
    /// Cell diameter in pixels. Used to compute rescaling: scale = diam_mean / diameter.
    /// None = no rescaling.
    pub diameter: Option<f32>,
    /// Number of tiles per batch (default 8).
    pub batch_size: usize,
    /// Tile size in pixels (default 256).
    pub bsize: usize,
    /// Tile overlap fraction (default 0.1).
    pub tile_overlap: f64,
    /// Test-time augmentation (default false).
    pub augment: bool,
    /// Run dynamics at original image size after network rescaling (Python `resample`).
    pub resample: bool,
    /// Run full 3D segmentation through Python `eval(..., do_3D=True)`.
    pub do_3d: bool,
    /// Flow error threshold; masks above this are removed (default 0.4).
    pub flow_threshold: f32,
    /// Cell probability threshold (default 0.0).
    pub cellprob_threshold: f32,
    /// Minimum mask size in pixels (default 15).
    pub min_size: i32,
    /// Maximum mask size as fraction of image (default 0.4).
    pub max_size_fraction: f32,
    /// Number of Euler integration iterations. None = auto-scale with diameter.
    pub niter: Option<usize>,
    /// Whether to compute masks (default true). Set false for flows-only.
    pub compute_masks: bool,
    /// Normalization parameters. None = default percentile normalization.
    pub normalize_params: Option<NormalizeParams>,
    /// Channel axis hint for convert_image.
    pub channel_axis: Option<usize>,
    /// Z axis hint for 3D images.
    pub z_axis: Option<usize>,
    /// 3D Z/YX sampling ratio used by Python `anisotropy`.
    pub anisotropy: Option<f32>,
    /// Optional 3D flow smoothing sigma in Z/Y/X order (Python `flow3D_smooth`).
    pub flow3d_smooth: Option<[f32; 3]>,
    /// IoU threshold for stitching 2D masks across z-slices (0 = no stitching).
    pub stitch_threshold: f32,
    /// Optional progress callback: receives (tiles_completed, total_tiles).
    pub progress: Option<ProgressFn>,
}

impl Default for EvalParams {
    fn default() -> Self {
        Self {
            diameter: None,
            batch_size: 8,
            bsize: 256,
            tile_overlap: 0.1,
            augment: false,
            resample: true,
            do_3d: false,
            flow_threshold: 0.4,
            cellprob_threshold: 0.0,
            min_size: 15,
            max_size_fraction: 0.4,
            niter: None,
            compute_masks: true,
            normalize_params: None,
            channel_axis: None,
            z_axis: None,
            anisotropy: None,
            flow3d_smooth: None,
            stitch_threshold: 0.0,
            progress: None,
        }
    }
}

/// Reject values that would otherwise divide by zero or allocate without bound.
fn validate_eval_params(params: &EvalParams) -> Result<()> {
    let invalid = |what: &str| Err(CellposeError::Shape(what.to_owned()));
    if params.batch_size == 0 {
        return invalid("batch_size must be greater than zero");
    }
    if params.bsize == 0 {
        return invalid("bsize must be greater than zero");
    }
    if !params.tile_overlap.is_finite() {
        return invalid("tile_overlap must be finite");
    }
    if params
        .anisotropy
        .is_some_and(|v| !v.is_finite() || v <= 0.0)
    {
        return invalid("anisotropy must be a positive number");
    }
    Ok(())
}

fn ensure_not_empty(img: &ArrayD<f32>) -> Result<()> {
    if img.is_empty() {
        return Err(CellposeError::Shape(format!(
            "image is empty, shape {:?}",
            img.shape()
        )));
    }
    Ok(())
}

fn stack_planes<T: Clone>(
    outputs: &[EvalOutput],
    axis: usize,
    field: impl Fn(&EvalOutput) -> &ArrayD<T>,
) -> Result<ArrayD<T>> {
    let views: Vec<_> = outputs.iter().map(|o| field(o).view()).collect();
    ndarray::stack(ndarray::Axis(axis), &views).map_err(|e| CellposeError::Shape(e.to_string()))
}

/// Nearest-neighbour resize of labels back to the image size.
fn resize_labels_2d(masks: &Array2<i32>, ly: usize, lx: usize) -> Array2<i32> {
    let (h, w) = masks.dim();
    if (h, w) == (ly, lx) || h == 0 || w == 0 {
        return masks.clone();
    }
    Array2::from_shape_fn((ly, lx), |(y, x)| {
        masks[[
            transforms::nearest_index(y, h, ly),
            transforms::nearest_index(x, w, lx),
        ]]
    })
}

fn resize_labels_3d(masks: &Array3<i32>, lz: usize, ly: usize, lx: usize) -> Array3<i32> {
    let (d, h, w) = masks.dim();
    if (d, h, w) == (lz, ly, lx) || d == 0 || h == 0 || w == 0 {
        return masks.clone();
    }
    Array3::from_shape_fn((lz, ly, lx), |(z, y, x)| {
        masks[[
            transforms::nearest_index(z, d, lz),
            transforms::nearest_index(y, h, ly),
            transforms::nearest_index(x, w, lx),
        ]]
    })
}

fn effective_bsize(params: &EvalParams, model_family: ModelFamily) -> usize {
    if params.bsize == EvalParams::default().bsize {
        model_family.default_bsize()
    } else {
        params.bsize
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EvalMode {
    TwoD,
    StitchStack,
    ThreeD,
}

fn eval_mode(params: &EvalParams) -> EvalMode {
    if params.do_3d {
        EvalMode::ThreeD
    } else if params.stitch_threshold > 0.0 {
        EvalMode::StitchStack
    } else {
        EvalMode::TwoD
    }
}

fn image_scaling(diameter: Option<f32>) -> f32 {
    match diameter {
        Some(d) if d > 0.0 => 30.0 / d,
        _ => 1.0,
    }
}

fn scaled_len(len: usize, scale: f32) -> usize {
    ((len as f32) * scale).max(1.0) as usize
}

fn auto_niter(params: &EvalParams, image_scaling: f32) -> usize {
    match params.niter {
        Some(n) if n > 0 => n,
        // Without resampling, dynamics run at the network's own scale.
        _ if !params.resample => 200,
        _ => (200.0 / image_scaling.max(f32::EPSILON)) as usize,
    }
}

fn should_apply_normalization(params: &NormalizeParams) -> bool {
    params.normalize
}

fn eval_normalize_params(
    params: Option<&NormalizeParams>,
    nimg: usize,
    do_3d: bool,
) -> NormalizeParams {
    let mut normalize_params = params.cloned().unwrap_or_default();
    if nimg > 1 && normalize_params.normalize && do_3d {
        normalize_params.norm3d = true;
    }
    normalize_params
}

fn eval_batch_has_uniform_yx(imgs: &[ArrayD<f32>], channel_axis: Option<usize>) -> Result<bool> {
    let mut shape_yx: Option<(usize, usize)> = None;
    for img in imgs {
        let img_conv = transforms::convert_image(img, channel_axis, None, false)?;
        if img_conv.ndim() != 3 || img_conv.is_empty() {
            return Ok(false);
        }
        let yx = (img_conv.shape()[0], img_conv.shape()[1]);
        if let Some(expected) = shape_yx {
            if yx != expected {
                return Ok(false);
            }
        } else {
            shape_yx = Some(yx);
        }
    }
    Ok(true)
}

fn eval_batch_should_recurse_for_python_list_branch(params: &EvalParams) -> bool {
    // Python `CellposeModel.eval` handles list input by recursively calling
    // `eval` for each image. Keep the Rust batch fast path only for cases where
    // it preserves the same core resize/pad/tile order. Non-identity diameter
    // scaling must go through `eval`, which routes resizing through
    // `core.run_net(..., rsz=...)` like Python.
    (image_scaling(params.diameter) - 1.0).abs() > 1e-4
}

fn squeeze_styles(styles: Array2<f32>) -> ArrayD<f32> {
    let (n, features) = styles.dim();
    if n == 1 {
        styles.into_shape_with_order(IxDyn(&[features])).unwrap()
    } else {
        styles.into_dyn()
    }
}

fn output_channels(nout: usize) -> Result<(usize, usize, usize)> {
    if nout < 3 {
        return Err(CellposeError::Shape(format!(
            "network output must have at least 3 channels, got {nout}"
        )));
    }
    Ok((nout - 3, nout - 2, nout - 1))
}

fn pad_channel_last_image_for_tiling(
    img: &Array3<f32>,
    ypad1: usize,
    ypad2: usize,
    xpad1: usize,
    xpad2: usize,
) -> Array3<f32> {
    let (img_ly, img_lx, nchan) = img.dim();
    let mut padded = Array3::<f32>::zeros((nchan, img_ly + ypad1 + ypad2, img_lx + xpad1 + xpad2));
    for yi in 0..img_ly {
        for xi in 0..img_lx {
            for c in 0..nchan {
                padded[[c, ypad1 + yi, xpad1 + xi]] = img[[yi, xi, c]];
            }
        }
    }
    padded
}

fn dx_to_circ_stack(dp: &Array4<f32>) -> Array4<u8> {
    let (_, lz, h, w) = dp.dim();
    let mut out = Array4::<u8>::zeros((lz, h, w, 3));
    for z in 0..lz {
        let rgb = plot::dx_to_circ(&dp.slice(s![.., z, .., ..]).to_owned());
        out.slice_mut(s![z, .., .., ..]).assign(&rgb);
    }
    out
}

fn finish_stitch_masks(masks: &Array3<i32>, stitch_threshold: f32, min_size: i32) -> Array3<i32> {
    if stitch_threshold > 0.0 && masks.dim().0 > 1 {
        let stitched = utils::stitch_3d(masks, stitch_threshold);
        utils::fill_holes_and_remove_small_masks_3d(&stitched, min_size)
    } else {
        masks.clone()
    }
}

fn stitch_plane_min_size(stitch_threshold: f32, nimg: usize, min_size: i32) -> i32 {
    if stitch_threshold == 0.0 || nimg == 1 {
        min_size
    } else {
        -1
    }
}

fn gaussian_smooth_flows_3d(dp: &Array4<f32>, sigma_zyx: [f32; 3]) -> Array4<f32> {
    let mut out = dp.clone();
    for axis in 1..=3 {
        let sigma = sigma_zyx[axis - 1];
        if sigma > 0.0 {
            out = gaussian_smooth_axis4(&out, axis, sigma);
        }
    }
    out
}

fn gaussian_smooth_axis4(arr: &Array4<f32>, axis: usize, sigma: f32) -> Array4<f32> {
    // scipy.ndimage.gaussian_filter defaults to truncate=4.0 and mode="reflect".
    let radius = (4.0 * sigma + 0.5).floor() as isize;
    if radius <= 0 {
        return arr.clone();
    }
    let mut kernel = Vec::with_capacity((2 * radius + 1) as usize);
    let mut sum = 0.0f32;
    for k in -radius..=radius {
        let v = (-(k * k) as f32 / (2.0 * sigma * sigma)).exp();
        kernel.push(v);
        sum += v;
    }
    for v in &mut kernel {
        *v /= sum;
    }

    let (cmax, zmax, ymax, xmax) = arr.dim();
    let mut out = Array4::<f32>::zeros(arr.dim());
    for c in 0..cmax {
        for z in 0..zmax {
            for y in 0..ymax {
                for x in 0..xmax {
                    let mut acc = 0.0;
                    for (ki, &kv) in kernel.iter().enumerate() {
                        let offset = ki as isize - radius;
                        let (zz, yy, xx) = match axis {
                            1 => (reflect_index(z as isize + offset, zmax), y, x),
                            2 => (z, reflect_index(y as isize + offset, ymax), x),
                            3 => (z, y, reflect_index(x as isize + offset, xmax)),
                            _ => (z, y, x),
                        };
                        acc += arr[[c, zz, yy, xx]] * kv;
                    }
                    out[[c, z, y, x]] = acc;
                }
            }
        }
    }
    out
}

fn reflect_index(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let period = 2 * len as isize;
    let mut idx = idx % period;
    if idx < 0 {
        idx += period;
    }
    if idx >= len as isize {
        (period - 1 - idx) as usize
    } else {
        idx as usize
    }
}

fn resize_stack_xy_channel_last(img: &Array4<f32>, new_h: usize, new_w: usize) -> Array4<f32> {
    let (lz, _, _, nchan) = img.dim();
    let mut out = Array4::<f32>::zeros((lz, new_h, new_w, nchan));
    for z in 0..lz {
        for c in 0..nchan {
            let resized =
                transforms::resize_image_2d(&img.slice(s![z, .., .., c]).to_owned(), new_h, new_w);
            out.slice_mut(s![z, .., .., c]).assign(&resized);
        }
    }
    out
}

/// Source planes and weight for half-pixel linear resizing, like OpenCV.
fn linear_source(dst: usize, src_len: usize, dst_len: usize) -> (usize, usize, f32) {
    let pos = ((dst as f64 + 0.5) * src_len as f64 / dst_len as f64 - 0.5)
        .clamp(0.0, (src_len - 1) as f64);
    let lower = pos.floor() as usize;
    let upper = (lower + 1).min(src_len - 1);
    (lower, upper, (pos - lower as f64) as f32)
}

/// Linearly resize one axis.
fn resize_axis_linear<D: ndarray::Dimension + ndarray::RemoveAxis>(
    arr: &ndarray::Array<f32, D>,
    axis: usize,
    new_len: usize,
) -> ndarray::Array<f32, D> {
    let axis = ndarray::Axis(axis);
    let old_len = arr.len_of(axis);
    let mut dim = arr.raw_dim();
    dim[axis.index()] = new_len;
    let mut out = ndarray::Array::<f32, D>::zeros(dim);
    for (i, mut plane) in out.axis_iter_mut(axis).enumerate() {
        let (lower, upper, t) = linear_source(i, old_len, new_len);
        ndarray::Zip::from(&mut plane)
            .and(arr.index_axis(axis, lower))
            .and(arr.index_axis(axis, upper))
            .for_each(|o, &a, &b| *o = a * (1.0 - t) + b * t);
    }
    out
}

fn resize_flows_3d_to_shape(
    dp: &Array4<f32>,
    new_z: usize,
    new_h: usize,
    new_w: usize,
) -> Array4<f32> {
    let (nflow, lz, _, _) = dp.dim();
    let mut xy = Array4::<f32>::zeros((nflow, lz, new_h, new_w));
    for c in 0..nflow {
        for z in 0..lz {
            let resized =
                transforms::resize_image_2d(&dp.slice(s![c, z, .., ..]).to_owned(), new_h, new_w);
            xy.slice_mut(s![c, z, .., ..]).assign(&resized);
        }
    }
    resize_axis_linear(&xy, 1, new_z)
}

fn resize_cellprob_3d_to_shape(
    cellprob: &Array3<f32>,
    new_z: usize,
    new_h: usize,
    new_w: usize,
) -> Array3<f32> {
    let (lz, _, _) = cellprob.dim();
    let mut xy = Array3::<f32>::zeros((lz, new_h, new_w));
    for z in 0..lz {
        let resized =
            transforms::resize_image_2d(&cellprob.slice(s![z, .., ..]).to_owned(), new_h, new_w);
        xy.slice_mut(s![z, .., ..]).assign(&resized);
    }
    resize_axis_linear(&xy, 0, new_z)
}

#[cfg(test)]
mod tests {
    use super::{
        as_python_eval_batch, auto_niter, effective_bsize, eval_batch_has_uniform_yx,
        eval_batch_should_recurse_for_python_list_branch, eval_mode, eval_normalize_params,
        finish_stitch_masks, gaussian_smooth_axis4, image_scaling, output_channels,
        pad_channel_last_image_for_tiling, reflect_index, stitch_plane_min_size, CellposeModel,
        CellposeModelOptions, EvalMode, EvalOutput, EvalParams, InferenceBackend, ModelFamily,
        PythonEvalFlow, DEFAULT_MODEL_NAME, MODEL_NAMES,
    };
    use ndarray::{Array3, Array4, ArrayD, IxDyn};

    #[test]
    fn diameter_uses_cellpose_training_diameter() {
        assert!((image_scaling(Some(15.0)) - 2.0).abs() < 1e-6);
        assert!((image_scaling(Some(60.0)) - 0.5).abs() < 1e-6);
        assert_eq!(image_scaling(Some(0.0)), 1.0);
        assert_eq!(image_scaling(None), 1.0);
    }

    #[test]
    fn auto_niter_matches_python_scaling() {
        let with_niter = |niter, resample| EvalParams {
            niter,
            resample,
            ..Default::default()
        };
        assert_eq!(auto_niter(&with_niter(None, true), 2.0), 100);
        assert_eq!(auto_niter(&with_niter(Some(0), true), 0.5), 400);
        assert_eq!(auto_niter(&with_niter(Some(123), true), 2.0), 123);
        assert_eq!(auto_niter(&with_niter(None, false), 2.0), 200);
    }

    #[test]
    fn eval_params_default_diameter_matches_python_none() {
        assert_eq!(EvalParams::default().diameter, None);
    }

    #[test]
    fn eval_params_expose_python_do_3d_default() {
        assert!(!EvalParams::default().do_3d);
    }

    #[test]
    fn do_3d_forces_norm3d_like_python_eval() {
        let params = crate::transforms::NormalizeParams {
            norm3d: false,
            ..Default::default()
        };
        let two_d = eval_normalize_params(Some(&params), 3, false);
        assert!(!two_d.norm3d);

        let three_d = eval_normalize_params(Some(&params), 3, true);
        assert!(three_d.norm3d);
    }

    #[test]
    fn eval_mode_matches_python_eval_branch_priority() {
        let params = EvalParams::default();
        assert_eq!(eval_mode(&params), EvalMode::TwoD);

        let params = EvalParams {
            stitch_threshold: 0.1,
            ..Default::default()
        };
        assert_eq!(eval_mode(&params), EvalMode::StitchStack);

        let params = EvalParams {
            do_3d: true,
            stitch_threshold: 0.1,
            ..Default::default()
        };
        assert_eq!(eval_mode(&params), EvalMode::ThreeD);
    }

    #[test]
    fn scaled_len_matches_python_int_truncation() {
        assert_eq!(super::scaled_len(101, 0.5), 50);
        assert_eq!(super::scaled_len(5, 0.19), 1);
        assert_eq!(super::scaled_len(10, 1.9), 19);
    }

    #[test]
    fn output_channels_match_python_negative_indices() {
        assert_eq!(output_channels(3).unwrap(), (0, 1, 2));
        assert_eq!(output_channels(5).unwrap(), (2, 3, 4));
        assert!(output_channels(2).is_err());
    }

    #[test]
    fn batch_tiling_padding_preserves_channel_last_input_values() {
        let img = Array3::from_shape_vec(
            (2, 2, 3),
            vec![
                1.0, 10.0, 100.0, 2.0, 20.0, 200.0, 3.0, 30.0, 300.0, 4.0, 40.0, 400.0,
            ],
        )
        .unwrap();

        let padded = pad_channel_last_image_for_tiling(&img, 1, 0, 1, 0);

        assert_eq!(padded.shape(), &[3, 3, 3]);
        assert_eq!(padded[[0, 1, 1]], 1.0);
        assert_eq!(padded[[1, 1, 1]], 10.0);
        assert_eq!(padded[[2, 1, 1]], 100.0);
        assert_eq!(padded[[0, 2, 2]], 4.0);
        assert_eq!(padded[[1, 2, 2]], 40.0);
        assert_eq!(padded[[2, 2, 2]], 400.0);
    }

    #[test]
    fn cellpose_model_options_match_python_constructor_defaults() {
        let options = CellposeModelOptions::default();
        assert!(!options.gpu);
        assert_eq!(
            options.pretrained_model.as_deref(),
            Some(std::path::Path::new(DEFAULT_MODEL_NAME))
        );
        assert!(options.model_type.is_none());
        assert!(options.diam_mean.is_none());
        assert!(options.device.is_none());
        assert!(options.nchan.is_none());
        assert!(options.use_bfloat16);
        assert_eq!(options.backend, InferenceBackend::Auto);
        assert!(options.config.is_none());
    }

    #[test]
    fn model_names_match_upstream_builtin_order() {
        assert_eq!(MODEL_NAMES, &["cpsam_v2", "cpdino", "cpdino-vitb", "cpsam"]);
    }

    #[test]
    fn effective_bsize_keeps_cpsam_default_and_uses_dino_default() {
        let params = EvalParams::default();
        assert_eq!(effective_bsize(&params, ModelFamily::Cpsam), 256);
        assert_eq!(effective_bsize(&params, ModelFamily::CpdinoVitl), 384);
        assert_eq!(effective_bsize(&params, ModelFamily::CpdinoVitb), 384);
    }

    #[test]
    fn effective_bsize_respects_explicit_override() {
        let params = EvalParams {
            bsize: 512,
            ..Default::default()
        };
        assert_eq!(effective_bsize(&params, ModelFamily::Cpsam), 512);
        assert_eq!(effective_bsize(&params, ModelFamily::CpdinoVitl), 512);
    }

    #[test]
    fn inference_backend_resolves_available_backends() {
        assert_eq!(
            InferenceBackend::Auto.resolve().unwrap(),
            InferenceBackend::Candle
        );
        assert_eq!(
            InferenceBackend::Candle.resolve().unwrap(),
            InferenceBackend::Candle
        );

        #[cfg(feature = "burn")]
        assert_eq!(
            InferenceBackend::Burn.resolve().unwrap(),
            InferenceBackend::Burn
        );
        #[cfg(not(feature = "burn"))]
        {
            let err = InferenceBackend::Burn.resolve().unwrap_err();
            assert!(err.to_string().contains("Burn backend"));
        }
    }

    #[test]
    fn cellpose_model_options_reject_missing_pretrained_model_like_python() {
        let err = match CellposeModel::from_options(CellposeModelOptions {
            pretrained_model: None,
            ..Default::default()
        }) {
            Ok(_) => panic!("Python raises when pretrained_model is None"),
            Err(err) => err,
        };

        assert!(err.to_string().contains("Must specify a pretrained model"));
    }

    #[test]
    fn gaussian_smooth_axis4_matches_scipy_reflect_edge() {
        assert_eq!(reflect_index(-1, 3), 0);
        assert_eq!(reflect_index(-2, 3), 1);
        assert_eq!(reflect_index(3, 3), 2);
        assert_eq!(reflect_index(4, 3), 1);

        let mut arr = Array4::<f32>::zeros((1, 1, 1, 3));
        arr[[0, 0, 0, 0]] = 1.0;
        let smoothed = gaussian_smooth_axis4(&arr, 3, 1.0);

        // scipy.ndimage.gaussian_filter(arr, [0, 0, 0, 1]) defaults:
        // mode="reflect", truncate=4.0.
        let expected = [0.6409149, 0.2960964, 0.06298868];
        for x in 0..3 {
            assert!((smoothed[[0, 0, 0, x]] - expected[x]).abs() < 1e-6);
        }
    }

    #[test]
    fn eval_output_exposes_python_return_grouping() {
        let output = EvalOutput {
            masks: ArrayD::zeros(IxDyn(&[4, 5])),
            flows: ArrayD::zeros(IxDyn(&[2, 4, 5])),
            flow_rgb: ArrayD::zeros(IxDyn(&[4, 5, 3])),
            cellprob: ArrayD::zeros(IxDyn(&[4, 5])),
            styles: ArrayD::zeros(IxDyn(&[256])),
        };

        let (masks, flows, styles) = output.as_python_eval();
        assert_eq!(masks.shape(), &[4, 5]);
        assert_eq!(flows.flow_rgb.shape(), &[4, 5, 3]);
        assert_eq!(flows.d_p.shape(), &[2, 4, 5]);
        assert_eq!(flows.cellprob.shape(), &[4, 5]);
        assert_eq!(styles.shape(), &[256]);

        let flow_list = flows.as_python_list();
        assert!(matches!(flow_list[0], PythonEvalFlow::FlowRgb(_)));
        assert!(matches!(flow_list[1], PythonEvalFlow::Dp(_)));
        assert!(matches!(flow_list[2], PythonEvalFlow::Cellprob(_)));
    }

    #[test]
    fn eval_batch_exposes_python_list_input_grouping() {
        let outputs = vec![
            EvalOutput {
                masks: ArrayD::zeros(IxDyn(&[4, 5])),
                flows: ArrayD::zeros(IxDyn(&[2, 4, 5])),
                flow_rgb: ArrayD::zeros(IxDyn(&[4, 5, 3])),
                cellprob: ArrayD::zeros(IxDyn(&[4, 5])),
                styles: ArrayD::zeros(IxDyn(&[256])),
            },
            EvalOutput {
                masks: ArrayD::zeros(IxDyn(&[6, 7])),
                flows: ArrayD::zeros(IxDyn(&[2, 6, 7])),
                flow_rgb: ArrayD::zeros(IxDyn(&[6, 7, 3])),
                cellprob: ArrayD::zeros(IxDyn(&[6, 7])),
                styles: ArrayD::zeros(IxDyn(&[256])),
            },
        ];

        let batch = as_python_eval_batch(&outputs);
        assert_eq!(batch.masks.len(), 2);
        assert_eq!(batch.flows.len(), 2);
        assert_eq!(batch.styles.len(), 2);
        assert_eq!(batch.masks[1].shape(), &[6, 7]);
        assert_eq!(batch.flows[1].d_p.shape(), &[2, 6, 7]);
        assert_eq!(batch.styles[1].shape(), &[256]);
    }

    #[test]
    fn eval_batch_detects_mixed_shapes_for_python_list_fallback() {
        let same = vec![
            ArrayD::<f32>::zeros(IxDyn(&[4, 5, 3])),
            ArrayD::<f32>::zeros(IxDyn(&[4, 5, 3])),
        ];
        let mixed = vec![
            ArrayD::<f32>::zeros(IxDyn(&[4, 5, 3])),
            ArrayD::<f32>::zeros(IxDyn(&[6, 5, 3])),
        ];

        assert!(eval_batch_has_uniform_yx(&same, None).unwrap());
        assert!(!eval_batch_has_uniform_yx(&mixed, None).unwrap());
    }

    #[test]
    fn eval_batch_reuses_eval_for_rescale_like_python_list_branch() {
        assert!(!eval_batch_should_recurse_for_python_list_branch(
            &EvalParams::default()
        ));
        assert!(eval_batch_should_recurse_for_python_list_branch(
            &EvalParams {
                diameter: Some(15.0),
                ..Default::default()
            }
        ));
        assert!(!eval_batch_should_recurse_for_python_list_branch(
            &EvalParams {
                diameter: Some(30.0),
                ..Default::default()
            }
        ));
    }

    #[test]
    fn stitch_stack_threshold_zero_keeps_python_per_plane_masks() {
        let mut masks = Array3::<i32>::zeros((2, 6, 6));
        masks[[0, 2, 2]] = 1;
        masks[[0, 2, 3]] = 1;
        masks[[1, 2, 2]] = 1;
        masks[[1, 2, 3]] = 1;

        let out = finish_stitch_masks(&masks, 0.0, 15);

        assert_eq!(out, masks);
    }

    #[test]
    fn stitch_plane_min_size_matches_python_compute_masks_branch() {
        assert_eq!(stitch_plane_min_size(0.0, 2, 15), 15);
        assert_eq!(stitch_plane_min_size(0.25, 1, 15), 15);
        assert_eq!(stitch_plane_min_size(0.25, 2, 15), -1);
    }

    #[test]
    fn z_resizing_uses_half_pixel_centres() {
        let arr = Array3::from_shape_fn((4, 1, 1), |(z, _, _)| z as f32);
        let get = |n: usize| {
            super::resize_axis_linear(&arr, 0, n)
                .into_raw_vec_and_offset()
                .0
        };
        assert_eq!(get(1), [1.5]);
        assert_eq!(get(2), [0.5, 2.5]);
        assert_eq!(get(8), [0.0, 0.25, 0.75, 1.25, 1.75, 2.25, 2.75, 3.0]);
    }

    #[test]
    fn labels_are_resized_back_to_the_image() {
        let masks = ndarray::Array2::from_shape_vec((2, 2), vec![1, 2, 3, 4]).unwrap();
        let big = super::resize_labels_2d(&masks, 4, 5);
        assert_eq!(big.dim(), (4, 5));
        assert_eq!(
            (big[[0, 0]], big[[0, 4]], big[[3, 0]], big[[3, 4]]),
            (1, 2, 3, 4)
        );
    }

    #[test]
    fn invalid_eval_params_are_rejected() {
        let ok = EvalParams::default();
        assert!(super::validate_eval_params(&ok).is_ok());
        for bad in [
            EvalParams {
                batch_size: 0,
                ..ok.clone()
            },
            EvalParams {
                bsize: 0,
                ..ok.clone()
            },
            EvalParams {
                tile_overlap: f64::NAN,
                ..ok.clone()
            },
            EvalParams {
                anisotropy: Some(0.0),
                ..ok.clone()
            },
        ] {
            assert!(super::validate_eval_params(&bad).is_err());
        }
    }
}
