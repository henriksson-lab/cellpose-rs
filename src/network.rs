//! ViT-SAM Transformer architecture for Cellpose.
//!
//! Port of cellpose/vit_sam.py — wraps SAM's image encoder from candle-transformers
//! with a custom readout head for flow + cell probability prediction.

use std::collections::HashMap;
use std::io::Read;

use candle_core::{DType, Device, Result, Tensor};
use candle_nn::{Module, VarBuilder};
use candle_transformers::models::segment_anything::image_encoder::ImageEncoderViT;

/// ViT backbone variant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Backbone {
    VitB,
    VitL,
    VitH,
}

impl Backbone {
    pub fn embed_dim(self) -> usize {
        match self {
            Backbone::VitB => 768,
            Backbone::VitL => 1024,
            Backbone::VitH => 1280,
        }
    }

    pub fn depth(self) -> usize {
        match self {
            Backbone::VitB => 12,
            Backbone::VitL => 24,
            Backbone::VitH => 32,
        }
    }

    pub fn num_heads(self) -> usize {
        match self {
            Backbone::VitB => 12,
            Backbone::VitL => 16,
            Backbone::VitH => 16,
        }
    }
}

/// Configuration for the Cellpose-SAM transformer.
#[derive(Clone, Debug)]
pub struct TransformerConfig {
    pub backbone: Backbone,
    /// Patch size (token spatial resolution). Default: 8.
    pub ps: usize,
    /// Number of output channels (dY, dX, cellprob). Default: 3.
    pub nout: usize,
    /// Input tile size for position embeddings. Default: 256.
    pub bsize: usize,
    /// Fraction of layers randomly dropped during training. Default: 0.4.
    pub rdrop: f32,
}

impl Default for TransformerConfig {
    fn default() -> Self {
        Self {
            backbone: Backbone::VitL,
            ps: 8,
            nout: 3,
            bsize: 256,
            rdrop: 0.4,
        }
    }
}

/// Cellpose-SAM transformer model.
///
/// Architecture: SAM ImageEncoderViT + custom readout head.
/// - Encoder: ViT with global attention in all blocks
/// - Readout: Conv2d(256, nout*ps², 1) → ConvTranspose2d(W2, stride=ps)
pub struct Transformer {
    encoder: ImageEncoderViT,
    out: candle_nn::Conv2d,
    w2: Tensor,
    pub diam_labels: f32,
    pub diam_mean: f32,
    /// Python `Transformer.rdrop`; retained as exposed constructor state.
    pub rdrop: f32,
    /// Requested model dtype, matching Python `Transformer.dtype`.
    pub dtype: DType,
    /// Actual execution dtype used by Candle weights.
    pub execution_dtype: DType,
    pub config: TransformerConfig,
}

/// Type alias for Python `CPnetBioImageIO`.
///
/// Python's `CPnetBioImageIO` subclasses `Transformer` for BioImage.IO export
/// state-dict conventions. This Rust port does not implement that alternate
/// loader; the executable network is the same `Transformer`.
#[allow(non_camel_case_types)]
pub type CPnetBioImageIO = Transformer;

/// Rust-style spelling of Python `CPnetBioImageIO`.
pub type CpnetBioImageIo = CPnetBioImageIO;

impl Transformer {
    /// Create a new Cellpose-SAM transformer.
    ///
    /// `vb` should be a VarBuilder rooted at the model state dict. Weight keys expected:
    /// - `encoder.patch_embed.proj.{weight,bias}`
    /// - `encoder.blocks.{i}.{norm1,attn,norm2,mlp}.*`
    /// - `encoder.neck.{0,1,2,3}.*`
    /// - `encoder.pos_embed`
    /// - `out.{weight,bias}`
    /// - `W2`
    /// - `diam_labels`, `diam_mean`
    pub fn new(config: &TransformerConfig, vb: VarBuilder) -> Result<Self> {
        let dtype = vb.dtype();
        Self::new_with_dtype_state(config, vb, dtype, dtype)
    }

    fn new_with_dtype_state(
        config: &TransformerConfig,
        vb: VarBuilder,
        requested_dtype: DType,
        execution_dtype: DType,
    ) -> Result<Self> {
        let bb = config.backbone;
        let ps = config.ps;
        let nout = config.nout;
        let bsize = config.bsize;
        let img_size = bsize;

        // All block indices → global attention everywhere (window_size=0)
        let global_attn_indexes: Vec<usize> = (0..bb.depth()).collect();

        let encoder = ImageEncoderViT::new(
            img_size,
            ps,
            3, // in_chans (RGB)
            bb.embed_dim(),
            bb.depth(),
            bb.num_heads(),
            256,  // out_chans (neck output)
            true, // qkv_bias
            true, // use_rel_pos
            true, // use_abs_pos
            14,   // window_size (unused since all blocks are global)
            &global_attn_indexes,
            vb.pp("encoder"),
        )?;

        // Readout head: Conv2d(256, nout * ps², kernel=1)
        let out = candle_nn::conv2d(256, nout * ps * ps, 1, Default::default(), vb.pp("out"))?;

        // W2: identity matrix reshaped for transposed convolution
        // Shape: (nout*ps², nout, ps, ps) — non-trainable
        let w2 = match vb.get((nout * ps * ps, nout, ps, ps), "W2") {
            Ok(w) => w,
            Err(_) => {
                // Build default W2 = eye(nout*ps²) reshaped
                let eye = Tensor::eye(nout * ps * ps, vb.dtype(), vb.device())?;
                eye.reshape((nout * ps * ps, nout, ps, ps))?
            }
        };

        // Diameter parameters
        let diam_labels = match vb.get(1, "diam_labels") {
            Ok(t) => t.to_dtype(DType::F32)?.to_vec1::<f32>()?[0],
            Err(_) => 30.0,
        };
        let diam_mean = match vb.get(1, "diam_mean") {
            Ok(t) => t.to_dtype(DType::F32)?.to_vec1::<f32>()?[0],
            Err(_) => 30.0,
        };

        Ok(Self {
            encoder,
            out,
            w2,
            diam_labels,
            diam_mean,
            rdrop: config.rdrop,
            dtype: requested_dtype,
            execution_dtype,
            config: config.clone(),
        })
    }

    /// Run forward pass.
    ///
    /// Input:  (batch, 3, H, W)
    /// Output: ((batch, nout, H, W), (batch, 256)) — predictions and style vector
    pub fn forward(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let (b, _c, _h, _w) = x.dims4()?;

        // Process each sample individually to avoid pos_embed broadcast issues
        // in candle's SAM encoder, then concatenate results.
        let ps = self.config.ps;

        let mut preds = Vec::with_capacity(b);
        for i in 0..b {
            let xi = x.narrow(0, i, 1)?;

            // Encoder: (1, 3, H, W) → (1, 256, H/ps, W/ps)
            let enc = self.encoder.forward(&xi)?;

            // Readout: Conv2d → (1, nout*ps², H/ps, W/ps)
            let x1 = self.out.forward(&enc)?;

            // Transpose convolution with W2: → (1, nout, H, W)
            let x1 = x1.conv_transpose2d(
                &self.w2, 0,  // padding
                0,  // output_padding
                ps, // stride
                1,  // dilation
            )?;

            preds.push(x1);
        }

        let x1 = Tensor::cat(&preds, 0)?;

        // Style vector: zeros for backward compatibility
        let device = x.device();
        let style = Tensor::zeros((b, 256), DType::F32, device)?;

        Ok((x1, style))
    }

    /// Get the device this model lives on.
    pub fn device(&self) -> &Device {
        self.w2.device()
    }

    /// Get the dtype of the model weights.
    pub fn w2_dtype(&self) -> DType {
        self.w2.dtype()
    }

    /// Get the dtype requested by the caller, matching Python `Transformer.dtype`.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Get the dtype Candle actually executes with.
    pub fn execution_dtype(&self) -> DType {
        self.execution_dtype
    }
}

/// Load a Cellpose-SAM model from a .pth or .safetensors file.
///
/// Automatically detects format based on file extension.
pub fn load_model(
    path: &std::path::Path,
    config: &TransformerConfig,
    device: &Device,
) -> Result<Transformer> {
    load_model_with_dtype(path, config, device, default_inference_dtype(device))
}

/// Load a Cellpose-SAM model with a specific inference dtype (F32, BF16, or F16).
///
/// Python loads checkpoints as F32 and then casts the module to bfloat16 by
/// default. This mirrors that behavior by loading as F32 first, then casting
/// the VarBuilder to the requested execution dtype.
///
/// When using a 16-bit dtype, weights are loaded in F32 then cast to avoid
/// precision issues during loading.
pub fn load_model_with_dtype(
    path: &std::path::Path,
    config: &TransformerConfig,
    device: &Device,
    dtype: DType,
) -> Result<Transformer> {
    let requested_dtype = dtype;
    let execution_dtype = execution_dtype(dtype, device);

    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();

    // Load weights in their native precision first. Cellpose's canonical
    // CP-SAM file is a PyTorch checkpoint named "cpsam" with no extension.
    let vb = match ext.as_str() {
        "" | "pth" | "pt" => var_builder_from_pth_contiguous(path, DType::F32, device, config)?,
        _ => unsafe { VarBuilder::from_mmaped_safetensors(&[path], DType::F32, device)? },
    };

    let vb = normalize_cellpose_weight_names(vb)?;

    let vb = if execution_dtype != DType::F32 {
        vb.to_dtype(execution_dtype)
    } else {
        vb
    };

    Transformer::new_with_dtype_state(config, vb, requested_dtype, execution_dtype)
}

pub fn default_inference_dtype(_device: &Device) -> DType {
    // Python defaults CP-SAM to bfloat16 regardless of device. The loader may
    // still coerce the execution dtype for Candle backends that cannot run it.
    DType::BF16
}

pub fn execution_dtype(dtype: DType, device: &Device) -> DType {
    if dtype == DType::BF16 && matches!(device, Device::Cpu) {
        DType::F32
    } else {
        dtype
    }
}

fn normalize_cellpose_weight_names<'a>(vb: VarBuilder<'a>) -> Result<VarBuilder<'a>> {
    match (vb.contains_tensor("W2"), vb.contains_tensor("module.W2")) {
        (true, _) => Ok(vb),
        (false, true) => Ok(vb.rename_f(|name| format!("module.{name}"))),
        (false, false) => candle_core::bail!(
            "This model does not appear to be a CP4 model. CP3 models are not compatible with CP4."
        ),
    }
}

fn var_builder_from_pth_contiguous(
    path: &std::path::Path,
    dtype: DType,
    device: &Device,
    config: &TransformerConfig,
) -> Result<VarBuilder<'static>> {
    let pth = candle_core::pickle::PthTensors::new(path, None)?;
    let infos: Vec<_> = pth.tensor_infos().values().cloned().collect();
    let mut tensors = HashMap::with_capacity(infos.len());

    for info in infos {
        let mut tensor = match pth.get(&info.name) {
            Ok(Some(tensor)) => tensor,
            Ok(None) => candle_core::bail!("missing tensor {}", info.name),
            Err(err) if err.to_string().contains("non-contiguous tensors") => {
                read_strided_f32_tensor(path, &info)?
            }
            Err(err) => return Err(err),
        };
        tensor = maybe_interpolate_rel_pos(&info.name, tensor, config)?;
        tensors.insert(info.name, tensor);
    }

    Ok(VarBuilder::from_tensors(tensors, dtype, device))
}

fn maybe_interpolate_rel_pos(
    name: &str,
    tensor: Tensor,
    config: &TransformerConfig,
) -> Result<Tensor> {
    if !(name.contains("rel_pos_h") || name.contains("rel_pos_w")) {
        return Ok(tensor);
    }
    let dims = tensor.dims();
    if dims.len() != 2 {
        return Ok(tensor);
    }
    let target = 2 * (config.bsize / config.ps) - 1;
    if dims[0] == target {
        return Ok(tensor);
    }

    let src = tensor.to_vec2::<f32>()?;
    let old = dims[0];
    let width = dims[1];
    let mut out = vec![0.0f32; target * width];
    let scale = old as f32 / target as f32;

    for y in 0..target {
        let src_y = ((y as f32 + 0.5) * scale - 0.5).clamp(0.0, (old - 1) as f32);
        let y0 = src_y.floor() as usize;
        let y1 = (y0 + 1).min(old - 1);
        let fy = src_y - y0 as f32;
        for x in 0..width {
            out[y * width + x] = src[y0][x] * (1.0 - fy) + src[y1][x] * fy;
        }
    }

    Tensor::from_vec(out, (target, width), &Device::Cpu)
}

fn read_strided_f32_tensor(
    path: &std::path::Path,
    info: &candle_core::pickle::TensorInfo,
) -> Result<Tensor> {
    if info.dtype != DType::F32 {
        candle_core::bail!(
            "cannot copy non-contiguous tensor {} with unsupported dtype {:?}",
            info.name,
            info.dtype
        );
    }

    let zip_reader = std::io::BufReader::new(std::fs::File::open(path)?);
    let mut zip = zip::ZipArchive::new(zip_reader)?;
    let mut reader = zip.by_name(&info.path)?;
    let mut bytes = vec![0u8; info.storage_size * info.dtype.size_in_bytes()];
    reader.read_exact(&mut bytes)?;

    let storage: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();

    let data: Vec<f32> = strided_offsets(&info.layout)
        .into_iter()
        .map(|idx| storage[idx])
        .collect();

    Tensor::from_vec(data, info.layout.dims(), &Device::Cpu)
}

fn strided_offsets(layout: &candle_core::Layout) -> Vec<usize> {
    let dims = layout.dims();
    let strides = layout.stride();
    let elem_count: usize = dims.iter().product();
    let mut offsets = Vec::with_capacity(elem_count);

    for linear in 0..elem_count {
        let mut rem = linear;
        let mut offset = layout.start_offset();
        for axis in (0..dims.len()).rev() {
            let coord = rem % dims[axis];
            rem /= dims[axis];
            offset += coord * strides[axis];
        }
        offsets.push(offset);
    }

    offsets
}

/// Load a Cellpose-SAM model with mutable parameters for training.
///
/// Returns the model and its VarMap (for optimizer and saving).
pub fn load_model_for_training(
    path: &std::path::Path,
    config: &TransformerConfig,
    device: &Device,
) -> Result<(Transformer, candle_nn::VarMap)> {
    let mut var_map = candle_nn::VarMap::new();

    // Load pretrained weights into VarMap
    var_map.load(path)?;

    // Build model from VarMap
    let vb = candle_nn::VarBuilder::from_varmap(&var_map, DType::F32, device);
    let net = Transformer::new(config, vb)?;

    Ok((net, var_map))
}

/// Default model directory (~/.cellpose/models/).
pub fn default_model_dir() -> std::path::PathBuf {
    if let Ok(model_dir) = std::env::var("CELLPOSE_LOCAL_MODELS_PATH") {
        if !model_dir.is_empty() {
            return std::path::PathBuf::from(model_dir);
        }
    }

    let home = std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .unwrap_or_else(|_| ".".to_string());
    std::path::PathBuf::from(home)
        .join(".cellpose")
        .join("models")
}

/// Default path for the CP-SAM model.
pub fn default_model_path() -> std::path::PathBuf {
    default_model_dir().join("cpsam")
}

/// Hugging Face URL for the default CP-SAM model.
const CPSAM_MODEL_URL: &str = "https://huggingface.co/mouseland/cellpose-sam/resolve/main/cpsam";

/// Download the pretrained CP-SAM model.
///
/// Saves to `~/.cellpose/models/cpsam`. Returns the path.
pub fn download_model(
    verbose: bool,
) -> std::result::Result<std::path::PathBuf, Box<dyn std::error::Error>> {
    let dest = default_model_path();

    if dest.exists() {
        if verbose {
            eprintln!("Model already exists at {}", dest.display());
        }
        return Ok(dest);
    }

    let model_dir = default_model_dir();
    std::fs::create_dir_all(&model_dir)?;

    if verbose {
        eprintln!("Downloading CP-SAM model to {} ...", dest.display());
    }

    let client = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(600))
        .redirect(reqwest::redirect::Policy::limited(10))
        .build()?;

    if verbose {
        eprintln!("URL: {}", CPSAM_MODEL_URL);
    }

    let mut response = client.get(CPSAM_MODEL_URL).send()?;

    if !response.status().is_success() {
        return Err(format!("Download failed with status: {}", response.status()).into());
    }

    // Stream to file chunk by chunk to handle large files
    let mut file = std::fs::File::create(&dest)?;
    let size = std::io::copy(&mut response, &mut file)?;

    if verbose {
        eprintln!("Downloaded {} bytes ({:.0} MB)", size, size as f64 / 1e6);
    }

    if size < 1_000_000 {
        // Likely got an error page instead of the model file
        std::fs::remove_file(&dest).ok();
        return Err("Download appears to have failed (file too small). \
            Try downloading manually from Hugging Face and placing it at the model path."
            .into());
    }

    if verbose {
        eprintln!("Saved model to {}", dest.display());
    }

    Ok(dest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_defaults() {
        let cfg = TransformerConfig::default();
        assert_eq!(cfg.backbone, Backbone::VitL);
        assert_eq!(cfg.ps, 8);
        assert_eq!(cfg.nout, 3);
        assert_eq!(cfg.bsize, 256);
        assert_eq!(cfg.rdrop, 0.4);
    }

    #[test]
    fn test_backbone_params() {
        assert_eq!(Backbone::VitL.embed_dim(), 1024);
        assert_eq!(Backbone::VitL.depth(), 24);
        assert_eq!(Backbone::VitL.num_heads(), 16);

        assert_eq!(Backbone::VitB.embed_dim(), 768);
        assert_eq!(Backbone::VitB.depth(), 12);

        assert_eq!(Backbone::VitH.embed_dim(), 1280);
        assert_eq!(Backbone::VitH.depth(), 32);
    }

    #[test]
    fn test_cp4_weight_check_accepts_direct_w2() {
        let device = Device::Cpu;
        let mut tensors = HashMap::new();
        tensors.insert(
            "W2".to_string(),
            Tensor::zeros((1,), DType::F32, &device).unwrap(),
        );

        let vb = VarBuilder::from_tensors(tensors, DType::F32, &device);
        let vb = normalize_cellpose_weight_names(vb).unwrap();

        assert!(vb.contains_tensor("W2"));
    }

    #[test]
    fn test_cp4_weight_check_accepts_module_prefix() {
        let device = Device::Cpu;
        let mut tensors = HashMap::new();
        tensors.insert(
            "module.W2".to_string(),
            Tensor::zeros((1,), DType::F32, &device).unwrap(),
        );

        let vb = VarBuilder::from_tensors(tensors, DType::F32, &device);
        let vb = normalize_cellpose_weight_names(vb).unwrap();

        assert!(vb.contains_tensor("W2"));
        assert!(vb.get(1, "W2").is_ok());
    }

    #[test]
    fn test_cp4_weight_check_rejects_missing_w2() {
        let device = Device::Cpu;
        let vb = VarBuilder::from_tensors(HashMap::new(), DType::F32, &device);

        let err = match normalize_cellpose_weight_names(vb) {
            Ok(_) => panic!("missing W2 should reject non-CP4 weights"),
            Err(err) => err.to_string(),
        };

        assert!(err.contains("does not appear to be a CP4 model"));
    }

    #[test]
    fn default_dtype_matches_python_bfloat16_request() {
        assert_eq!(default_inference_dtype(&Device::Cpu), DType::BF16);
    }

    #[test]
    fn cpu_execution_dtype_falls_back_from_bfloat16() {
        assert_eq!(execution_dtype(DType::BF16, &Device::Cpu), DType::F32);
        assert_eq!(execution_dtype(DType::F32, &Device::Cpu), DType::F32);
    }

    #[test]
    fn requested_dtype_remains_separate_from_cpu_execution_fallback() {
        let requested = default_inference_dtype(&Device::Cpu);
        let executed = execution_dtype(requested, &Device::Cpu);

        assert_eq!(requested, DType::BF16);
        assert_eq!(executed, DType::F32);
    }
}
