//! ViT-SAM Transformer architecture for Cellpose.
//!
//! Port of cellpose/vit_sam.py — wraps SAM's image encoder from candle-transformers
//! with a custom readout head for flow + cell probability prediction.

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
    /// Number of output channels (dx, dy, cellprob). Default: 3.
    pub nout: usize,
    /// Input tile size for position embeddings. Default: 256.
    pub bsize: usize,
}

impl Default for TransformerConfig {
    fn default() -> Self {
        Self {
            backbone: Backbone::VitL,
            ps: 8,
            nout: 3,
            bsize: 256,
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
    pub config: TransformerConfig,
}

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
            3,                // in_chans (RGB)
            bb.embed_dim(),
            bb.depth(),
            bb.num_heads(),
            256,              // out_chans (neck output)
            true,             // qkv_bias
            true,             // use_rel_pos
            true,             // use_abs_pos
            14,               // window_size (unused since all blocks are global)
            &global_attn_indexes,
            vb.pp("encoder"),
        )?;

        // Readout head: Conv2d(256, nout * ps², kernel=1)
        let out = candle_nn::conv2d(
            256,
            nout * ps * ps,
            1,
            Default::default(),
            vb.pp("out"),
        )?;

        // W2: identity matrix reshaped for transposed convolution
        // Shape: (nout*ps², nout, ps, ps) — non-trainable
        let w2 = match vb.get((nout * ps * ps, nout, ps, ps), "W2") {
            Ok(w) => w,
            Err(_) => {
                // Build default W2 = eye(nout*ps²) reshaped
                let eye = Tensor::eye(nout * ps * ps, DType::F32, vb.device())?;
                eye.reshape((nout * ps * ps, nout, ps, ps))?
            }
        };

        // Diameter parameters
        let diam_labels = match vb.get(1, "diam_labels") {
            Ok(t) => t.to_vec1::<f32>()?[0],
            Err(_) => 30.0,
        };
        let diam_mean = match vb.get(1, "diam_mean") {
            Ok(t) => t.to_vec1::<f32>()?[0],
            Err(_) => 30.0,
        };

        Ok(Self {
            encoder,
            out,
            w2,
            diam_labels,
            diam_mean,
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
                &self.w2,
                0,                  // padding
                0,                  // output_padding
                ps,                 // stride
                1,                  // dilation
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
}

/// Load a Cellpose-SAM model from a .pth or .safetensors file.
///
/// Automatically detects format based on file extension.
pub fn load_model(
    path: &std::path::Path,
    config: &TransformerConfig,
    device: &Device,
) -> Result<Transformer> {
    load_model_with_dtype(path, config, device, DType::F32)
}

/// Load a Cellpose-SAM model with a specific dtype (F32 or F16).
///
/// When using F16, weights are loaded in F32 then cast to F16 to avoid
/// precision issues during loading.
pub fn load_model_with_dtype(
    path: &std::path::Path,
    config: &TransformerConfig,
    device: &Device,
    dtype: DType,
) -> Result<Transformer> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();

    // Load weights in their native precision first
    let vb = match ext.as_str() {
        "pth" | "pt" => {
            VarBuilder::from_pth(path, DType::F32, device)?
        }
        _ => unsafe {
            VarBuilder::from_mmaped_safetensors(&[path], DType::F32, device)?
        },
    };

    // If fp16 requested, cast the VarBuilder
    let vb = if dtype == DType::F16 {
        vb.to_dtype(DType::F16)
    } else {
        vb
    };

    Transformer::new(config, vb)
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
    let home = std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .unwrap_or_else(|_| ".".to_string());
    std::path::PathBuf::from(home).join(".cellpose").join("models")
}

/// Default path for the CP-SAM model.
pub fn default_model_path() -> std::path::PathBuf {
    default_model_dir().join("cpsam_global.safetensors")
}

/// Google Drive file ID for the default CP-SAM model.
const CPSAM_GDRIVE_ID: &str = "1zHGFYCqRCTwTPwgEUMNZu0EhQy2zaovg";

/// Download the pretrained CP-SAM model from Google Drive.
///
/// Saves to `~/.cellpose/models/cpsam.pth`. Returns the path.
pub fn download_model(verbose: bool) -> std::result::Result<std::path::PathBuf, Box<dyn std::error::Error>> {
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

    // Google Drive: for large files, use drive.usercontent.google.com with confirm=t
    // to bypass the virus scan warning page.
    let url = format!(
        "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t",
        CPSAM_GDRIVE_ID
    );

    if verbose {
        eprintln!("URL: {}", url);
    }

    let mut response = client.get(&url).send()?;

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
            Try downloading manually from Google Drive and placing at the model path.".into());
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
}
