//! CP4 transformer-family network architecture for Cellpose.
//!
//! The current executable path is CPSAM, which wraps SAM's image encoder from
//! candle-transformers with a custom readout head for flow + cell probability
//! prediction. The module also carries the model-family boundary needed for
//! upstream CPDINO checkpoints.

use std::collections::HashMap;
use std::io::Read;
use std::time::Instant;

use candle_core::{DType, Device, Result, Shape, Tensor, D};
use candle_nn::var_builder::SimpleBackend;
use candle_nn::{Init, Module, VarBuilder};
use candle_transformers::models::segment_anything::image_encoder::{
    ImageEncoderViT, ImageEncoderViTTiming,
};
use serde::Serialize;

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

/// CP4 model family inferred from model names or checkpoint tensors.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ModelFamily {
    Cpsam,
    CpsamV2,
    CpdinoVitl,
    CpdinoVitb,
}

impl ModelFamily {
    pub fn from_model_name(name: &str) -> Option<Self> {
        match name {
            "cpsam" => Some(Self::Cpsam),
            "cpsam_v2" => Some(Self::CpsamV2),
            "cpdino" | "cpdino_vitl" | "cpdino-vitl" => Some(Self::CpdinoVitl),
            "cpdino_vitb" | "cpdino-vitb" => Some(Self::CpdinoVitb),
            _ => None,
        }
    }

    pub fn canonical_model_name(self) -> &'static str {
        match self {
            Self::Cpsam => "cpsam",
            Self::CpsamV2 => "cpsam_v2",
            Self::CpdinoVitl => "cpdino",
            Self::CpdinoVitb => "cpdino-vitb",
        }
    }

    pub fn default_bsize(self) -> usize {
        match self {
            Self::Cpsam | Self::CpsamV2 => 256,
            Self::CpdinoVitl | Self::CpdinoVitb => 384,
        }
    }

    pub fn embed_dim(self) -> usize {
        match self {
            Self::Cpsam | Self::CpsamV2 | Self::CpdinoVitl => 1024,
            Self::CpdinoVitb => 768,
        }
    }

    pub fn dino_depth(self) -> Result<usize> {
        match self {
            Self::CpdinoVitl => Ok(24),
            Self::CpdinoVitb => Ok(12),
            _ => candle_core::bail!("DINO depth requires a DINO model family"),
        }
    }

    pub fn dino_num_heads(self) -> Result<usize> {
        match self {
            Self::CpdinoVitl => Ok(16),
            Self::CpdinoVitb => Ok(12),
            _ => candle_core::bail!("DINO attention heads require a DINO model family"),
        }
    }

    pub fn is_dino(self) -> bool {
        matches!(self, Self::CpdinoVitl | Self::CpdinoVitb)
    }

    pub fn from_checkpoint_index(index: &CpSamCheckpointIndex) -> Result<Self> {
        match index.tensor("encoder.cls_token") {
            None => Ok(Self::Cpsam),
            Some(_) => {
                let patch = index
                    .tensor("encoder.patch_embed.proj.weight")
                    .ok_or_else(|| {
                        candle_core::Error::msg(
                            "DINO checkpoint is missing encoder.patch_embed.proj.weight",
                        )
                    })?;
                match patch.shape.first().copied() {
                    Some(1024) => Ok(Self::CpdinoVitl),
                    Some(768) => Ok(Self::CpdinoVitb),
                    Some(dim) => candle_core::bail!("unknown DINO feature dimension {dim}"),
                    None => candle_core::bail!(
                        "DINO checkpoint has invalid encoder.patch_embed.proj.weight shape"
                    ),
                }
            }
        }
    }
}

/// Backend-neutral description of the foundational CPDINO tensors.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CpDinoWeightManifest {
    pub family: ModelFamily,
    pub required_core: Vec<String>,
    pub required_blocks: Vec<String>,
    /// Tensors that only some checkpoints contain.
    pub optional: Vec<String>,
}

impl CpDinoWeightManifest {
    pub fn from_family(family: ModelFamily) -> Result<Self> {
        if !family.is_dino() {
            candle_core::bail!("CPDINO manifest requires a DINO model family");
        }
        Ok(Self {
            family,
            required_core: cp_dino_core_weight_names(),
            required_blocks: cp_dino_block_weight_names(family)?,
            optional: cp_dino_optional_weight_names(family)?,
        })
    }

    pub fn missing_from_index(&self, index: &CpSamCheckpointIndex) -> Vec<String> {
        self.required_core
            .iter()
            .filter(|name| !index.tensors.contains_key(*name))
            .cloned()
            .collect()
    }

    pub fn required_all(&self) -> Vec<String> {
        self.required_core
            .iter()
            .chain(self.required_blocks.iter())
            .cloned()
            .collect()
    }

    pub fn missing_required_from_index(&self, index: &CpSamCheckpointIndex) -> Vec<String> {
        self.required_all()
            .into_iter()
            .filter(|name| !index.tensors.contains_key(name))
            .collect()
    }

    pub fn validate_index(&self, index: &CpSamCheckpointIndex) -> Result<()> {
        let inferred = ModelFamily::from_checkpoint_index(index)?;
        if inferred != self.family {
            candle_core::bail!(
                "CPDINO checkpoint family mismatch: expected {:?}, got {:?}",
                self.family,
                inferred
            );
        }
        let missing = self.missing_from_index(index);
        if !missing.is_empty() {
            candle_core::bail!(
                "CPDINO checkpoint is missing {} required core tensor(s): {}",
                missing.len(),
                missing.join(", ")
            );
        }
        Ok(())
    }

    pub fn validate_required_index(&self, index: &CpSamCheckpointIndex) -> Result<()> {
        self.validate_index(index)?;
        let missing = self.missing_required_from_index(index);
        if !missing.is_empty() {
            candle_core::bail!(
                "CPDINO checkpoint is missing {} required full-execution tensor(s): {}",
                missing.len(),
                missing.join(", ")
            );
        }
        Ok(())
    }
}

pub fn cp_dino_core_weight_names() -> Vec<String> {
    [
        "encoder.cls_token",
        "encoder.storage_tokens",
        "encoder.patch_embed.proj.weight",
        "encoder.patch_embed.proj.bias",
        "encoder.norm.weight",
        "encoder.norm.bias",
        "out.weight",
        "out.bias",
        "W2",
    ]
    .into_iter()
    .map(str::to_string)
    .collect()
}

pub fn cp_dino_block_weight_names(family: ModelFamily) -> Result<Vec<String>> {
    let depth = family.dino_depth()?;
    let mut names = Vec::with_capacity(depth * 14);
    for i in 0..depth {
        let block = format!("encoder.blocks.{i}");
        names.extend([
            format!("{block}.norm1.weight"),
            format!("{block}.norm1.bias"),
            format!("{block}.attn.qkv.weight"),
            format!("{block}.attn.qkv.bias"),
            format!("{block}.attn.proj.weight"),
            format!("{block}.attn.proj.bias"),
            format!("{block}.ls1.gamma"),
            format!("{block}.norm2.weight"),
            format!("{block}.norm2.bias"),
            format!("{block}.mlp.fc1.weight"),
            format!("{block}.mlp.fc1.bias"),
            format!("{block}.mlp.fc2.weight"),
            format!("{block}.mlp.fc2.bias"),
            format!("{block}.ls2.gamma"),
        ]);
    }
    Ok(names)
}

fn cp_dino_optional_weight_names(family: ModelFamily) -> Result<Vec<String>> {
    let mut names: Vec<String> = [
        "encoder.rope_embed.periods",
        "encoder.patch_embed.norm.weight",
        "encoder.patch_embed.norm.bias",
        "diam_labels",
        "diam_mean",
    ]
    .map(str::to_string)
    .into();
    names.extend(
        (0..family.dino_depth()?).map(|i| format!("encoder.blocks.{i}.attn.qkv.bias_mask")),
    );
    Ok(names)
}

pub fn cp_dino_required_weight_names(family: ModelFamily) -> Result<Vec<String>> {
    Ok(CpDinoWeightManifest::from_family(family)?.required_all())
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

/// Backend-neutral description of the CP-SAM checkpoint tensors this port uses.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CpSamWeightManifest {
    pub required: Vec<String>,
    pub optional: Vec<String>,
}

impl CpSamWeightManifest {
    pub fn from_config(config: &TransformerConfig) -> Self {
        Self {
            required: cp_sam_required_weight_names(config),
            optional: vec!["diam_labels".to_string(), "diam_mean".to_string()],
        }
    }

    pub fn missing_from_var_builder(&self, vb: &VarBuilder<'_>) -> Vec<String> {
        self.required
            .iter()
            .filter(|name| !vb.contains_tensor(name))
            .cloned()
            .collect()
    }
}

/// Lightweight checkpoint tensor metadata, independent of a concrete backend.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CheckpointTensorInfo {
    /// Logical CP-SAM key used by this crate after prefix normalization.
    pub name: String,
    /// Original key in the checkpoint file.
    pub source_name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub contiguous: bool,
}

/// Backend-neutral index of a CP-SAM checkpoint.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CpSamCheckpointIndex {
    pub tensors: HashMap<String, CheckpointTensorInfo>,
    pub format: String,
}

impl CpSamCheckpointIndex {
    pub fn tensor(&self, name: &str) -> Option<&CheckpointTensorInfo> {
        self.tensors.get(name)
    }

    pub fn validate_manifest(&self, config: &TransformerConfig) -> Result<CpSamWeightManifest> {
        let manifest = CpSamWeightManifest::from_config(config);
        let missing: Vec<_> = manifest
            .required
            .iter()
            .filter(|name| !self.tensors.contains_key(*name))
            .cloned()
            .collect();
        if !missing.is_empty() {
            candle_core::bail!(
                "CP-SAM checkpoint is missing {} required tensor(s): {}",
                missing.len(),
                missing.join(", ")
            );
        }
        Ok(manifest)
    }
}

/// Owned F32 tensor data loaded from a CP-SAM checkpoint.
#[derive(Clone, Debug, PartialEq)]
pub struct OwnedCheckpointTensor {
    pub name: String,
    pub source_name: String,
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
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

/// SAM image encoder, either Candle's fused inference version or one that
/// supports backpropagation.
enum Encoder {
    Inference(ImageEncoderViT),
    Trainable(TrainableEncoder),
}

impl Encoder {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Inference(encoder) => encoder.forward(x),
            Self::Trainable(encoder) => encoder.forward(x),
        }
    }

    fn forward_with_timing(
        &self,
        x: &Tensor,
        timing: &mut ImageEncoderViTTiming,
    ) -> Result<Tensor> {
        match self {
            Self::Inference(encoder) => encoder.forward_with_timing(x, timing),
            Self::Trainable(encoder) => encoder.forward(x),
        }
    }
}

struct TrainableEncoderConfig {
    grid: usize,
    patch_size: usize,
    in_chans: usize,
    embed_dim: usize,
    depth: usize,
    num_heads: usize,
    out_chans: usize,
}

/// The SAM encoder with global attention, written with differentiable ops only.
///
/// Candle's `ImageEncoderViT` uses fused layer-norm, softmax and
/// relative-position kernels that have no backward pass, which silently drops
/// gradients when training through it.
struct TrainableEncoder {
    patch_embed: candle_nn::Conv2d,
    pos_embed: Tensor,
    blocks: Vec<TrainableBlock>,
    neck_conv1: candle_nn::Conv2d,
    neck_norm1: AffineNorm,
    neck_conv2: candle_nn::Conv2d,
    neck_norm2: AffineNorm,
}

struct TrainableBlock {
    norm1: AffineNorm,
    qkv: candle_nn::Linear,
    proj: candle_nn::Linear,
    rel_pos_h: Tensor,
    rel_pos_w: Tensor,
    norm2: AffineNorm,
    lin1: candle_nn::Linear,
    lin2: candle_nn::Linear,
    num_heads: usize,
}

/// Layer norm over the last dimension built from differentiable ops.
struct AffineNorm {
    weight: Tensor,
    bias: Tensor,
}

impl AffineNorm {
    fn new(dim: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            weight: vb.get(dim, "weight")?,
            bias: vb.get(dim, "bias")?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = x.broadcast_sub(&x.mean_keepdim(D::Minus1)?)?;
        let std = (x.sqr()?.mean_keepdim(D::Minus1)? + 1e-6)?.sqrt()?;
        x.broadcast_div(&std)?
            .broadcast_mul(&self.weight)?
            .broadcast_add(&self.bias)
    }

    /// Normalize the channels of an NCHW tensor.
    fn forward_nchw(&self, x: &Tensor) -> Result<Tensor> {
        self.forward(&x.permute((0, 2, 3, 1))?)?
            .permute((0, 3, 1, 2))?
            .contiguous()
    }
}

impl TrainableBlock {
    fn new(cfg: &TrainableEncoderConfig, vb: VarBuilder) -> Result<Self> {
        let dim = cfg.embed_dim;
        let rel_pos_shape = (2 * cfg.grid - 1, dim / cfg.num_heads);
        let attn = vb.pp("attn");
        Ok(Self {
            norm1: AffineNorm::new(dim, vb.pp("norm1"))?,
            qkv: candle_nn::linear(dim, 3 * dim, attn.pp("qkv"))?,
            proj: candle_nn::linear(dim, dim, attn.pp("proj"))?,
            rel_pos_h: attn.get(rel_pos_shape, "rel_pos_h")?,
            rel_pos_w: attn.get(rel_pos_shape, "rel_pos_w")?,
            norm2: AffineNorm::new(dim, vb.pp("norm2"))?,
            lin1: candle_nn::linear(dim, 4 * dim, vb.pp("mlp.lin1"))?,
            lin2: candle_nn::linear(4 * dim, dim, vb.pp("mlp.lin2"))?,
            num_heads: cfg.num_heads,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = (x + self.attention(&self.norm1.forward(x)?)?)?;
        let hidden = self.lin1.forward(&self.norm2.forward(&x)?)?.gelu_erf()?;
        x + self.lin2.forward(&hidden)?
    }

    fn attention(&self, x: &Tensor) -> Result<Tensor> {
        let (batch, h, w, dim) = x.dims4()?;
        let (heads, tokens) = (batch * self.num_heads, h * w);
        let head_dim = dim / self.num_heads;
        let qkv = self
            .qkv
            .forward(&x.reshape((batch, tokens, dim))?)?
            .reshape((batch, tokens, 3, self.num_heads, head_dim))?
            .permute((2, 0, 3, 1, 4))?
            .reshape((3, heads, tokens, head_dim))?;
        let part = |i: usize| qkv.narrow(0, i, 1)?.squeeze(0)?.contiguous();
        let (q, k, v) = (part(0)?, part(1)?, part(2)?);

        let scale = 1.0 / (head_dim as f64).sqrt();
        let attn = (&q * scale)?.matmul(&k.t()?.contiguous()?)?;

        // Decomposed relative positions: bhwc,hkc->bhwk and bhwc,wkc->bhwk.
        let r_h = relative_positions(&self.rel_pos_h, h)?.t()?.contiguous()?;
        let r_w = relative_positions(&self.rel_pos_w, w)?.t()?.contiguous()?;
        let q = q.reshape((heads, h, w, head_dim))?;
        let rel_h = q
            .transpose(0, 1)?
            .reshape((h, heads * w, head_dim))?
            .matmul(&r_h)?
            .reshape((h, heads, w, h))?
            .transpose(0, 1)?;
        let rel_w = q
            .permute((2, 0, 1, 3))?
            .reshape((w, heads * h, head_dim))?
            .matmul(&r_w)?
            .reshape((w, heads, h, w))?
            .permute((1, 2, 0, 3))?;
        let rel = rel_h.unsqueeze(4)?.broadcast_add(&rel_w.unsqueeze(3)?)?;
        let attn = (attn + rel.reshape((heads, tokens, tokens))?)?;

        let out = candle_nn::ops::softmax(&attn, D::Minus1)?
            .matmul(&v)?
            .reshape((batch, self.num_heads, tokens, head_dim))?
            .transpose(1, 2)?
            .reshape((batch, tokens, dim))?;
        self.proj.forward(&out)?.reshape((batch, h, w, dim))
    }
}

/// Gather `[size, size, head_dim]` embeddings for all query/key offsets.
fn relative_positions(table: &Tensor, size: usize) -> Result<Tensor> {
    if table.dim(0)? != 2 * size - 1 {
        candle_core::bail!(
            "relative-position table of length {} does not fit {size} tokens",
            table.dim(0)?
        );
    }
    let index: Vec<u32> = (0..size)
        .flat_map(|q| (0..size).map(move |k| (q + size - 1 - k) as u32))
        .collect();
    let index = Tensor::from_vec(index, size * size, table.device())?;
    table
        .index_select(&index, 0)?
        .reshape((size, size, table.dim(1)?))
}

impl TrainableEncoder {
    fn new(cfg: TrainableEncoderConfig, vb: VarBuilder) -> Result<Self> {
        let patch_cfg = candle_nn::Conv2dConfig {
            stride: cfg.patch_size,
            ..Default::default()
        };
        let neck_cfg = candle_nn::Conv2dConfig {
            padding: 1,
            ..Default::default()
        };
        let (dim, out) = (cfg.embed_dim, cfg.out_chans);
        Ok(Self {
            patch_embed: candle_nn::conv2d(
                cfg.in_chans,
                dim,
                cfg.patch_size,
                patch_cfg,
                vb.pp("patch_embed.proj"),
            )?,
            pos_embed: vb.get((1, cfg.grid, cfg.grid, dim), "pos_embed")?,
            blocks: (0..cfg.depth)
                .map(|i| TrainableBlock::new(&cfg, vb.pp(format!("blocks.{i}"))))
                .collect::<Result<_>>()?,
            neck_conv1: candle_nn::conv2d_no_bias(
                dim,
                out,
                1,
                Default::default(),
                vb.pp("neck.0"),
            )?,
            neck_norm1: AffineNorm::new(out, vb.pp("neck.1"))?,
            neck_conv2: candle_nn::conv2d_no_bias(out, out, 3, neck_cfg, vb.pp("neck.2"))?,
            neck_norm2: AffineNorm::new(out, vb.pp("neck.3"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.forward_with_skips(x, &[])
    }

    /// `skip[block][sample]` makes a sample bypass a block; missing blocks run.
    fn forward_with_skips(&self, x: &Tensor, skip: &[Vec<bool>]) -> Result<Tensor> {
        let mut x = self
            .patch_embed
            .forward(x)?
            .permute((0, 2, 3, 1))?
            .broadcast_add(&self.pos_embed)?;
        for (i, block) in self.blocks.iter().enumerate() {
            let skip = skip.get(i).map(Vec::as_slice).unwrap_or_default();
            if !skip.contains(&true) {
                x = block.forward(&x)?;
            } else if skip.contains(&false) {
                let mask: Vec<f32> = skip.iter().map(|&s| f32::from(u8::from(s))).collect();
                let mask = Tensor::from_vec(mask, (skip.len(), 1, 1, 1), x.device())?;
                let keep = mask.affine(-1.0, 1.0)?;
                x = (x.broadcast_mul(&mask)? + block.forward(&x)?.broadcast_mul(&keep)?)?;
            }
        }
        let x = x.permute((0, 3, 1, 2))?.contiguous()?;
        let x = self
            .neck_norm1
            .forward_nchw(&self.neck_conv1.forward(&x)?)?;
        self.neck_norm2.forward_nchw(&self.neck_conv2.forward(&x)?)
    }
}

/// Cellpose-SAM transformer model.
///
/// Architecture: SAM ImageEncoderViT + custom readout head.
/// - Encoder: ViT with global attention in all blocks
/// - Readout: Conv2d(256, nout*ps², 1) → ConvTranspose2d(W2, stride=ps)
pub struct Transformer {
    encoder: Encoder,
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

/// Optional timing counters for `Transformer::forward`.
#[derive(Clone, Debug, Default, Serialize)]
pub struct TransformerForwardTiming {
    pub total_s: f64,
    pub samples: usize,
    pub encoder_s: f64,
    pub cpdino_norm_s: f64,
    pub cpdino_qkv_s: f64,
    pub cpdino_rope_s: f64,
    pub cpdino_attention_core_s: f64,
    pub cpdino_projection_s: f64,
    pub cpdino_mlp_s: f64,
    pub readout_s: f64,
    pub deconv_s: f64,
    pub concat_s: f64,
    pub style_alloc_s: f64,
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
        let dtype = vb.dtype();
        Self::new_with_dtype_state(config, vb, dtype, dtype)
    }

    /// Build a model whose forward pass supports backpropagation.
    pub fn new_for_training(config: &TransformerConfig, vb: VarBuilder) -> Result<Self> {
        let dtype = vb.dtype();
        let bb = config.backbone;
        let encoder = Encoder::Trainable(TrainableEncoder::new(
            TrainableEncoderConfig {
                grid: config.bsize / config.ps,
                patch_size: config.ps,
                in_chans: 3,
                embed_dim: bb.embed_dim(),
                depth: bb.depth(),
                num_heads: bb.num_heads(),
                out_chans: 256,
            },
            vb.pp("encoder"),
        )?);
        Self::with_encoder(config, vb, encoder, dtype, dtype)
    }

    fn new_with_dtype_state(
        config: &TransformerConfig,
        vb: VarBuilder,
        requested_dtype: DType,
        execution_dtype: DType,
    ) -> Result<Self> {
        let bb = config.backbone;
        let ps = config.ps;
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
        Self::with_encoder(
            config,
            vb,
            Encoder::Inference(encoder),
            requested_dtype,
            execution_dtype,
        )
    }

    fn with_encoder(
        config: &TransformerConfig,
        vb: VarBuilder,
        encoder: Encoder,
        requested_dtype: DType,
        execution_dtype: DType,
    ) -> Result<Self> {
        let ps = config.ps;
        let nout = config.nout;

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
        self.forward_with_timing(x, None)
    }

    /// Directly run the underlying Candle SAM encoder on a full input batch.
    ///
    /// This is intentionally excluded from the normal inference path. It exists
    /// so backend probes can keep the current per-sample workaround honest.
    #[doc(hidden)]
    pub fn probe_batched_encoder_forward(&self, x: &Tensor) -> Result<Tensor> {
        self.encoder.forward(x)
    }

    /// Directly run the underlying Candle SAM encoder with detailed timing.
    #[doc(hidden)]
    pub fn probe_batched_encoder_forward_with_timing(
        &self,
        x: &Tensor,
        timing: &mut ImageEncoderViTTiming,
    ) -> Result<Tensor> {
        self.encoder.forward_with_timing(x, timing)
    }

    /// Like `forward`, with optional stage timing for backend profiling.
    pub fn forward_with_timing(
        &self,
        x: &Tensor,
        mut timing: Option<&mut TransformerForwardTiming>,
    ) -> Result<(Tensor, Tensor)> {
        let total_start = Instant::now();
        let (b, _c, _h, _w) = x.dims4()?;
        if let Some(t) = timing.as_deref_mut() {
            t.samples += b;
        }

        let ps = self.config.ps;

        // Encoder: (B, 3, H, W) -> (B, 256, H/ps, W/ps)
        let t0 = Instant::now();
        let enc = self.encoder.forward(x)?;
        if timing.is_some() {
            synchronize_tensor(&enc)?;
        }
        if let Some(t) = timing.as_deref_mut() {
            t.encoder_s += t0.elapsed().as_secs_f64();
        }

        // Readout: Conv2d -> (B, nout*ps^2, H/ps, W/ps)
        let t0 = Instant::now();
        let x1 = self.out.forward(&enc)?;
        if timing.is_some() {
            synchronize_tensor(&x1)?;
        }
        if let Some(t) = timing.as_deref_mut() {
            t.readout_s += t0.elapsed().as_secs_f64();
        }

        // Transpose convolution with W2: -> (B, nout, H, W)
        let t0 = Instant::now();
        let x1 = x1.conv_transpose2d(
            &self.w2, 0,  // padding
            0,  // output_padding
            ps, // stride
            1,  // dilation
        )?;
        if timing.is_some() {
            synchronize_tensor(&x1)?;
        }
        if let Some(t) = timing.as_deref_mut() {
            t.deconv_s += t0.elapsed().as_secs_f64();
        }

        // Style vector: zeros for backward compatibility
        let device = x.device();
        let t0 = Instant::now();
        let style = Tensor::zeros((b, 256), DType::F32, device)?;
        if timing.is_some() {
            synchronize_tensor(&style)?;
        }
        if let Some(t) = timing.as_deref_mut() {
            t.style_alloc_s += t0.elapsed().as_secs_f64();
            t.total_s += total_start.elapsed().as_secs_f64();
        }

        Ok((x1, style))
    }

    /// Forward pass with stochastic depth, as Python uses while training.
    ///
    /// `skip` holds one entry per encoder block, telling for every sample
    /// whether it bypasses that block.
    pub fn forward_with_skips(&self, x: &Tensor, skip: &[Vec<bool>]) -> Result<Tensor> {
        let Encoder::Trainable(encoder) = &self.encoder else {
            candle_core::bail!("layer dropout needs a model loaded for training");
        };
        self.out
            .forward(&encoder.forward_with_skips(x, skip)?)?
            .conv_transpose2d(&self.w2, 0, 0, self.config.ps, 1)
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

fn synchronize_tensor(tensor: &Tensor) -> Result<()> {
    tensor.device().synchronize()
}

/// Load a Cellpose-SAM model from a .pth or .safetensors file.
///
/// The format is detected from the file contents, because both CP-SAM
/// (`cpsam`) and Python fine-tunes (`cellpose_1712345678.12`) have names
/// without a meaningful extension.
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

    inspect_cp_sam_checkpoint(path, config)?;

    // Load weights in their native precision first.
    let vb = cp_sam_f32_var_builder(path, config, device)?;

    let vb = if execution_dtype != DType::F32 {
        vb.to_dtype(execution_dtype)
    } else {
        vb
    };

    Transformer::new_with_dtype_state(config, vb, requested_dtype, execution_dtype)
}

/// Whether `path` is a PyTorch zip checkpoint; anything else is treated as safetensors.
fn is_pth_checkpoint(path: &std::path::Path) -> Result<bool> {
    let mut magic = Vec::with_capacity(4);
    std::fs::File::open(path)?.take(4).read_to_end(&mut magic)?;
    Ok(magic == b"PK\x03\x04")
}

/// Open a CP-SAM checkpoint with normalized names and prepared position tables.
fn cp_sam_f32_var_builder(
    path: &std::path::Path,
    config: &TransformerConfig,
    device: &Device,
) -> Result<VarBuilder<'static>> {
    let vb = if is_pth_checkpoint(path)? {
        normalize_cellpose_weight_names(var_builder_from_pth_contiguous(
            path,
            DType::F32,
            device,
            config,
        )?)?
    } else {
        // SAFETY: the file must not be modified while mapped. Checkpoints are
        // treated as immutable; downloads are published with an atomic rename.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[path], DType::F32, device)? };
        // PTH already prepares relative-position tables. Preserve lazy mmap reads
        // for other safetensors weights while applying the same preparation here.
        var_builder_with_prepared_rel_pos(normalize_cellpose_weight_names(vb)?, config)
    };
    validate_cp_sam_weight_manifest(&vb, config)?;
    Ok(vb)
}

pub fn default_inference_dtype(_device: &Device) -> DType {
    // Python defaults CP-SAM to bfloat16 regardless of device. The loader may
    // still coerce the execution dtype for Candle backends that cannot run it.
    DType::BF16
}

pub fn execution_dtype(dtype: DType, device: &Device) -> DType {
    // Candle's relative-position attention kernels on CPU and CUDA are F32-only.
    if matches!(dtype, DType::BF16 | DType::F16) && !device.is_metal() {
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

pub fn cp_sam_required_weight_names(config: &TransformerConfig) -> Vec<String> {
    let bb = config.backbone;
    let mut names = vec![
        "encoder.patch_embed.proj.weight".to_string(),
        "encoder.patch_embed.proj.bias".to_string(),
        "encoder.pos_embed".to_string(),
        "encoder.neck.0.weight".to_string(),
        "encoder.neck.1.weight".to_string(),
        "encoder.neck.1.bias".to_string(),
        "encoder.neck.2.weight".to_string(),
        "encoder.neck.3.weight".to_string(),
        "encoder.neck.3.bias".to_string(),
        "out.weight".to_string(),
        "out.bias".to_string(),
        "W2".to_string(),
    ];

    for i in 0..bb.depth() {
        let block = format!("encoder.blocks.{i}");
        names.extend([
            format!("{block}.norm1.weight"),
            format!("{block}.norm1.bias"),
            format!("{block}.attn.qkv.weight"),
            format!("{block}.attn.qkv.bias"),
            format!("{block}.attn.proj.weight"),
            format!("{block}.attn.proj.bias"),
            format!("{block}.attn.rel_pos_h"),
            format!("{block}.attn.rel_pos_w"),
            format!("{block}.norm2.weight"),
            format!("{block}.norm2.bias"),
            format!("{block}.mlp.lin1.weight"),
            format!("{block}.mlp.lin1.bias"),
            format!("{block}.mlp.lin2.weight"),
            format!("{block}.mlp.lin2.bias"),
        ]);
    }

    names
}

pub fn validate_cp_sam_weight_manifest(
    vb: &VarBuilder<'_>,
    config: &TransformerConfig,
) -> Result<CpSamWeightManifest> {
    let manifest = CpSamWeightManifest::from_config(config);
    let missing = manifest.missing_from_var_builder(vb);
    if !missing.is_empty() {
        candle_core::bail!(
            "CP-SAM checkpoint is missing {} required tensor(s): {}",
            missing.len(),
            missing.join(", ")
        );
    }
    Ok(manifest)
}

pub fn inspect_cp_sam_checkpoint(
    path: &std::path::Path,
    config: &TransformerConfig,
) -> Result<CpSamCheckpointIndex> {
    let mut index = if is_pth_checkpoint(path)? {
        inspect_pth_checkpoint(path)?
    } else {
        inspect_safetensors_checkpoint(path)?
    };
    normalize_checkpoint_index_names(&mut index)?;
    index.validate_manifest(config)?;
    Ok(index)
}

pub fn inspect_checkpoint_model_family(path: &std::path::Path) -> Result<ModelFamily> {
    let mut index = if is_pth_checkpoint(path)? {
        inspect_pth_checkpoint(path)?
    } else {
        inspect_safetensors_checkpoint(path)?
    };
    normalize_checkpoint_index_names(&mut index)?;
    ModelFamily::from_checkpoint_index(&index)
}

pub fn load_cp_sam_checkpoint_tensor_f32(
    path: &std::path::Path,
    config: &TransformerConfig,
    name: &str,
) -> Result<OwnedCheckpointTensor> {
    let index = inspect_cp_sam_checkpoint(path, config)?;
    load_cp_sam_checkpoint_tensor_from_index(path, config, &index, name)
}

pub fn load_cp_sam_required_checkpoint_tensors_f32(
    path: &std::path::Path,
    config: &TransformerConfig,
) -> Result<HashMap<String, OwnedCheckpointTensor>> {
    let index = inspect_cp_sam_checkpoint(path, config)?;
    let manifest = CpSamWeightManifest::from_config(config);
    let optional = manifest
        .optional
        .iter()
        .filter(|name| index.tensors.contains_key(*name));
    manifest
        .required
        .iter()
        .chain(optional)
        .map(|name| {
            load_cp_sam_checkpoint_tensor_from_index(path, config, &index, name)
                .map(|tensor| (name.clone(), tensor))
        })
        .collect()
}

pub fn load_cp_dino_required_checkpoint_tensors_f32(
    path: &std::path::Path,
    family: ModelFamily,
) -> Result<(CpSamCheckpointIndex, HashMap<String, OwnedCheckpointTensor>)> {
    let mut index = if is_pth_checkpoint(path)? {
        inspect_pth_checkpoint(path)?
    } else {
        inspect_safetensors_checkpoint(path)?
    };
    normalize_checkpoint_index_names(&mut index)?;
    let manifest = CpDinoWeightManifest::from_family(family)?;
    manifest.validate_required_index(&index)?;
    let optional = manifest
        .optional
        .iter()
        .filter(|name| index.tensors.contains_key(*name))
        .cloned();
    let tensors = manifest
        .required_all()
        .into_iter()
        .chain(optional)
        .map(|name| {
            load_checkpoint_tensor_from_index(path, &index, &name).map(|tensor| (name, tensor))
        })
        .collect::<Result<HashMap<_, _>>>()?;
    Ok((index, tensors))
}

fn load_cp_sam_checkpoint_tensor_from_index(
    path: &std::path::Path,
    config: &TransformerConfig,
    index: &CpSamCheckpointIndex,
    name: &str,
) -> Result<OwnedCheckpointTensor> {
    let info = index
        .tensor(name)
        .ok_or_else(|| candle_core::Error::msg(format!("missing CP-SAM tensor {name}")))?;
    let tensor = load_checkpoint_tensor_by_source_name(path, &index.format, info)?;
    let tensor = maybe_interpolate_rel_pos(name, tensor, config)?.to_dtype(DType::F32)?;
    owned_checkpoint_tensor_from_candle(name, info, tensor)
}

fn load_checkpoint_tensor_from_index(
    path: &std::path::Path,
    index: &CpSamCheckpointIndex,
    name: &str,
) -> Result<OwnedCheckpointTensor> {
    let info = index
        .tensor(name)
        .ok_or_else(|| candle_core::Error::msg(format!("missing checkpoint tensor {name}")))?;
    let tensor = load_checkpoint_tensor_by_source_name(path, &index.format, info)?;
    let tensor = tensor.to_dtype(DType::F32)?;
    owned_checkpoint_tensor_from_candle(name, info, tensor)
}

fn owned_checkpoint_tensor_from_candle(
    name: &str,
    info: &CheckpointTensorInfo,
    tensor: Tensor,
) -> Result<OwnedCheckpointTensor> {
    let shape = tensor.dims().to_vec();
    let data = tensor
        .flatten_all()?
        .to_vec1::<f32>()
        .map_err(|err| candle_core::Error::msg(format!("while reading tensor {name}: {err}")))?;

    Ok(OwnedCheckpointTensor {
        name: name.to_string(),
        source_name: info.source_name.clone(),
        shape,
        data,
    })
}

fn load_checkpoint_tensor_by_source_name(
    path: &std::path::Path,
    format: &str,
    info: &CheckpointTensorInfo,
) -> Result<Tensor> {
    match format {
        "pth" => {
            let pth = candle_core::pickle::PthTensors::new(path, None)?;
            match pth.get(&info.source_name) {
                Ok(Some(tensor)) => Ok(tensor),
                Ok(None) => candle_core::bail!("missing tensor {}", info.source_name),
                Err(err) if err.to_string().contains("non-contiguous tensors") => {
                    let tensor_info =
                        pth.tensor_infos().get(&info.source_name).ok_or_else(|| {
                            candle_core::Error::msg(format!(
                                "missing tensor metadata {}",
                                info.source_name
                            ))
                        })?;
                    read_strided_f32_tensor(path, tensor_info)
                }
                Err(err) => Err(err),
            }
        }
        "safetensors" => unsafe { candle_core::safetensors::MmapedSafetensors::new(path)? }
            .load(&info.source_name, &Device::Cpu),
        other => candle_core::bail!("unsupported checkpoint format {other}"),
    }
}

fn inspect_pth_checkpoint(path: &std::path::Path) -> Result<CpSamCheckpointIndex> {
    let pth = candle_core::pickle::PthTensors::new(path, None)?;
    let tensors = pth
        .tensor_infos()
        .values()
        .map(|info| {
            (
                info.name.clone(),
                CheckpointTensorInfo {
                    name: info.name.clone(),
                    source_name: info.name.clone(),
                    dtype: format!("{:?}", info.dtype),
                    shape: info.layout.dims().to_vec(),
                    contiguous: info.layout.is_contiguous() || info.layout.is_fortran_contiguous(),
                },
            )
        })
        .collect();
    Ok(CpSamCheckpointIndex {
        tensors,
        format: "pth".to_string(),
    })
}

fn inspect_safetensors_checkpoint(path: &std::path::Path) -> Result<CpSamCheckpointIndex> {
    let tensors = unsafe { candle_core::safetensors::MmapedSafetensors::new(path)? }
        .tensors()
        .into_iter()
        .map(|(name, view)| {
            (
                name.clone(),
                CheckpointTensorInfo {
                    name: name.clone(),
                    source_name: name,
                    dtype: format!("{:?}", view.dtype()),
                    shape: view.shape().to_vec(),
                    contiguous: true,
                },
            )
        })
        .collect();
    Ok(CpSamCheckpointIndex {
        tensors,
        format: "safetensors".to_string(),
    })
}

fn normalize_checkpoint_index_names(index: &mut CpSamCheckpointIndex) -> Result<()> {
    match (
        index.tensors.contains_key("W2"),
        index.tensors.contains_key("module.W2"),
    ) {
        (true, _) => Ok(()),
        (false, true) => {
            index.tensors = index
                .tensors
                .values()
                .cloned()
                .map(|mut info| {
                    let logical_name = info
                        .source_name
                        .strip_prefix("module.")
                        .unwrap_or(&info.source_name)
                        .to_string();
                    info.name = logical_name.clone();
                    (logical_name, info)
                })
                .collect();
            Ok(())
        }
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

fn is_rel_pos(name: &str) -> bool {
    matches!(name.rsplit('.').next(), Some("rel_pos_h" | "rel_pos_w"))
}

/// Overlay only the tiny positional tables; all other tensors keep the original
/// mmap-backed lazy retrieval. Prefix normalization precedes this wrapper.
struct PreparedRelPosBackend<'a> {
    base: VarBuilder<'a>,
    config: TransformerConfig,
}
impl SimpleBackend for PreparedRelPosBackend<'_> {
    fn get(
        &self,
        shape: Shape,
        name: &str,
        hints: Init,
        dtype: DType,
        device: &Device,
    ) -> Result<Tensor> {
        if !is_rel_pos(name) {
            return self
                .base
                .clone()
                .set_device(device.clone())
                .get_with_hints_dtype(shape, name, hints, dtype);
        }
        let tensor = self.get_unchecked(name, dtype, device)?;
        if tensor.shape() != &shape {
            candle_core::bail!(
                "shape mismatch for prepared {name}: expected {shape:?}, got {:?}",
                tensor.shape()
            );
        }
        Ok(tensor)
    }
    fn get_unchecked(&self, name: &str, dtype: DType, device: &Device) -> Result<Tensor> {
        if !is_rel_pos(name) {
            return self
                .base
                .clone()
                .set_device(device.clone())
                .get_unchecked_dtype(name, dtype);
        }
        let tensor = self
            .base
            .clone()
            .set_device(Device::Cpu)
            .get_unchecked_dtype(name, DType::F32)?;
        maybe_interpolate_rel_pos(name, tensor, &self.config)?
            .to_dtype(dtype)?
            .to_device(device)
    }
    fn contains_tensor(&self, name: &str) -> bool {
        self.base.contains_tensor(name)
    }
}
fn var_builder_with_prepared_rel_pos<'a>(
    base: VarBuilder<'a>,
    config: &TransformerConfig,
) -> VarBuilder<'a> {
    let dtype = base.dtype();
    let device = base.device().clone();
    VarBuilder::from_backend(
        Box::new(PreparedRelPosBackend {
            base,
            config: config.clone(),
        }),
        dtype,
        device,
    )
}

fn maybe_interpolate_rel_pos(
    name: &str,
    tensor: Tensor,
    config: &TransformerConfig,
) -> Result<Tensor> {
    if !is_rel_pos(name) {
        return Ok(tensor);
    }
    let dims = tensor.dims();
    let width = config.backbone.embed_dim() / config.backbone.num_heads();
    if dims.len() != 2 || dims[0] == 0 || dims[1] != width {
        candle_core::bail!("invalid relative-position table {name}: expected [positive_length, {width}], got {dims:?}");
    }
    if config.ps == 0 || config.bsize == 0 || config.bsize % config.ps != 0 {
        candle_core::bail!(
            "relative-position preparation needs positive bsize divisible by positive patch size"
        );
    }
    let target = (config.bsize / config.ps)
        .checked_mul(2)
        .and_then(|n| n.checked_sub(1))
        .ok_or_else(|| candle_core::Error::msg("relative-position target length overflow"))?;
    let dtype = tensor.dtype();
    if !matches!(dtype, DType::F16 | DType::BF16 | DType::F32 | DType::F64) {
        candle_core::bail!("relative-position table {name} must be floating point");
    }
    if dims[0] == target {
        return Ok(tensor);
    }
    let device = tensor.device().clone();
    let src = tensor
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .to_vec2::<f32>()?;
    let old = dims[0];
    let len = target
        .checked_mul(width)
        .ok_or_else(|| candle_core::Error::msg("relative-position table size overflow"))?;
    let mut out = vec![0.0f32; len];
    // Same half-pixel, align_corners=false rule as the existing PTH path.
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
    Tensor::from_vec(out, (target, width), &Device::Cpu)?
        .to_dtype(dtype)?
        .to_device(&device)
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
    let mut zip = zip::ZipArchive::new(zip_reader).map_err(candle_core::Error::wrap)?;
    let mut reader = zip.by_name(&info.path).map_err(candle_core::Error::wrap)?;
    let byte_len = info
        .storage_size
        .checked_mul(info.dtype.size_in_bytes())
        .filter(|&len| len as u64 <= reader.size())
        .ok_or_else(|| {
            candle_core::Error::msg(format!("invalid storage size for tensor {}", info.name))
        })?;
    let mut bytes = vec![0u8; byte_len];
    reader.read_exact(&mut bytes)?;

    let storage: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();

    let data = strided_values(
        &storage,
        info.layout.dims(),
        info.layout.stride(),
        // Candle's pickle reader stores the start offset in bytes.
        info.layout.start_offset() / info.dtype.size_in_bytes(),
    )
    .ok_or_else(|| candle_core::Error::msg(format!("tensor {} exceeds its storage", info.name)))?;

    Tensor::from_vec(data, info.layout.dims(), &Device::Cpu)
}

/// Gather a strided view in row-major order, or `None` if it leaves `storage`.
fn strided_values(
    storage: &[f32],
    dims: &[usize],
    strides: &[usize],
    start: usize,
) -> Option<Vec<f32>> {
    let elem_count = dims.iter().try_fold(1usize, |n, &d| n.checked_mul(d))?;
    if elem_count > storage.len() || dims.len() != strides.len() {
        return None;
    }
    (0..elem_count)
        .map(|linear| {
            let mut rem = linear;
            let mut offset = start;
            for (&dim, &stride) in dims.iter().zip(strides).rev() {
                offset = offset.checked_add((rem % dim).checked_mul(stride)?)?;
                rem /= dim;
            }
            storage.get(offset).copied()
        })
        .collect()
}

/// Load a Cellpose-SAM model with mutable parameters for training.
///
/// Returns the model and its VarMap (for optimizer and saving).
pub fn load_model_for_training(
    path: &std::path::Path,
    config: &TransformerConfig,
    device: &Device,
) -> Result<(Transformer, candle_nn::VarMap)> {
    let var_map = candle_nn::VarMap::new();
    let pretrained = cp_sam_f32_var_builder(path, config, device)?;
    let manifest = CpSamWeightManifest::from_config(config);
    {
        // `VarMap::load` only overwrites variables that already exist, so the
        // map has to be filled with the pretrained tensors explicitly.
        let mut vars = var_map.data().lock().unwrap_or_else(|e| e.into_inner());
        for name in &manifest.required {
            let tensor = pretrained.get_unchecked_dtype(name, DType::F32)?;
            vars.insert(name.clone(), candle_core::Var::from_tensor(&tensor)?);
        }
        for name in &manifest.optional {
            let tensor = if pretrained.contains_tensor(name) {
                pretrained.get_unchecked_dtype(name, DType::F32)?
            } else {
                Tensor::from_vec(vec![30.0f32], 1, device)?
            };
            vars.insert(name.clone(), candle_core::Var::from_tensor(&tensor)?);
        }
    }

    // Build model from VarMap
    let loaded = var_map.all_vars().len();
    let vb = candle_nn::VarBuilder::from_varmap(&var_map, DType::F32, device);
    let net = Transformer::new_for_training(config, vb)?;
    if var_map.all_vars().len() != loaded {
        candle_core::bail!("model requested tensors that are not in the checkpoint manifest");
    }

    Ok((net, var_map))
}

/// Variables to optimize: everything except the parameters Python creates with
/// `requires_grad=False` and the patch embedding, which it uses detached.
pub fn trainable_vars(var_map: &candle_nn::VarMap) -> Vec<candle_core::Var> {
    let vars = var_map.data().lock().unwrap_or_else(|e| e.into_inner());
    vars.iter()
        .filter(|(name, _)| {
            !matches!(
                name.as_str(),
                "W2" | "diam_labels"
                    | "diam_mean"
                    | "encoder.patch_embed.proj.weight"
                    | "encoder.patch_embed.proj.bias"
            )
        })
        .map(|(_, var)| var.clone())
        .collect()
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
    model_path_for_name("cpsam")
}

pub fn model_path_for_name(model_name: &str) -> std::path::PathBuf {
    default_model_dir().join(model_name)
}

const MODEL_URL_BASE: &str = "https://huggingface.co/mouseland/cellpose-sam/resolve/main/";

/// Download the pretrained CP-SAM model.
///
/// Saves to `~/.cellpose/models/cpsam`. Returns the path.
pub fn download_model(
    verbose: bool,
) -> std::result::Result<std::path::PathBuf, Box<dyn std::error::Error>> {
    download_model_named("cpsam", verbose)
}

pub fn download_model_named(
    model_name: &str,
    verbose: bool,
) -> std::result::Result<std::path::PathBuf, Box<dyn std::error::Error>> {
    let dest = model_path_for_name(model_name);

    if dest.exists() {
        if verbose {
            eprintln!("Model already exists at {}", dest.display());
        }
        return Ok(dest);
    }

    let model_dir = default_model_dir();
    std::fs::create_dir_all(&model_dir)?;

    if verbose {
        eprintln!(
            "Downloading Cellpose model {model_name} to {} ...",
            dest.display()
        );
    }

    let client = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(600))
        .redirect(reqwest::redirect::Policy::limited(10))
        .build()?;

    if verbose {
        eprintln!("URL: {}{}", MODEL_URL_BASE, model_name);
    }

    let mut response = client
        .get(format!("{}{}", MODEL_URL_BASE, model_name))
        .send()?;

    if !response.status().is_success() {
        return Err(format!("Download failed with status: {}", response.status()).into());
    }

    // Stream to a temporary file and rename, so that an interrupted download is
    // never mistaken for a valid model.
    let expected = response.content_length();
    let partial = model_dir.join(format!(".{model_name}.{}.part", std::process::id()));
    let result = (|| -> std::result::Result<(), Box<dyn std::error::Error>> {
        let mut file = std::fs::File::create(&partial)?;
        let size = std::io::copy(&mut response, &mut file)?;
        file.sync_all()?;
        if verbose {
            eprintln!("Downloaded {} bytes ({:.0} MB)", size, size as f64 / 1e6);
        }
        if expected.is_some_and(|expected| expected != size) || size < 1_000_000 {
            return Err("Download appears to have failed (file too small). \
                Try downloading manually from Hugging Face and placing it at the model path."
                .into());
        }
        std::fs::rename(&partial, &dest)?;
        Ok(())
    })();
    if result.is_err() {
        std::fs::remove_file(&partial).ok();
    }
    result?;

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

    fn checkpoint_info(name: &str, shape: Vec<usize>) -> CheckpointTensorInfo {
        CheckpointTensorInfo {
            name: name.to_string(),
            source_name: name.to_string(),
            dtype: "F32".to_string(),
            shape,
            contiguous: true,
        }
    }

    fn checkpoint_index(entries: &[(&str, Vec<usize>)]) -> CpSamCheckpointIndex {
        CpSamCheckpointIndex {
            tensors: entries
                .iter()
                .map(|(name, shape)| ((*name).to_string(), checkpoint_info(name, shape.clone())))
                .collect(),
            format: "test".to_string(),
        }
    }

    #[test]
    fn model_family_maps_python_model_names_and_aliases() {
        assert_eq!(
            ModelFamily::from_model_name("cpsam"),
            Some(ModelFamily::Cpsam)
        );
        assert_eq!(
            ModelFamily::from_model_name("cpsam_v2"),
            Some(ModelFamily::CpsamV2)
        );
        assert_eq!(
            ModelFamily::from_model_name("cpdino"),
            Some(ModelFamily::CpdinoVitl)
        );
        assert_eq!(
            ModelFamily::from_model_name("cpdino-vitb"),
            Some(ModelFamily::CpdinoVitb)
        );
        assert_eq!(
            ModelFamily::from_model_name("cpdino_vitb"),
            Some(ModelFamily::CpdinoVitb)
        );
        assert_eq!(ModelFamily::from_model_name("unknown"), None);
        assert_eq!(ModelFamily::CpdinoVitl.canonical_model_name(), "cpdino");
        assert_eq!(
            ModelFamily::CpdinoVitb.canonical_model_name(),
            "cpdino-vitb"
        );
        assert_eq!(ModelFamily::CpdinoVitl.default_bsize(), 384);
        assert_eq!(ModelFamily::CpdinoVitb.embed_dim(), 768);
        assert!(ModelFamily::CpdinoVitl.is_dino());
        assert!(!ModelFamily::Cpsam.is_dino());
        assert_eq!(ModelFamily::Cpsam.default_bsize(), 256);
    }

    #[test]
    fn model_family_infers_sam_when_cls_token_is_absent() {
        let index = checkpoint_index(&[
            ("W2", vec![192, 3, 8, 8]),
            ("encoder.patch_embed.proj.weight", vec![1024, 3, 8, 8]),
        ]);

        assert_eq!(
            ModelFamily::from_checkpoint_index(&index).unwrap(),
            ModelFamily::Cpsam
        );
    }

    #[test]
    fn model_family_infers_dino_variant_from_patch_feature_dim() {
        let vitl = checkpoint_index(&[
            ("W2", vec![192, 3, 8, 8]),
            ("encoder.cls_token", vec![1, 1, 1024]),
            ("encoder.patch_embed.proj.weight", vec![1024, 3, 16, 16]),
        ]);
        let vitb = checkpoint_index(&[
            ("W2", vec![192, 3, 8, 8]),
            ("encoder.cls_token", vec![1, 1, 768]),
            ("encoder.patch_embed.proj.weight", vec![768, 3, 16, 16]),
        ]);

        assert_eq!(
            ModelFamily::from_checkpoint_index(&vitl).unwrap(),
            ModelFamily::CpdinoVitl
        );
        assert_eq!(
            ModelFamily::from_checkpoint_index(&vitb).unwrap(),
            ModelFamily::CpdinoVitb
        );
    }

    #[test]
    fn model_family_rejects_unknown_dino_feature_dim() {
        let index = checkpoint_index(&[
            ("W2", vec![192, 3, 8, 8]),
            ("encoder.cls_token", vec![1, 1, 640]),
            ("encoder.patch_embed.proj.weight", vec![640, 3, 16, 16]),
        ]);

        let err = ModelFamily::from_checkpoint_index(&index)
            .unwrap_err()
            .to_string();
        assert!(err.contains("unknown DINO feature dimension 640"));
    }

    #[test]
    fn cp_dino_manifest_validates_foundational_tensors() {
        let mut entries = vec![
            ("encoder.cls_token", vec![1, 1, 1024]),
            ("encoder.storage_tokens", vec![1, 4, 1024]),
            ("encoder.patch_embed.proj.weight", vec![1024, 3, 16, 16]),
            ("encoder.patch_embed.proj.bias", vec![1024]),
            ("encoder.norm.weight", vec![1024]),
            ("encoder.norm.bias", vec![1024]),
            ("out.weight", vec![192, 1024]),
            ("out.bias", vec![192]),
            ("W2", vec![192, 3, 8, 8]),
        ];
        let index = checkpoint_index(&entries);
        let manifest = CpDinoWeightManifest::from_family(ModelFamily::CpdinoVitl).unwrap();
        manifest.validate_index(&index).unwrap();

        entries.retain(|(name, _)| *name != "encoder.storage_tokens");
        let missing_index = checkpoint_index(&entries);
        let err = manifest
            .validate_index(&missing_index)
            .unwrap_err()
            .to_string();
        assert!(err.contains("encoder.storage_tokens"));
    }

    #[test]
    fn cp_dino_manifest_accepts_checkpoints_without_patch_embed_norm() {
        let index = checkpoint_index(&[
            ("encoder.cls_token", vec![1, 1, 768]),
            ("encoder.storage_tokens", vec![1, 4, 768]),
            ("encoder.patch_embed.proj.weight", vec![768, 3, 16, 16]),
            ("encoder.patch_embed.proj.bias", vec![768]),
            ("encoder.norm.weight", vec![768]),
            ("encoder.norm.bias", vec![768]),
            ("out.weight", vec![192, 768]),
            ("out.bias", vec![192]),
            ("W2", vec![192, 3, 8, 8]),
        ]);
        let manifest = CpDinoWeightManifest::from_family(ModelFamily::CpdinoVitb).unwrap();

        manifest.validate_index(&index).unwrap();
    }

    #[test]
    fn cp_dino_family_exposes_block_topology_metadata() {
        assert_eq!(ModelFamily::CpdinoVitl.dino_depth().unwrap(), 24);
        assert_eq!(ModelFamily::CpdinoVitl.dino_num_heads().unwrap(), 16);
        assert_eq!(ModelFamily::CpdinoVitb.dino_depth().unwrap(), 12);
        assert_eq!(ModelFamily::CpdinoVitb.dino_num_heads().unwrap(), 12);
        assert!(ModelFamily::Cpsam.dino_depth().is_err());
    }

    #[test]
    fn cp_dino_block_weight_names_cover_attention_mlp_and_layerscale() {
        let vitb = cp_dino_block_weight_names(ModelFamily::CpdinoVitb).unwrap();
        let vitl = cp_dino_block_weight_names(ModelFamily::CpdinoVitl).unwrap();

        assert_eq!(vitb.len(), 12 * 14);
        assert_eq!(vitl.len(), 24 * 14);
        assert!(vitb.contains(&"encoder.blocks.0.attn.qkv.weight".to_string()));
        assert!(vitb.contains(&"encoder.blocks.0.ls1.gamma".to_string()));
        assert!(vitb.contains(&"encoder.blocks.0.mlp.fc1.weight".to_string()));
        assert!(vitb.contains(&"encoder.blocks.11.ls2.gamma".to_string()));
        assert!(!vitb.contains(&"encoder.blocks.12.norm1.weight".to_string()));
        assert!(vitl.contains(&"encoder.blocks.23.norm2.bias".to_string()));
    }

    #[test]
    fn cp_dino_full_manifest_reports_missing_block_weights_separately_from_core() {
        let index = checkpoint_index(&[
            ("encoder.cls_token", vec![1, 1, 768]),
            ("encoder.storage_tokens", vec![1, 4, 768]),
            ("encoder.patch_embed.proj.weight", vec![768, 3, 16, 16]),
            ("encoder.patch_embed.proj.bias", vec![768]),
            ("encoder.patch_embed.norm.weight", vec![768]),
            ("encoder.patch_embed.norm.bias", vec![768]),
            ("encoder.norm.weight", vec![768]),
            ("encoder.norm.bias", vec![768]),
            ("out.weight", vec![192, 768]),
            ("out.bias", vec![192]),
            ("W2", vec![192, 3, 8, 8]),
        ]);
        let manifest = CpDinoWeightManifest::from_family(ModelFamily::CpdinoVitb).unwrap();

        manifest.validate_index(&index).unwrap();
        let err = manifest
            .validate_required_index(&index)
            .unwrap_err()
            .to_string();

        assert!(err.contains("required full-execution tensor"));
        assert!(err.contains("encoder.blocks.0.norm1.weight"));
    }

    #[test]
    fn cp_dino_manifest_rejects_non_dino_family_and_variant_mismatch() {
        assert!(CpDinoWeightManifest::from_family(ModelFamily::Cpsam).is_err());

        let index = checkpoint_index(&[
            ("encoder.cls_token", vec![1, 1, 768]),
            ("encoder.storage_tokens", vec![1, 4, 768]),
            ("encoder.patch_embed.proj.weight", vec![768, 3, 16, 16]),
            ("encoder.patch_embed.proj.bias", vec![768]),
            ("encoder.patch_embed.norm.weight", vec![768]),
            ("encoder.patch_embed.norm.bias", vec![768]),
            ("encoder.norm.weight", vec![768]),
            ("encoder.norm.bias", vec![768]),
            ("out.weight", vec![192, 768]),
            ("out.bias", vec![192]),
            ("W2", vec![192, 3, 8, 8]),
        ]);
        let manifest = CpDinoWeightManifest::from_family(ModelFamily::CpdinoVitl).unwrap();
        let err = manifest.validate_index(&index).unwrap_err().to_string();
        assert!(err.contains("family mismatch"));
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
    fn cp_sam_weight_manifest_matches_vitl_expected_key_count() {
        let cfg = TransformerConfig::default();
        let manifest = CpSamWeightManifest::from_config(&cfg);

        assert_eq!(manifest.required.len(), 12 + Backbone::VitL.depth() * 14);
        assert!(manifest
            .required
            .contains(&"encoder.patch_embed.proj.weight".to_string()));
        assert!(manifest
            .required
            .contains(&"encoder.blocks.23.attn.rel_pos_w".to_string()));
        assert!(manifest.required.contains(&"W2".to_string()));
        assert_eq!(
            manifest.optional,
            vec!["diam_labels".to_string(), "diam_mean".to_string()]
        );
    }

    #[test]
    fn cp_sam_weight_manifest_validates_required_keys() {
        let device = Device::Cpu;
        let cfg = TransformerConfig {
            backbone: Backbone::VitB,
            ..Default::default()
        };
        let mut tensors = HashMap::new();
        for name in cp_sam_required_weight_names(&cfg) {
            tensors.insert(name, Tensor::zeros((1,), DType::F32, &device).unwrap());
        }

        let vb = VarBuilder::from_tensors(tensors, DType::F32, &device);
        let manifest = validate_cp_sam_weight_manifest(&vb, &cfg).unwrap();

        assert_eq!(manifest.required.len(), 12 + Backbone::VitB.depth() * 14);
    }

    #[test]
    fn cp_sam_weight_manifest_reports_missing_keys() {
        let device = Device::Cpu;
        let cfg = TransformerConfig {
            backbone: Backbone::VitB,
            ..Default::default()
        };
        let mut tensors = HashMap::new();
        for name in cp_sam_required_weight_names(&cfg) {
            if name != "encoder.blocks.0.attn.qkv.weight" {
                tensors.insert(name, Tensor::zeros((1,), DType::F32, &device).unwrap());
            }
        }

        let vb = VarBuilder::from_tensors(tensors, DType::F32, &device);
        let err = validate_cp_sam_weight_manifest(&vb, &cfg)
            .unwrap_err()
            .to_string();

        assert!(err.contains("missing 1 required tensor"));
        assert!(err.contains("encoder.blocks.0.attn.qkv.weight"));
    }

    #[test]
    fn cp_sam_checkpoint_index_normalizes_module_prefix() {
        let cfg = TransformerConfig {
            backbone: Backbone::VitB,
            ..Default::default()
        };
        let tensors = cp_sam_required_weight_names(&cfg)
            .into_iter()
            .map(|name| {
                let source_name = format!("module.{name}");
                (
                    source_name.clone(),
                    CheckpointTensorInfo {
                        name: source_name.clone(),
                        source_name,
                        dtype: "F32".to_string(),
                        shape: vec![1],
                        contiguous: true,
                    },
                )
            })
            .collect();
        let mut index = CpSamCheckpointIndex {
            tensors,
            format: "test".to_string(),
        };

        normalize_checkpoint_index_names(&mut index).unwrap();
        index.validate_manifest(&cfg).unwrap();

        let w2 = index.tensor("W2").unwrap();
        assert_eq!(w2.name, "W2");
        assert_eq!(w2.source_name, "module.W2");
    }

    #[test]
    fn cp_sam_checkpoint_tensor_materializes_w2_when_model_available() {
        let path = default_model_path();
        if !path.exists() {
            eprintln!(
                "Skipping CP-SAM tensor materialization: model not found at {}",
                path.display()
            );
            return;
        }

        let cfg = TransformerConfig::default();
        let tensor = load_cp_sam_checkpoint_tensor_f32(&path, &cfg, "W2").unwrap();

        assert_eq!(tensor.name, "W2");
        assert_eq!(
            tensor.shape,
            vec![cfg.nout * cfg.ps * cfg.ps, cfg.nout, cfg.ps, cfg.ps]
        );
        assert_eq!(tensor.data.len(), tensor.shape.iter().product::<usize>());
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
    fn rel_pos_input(old: usize) -> Tensor {
        let data: Vec<f32> = (0..old)
            .flat_map(|y| (0..64).map(move |x| ((y * 7 + x * 3) % 29) as f32 / 13. - 0.7))
            .collect();
        Tensor::from_vec(data, (old, 64), &Device::Cpu).unwrap()
    }
    #[test]
    fn safetensors_rel_pos_matches_pytorch_half_pixel_fixtures() {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/rel_pos_pytorch.json")).unwrap();
        let cfg = TransformerConfig::default();
        for case in fixture["cases"].as_array().unwrap() {
            let old = case["old"].as_u64().unwrap() as usize;
            let data = maybe_interpolate_rel_pos(
                "encoder.blocks.0.attn.rel_pos_h",
                rel_pos_input(old),
                &cfg,
            )
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
            let mut max_error = 0f64;
            for (y, row) in case["expected"].as_array().unwrap().iter().enumerate() {
                for (j, x) in case["channels"].as_array().unwrap().iter().enumerate() {
                    let error = (data[y][x.as_u64().unwrap() as usize] as f64
                        - row[j].as_f64().unwrap())
                    .abs();
                    max_error = max_error.max(error);
                }
            }
            eprintln!("PyTorch {old}->63 maximum error {max_error}");
            assert!(max_error <= 2e-5, "PyTorch fixture mismatch: {max_error}");
        }
    }
    #[test]
    fn safetensors_rel_pos_mmap_prefix_shape_and_dtype() {
        let path = std::env::temp_dir().join(format!(
            "cellpose-rel-pos-{}.safetensors",
            std::process::id()
        ));
        let mut tensors = HashMap::new();
        tensors.insert(
            "module.W2",
            Tensor::zeros((1,), DType::F32, &Device::Cpu).unwrap(),
        );
        tensors.insert("module.encoder.blocks.0.attn.rel_pos_h", rel_pos_input(27));
        tensors.insert("module.encoder.blocks.0.attn.rel_pos_w", rel_pos_input(127));
        tensors.insert(
            "module.ordinary",
            Tensor::from_vec(vec![3f32, 5., 7.], (3,), &Device::Cpu).unwrap(),
        );
        candle_core::safetensors::save(&tensors, &path).unwrap();
        let base = unsafe {
            VarBuilder::from_mmaped_safetensors(&[&path], DType::F32, &Device::Cpu).unwrap()
        };
        let base = normalize_cellpose_weight_names(base).unwrap();
        let vb = var_builder_with_prepared_rel_pos(base, &TransformerConfig::default());
        assert!(vb.contains_tensor("W2"));
        for suffix in ["h", "w"] {
            let name = format!("encoder.blocks.0.attn.rel_pos_{suffix}");
            let prepared = vb.get((63, 64), &name).unwrap();
            assert_eq!(prepared.dims(), [63, 64]);
            assert_eq!(prepared.dtype(), DType::F32);
            assert!(matches!(prepared.device(), Device::Cpu));
            let half = vb.to_dtype(DType::F16).get((63, 64), &name).unwrap();
            assert_eq!(half.dtype(), DType::F16);
            assert!(vb.get((62, 64), &name).is_err());
        }
        assert_eq!(
            vb.get((3,), "ordinary").unwrap().to_vec1::<f32>().unwrap(),
            [3., 5., 7.]
        );
        assert!(vb.get((2,), "ordinary").is_err());
        std::fs::remove_file(path).unwrap();
    }
    #[test]
    fn safetensors_rel_pos_same_size_and_malformed_shapes() {
        let cfg = TransformerConfig::default();
        let source = rel_pos_input(63);
        let expected = source.to_vec2::<f32>().unwrap();
        let actual =
            maybe_interpolate_rel_pos("module.encoder.blocks.0.attn.rel_pos_w", source, &cfg)
                .unwrap();
        assert_eq!(actual.to_vec2::<f32>().unwrap(), expected);
        for shape in [vec![64], vec![27, 63], vec![1, 27, 64], vec![0, 64]] {
            let tensor = Tensor::zeros(shape, DType::F32, &Device::Cpu).unwrap();
            assert!(
                maybe_interpolate_rel_pos("encoder.blocks.0.attn.rel_pos_h", tensor, &cfg).is_err()
            );
        }
        let bad = TransformerConfig {
            ps: 0,
            ..cfg.clone()
        };
        assert!(maybe_interpolate_rel_pos("rel_pos_h", rel_pos_input(27), &bad).is_err());
        let integer = Tensor::zeros((63, 64), DType::U8, &Device::Cpu).unwrap();
        assert!(maybe_interpolate_rel_pos("rel_pos_h", integer, &cfg).is_err());
        let half = rel_pos_input(27).to_dtype(DType::F16).unwrap();
        assert_eq!(
            maybe_interpolate_rel_pos("rel_pos_h", half, &cfg)
                .unwrap()
                .dtype(),
            DType::F16
        );
        let ordinary = Tensor::zeros((7,), DType::F32, &Device::Cpu).unwrap();
        assert_eq!(
            maybe_interpolate_rel_pos("ordinary_rel_pos_h_suffix", ordinary, &bad)
                .unwrap()
                .dims(),
            [7]
        );
    }
    #[test]
    fn safetensors_rel_pos_overlay_remains_lazy_for_other_weights() {
        use std::sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        };
        struct Spy(Arc<AtomicUsize>);
        impl SimpleBackend for Spy {
            fn get(
                &self,
                s: Shape,
                _name: &str,
                _h: Init,
                dtype: DType,
                dev: &Device,
            ) -> Result<Tensor> {
                self.0.fetch_add(1, Ordering::SeqCst);
                Tensor::zeros(s, dtype, dev)
            }
            fn get_unchecked(&self, _name: &str, dtype: DType, dev: &Device) -> Result<Tensor> {
                self.0.fetch_add(1, Ordering::SeqCst);
                Tensor::zeros((27, 64), dtype, dev)
            }
            fn contains_tensor(&self, _name: &str) -> bool {
                true
            }
        }
        let reads = Arc::new(AtomicUsize::new(0));
        let base = VarBuilder::from_backend(Box::new(Spy(reads.clone())), DType::F32, Device::Cpu);
        let vb = var_builder_with_prepared_rel_pos(base, &TransformerConfig::default());
        assert_eq!(reads.load(Ordering::SeqCst), 0);
        assert!(vb.contains_tensor("ordinary"));
        assert_eq!(reads.load(Ordering::SeqCst), 0);
        assert_eq!(vb.get((3, 4), "ordinary").unwrap().dims(), [3, 4]);
        assert_eq!(reads.load(Ordering::SeqCst), 1);
        assert_eq!(
            vb.get((63, 64), "encoder.blocks.0.attn.rel_pos_h")
                .unwrap()
                .dims(),
            [63, 64]
        );
        assert_eq!(reads.load(Ordering::SeqCst), 2);
    }
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires an exclusive CUDA test slot"]
    fn safetensors_rel_pos_overlay_honors_requested_cuda_device() {
        let device = Device::new_cuda(0).unwrap();
        let mut tensors = HashMap::new();
        tensors.insert(
            "encoder.blocks.0.attn.rel_pos_h".to_string(),
            rel_pos_input(27),
        );
        let base = VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu);
        let vb = var_builder_with_prepared_rel_pos(base, &TransformerConfig::default())
            .set_device(device);
        let actual = vb
            .to_dtype(DType::F16)
            .get((63, 64), "encoder.blocks.0.attn.rel_pos_h")
            .unwrap();
        assert!(matches!(actual.device(), Device::Cuda(_)));
        assert_eq!(actual.dtype(), DType::F16);
        assert_eq!(actual.dims(), [63, 64]);
    }

    #[test]
    fn checkpoint_format_is_detected_from_contents() {
        let dir = std::env::temp_dir().join(format!("cellpose-sniff-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let pth = dir.join("cellpose_1712345678.12");
        std::fs::write(&pth, b"PK\x03\x04rest").unwrap();
        let safetensors = dir.join("mymodel");
        std::fs::write(&safetensors, b"\x08\0\0\0\0\0\0\0{}").unwrap();
        let empty = dir.join("empty.pth");
        std::fs::write(&empty, b"").unwrap();
        assert!(is_pth_checkpoint(&pth).unwrap());
        assert!(!is_pth_checkpoint(&safetensors).unwrap());
        assert!(!is_pth_checkpoint(&empty).unwrap());
        assert!(inspect_checkpoint_model_family(&pth).is_err());
        assert!(inspect_checkpoint_model_family(&empty).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn strided_values_checks_bounds() {
        let storage: Vec<f32> = (0..12).map(|v| v as f32).collect();
        // Transposed 2x3 view starting at element 6.
        assert_eq!(
            strided_values(&storage, &[3, 2], &[1, 3], 6).unwrap(),
            [6.0, 9.0, 7.0, 10.0, 8.0, 11.0]
        );
        assert!(strided_values(&storage, &[3, 2], &[1, 3], 7).is_none());
        assert!(strided_values(&storage, &[usize::MAX, 2], &[1, 3], 0).is_none());
        assert!(strided_values(&storage, &[3, 2], &[usize::MAX, 3], 0).is_none());
    }

    #[test]
    fn half_precision_executes_as_f32_on_cpu() {
        for dtype in [DType::BF16, DType::F16] {
            assert_eq!(execution_dtype(dtype, &Device::Cpu), DType::F32);
        }
    }

    #[test]
    fn training_loader_uses_pretrained_weights_when_model_available() {
        let path = default_model_dir().join("cpsam");
        if !path.exists() {
            return;
        }
        let config = TransformerConfig::default();
        let (net, var_map) = load_model_for_training(&path, &config, &Device::Cpu).unwrap();
        assert!(net.diam_mean > 0.0);
        let want = load_cp_sam_checkpoint_tensor_f32(&path, &config, "out.weight").unwrap();
        let vars = var_map.data().lock().unwrap();
        let got = vars["out.weight"].flatten_all().unwrap();
        assert_eq!(got.to_vec1::<f32>().unwrap(), want.data);
        let total = vars.len();
        drop(vars);
        assert_eq!(trainable_vars(&var_map).len(), total - 5);
    }

    #[test]
    fn trainable_encoder_matches_inference_and_has_correct_gradients() {
        let dev = Device::Cpu;
        let (grid, ps, dim, heads, out) = (4, 2, 8, 2, 4);
        let var_map = candle_nn::VarMap::new();
        let vb = VarBuilder::from_varmap(&var_map, DType::F32, &dev);
        let reference = ImageEncoderViT::new(
            grid * ps,
            ps,
            3,
            dim,
            2,
            heads,
            out,
            true,
            true,
            true,
            0,
            &[0, 1],
            vb.clone(),
        )
        .unwrap();
        // Deterministic pseudo-random values.
        let mut seed = 1u32;
        let mut values = |shape: &Shape, scale: f32| {
            let data: Vec<f32> = (0..shape.elem_count())
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    ((seed >> 16) as f32 / 65536.0 - 0.5) * scale
                })
                .collect();
            Tensor::from_vec(data, shape, &dev).unwrap()
        };
        let mut vars: Vec<_> = var_map
            .data()
            .lock()
            .unwrap()
            .iter()
            .map(|(name, var)| (name.clone(), var.clone()))
            .collect();
        vars.sort_by(|a, b| a.0.cmp(&b.0));
        for (_, var) in &vars {
            var.set(&values(var.shape(), 1.0)).unwrap();
        }
        let encoder = TrainableEncoder::new(
            TrainableEncoderConfig {
                grid,
                patch_size: ps,
                in_chans: 3,
                embed_dim: dim,
                depth: 2,
                num_heads: heads,
                out_chans: out,
            },
            vb,
        )
        .unwrap();
        let x = values(&Shape::from((2, 3, grid * ps, grid * ps)), 2.0);
        let want = reference.forward(&x).unwrap();
        let got = encoder.forward(&x).unwrap();
        let diff = (&got - &want).unwrap().abs().unwrap().max_all().unwrap();
        assert!(diff.to_scalar::<f32>().unwrap() < 1e-4);

        // Skipping both blocks for one sample leaves the other unchanged.
        let skips = vec![vec![true, false]; 2];
        let skipped = encoder.forward_with_skips(&x, &skips).unwrap();
        let sample_diff = |i: usize| {
            let a = skipped.get(i).unwrap();
            let diff = (a - got.get(i).unwrap()).unwrap().abs().unwrap();
            diff.max_all().unwrap().to_scalar::<f32>().unwrap()
        };
        assert!(sample_diff(0) > 1e-3);
        assert!(sample_diff(1) < 1e-6);

        // The fixed W2 deconvolution sits between the encoder and the loss.
        let w2 = values(&Shape::from((out, 1, ps, ps)), 1.0);
        let target = values(&Shape::from((2, 1, grid * ps, grid * ps)), 2.0);
        let loss = || {
            let y = encoder.forward(&x).unwrap();
            let y = y.conv_transpose2d(&w2, 0, 0, ps, 1).unwrap();
            (y - &target).unwrap().sqr().unwrap().sum_all().unwrap()
        };
        let grads = loss().backward().unwrap();
        for (name, var) in &vars {
            let grad = grads
                .get(var)
                .unwrap_or_else(|| panic!("no gradient for {name}"));
            let original = var.as_tensor().copy().unwrap();
            let direction = values(var.shape(), 2.0);
            let step = 2e-3;
            let shifted = |sign: f64| {
                let delta = (&direction * (sign * step)).unwrap();
                var.set(&(&original + delta).unwrap()).unwrap();
                loss().to_scalar::<f32>().unwrap() as f64
            };
            let numeric = (shifted(1.0) - shifted(-1.0)) / (2.0 * step);
            var.set(&original).unwrap();
            let auto = (grad * &direction).unwrap().sum_all().unwrap();
            let auto = auto.to_scalar::<f32>().unwrap() as f64;
            assert!(
                (numeric - auto).abs() < 0.05 * numeric.abs().max(1.0),
                "{name}: numeric {numeric}, autograd {auto}"
            );
        }
    }
}
