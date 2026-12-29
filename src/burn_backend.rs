//! Burn backend prototype for CP-SAM inference.
//!
//! Keeping it behind `--features burn-*` gives the prototype a real compile
//! surface without changing the validated Candle default path.

#[cfg(any(feature = "burn-flex", feature = "burn-cuda"))]
use ndarray::Array2;
use ndarray::Array4;
use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};
#[cfg(any(feature = "burn-flex", feature = "burn-cuda"))]
use std::sync::Mutex;
use std::time::Instant;

use crate::core::{InferenceBatchOutput, InferenceNetwork, RunNetTiming};
use crate::error::{CellposeError, Result};
use crate::network::{
    inspect_cp_sam_checkpoint, load_cp_dino_required_checkpoint_tensors_f32,
    load_cp_sam_required_checkpoint_tensors_f32, CpDinoWeightManifest, CpSamCheckpointIndex,
    ModelFamily, OwnedCheckpointTensor, TransformerConfig, TransformerForwardTiming,
};
use burn as _;

/// Human-readable status for the feature-gated Burn backend.
pub const STATUS: &str =
    "Burn backend was compiled without an executable Burn tensor backend; rebuild with --features burn-flex or --features burn-cuda";

/// Return the current unsupported-backend error for explicit Burn selection.
pub fn unsupported_backend_error() -> CellposeError {
    CellposeError::Model(STATUS.to_string())
}

/// Feature-gated Burn CP-SAM prototype.
pub struct BurnCpsamModel {
    pub model_path: PathBuf,
    pub config: TransformerConfig,
    pub checkpoint: CpSamCheckpointIndex,
    pub weights: BurnCpSamWeights,
    /// CUDA device used by the `burn-cuda` backend.
    pub device_ordinal: usize,
    #[cfg(feature = "burn-flex")]
    flex_tensors: Mutex<Option<BurnCpsamTensors>>,
    #[cfg(feature = "burn-cuda")]
    cuda_tensors: Mutex<Option<BurnCpsamTensors>>,
}

/// Feature-gated Burn CPDINO prototype.
pub struct BurnCpdinoModel {
    pub model_path: PathBuf,
    pub config: TransformerConfig,
    pub checkpoint: CpSamCheckpointIndex,
    pub weights: BurnCpDinoWeights,
    /// CUDA device used by the `burn-cuda` backend.
    pub device_ordinal: usize,
    #[cfg(feature = "burn-flex")]
    flex_tensors: Mutex<Option<BurnCpDinoNoRopeTensors>>,
    #[cfg(feature = "burn-cuda")]
    cuda_tensors: Mutex<Option<BurnCpDinoNoRopeTensors>>,
}

/// Owned CP-SAM checkpoint weights staged for Burn parameter loading.
#[derive(Clone, Debug)]
pub struct BurnCpSamWeights {
    pub tensors: HashMap<String, OwnedCheckpointTensor>,
}

/// Burn panics on shape mismatches, so reject inconsistent checkpoints up front.
fn validate_shapes(
    tensors: &HashMap<String, OwnedCheckpointTensor>,
    expected: impl Fn(&str) -> Option<Vec<usize>>,
) -> Result<()> {
    for (name, tensor) in tensors {
        if let Some(want) = expected(name) {
            if tensor.shape != want {
                return Err(CellposeError::Shape(format!(
                    "checkpoint tensor {name} has shape {:?}, expected {want:?}",
                    tensor.shape
                )));
            }
        }
    }
    Ok(())
}

fn cp_sam_expected_shape(name: &str, config: &TransformerConfig) -> Option<Vec<usize>> {
    let dim = config.backbone.embed_dim();
    let ps = config.ps;
    let grid = config.bsize / ps;
    let pixels = config.nout * ps * ps;
    let leaf = name
        .strip_prefix("encoder.blocks.")
        .and_then(|rest| rest.split_once('.'))
        .map_or(name, |(_, leaf)| leaf);
    Some(match leaf {
        "encoder.patch_embed.proj.weight" => vec![dim, 3, ps, ps],
        "encoder.pos_embed" => vec![1, grid, grid, dim],
        "encoder.neck.0.weight" => vec![256, dim, 1, 1],
        "encoder.neck.2.weight" => vec![256, 256, 3, 3],
        "encoder.neck.1.weight" | "encoder.neck.1.bias" => vec![256],
        "encoder.neck.3.weight" | "encoder.neck.3.bias" => vec![256],
        "out.weight" => vec![pixels, 256, 1, 1],
        "out.bias" => vec![pixels],
        "W2" => vec![pixels, config.nout, ps, ps],
        "attn.qkv.weight" => vec![3 * dim, dim],
        "attn.qkv.bias" => vec![3 * dim],
        "attn.proj.weight" => vec![dim, dim],
        "attn.rel_pos_h" | "attn.rel_pos_w" => {
            vec![2 * grid - 1, dim / config.backbone.num_heads()]
        }
        "mlp.lin1.weight" => vec![4 * dim, dim],
        "mlp.lin1.bias" => vec![4 * dim],
        "mlp.lin2.weight" => vec![dim, 4 * dim],
        "encoder.patch_embed.proj.bias"
        | "norm1.weight"
        | "norm1.bias"
        | "norm2.weight"
        | "norm2.bias"
        | "attn.proj.bias"
        | "mlp.lin2.bias" => vec![dim],
        "diam_mean" | "diam_labels" => vec![1],
        _ => return None,
    })
}

fn cp_dino_expected_shape(
    name: &str,
    dim: usize,
    config: &TransformerConfig,
) -> Option<Vec<usize>> {
    let pixels = config.nout * config.ps * config.ps;
    let leaf = name
        .strip_prefix("encoder.blocks.")
        .and_then(|rest| rest.split_once('.'))
        .map_or(name, |(_, leaf)| leaf);
    Some(match leaf {
        "encoder.cls_token" => vec![1, 1, dim],
        "encoder.storage_tokens" => vec![1, 4, dim],
        "out.weight" => vec![pixels, dim],
        "out.bias" => vec![pixels],
        "W2" => vec![pixels, config.nout, config.ps, config.ps],
        "attn.qkv.weight" => vec![3 * dim, dim],
        "attn.qkv.bias" | "attn.qkv.bias_mask" => vec![3 * dim],
        "attn.proj.weight" => vec![dim, dim],
        "mlp.fc1.weight" => vec![4 * dim, dim],
        "mlp.fc1.bias" => vec![4 * dim],
        "mlp.fc2.weight" => vec![dim, 4 * dim],
        "encoder.patch_embed.proj.bias"
        | "encoder.patch_embed.norm.weight"
        | "encoder.patch_embed.norm.bias"
        | "encoder.norm.weight"
        | "encoder.norm.bias"
        | "norm1.weight"
        | "norm1.bias"
        | "norm2.weight"
        | "norm2.bias"
        | "attn.proj.bias"
        | "mlp.fc2.bias"
        | "ls1.gamma"
        | "ls2.gamma" => vec![dim],
        "diam_mean" | "diam_labels" => vec![1],
        _ => return None,
    })
}

fn tile_shape_error(tiles: &Array4<f32>, requirement: &str) -> CellposeError {
    CellposeError::Shape(format!(
        "unsupported tile batch {:?}: {requirement}",
        tiles.shape()
    ))
}

impl BurnCpSamWeights {
    pub fn load(model_path: impl AsRef<Path>, config: &TransformerConfig) -> Result<Self> {
        let tensors = load_cp_sam_required_checkpoint_tensors_f32(model_path.as_ref(), config)?;
        validate_shapes(&tensors, |name| cp_sam_expected_shape(name, config))?;
        Ok(Self { tensors })
    }

    pub fn tensor(&self, name: &str) -> Option<&OwnedCheckpointTensor> {
        self.tensors.get(name)
    }

    pub fn required_len(&self) -> usize {
        self.tensors.len()
    }
}

/// Owned CPDINO checkpoint weights staged separately from the CPSAM tensor set.
#[derive(Clone, Debug)]
pub struct BurnCpDinoWeights {
    pub family: ModelFamily,
    pub tensors: HashMap<String, OwnedCheckpointTensor>,
}

impl BurnCpDinoWeights {
    pub fn from_core_tensors(
        family: ModelFamily,
        tensors: HashMap<String, OwnedCheckpointTensor>,
    ) -> Result<Self> {
        let manifest = CpDinoWeightManifest::from_family(family)?;
        let missing: Vec<_> = manifest
            .required_core
            .iter()
            .filter(|name| !tensors.contains_key(*name))
            .cloned()
            .collect();
        if !missing.is_empty() {
            return Err(CellposeError::Model(format!(
                "CPDINO staged weights are missing {} required core tensor(s): {}",
                missing.len(),
                missing.join(", ")
            )));
        }
        Ok(Self { family, tensors })
    }

    pub fn from_required_tensors(
        family: ModelFamily,
        tensors: HashMap<String, OwnedCheckpointTensor>,
    ) -> Result<Self> {
        let manifest = CpDinoWeightManifest::from_family(family)?;
        let missing: Vec<_> = manifest
            .required_all()
            .into_iter()
            .filter(|name| !tensors.contains_key(name))
            .collect();
        if !missing.is_empty() {
            return Err(CellposeError::Model(format!(
                "CPDINO staged weights are missing {} required full-execution tensor(s): {}",
                missing.len(),
                missing.join(", ")
            )));
        }
        Ok(Self { family, tensors })
    }

    pub fn tensor(&self, name: &str) -> Option<&OwnedCheckpointTensor> {
        self.tensors.get(name)
    }

    pub fn required_len(&self) -> usize {
        self.tensors.len()
    }
}

/// dinov3's ViT-B/16 and ViT-L/16 use `layernormbf16`, i.e. `eps=1e-5`.
const CPDINO_NORM_EPS: f64 = 1e-5;

/// Burn tensors for the CPDINO patch embedding and token normalization.
pub struct BurnCpDinoPatchEmbedTensors {
    pub proj_weight: burn::tensor::Tensor<4>,
    pub proj_bias: burn::tensor::Tensor<1>,
    /// Weight and bias of the optional patch norm; `None` is Python's `nn.Identity`.
    pub norm: Option<(burn::tensor::Tensor<1>, burn::tensor::Tensor<1>)>,
    pub patch_size: usize,
}

impl BurnCpDinoPatchEmbedTensors {
    pub fn forward_tokens(&self, input: burn::tensor::Tensor<4>) -> burn::tensor::Tensor<3> {
        self.forward_tokens_and_grid(input).0
    }

    pub fn forward_tokens_and_grid(
        &self,
        input: burn::tensor::Tensor<4>,
    ) -> (burn::tensor::Tensor<3>, (usize, usize)) {
        let input_channels = input.dims()[1];
        let padding = cpdino_patch_padding(self.patch_size);
        let x = burn::tensor::module::conv2d(
            input,
            self.proj_weight.clone().narrow(1, 0, input_channels),
            Some(self.proj_bias.clone()),
            burn::tensor::ops::ConvOptions::new(
                [self.patch_size, self.patch_size],
                [padding, padding],
                [1, 1],
                1,
            ),
        );
        let [batch, channels, height, width] = x.dims();
        let x = x
            .permute([0, 2, 3, 1])
            .reshape([batch, height * width, channels]);
        let x = match &self.norm {
            Some((weight, bias)) => {
                layer_norm_rank3_last_dim(x, weight.clone(), bias.clone(), CPDINO_NORM_EPS)
            }
            None => x,
        };
        (x, (height, width))
    }
}

pub fn cpdino_patch_padding(patch_size: usize) -> usize {
    if patch_size < 16 {
        patch_size / 2
    } else {
        0
    }
}

pub fn load_burn_cpdino_patch_embed_tensors(
    weights: &BurnCpDinoWeights,
    device: &burn::tensor::Device,
    patch_size: usize,
) -> Result<BurnCpDinoPatchEmbedTensors> {
    let proj_weight = weights
        .tensor("encoder.patch_embed.proj.weight")
        .ok_or_else(|| {
            CellposeError::Model(
                "missing staged Burn tensor encoder.patch_embed.proj.weight".to_string(),
            )
        })?;
    let proj_bias = weights
        .tensor("encoder.patch_embed.proj.bias")
        .ok_or_else(|| {
            CellposeError::Model(
                "missing staged Burn tensor encoder.patch_embed.proj.bias".to_string(),
            )
        })?;
    let norm = match (
        weights.tensor("encoder.patch_embed.norm.weight"),
        weights.tensor("encoder.patch_embed.norm.bias"),
    ) {
        (Some(weight), Some(bias)) => Some((
            checkpoint_tensor_to_burn(weight, device)?,
            checkpoint_tensor_to_burn(bias, device)?,
        )),
        _ => None,
    };

    Ok(BurnCpDinoPatchEmbedTensors {
        proj_weight: checkpoint_tensor_to_burn(proj_weight, device)?,
        proj_bias: checkpoint_tensor_to_burn(proj_bias, device)?,
        norm,
        patch_size,
    })
}

/// Burn tensors for CPDINO's class token and four storage tokens.
pub struct BurnCpDinoTokenTensors {
    pub cls_token: burn::tensor::Tensor<3>,
    pub storage_tokens: burn::tensor::Tensor<3>,
}

impl BurnCpDinoTokenTensors {
    pub fn prepend_to_patch_tokens(
        &self,
        patch_tokens: burn::tensor::Tensor<3>,
    ) -> burn::tensor::Tensor<3> {
        let [batch, _patch_count, channels] = patch_tokens.dims();
        let cls = self.cls_token.clone().expand([batch, 1, channels]);
        let storage = self.storage_tokens.clone().expand([batch, 4, channels]);
        burn::tensor::Tensor::cat(vec![cls, storage, patch_tokens], 1)
    }
}

pub fn load_burn_cpdino_token_tensors(
    weights: &BurnCpDinoWeights,
    device: &burn::tensor::Device,
) -> Result<BurnCpDinoTokenTensors> {
    let cls_token = weights.tensor("encoder.cls_token").ok_or_else(|| {
        CellposeError::Model("missing staged Burn tensor encoder.cls_token".to_string())
    })?;
    let storage_tokens = weights.tensor("encoder.storage_tokens").ok_or_else(|| {
        CellposeError::Model("missing staged Burn tensor encoder.storage_tokens".to_string())
    })?;

    Ok(BurnCpDinoTokenTensors {
        cls_token: checkpoint_tensor_to_burn(cls_token, device)?,
        storage_tokens: checkpoint_tensor_to_burn(storage_tokens, device)?,
    })
}

/// Burn tensors for the CPDINO final token norm, linear readout, and pixel upsampling.
pub struct BurnCpDinoHeadTensors {
    pub norm_weight: burn::tensor::Tensor<1>,
    pub norm_bias: burn::tensor::Tensor<1>,
    pub out_weight: burn::tensor::Tensor<2>,
    pub out_bias: burn::tensor::Tensor<1>,
    pub w2: burn::tensor::Tensor<4>,
}

impl BurnCpDinoHeadTensors {
    pub fn forward_patch_tokens(
        &self,
        patch_tokens: burn::tensor::Tensor<3>,
        grid: (usize, usize),
        patch_size: usize,
        nout: usize,
    ) -> burn::tensor::Tensor<4> {
        let [batch, tokens, _channels] = patch_tokens.dims();
        let (height, width) = grid;
        assert_eq!(
            tokens,
            height * width,
            "CPDINO patch token count must match the output grid"
        );

        let normalized = layer_norm_rank3_last_dim(
            patch_tokens,
            self.norm_weight.clone(),
            self.norm_bias.clone(),
            CPDINO_NORM_EPS,
        );
        let readout = burn::tensor::module::linear(
            normalized,
            self.out_weight.clone(),
            Some(self.out_bias.clone()),
        );
        let readout: burn::tensor::Tensor<4> =
            readout.reshape([batch, height, width, nout * patch_size * patch_size]);
        let readout = readout.permute([0, 3, 1, 2]);
        burn::tensor::module::conv_transpose2d(
            readout,
            self.w2.clone(),
            None,
            burn::tensor::ops::ConvTransposeOptions::new(
                [patch_size, patch_size],
                [0, 0],
                [0, 0],
                [1, 1],
                1,
            ),
        )
    }

    pub fn forward_prefixed_tokens(
        &self,
        tokens: burn::tensor::Tensor<3>,
        grid: (usize, usize),
        patch_size: usize,
        nout: usize,
    ) -> burn::tensor::Tensor<4> {
        let token_count = tokens.dims()[1];
        assert!(
            token_count >= 5,
            "CPDINO token stream must include cls + four storage tokens"
        );
        self.forward_patch_tokens(tokens.narrow(1, 5, token_count - 5), grid, patch_size, nout)
    }

    pub fn forward_patch_tokens_with_timing(
        &self,
        patch_tokens: burn::tensor::Tensor<3>,
        grid: (usize, usize),
        patch_size: usize,
        nout: usize,
        device: &burn::tensor::Device,
        mut timing: Option<&mut TransformerForwardTiming>,
    ) -> Result<burn::tensor::Tensor<4>> {
        let [batch, tokens, _channels] = patch_tokens.dims();
        let (height, width) = grid;
        assert_eq!(
            tokens,
            height * width,
            "CPDINO patch token count must match the output grid"
        );

        let t0 = Instant::now();
        let normalized = layer_norm_rank3_last_dim(
            patch_tokens,
            self.norm_weight.clone(),
            self.norm_bias.clone(),
            CPDINO_NORM_EPS,
        );
        let readout = burn::tensor::module::linear(
            normalized,
            self.out_weight.clone(),
            Some(self.out_bias.clone()),
        );
        let readout: burn::tensor::Tensor<4> =
            readout.reshape([batch, height, width, nout * patch_size * patch_size]);
        let readout = readout.permute([0, 3, 1, 2]);
        sync_burn_for_timing(device, timing.is_some())?;
        if let Some(t) = timing.as_deref_mut() {
            t.readout_s += t0.elapsed().as_secs_f64();
        }

        let t0 = Instant::now();
        let output = burn::tensor::module::conv_transpose2d(
            readout,
            self.w2.clone(),
            None,
            burn::tensor::ops::ConvTransposeOptions::new(
                [patch_size, patch_size],
                [0, 0],
                [0, 0],
                [1, 1],
                1,
            ),
        );
        sync_burn_for_timing(device, timing.is_some())?;
        if let Some(t) = timing.as_deref_mut() {
            t.deconv_s += t0.elapsed().as_secs_f64();
        }
        Ok(output)
    }
}

pub fn load_burn_cpdino_head_tensors(
    weights: &BurnCpDinoWeights,
    device: &burn::tensor::Device,
) -> Result<BurnCpDinoHeadTensors> {
    let norm_weight = weights.tensor("encoder.norm.weight").ok_or_else(|| {
        CellposeError::Model("missing staged Burn tensor encoder.norm.weight".to_string())
    })?;
    let norm_bias = weights.tensor("encoder.norm.bias").ok_or_else(|| {
        CellposeError::Model("missing staged Burn tensor encoder.norm.bias".to_string())
    })?;
    let out_weight = weights
        .tensor("out.weight")
        .ok_or_else(|| CellposeError::Model("missing staged Burn tensor out.weight".to_string()))?;
    let out_bias = weights
        .tensor("out.bias")
        .ok_or_else(|| CellposeError::Model("missing staged Burn tensor out.bias".to_string()))?;
    let w2 = weights
        .tensor("W2")
        .ok_or_else(|| CellposeError::Model("missing staged Burn tensor W2".to_string()))?;

    Ok(BurnCpDinoHeadTensors {
        norm_weight: checkpoint_tensor_to_burn(norm_weight, device)?,
        norm_bias: checkpoint_tensor_to_burn(norm_bias, device)?,
        out_weight: checkpoint_linear_weight_to_burn(out_weight, device)?,
        out_bias: checkpoint_tensor_to_burn(out_bias, device)?,
        w2: checkpoint_tensor_to_burn(w2, device)?,
    })
}

/// Burn tensors for a CPDINO transformer block.
pub struct BurnCpDinoBlockTensors {
    pub norm1_weight: burn::tensor::Tensor<1>,
    pub norm1_bias: burn::tensor::Tensor<1>,
    pub qkv_weight: burn::tensor::Tensor<2>,
    pub qkv_bias: burn::tensor::Tensor<1>,
    pub proj_weight: burn::tensor::Tensor<2>,
    pub proj_bias: burn::tensor::Tensor<1>,
    pub ls1_gamma: burn::tensor::Tensor<1>,
    pub norm2_weight: burn::tensor::Tensor<1>,
    pub norm2_bias: burn::tensor::Tensor<1>,
    pub fc1_weight: burn::tensor::Tensor<2>,
    pub fc1_bias: burn::tensor::Tensor<1>,
    pub fc2_weight: burn::tensor::Tensor<2>,
    pub fc2_bias: burn::tensor::Tensor<1>,
    pub ls2_gamma: burn::tensor::Tensor<1>,
    pub num_heads: usize,
}

pub struct BurnCpDinoRope {
    periods: Vec<f32>,
    head_dim: usize,
}

impl BurnCpDinoRope {
    pub fn from_weights(weights: &BurnCpDinoWeights) -> Result<Self> {
        let head_dim = weights.family.embed_dim() / weights.family.dino_num_heads()?;
        let periods = match weights.tensor("encoder.rope_embed.periods") {
            Some(tensor) => {
                if tensor.shape != [head_dim / 4] {
                    return Err(CellposeError::Model(format!(
                        "CPDINO RoPE periods shape mismatch: expected [{}], got {:?}",
                        head_dim / 4,
                        tensor.shape
                    )));
                }
                tensor.data.clone()
            }
            None => cpdino_default_rope_periods(head_dim),
        };
        Ok(Self { periods, head_dim })
    }

    pub fn sincos(
        &self,
        grid: (usize, usize),
        device: &burn::tensor::Device,
    ) -> (burn::tensor::Tensor<2>, burn::tensor::Tensor<2>) {
        let (height, width) = grid;
        let patch_count = height * width;
        let mut sin = Vec::with_capacity(patch_count * self.head_dim);
        let mut cos = Vec::with_capacity(patch_count * self.head_dim);
        for y in 0..height {
            let coord_h = 2.0 * ((y as f64 + 0.5) / height as f64) - 1.0;
            for x in 0..width {
                let coord_w = 2.0 * ((x as f64 + 0.5) / width as f64) - 1.0;
                let mut angles = Vec::with_capacity(self.head_dim / 2);
                for coord in [coord_h, coord_w] {
                    for period in &self.periods {
                        angles.push(2.0 * std::f64::consts::PI * coord / *period as f64);
                    }
                }
                for _ in 0..2 {
                    for angle in &angles {
                        sin.push(angle.sin() as f32);
                        cos.push(angle.cos() as f32);
                    }
                }
            }
        }
        let sin = burn::tensor::Tensor::<2>::from_data(
            burn::tensor::TensorData::new(sin, vec![patch_count, self.head_dim]),
            device,
        );
        let cos = burn::tensor::Tensor::<2>::from_data(
            burn::tensor::TensorData::new(cos, vec![patch_count, self.head_dim]),
            device,
        );
        (sin, cos)
    }
}

fn cpdino_default_rope_periods(head_dim: usize) -> Vec<f32> {
    (0..head_dim / 4)
        .map(|i| 100_f64.powf(2.0 * i as f64 / (head_dim / 2) as f64) as f32)
        .collect()
}

fn cpdino_rope_rotate_half(x: burn::tensor::Tensor<4>) -> burn::tensor::Tensor<4> {
    let half = x.dims()[3] / 2;
    let x1 = x.clone().narrow(3, 0, half);
    let x2 = x.narrow(3, half, half);
    burn::tensor::Tensor::cat(vec![x2 * -1.0, x1], 3)
}

fn cpdino_rope_apply(
    x: burn::tensor::Tensor<4>,
    sin: burn::tensor::Tensor<2>,
    cos: burn::tensor::Tensor<2>,
) -> burn::tensor::Tensor<4> {
    let [_, _, patch_count, head_dim] = x.dims();
    let sin = sin.reshape([1, 1, patch_count, head_dim]);
    let cos = cos.reshape([1, 1, patch_count, head_dim]);
    x.clone() * cos + cpdino_rope_rotate_half(x) * sin
}

fn cpdino_apply_rope_to_qk(
    q: burn::tensor::Tensor<4>,
    k: burn::tensor::Tensor<4>,
    sin: burn::tensor::Tensor<2>,
    cos: burn::tensor::Tensor<2>,
) -> (burn::tensor::Tensor<4>, burn::tensor::Tensor<4>) {
    let token_count = q.dims()[2];
    let patch_count = sin.dims()[0];
    let prefix = token_count - patch_count;
    let q_prefix = q.clone().narrow(2, 0, prefix);
    let q_patch = q.narrow(2, prefix, patch_count);
    let k_prefix = k.clone().narrow(2, 0, prefix);
    let k_patch = k.narrow(2, prefix, patch_count);
    (
        burn::tensor::Tensor::cat(
            vec![
                q_prefix,
                cpdino_rope_apply(q_patch, sin.clone(), cos.clone()),
            ],
            2,
        ),
        burn::tensor::Tensor::cat(vec![k_prefix, cpdino_rope_apply(k_patch, sin, cos)], 2),
    )
}

impl BurnCpDinoBlockTensors {
    fn attention(
        &self,
        tokens: burn::tensor::Tensor<3>,
        rope: Option<(burn::tensor::Tensor<2>, burn::tensor::Tensor<2>)>,
    ) -> burn::tensor::Tensor<3> {
        self.attention_with_timing(tokens, rope, None, None)
            .expect("Burn CPDINO attention timing sync failed")
    }

    fn attention_with_timing(
        &self,
        tokens: burn::tensor::Tensor<3>,
        rope: Option<(burn::tensor::Tensor<2>, burn::tensor::Tensor<2>)>,
        device: Option<&burn::tensor::Device>,
        mut timing: Option<&mut TransformerForwardTiming>,
    ) -> Result<burn::tensor::Tensor<3>> {
        let [batch, token_count, channels] = tokens.dims();
        let head_dim = channels / self.num_heads;
        let t0 = Instant::now();
        let normalized = layer_norm_rank3_last_dim(
            tokens,
            self.norm1_weight.clone(),
            self.norm1_bias.clone(),
            CPDINO_NORM_EPS,
        );
        if let Some(device) = device {
            sync_burn_for_timing(device, timing.is_some())?;
        }
        if let Some(t) = timing.as_deref_mut() {
            t.cpdino_norm_s += t0.elapsed().as_secs_f64();
        }

        let t0 = Instant::now();
        let qkv = burn::tensor::module::linear(
            normalized,
            self.qkv_weight.clone(),
            Some(self.qkv_bias.clone()),
        );
        let qkv: burn::tensor::Tensor<5> =
            qkv.reshape([batch, token_count, 3, self.num_heads, head_dim]);
        let qkv: burn::tensor::Tensor<5> = qkv.permute([2, 0, 3, 1, 4]);
        let q: burn::tensor::Tensor<4> = qkv.clone().narrow(0, 0, 1).squeeze_dim(0);
        let k: burn::tensor::Tensor<4> = qkv.clone().narrow(0, 1, 1).squeeze_dim(0);
        let v: burn::tensor::Tensor<4> = qkv.narrow(0, 2, 1).squeeze_dim(0);
        if let Some(device) = device {
            sync_burn_for_timing(device, timing.is_some())?;
        }
        if let Some(t) = timing.as_deref_mut() {
            t.cpdino_qkv_s += t0.elapsed().as_secs_f64();
        }

        let t0 = Instant::now();
        let (q, k) = if let Some((sin, cos)) = rope {
            cpdino_apply_rope_to_qk(q, k, sin, cos)
        } else {
            (q, k)
        };
        if let Some(device) = device {
            sync_burn_for_timing(device, timing.is_some())?;
        }
        if let Some(t) = timing.as_deref_mut() {
            t.cpdino_rope_s += t0.elapsed().as_secs_f64();
        }

        let t0 = Instant::now();
        let values = burn::tensor::module::attention(
            q,
            k,
            v,
            None,
            None,
            None,
            burn::backend::ops::AttentionModuleOptions::default(),
        );
        if let Some(device) = device {
            sync_burn_for_timing(device, timing.is_some())?;
        }
        if let Some(t) = timing.as_deref_mut() {
            t.cpdino_attention_core_s += t0.elapsed().as_secs_f64();
        }

        let t0 = Instant::now();
        let values: burn::tensor::Tensor<4> =
            values.reshape([batch, self.num_heads, token_count, head_dim]);
        let values = values
            .permute([0, 2, 1, 3])
            .reshape([batch, token_count, channels]);
        let projected = burn::tensor::module::linear(
            values,
            self.proj_weight.clone(),
            Some(self.proj_bias.clone()),
        );
        if let Some(device) = device {
            sync_burn_for_timing(device, timing.is_some())?;
        }
        if let Some(t) = timing.as_deref_mut() {
            t.cpdino_projection_s += t0.elapsed().as_secs_f64();
        }
        Ok(projected)
    }

    fn mlp(&self, tokens: burn::tensor::Tensor<3>) -> burn::tensor::Tensor<3> {
        let normalized = layer_norm_rank3_last_dim(
            tokens,
            self.norm2_weight.clone(),
            self.norm2_bias.clone(),
            CPDINO_NORM_EPS,
        );
        let hidden = burn::tensor::activation::gelu(burn::tensor::module::linear(
            normalized,
            self.fc1_weight.clone(),
            Some(self.fc1_bias.clone()),
        ));
        burn::tensor::module::linear(hidden, self.fc2_weight.clone(), Some(self.fc2_bias.clone()))
    }

    fn mlp_with_timing(
        &self,
        tokens: burn::tensor::Tensor<3>,
        device: &burn::tensor::Device,
        mut timing: Option<&mut TransformerForwardTiming>,
    ) -> Result<burn::tensor::Tensor<3>> {
        let t0 = Instant::now();
        let output = self.mlp(tokens);
        sync_burn_for_timing(device, timing.is_some())?;
        if let Some(t) = timing.as_deref_mut() {
            t.cpdino_mlp_s += t0.elapsed().as_secs_f64();
        }
        Ok(output)
    }

    pub fn forward_no_rope(&self, tokens: burn::tensor::Tensor<3>) -> burn::tensor::Tensor<3> {
        self.forward(tokens, None)
    }

    pub fn forward(
        &self,
        tokens: burn::tensor::Tensor<3>,
        rope: Option<(burn::tensor::Tensor<2>, burn::tensor::Tensor<2>)>,
    ) -> burn::tensor::Tensor<3> {
        let attention = self.attention(tokens.clone(), rope)
            * self
                .ls1_gamma
                .clone()
                .reshape([1, 1, self.ls1_gamma.dims()[0]]);
        let tokens = tokens + attention;
        let mlp = self.mlp(tokens.clone())
            * self
                .ls2_gamma
                .clone()
                .reshape([1, 1, self.ls2_gamma.dims()[0]]);
        tokens + mlp
    }

    pub fn forward_with_timing(
        &self,
        tokens: burn::tensor::Tensor<3>,
        rope: Option<(burn::tensor::Tensor<2>, burn::tensor::Tensor<2>)>,
        device: &burn::tensor::Device,
        mut timing: Option<&mut TransformerForwardTiming>,
    ) -> Result<burn::tensor::Tensor<3>> {
        let attention =
            self.attention_with_timing(tokens.clone(), rope, Some(device), timing.as_deref_mut())?
                * self
                    .ls1_gamma
                    .clone()
                    .reshape([1, 1, self.ls1_gamma.dims()[0]]);
        let tokens = tokens + attention;
        let mlp = self.mlp_with_timing(tokens.clone(), device, timing.as_deref_mut())?
            * self
                .ls2_gamma
                .clone()
                .reshape([1, 1, self.ls2_gamma.dims()[0]]);
        Ok(tokens + mlp)
    }
}

pub fn load_burn_cpdino_block_tensors(
    weights: &BurnCpDinoWeights,
    block_index: usize,
    num_heads: usize,
    device: &burn::tensor::Device,
) -> Result<BurnCpDinoBlockTensors> {
    let prefix = format!("encoder.blocks.{block_index}");
    let tensor = |suffix: &str| {
        weights
            .tensor(&format!("{prefix}.{suffix}"))
            .ok_or_else(|| {
                CellposeError::Model(format!("missing staged Burn tensor {prefix}.{suffix}"))
            })
    };
    let qkv_bias = cpdino_masked_qkv_bias(weights, &prefix, tensor("attn.qkv.bias")?)?;

    Ok(BurnCpDinoBlockTensors {
        norm1_weight: checkpoint_tensor_to_burn(tensor("norm1.weight")?, device)?,
        norm1_bias: checkpoint_tensor_to_burn(tensor("norm1.bias")?, device)?,
        qkv_weight: checkpoint_linear_weight_to_burn(tensor("attn.qkv.weight")?, device)?,
        qkv_bias: checkpoint_tensor_to_burn(&qkv_bias, device)?,
        proj_weight: checkpoint_linear_weight_to_burn(tensor("attn.proj.weight")?, device)?,
        proj_bias: checkpoint_tensor_to_burn(tensor("attn.proj.bias")?, device)?,
        ls1_gamma: checkpoint_tensor_to_burn(tensor("ls1.gamma")?, device)?,
        norm2_weight: checkpoint_tensor_to_burn(tensor("norm2.weight")?, device)?,
        norm2_bias: checkpoint_tensor_to_burn(tensor("norm2.bias")?, device)?,
        fc1_weight: checkpoint_linear_weight_to_burn(tensor("mlp.fc1.weight")?, device)?,
        fc1_bias: checkpoint_tensor_to_burn(tensor("mlp.fc1.bias")?, device)?,
        fc2_weight: checkpoint_linear_weight_to_burn(tensor("mlp.fc2.weight")?, device)?,
        fc2_bias: checkpoint_tensor_to_burn(tensor("mlp.fc2.bias")?, device)?,
        ls2_gamma: checkpoint_tensor_to_burn(tensor("ls2.gamma")?, device)?,
        num_heads,
    })
}

fn cpdino_masked_qkv_bias(
    weights: &BurnCpDinoWeights,
    prefix: &str,
    qkv_bias: &OwnedCheckpointTensor,
) -> Result<OwnedCheckpointTensor> {
    let dim3 = qkv_bias.data.len();
    if dim3 % 3 != 0 {
        return Err(CellposeError::Model(format!(
            "CPDINO qkv bias length for {prefix}.attn.qkv.bias must be divisible by 3, got {dim3}"
        )));
    }
    let mut masked = qkv_bias.clone();
    let maybe_mask = weights.tensor(&format!("{prefix}.attn.qkv.bias_mask"));
    if let Some(mask) = maybe_mask {
        if mask.data.len() != dim3 {
            return Err(CellposeError::Model(format!(
                "CPDINO qkv bias mask length for {prefix}.attn.qkv.bias_mask must be {dim3}, got {}",
                mask.data.len()
            )));
        }
        for (value, mask) in masked.data.iter_mut().zip(mask.data.iter()) {
            *value *= *mask;
        }
    } else {
        let dim = dim3 / 3;
        for value in &mut masked.data[dim..2 * dim] {
            *value = 0.0;
        }
    }
    Ok(masked)
}

/// Burn tensors for the CPDINO path around the not-yet-ported transformer blocks.
pub struct BurnCpDinoTensors {
    pub patch_embed: BurnCpDinoPatchEmbedTensors,
    pub tokens: BurnCpDinoTokenTensors,
    pub head: BurnCpDinoHeadTensors,
}

impl BurnCpDinoTensors {
    pub fn forward_without_blocks(
        &self,
        input: burn::tensor::Tensor<4>,
        nout: usize,
    ) -> burn::tensor::Tensor<4> {
        let (patch_tokens, grid) = self.patch_embed.forward_tokens_and_grid(input);
        let prefixed = self.tokens.prepend_to_patch_tokens(patch_tokens);
        self.head
            .forward_prefixed_tokens(prefixed, grid, self.patch_embed.patch_size, nout)
    }
}

pub fn load_burn_cpdino_tensors(
    weights: &BurnCpDinoWeights,
    device: &burn::tensor::Device,
    patch_size: usize,
) -> Result<BurnCpDinoTensors> {
    Ok(BurnCpDinoTensors {
        patch_embed: load_burn_cpdino_patch_embed_tensors(weights, device, patch_size)?,
        tokens: load_burn_cpdino_token_tensors(weights, device)?,
        head: load_burn_cpdino_head_tensors(weights, device)?,
    })
}

/// Burn tensors for CPDINO with all transformer blocks loaded.
pub struct BurnCpDinoNoRopeTensors {
    pub stem: BurnCpDinoTensors,
    pub blocks: Vec<BurnCpDinoBlockTensors>,
    pub rope: BurnCpDinoRope,
}

impl BurnCpDinoNoRopeTensors {
    pub fn forward_no_rope(
        &self,
        input: burn::tensor::Tensor<4>,
        nout: usize,
    ) -> burn::tensor::Tensor<4> {
        let (patch_tokens, grid) = self.stem.patch_embed.forward_tokens_and_grid(input);
        let mut tokens = self.stem.tokens.prepend_to_patch_tokens(patch_tokens);
        for block in &self.blocks {
            tokens = block.forward_no_rope(tokens);
        }
        self.stem
            .head
            .forward_prefixed_tokens(tokens, grid, self.stem.patch_embed.patch_size, nout)
    }

    pub fn forward_with_rope(
        &self,
        input: burn::tensor::Tensor<4>,
        nout: usize,
    ) -> burn::tensor::Tensor<4> {
        let device = input.device();
        let (patch_tokens, grid) = self.stem.patch_embed.forward_tokens_and_grid(input);
        let mut tokens = self.stem.tokens.prepend_to_patch_tokens(patch_tokens);
        for block in &self.blocks {
            let (sin, cos) = self.rope.sincos(grid, &device);
            tokens = block.forward(tokens, Some((sin, cos)));
        }
        self.stem
            .head
            .forward_prefixed_tokens(tokens, grid, self.stem.patch_embed.patch_size, nout)
    }

    pub fn forward_with_rope_and_timing(
        &self,
        input: burn::tensor::Tensor<4>,
        nout: usize,
        mut timing: Option<&mut TransformerForwardTiming>,
    ) -> Result<burn::tensor::Tensor<4>> {
        let total_start = Instant::now();
        let device = input.device();
        if let Some(t) = timing.as_deref_mut() {
            t.samples += input.dims()[0];
        }

        let t0 = Instant::now();
        let (patch_tokens, grid) = self.stem.patch_embed.forward_tokens_and_grid(input);
        sync_burn_for_timing(&device, timing.is_some())?;
        if let Some(t) = timing.as_deref_mut() {
            t.encoder_s += t0.elapsed().as_secs_f64();
        }

        let t0 = Instant::now();
        let mut tokens = self.stem.tokens.prepend_to_patch_tokens(patch_tokens);
        sync_burn_for_timing(&device, timing.is_some())?;
        if let Some(t) = timing.as_deref_mut() {
            t.concat_s += t0.elapsed().as_secs_f64();
        }

        for block in &self.blocks {
            let t0 = Instant::now();
            let (sin, cos) = self.rope.sincos(grid, &device);
            sync_burn_for_timing(&device, timing.is_some())?;
            if let Some(t) = timing.as_deref_mut() {
                t.concat_s += t0.elapsed().as_secs_f64();
            }

            let t0 = Instant::now();
            tokens = if timing.is_some() {
                block.forward_with_timing(
                    tokens,
                    Some((sin, cos)),
                    &device,
                    timing.as_deref_mut(),
                )?
            } else {
                block.forward(tokens, Some((sin, cos)))
            };
            sync_burn_for_timing(&device, timing.is_some())?;
            if let Some(t) = timing.as_deref_mut() {
                t.encoder_s += t0.elapsed().as_secs_f64();
            }
        }

        let token_count = tokens.dims()[1];
        let patch_tokens = tokens.narrow(1, 5, token_count - 5);
        let output = self.stem.head.forward_patch_tokens_with_timing(
            patch_tokens,
            grid,
            self.stem.patch_embed.patch_size,
            nout,
            &device,
            timing.as_deref_mut(),
        )?;
        if let Some(t) = timing.as_deref_mut() {
            t.total_s += total_start.elapsed().as_secs_f64();
        }
        Ok(output)
    }
}

pub fn load_burn_cpdino_no_rope_tensors(
    weights: &BurnCpDinoWeights,
    device: &burn::tensor::Device,
    patch_size: usize,
) -> Result<BurnCpDinoNoRopeTensors> {
    let depth = weights.family.dino_depth()?;
    let num_heads = weights.family.dino_num_heads()?;
    let mut blocks = Vec::with_capacity(depth);
    for block_index in 0..depth {
        blocks.push(load_burn_cpdino_block_tensors(
            weights,
            block_index,
            num_heads,
            device,
        )?);
    }

    Ok(BurnCpDinoNoRopeTensors {
        stem: load_burn_cpdino_tensors(weights, device, patch_size)?,
        blocks,
        rope: BurnCpDinoRope::from_weights(weights)?,
    })
}

impl BurnCpsamModel {
    /// Construct the model from an already validated checkpoint index.
    pub fn from_checkpoint_index(
        model_path: impl AsRef<Path>,
        config: TransformerConfig,
        checkpoint: CpSamCheckpointIndex,
    ) -> Self {
        let weights = BurnCpSamWeights {
            tensors: HashMap::new(),
        };
        Self::from_checkpoint_index_and_weights(model_path, config, checkpoint, weights)
    }

    /// Construct the model from validated metadata and staged weights.
    pub fn from_checkpoint_index_and_weights(
        model_path: impl AsRef<Path>,
        config: TransformerConfig,
        checkpoint: CpSamCheckpointIndex,
        weights: BurnCpSamWeights,
    ) -> Self {
        Self {
            model_path: model_path.as_ref().to_path_buf(),
            config,
            checkpoint,
            weights,
            device_ordinal: 0,
            #[cfg(feature = "burn-flex")]
            flex_tensors: Mutex::new(None),
            #[cfg(feature = "burn-cuda")]
            cuda_tensors: Mutex::new(None),
        }
    }

    /// Inspect a CP-SAM checkpoint and construct the model from its
    /// backend-neutral tensor index and owned required weight tensors.
    pub fn new(model_path: impl AsRef<Path>, config: TransformerConfig) -> Result<Self> {
        let checkpoint = inspect_cp_sam_checkpoint(model_path.as_ref(), &config)?;
        let weights = BurnCpSamWeights::load(model_path.as_ref(), &config)?;
        Ok(Self {
            model_path: model_path.as_ref().to_path_buf(),
            config,
            checkpoint,
            weights,
            device_ordinal: 0,
            #[cfg(feature = "burn-flex")]
            flex_tensors: Mutex::new(None),
            #[cfg(feature = "burn-cuda")]
            cuda_tensors: Mutex::new(None),
        })
    }

    pub fn forward_burn_tensors(
        &self,
        input: burn::tensor::Tensor<4>,
        device: &burn::tensor::Device,
    ) -> Result<(burn::tensor::Tensor<4>, burn::tensor::Tensor<2>)> {
        let tensors = load_burn_cpsam_tensors(&self.weights, &self.config, device)?;
        let predictions = tensors.forward(input, self.config.ps);
        let batch = predictions.dims()[0];
        let styles = burn::tensor::Tensor::<2>::zeros([batch, 256], device);
        Ok((predictions, styles))
    }

    #[cfg(any(feature = "burn-flex", feature = "burn-cuda"))]
    fn forward_tiles_with_backend(
        &self,
        tiles: &Array4<f32>,
        device: &burn::tensor::Device,
        tensors: &BurnCpsamTensors,
        mut timing: Option<&mut RunNetTiming>,
    ) -> Result<InferenceBatchOutput> {
        let (batch, channels, height, width) = tiles.dim();

        let t0 = Instant::now();
        let input = burn::tensor::Tensor::<4>::from_data(
            burn::tensor::TensorData::new(
                tiles.iter().copied().collect::<Vec<_>>(),
                vec![batch, channels, height, width],
            ),
            device,
        );
        if let Some(t) = timing.as_deref_mut() {
            t.tensor_upload_s += t0.elapsed().as_secs_f64();
            t.tile_batches += 1;
        }

        let t0 = Instant::now();
        let predictions = tensors.forward(input, self.config.ps);
        let batch = predictions.dims()[0];
        let styles = burn::tensor::Tensor::<2>::zeros([batch, 256], device);
        if let Some(t) = timing.as_deref_mut() {
            t.forward_s += t0.elapsed().as_secs_f64();
        }

        let t0 = Instant::now();
        let predictions = burn_tensor4_to_array(predictions)?;
        if let Some(t) = timing.as_deref_mut() {
            t.pred_download_s += t0.elapsed().as_secs_f64();
        }

        let t0 = Instant::now();
        let styles = burn_tensor2_to_array(styles)?;
        if let Some(t) = timing.as_deref_mut() {
            t.style_download_s += t0.elapsed().as_secs_f64();
        }

        Ok(InferenceBatchOutput {
            predictions,
            styles,
        })
    }

    #[cfg(feature = "burn-flex")]
    fn with_flex_tensors<R>(
        &self,
        device: &burn::tensor::Device,
        f: impl FnOnce(&BurnCpsamTensors) -> Result<R>,
    ) -> Result<R> {
        let mut guard = self.flex_tensors.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            *guard = Some(load_burn_cpsam_tensors(
                &self.weights,
                &self.config,
                device,
            )?);
        }
        f(guard.as_ref().expect("Burn Flex cache initialized"))
    }

    #[cfg(feature = "burn-cuda")]
    fn with_cuda_tensors<R>(
        &self,
        device: &burn::tensor::Device,
        f: impl FnOnce(&BurnCpsamTensors) -> Result<R>,
    ) -> Result<R> {
        let mut guard = self.cuda_tensors.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            *guard = Some(load_burn_cpsam_tensors(
                &self.weights,
                &self.config,
                device,
            )?);
        }
        f(guard.as_ref().expect("Burn CUDA cache initialized"))
    }

    #[cfg(feature = "burn-flex")]
    fn forward_tiles_impl(
        &self,
        tiles: &Array4<f32>,
        timing: Option<&mut RunNetTiming>,
    ) -> Result<InferenceBatchOutput> {
        let device = burn::tensor::Device::flex();
        self.with_flex_tensors(&device, |tensors| {
            self.forward_tiles_with_backend(tiles, &device, tensors, timing)
        })
    }

    #[cfg(all(feature = "burn-cuda", not(feature = "burn-flex")))]
    fn forward_tiles_impl(
        &self,
        tiles: &Array4<f32>,
        timing: Option<&mut RunNetTiming>,
    ) -> Result<InferenceBatchOutput> {
        let device = burn::tensor::Device::cuda(self.device_ordinal);
        self.with_cuda_tensors(&device, |tensors| {
            self.forward_tiles_with_backend(tiles, &device, tensors, timing)
        })
    }

    #[cfg(not(any(feature = "burn-flex", feature = "burn-cuda")))]
    fn forward_tiles_impl(
        &self,
        _tiles: &Array4<f32>,
        _timing: Option<&mut RunNetTiming>,
    ) -> Result<InferenceBatchOutput> {
        Err(unsupported_backend_error())
    }
}

impl BurnCpdinoModel {
    /// Construct the model from validated metadata and staged weights.
    pub fn from_checkpoint_index_and_weights(
        model_path: impl AsRef<Path>,
        config: TransformerConfig,
        checkpoint: CpSamCheckpointIndex,
        weights: BurnCpDinoWeights,
    ) -> Self {
        Self {
            model_path: model_path.as_ref().to_path_buf(),
            config,
            checkpoint,
            weights,
            device_ordinal: 0,
            #[cfg(feature = "burn-flex")]
            flex_tensors: Mutex::new(None),
            #[cfg(feature = "burn-cuda")]
            cuda_tensors: Mutex::new(None),
        }
    }

    /// Inspect a CPDINO checkpoint and construct the model from owned required tensors.
    pub fn new(
        model_path: impl AsRef<Path>,
        family: ModelFamily,
        config: TransformerConfig,
    ) -> Result<Self> {
        let (checkpoint, tensors) =
            load_cp_dino_required_checkpoint_tensors_f32(model_path.as_ref(), family)?;
        validate_shapes(&tensors, |name| {
            cp_dino_expected_shape(name, family.embed_dim(), &config)
        })?;
        let weights = BurnCpDinoWeights::from_required_tensors(family, tensors)?;
        Ok(Self::from_checkpoint_index_and_weights(
            model_path, config, checkpoint, weights,
        ))
    }

    #[cfg(any(feature = "burn-flex", feature = "burn-cuda"))]
    fn forward_tiles_with_backend(
        &self,
        tiles: &Array4<f32>,
        device: &burn::tensor::Device,
        tensors: &BurnCpDinoNoRopeTensors,
        mut timing: Option<&mut RunNetTiming>,
    ) -> Result<InferenceBatchOutput> {
        let (batch, channels, height, width) = tiles.dim();

        let t0 = Instant::now();
        let input = burn::tensor::Tensor::<4>::from_data(
            burn::tensor::TensorData::new(
                tiles.iter().copied().collect::<Vec<_>>(),
                vec![batch, channels, height, width],
            ),
            device,
        );
        if let Some(t) = timing.as_deref_mut() {
            t.tensor_upload_s += t0.elapsed().as_secs_f64();
            t.tile_batches += 1;
        }

        let t0 = Instant::now();
        let predictions = tensors.forward_with_rope_and_timing(
            input,
            self.config.nout,
            timing.as_deref_mut().map(|t| &mut t.network),
        )?;
        let batch = predictions.dims()[0];
        let styles = burn::tensor::Tensor::<2>::zeros([batch, 256], device);
        if let Some(t) = timing.as_deref_mut() {
            t.forward_s += t0.elapsed().as_secs_f64();
        }

        let t0 = Instant::now();
        let predictions = burn_tensor4_to_array(predictions)?;
        if let Some(t) = timing.as_deref_mut() {
            t.pred_download_s += t0.elapsed().as_secs_f64();
        }

        let t0 = Instant::now();
        let styles = burn_tensor2_to_array(styles)?;
        if let Some(t) = timing.as_deref_mut() {
            t.style_download_s += t0.elapsed().as_secs_f64();
        }

        Ok(InferenceBatchOutput {
            predictions,
            styles,
        })
    }

    #[cfg(feature = "burn-flex")]
    fn with_flex_tensors<R>(
        &self,
        device: &burn::tensor::Device,
        f: impl FnOnce(&BurnCpDinoNoRopeTensors) -> Result<R>,
    ) -> Result<R> {
        let mut guard = self.flex_tensors.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            *guard = Some(load_burn_cpdino_no_rope_tensors(
                &self.weights,
                device,
                self.config.ps,
            )?);
        }
        f(guard.as_ref().expect("Burn Flex CPDINO cache initialized"))
    }

    #[cfg(feature = "burn-cuda")]
    fn with_cuda_tensors<R>(
        &self,
        device: &burn::tensor::Device,
        f: impl FnOnce(&BurnCpDinoNoRopeTensors) -> Result<R>,
    ) -> Result<R> {
        let mut guard = self.cuda_tensors.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            *guard = Some(load_burn_cpdino_no_rope_tensors(
                &self.weights,
                device,
                self.config.ps,
            )?);
        }
        f(guard.as_ref().expect("Burn CUDA CPDINO cache initialized"))
    }

    #[cfg(feature = "burn-flex")]
    fn forward_tiles_impl(
        &self,
        tiles: &Array4<f32>,
        timing: Option<&mut RunNetTiming>,
    ) -> Result<InferenceBatchOutput> {
        let device = burn::tensor::Device::flex();
        self.with_flex_tensors(&device, |tensors| {
            self.forward_tiles_with_backend(tiles, &device, tensors, timing)
        })
    }

    #[cfg(all(feature = "burn-cuda", not(feature = "burn-flex")))]
    fn forward_tiles_impl(
        &self,
        tiles: &Array4<f32>,
        timing: Option<&mut RunNetTiming>,
    ) -> Result<InferenceBatchOutput> {
        let device = burn::tensor::Device::cuda(self.device_ordinal);
        self.with_cuda_tensors(&device, |tensors| {
            self.forward_tiles_with_backend(tiles, &device, tensors, timing)
        })
    }

    #[cfg(not(any(feature = "burn-flex", feature = "burn-cuda")))]
    fn forward_tiles_impl(
        &self,
        _tiles: &Array4<f32>,
        _timing: Option<&mut RunNetTiming>,
    ) -> Result<InferenceBatchOutput> {
        Err(unsupported_backend_error())
    }
}

impl Clone for BurnCpsamModel {
    fn clone(&self) -> Self {
        Self {
            model_path: self.model_path.clone(),
            config: self.config.clone(),
            checkpoint: self.checkpoint.clone(),
            weights: self.weights.clone(),
            device_ordinal: self.device_ordinal,
            #[cfg(feature = "burn-flex")]
            flex_tensors: Mutex::new(None),
            #[cfg(feature = "burn-cuda")]
            cuda_tensors: Mutex::new(None),
        }
    }
}

impl Clone for BurnCpdinoModel {
    fn clone(&self) -> Self {
        Self {
            model_path: self.model_path.clone(),
            config: self.config.clone(),
            checkpoint: self.checkpoint.clone(),
            weights: self.weights.clone(),
            device_ordinal: self.device_ordinal,
            #[cfg(feature = "burn-flex")]
            flex_tensors: Mutex::new(None),
            #[cfg(feature = "burn-cuda")]
            cuda_tensors: Mutex::new(None),
        }
    }
}

impl fmt::Debug for BurnCpsamModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BurnCpsamModel")
            .field("model_path", &self.model_path)
            .field("config", &self.config)
            .field("checkpoint", &self.checkpoint)
            .field("weights_len", &self.weights.required_len())
            .finish()
    }
}

impl fmt::Debug for BurnCpdinoModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BurnCpdinoModel")
            .field("model_path", &self.model_path)
            .field("config", &self.config)
            .field("checkpoint", &self.checkpoint)
            .field("family", &self.weights.family)
            .field("weights_len", &self.weights.required_len())
            .finish()
    }
}

impl InferenceNetwork for BurnCpsamModel {
    fn output_channels(&self) -> usize {
        self.config.nout
    }

    fn forward_tiles(
        &self,
        tiles: &Array4<f32>,
        timing: Option<&mut RunNetTiming>,
    ) -> Result<InferenceBatchOutput> {
        let (_, channels, height, width) = tiles.dim();
        let bsize = self.config.bsize;
        let proj = self.weights.tensor("encoder.patch_embed.proj.weight");
        if proj.is_some_and(|w| w.shape.get(1) != Some(&channels))
            || (height, width) != (bsize, bsize)
        {
            return Err(tile_shape_error(
                tiles,
                &format!("the Burn CP-SAM backend needs 3-channel {bsize}x{bsize} tiles"),
            ));
        }
        self.forward_tiles_impl(tiles, timing)
    }
}

impl InferenceNetwork for BurnCpdinoModel {
    fn output_channels(&self) -> usize {
        self.config.nout
    }

    fn forward_tiles(
        &self,
        tiles: &Array4<f32>,
        timing: Option<&mut RunNetTiming>,
    ) -> Result<InferenceBatchOutput> {
        let (_, channels, height, width) = tiles.dim();
        let ps = self.config.ps;
        let proj = self.weights.tensor("encoder.patch_embed.proj.weight");
        if proj.is_some_and(|w| w.shape.get(1).is_none_or(|&max| channels > max))
            || height % ps != 0
            || width % ps != 0
        {
            return Err(tile_shape_error(
                tiles,
                &format!("too many channels, or tile size not divisible by {ps}"),
            ));
        }
        self.forward_tiles_impl(tiles, timing)
    }
}

/// Compile-time marker that this build linked the `burn` crate.
pub fn burn_dependency_available() -> bool {
    true
}

/// Convert an owned F32 checkpoint tensor into a Burn tensor on the requested device.
pub fn checkpoint_tensor_to_burn<const D: usize>(
    tensor: &OwnedCheckpointTensor,
    device: &burn::tensor::Device,
) -> Result<burn::tensor::Tensor<D>> {
    if tensor.shape.len() != D {
        return Err(CellposeError::Shape(format!(
            "tensor {} has rank {}, expected rank {}",
            tensor.name,
            tensor.shape.len(),
            D
        )));
    }
    let data = burn::tensor::TensorData::new(tensor.data.clone(), tensor.shape.clone());
    Ok(burn::tensor::Tensor::<D>::from_data(data, device))
}

pub fn checkpoint_linear_weight_to_burn(
    tensor: &OwnedCheckpointTensor,
    device: &burn::tensor::Device,
) -> Result<burn::tensor::Tensor<2>> {
    if tensor.shape.len() != 2 {
        return Err(CellposeError::Shape(format!(
            "linear tensor {} has rank {}, expected rank 2",
            tensor.name,
            tensor.shape.len()
        )));
    }
    let out_dim = tensor.shape[0];
    let in_dim = tensor.shape[1];
    let mut transposed = vec![0.0; tensor.data.len()];
    for out_idx in 0..out_dim {
        for in_idx in 0..in_dim {
            transposed[in_idx * out_dim + out_idx] = tensor.data[out_idx * in_dim + in_idx];
        }
    }
    let data = burn::tensor::TensorData::new(transposed, vec![in_dim, out_dim]);
    Ok(burn::tensor::Tensor::<2>::from_data(data, device))
}

fn sync_burn_for_timing(device: &burn::tensor::Device, enabled: bool) -> Result<()> {
    if enabled {
        device
            .sync()
            .map_err(|e| CellposeError::Model(e.to_string()))?;
    }
    Ok(())
}

#[cfg(any(feature = "burn-flex", feature = "burn-cuda"))]
fn burn_tensor4_to_array(tensor: burn::tensor::Tensor<4>) -> Result<Array4<f32>> {
    let [batch, channels, height, width] = tensor.dims();
    let data = tensor
        .into_data()
        .try_into_vec::<f32>()
        .map_err(|e| CellposeError::Model(e.to_string()))?;
    Array4::from_shape_vec((batch, channels, height, width), data)
        .map_err(|e| CellposeError::Shape(e.to_string()))
}

#[cfg(any(feature = "burn-flex", feature = "burn-cuda"))]
fn burn_tensor2_to_array(tensor: burn::tensor::Tensor<2>) -> Result<Array2<f32>> {
    let [batch, channels] = tensor.dims();
    let data = tensor
        .into_data()
        .try_into_vec::<f32>()
        .map_err(|e| CellposeError::Model(e.to_string()))?;
    Array2::from_shape_vec((batch, channels), data).map_err(|e| CellposeError::Shape(e.to_string()))
}

/// Burn tensors for the CP-SAM readout head and transposed convolution.
pub struct BurnCpsamHeadTensors {
    pub out_weight: burn::tensor::Tensor<4>,
    pub out_bias: burn::tensor::Tensor<1>,
    pub w2: burn::tensor::Tensor<4>,
}

impl BurnCpsamHeadTensors {
    pub fn forward(
        &self,
        encoded: burn::tensor::Tensor<4>,
        patch_size: usize,
    ) -> burn::tensor::Tensor<4> {
        let readout = burn::tensor::module::conv2d(
            encoded,
            self.out_weight.clone(),
            Some(self.out_bias.clone()),
            burn::tensor::ops::ConvOptions::new([1, 1], [0, 0], [1, 1], 1),
        );
        burn::tensor::module::conv_transpose2d(
            readout,
            self.w2.clone(),
            None,
            burn::tensor::ops::ConvTransposeOptions::new(
                [patch_size, patch_size],
                [0, 0],
                [0, 0],
                [1, 1],
                1,
            ),
        )
    }
}

pub fn load_burn_head_tensors(
    weights: &BurnCpSamWeights,
    device: &burn::tensor::Device,
) -> Result<BurnCpsamHeadTensors> {
    let out_weight = weights
        .tensor("out.weight")
        .ok_or_else(|| CellposeError::Model("missing staged Burn tensor out.weight".to_string()))?;
    let out_bias = weights
        .tensor("out.bias")
        .ok_or_else(|| CellposeError::Model("missing staged Burn tensor out.bias".to_string()))?;
    let w2 = weights
        .tensor("W2")
        .ok_or_else(|| CellposeError::Model("missing staged Burn tensor W2".to_string()))?;

    Ok(BurnCpsamHeadTensors {
        out_weight: checkpoint_tensor_to_burn(out_weight, device)?,
        out_bias: checkpoint_tensor_to_burn(out_bias, device)?,
        w2: checkpoint_tensor_to_burn(w2, device)?,
    })
}

/// Burn tensors for the CP-SAM patch embedding and absolute positional embedding.
pub struct BurnPatchEmbedTensors {
    pub proj_weight: burn::tensor::Tensor<4>,
    pub proj_bias: burn::tensor::Tensor<1>,
    pub pos_embed: burn::tensor::Tensor<4>,
}

impl BurnPatchEmbedTensors {
    pub fn forward(
        &self,
        input: burn::tensor::Tensor<4>,
        patch_size: usize,
    ) -> burn::tensor::Tensor<4> {
        burn::tensor::module::conv2d(
            input,
            self.proj_weight.clone(),
            Some(self.proj_bias.clone()),
            burn::tensor::ops::ConvOptions::new([patch_size, patch_size], [0, 0], [1, 1], 1),
        )
        .permute([0, 2, 3, 1])
            + self.pos_embed.clone()
    }
}

pub fn load_burn_patch_embed_tensors(
    weights: &BurnCpSamWeights,
    device: &burn::tensor::Device,
) -> Result<BurnPatchEmbedTensors> {
    let proj_weight = weights
        .tensor("encoder.patch_embed.proj.weight")
        .ok_or_else(|| {
            CellposeError::Model(
                "missing staged Burn tensor encoder.patch_embed.proj.weight".to_string(),
            )
        })?;
    let proj_bias = weights
        .tensor("encoder.patch_embed.proj.bias")
        .ok_or_else(|| {
            CellposeError::Model(
                "missing staged Burn tensor encoder.patch_embed.proj.bias".to_string(),
            )
        })?;
    let pos_embed = weights.tensor("encoder.pos_embed").ok_or_else(|| {
        CellposeError::Model("missing staged Burn tensor encoder.pos_embed".to_string())
    })?;

    Ok(BurnPatchEmbedTensors {
        proj_weight: checkpoint_tensor_to_burn(proj_weight, device)?,
        proj_bias: checkpoint_tensor_to_burn(proj_bias, device)?,
        pos_embed: checkpoint_tensor_to_burn(pos_embed, device)?,
    })
}

/// Burn tensors for the SAM encoder neck after transformer blocks.
pub struct BurnNeckTensors {
    pub conv1_weight: burn::tensor::Tensor<4>,
    pub ln1_weight: burn::tensor::Tensor<1>,
    pub ln1_bias: burn::tensor::Tensor<1>,
    pub conv2_weight: burn::tensor::Tensor<4>,
    pub ln2_weight: burn::tensor::Tensor<1>,
    pub ln2_bias: burn::tensor::Tensor<1>,
}

impl BurnNeckTensors {
    pub fn forward(&self, pre_neck_nhwc: burn::tensor::Tensor<4>) -> burn::tensor::Tensor<4> {
        let x = pre_neck_nhwc.permute([0, 3, 1, 2]);
        let x = burn::tensor::module::conv2d(
            x,
            self.conv1_weight.clone(),
            None,
            burn::tensor::ops::ConvOptions::new([1, 1], [0, 0], [1, 1], 1),
        );
        let x = layer_norm2d(x, self.ln1_weight.clone(), self.ln1_bias.clone(), 1e-6);
        let x = burn::tensor::module::conv2d(
            x,
            self.conv2_weight.clone(),
            None,
            burn::tensor::ops::ConvOptions::new([1, 1], [1, 1], [1, 1], 1),
        );
        layer_norm2d(x, self.ln2_weight.clone(), self.ln2_bias.clone(), 1e-6)
    }
}

pub fn load_burn_neck_tensors(
    weights: &BurnCpSamWeights,
    device: &burn::tensor::Device,
) -> Result<BurnNeckTensors> {
    let conv1_weight = weights.tensor("encoder.neck.0.weight").ok_or_else(|| {
        CellposeError::Model("missing staged Burn tensor encoder.neck.0.weight".to_string())
    })?;
    let ln1_weight = weights.tensor("encoder.neck.1.weight").ok_or_else(|| {
        CellposeError::Model("missing staged Burn tensor encoder.neck.1.weight".to_string())
    })?;
    let ln1_bias = weights.tensor("encoder.neck.1.bias").ok_or_else(|| {
        CellposeError::Model("missing staged Burn tensor encoder.neck.1.bias".to_string())
    })?;
    let conv2_weight = weights.tensor("encoder.neck.2.weight").ok_or_else(|| {
        CellposeError::Model("missing staged Burn tensor encoder.neck.2.weight".to_string())
    })?;
    let ln2_weight = weights.tensor("encoder.neck.3.weight").ok_or_else(|| {
        CellposeError::Model("missing staged Burn tensor encoder.neck.3.weight".to_string())
    })?;
    let ln2_bias = weights.tensor("encoder.neck.3.bias").ok_or_else(|| {
        CellposeError::Model("missing staged Burn tensor encoder.neck.3.bias".to_string())
    })?;

    Ok(BurnNeckTensors {
        conv1_weight: checkpoint_tensor_to_burn(conv1_weight, device)?,
        ln1_weight: checkpoint_tensor_to_burn(ln1_weight, device)?,
        ln1_bias: checkpoint_tensor_to_burn(ln1_bias, device)?,
        conv2_weight: checkpoint_tensor_to_burn(conv2_weight, device)?,
        ln2_weight: checkpoint_tensor_to_burn(ln2_weight, device)?,
        ln2_bias: checkpoint_tensor_to_burn(ln2_bias, device)?,
    })
}

/// Burn tensors for the SAM image encoder: patch embedding, transformer blocks, and neck.
pub struct BurnImageEncoderTensors {
    pub patch_embed: BurnPatchEmbedTensors,
    pub blocks: Vec<BurnBlockTensors>,
    pub neck: BurnNeckTensors,
}

impl BurnImageEncoderTensors {
    pub fn forward(
        &self,
        input: burn::tensor::Tensor<4>,
        patch_size: usize,
    ) -> burn::tensor::Tensor<4> {
        let mut x = self.patch_embed.forward(input, patch_size);
        for block in &self.blocks {
            x = block.forward(x);
        }
        self.neck.forward(x)
    }
}

pub fn load_burn_image_encoder_tensors(
    weights: &BurnCpSamWeights,
    config: &TransformerConfig,
    device: &burn::tensor::Device,
) -> Result<BurnImageEncoderTensors> {
    let patch_embed = load_burn_patch_embed_tensors(weights, device)?;
    let mut blocks = Vec::with_capacity(config.backbone.depth());
    for block_index in 0..config.backbone.depth() {
        blocks.push(load_burn_block_tensors(
            weights,
            block_index,
            config.backbone.num_heads(),
            0,
            device,
        )?);
    }
    let neck = load_burn_neck_tensors(weights, device)?;

    Ok(BurnImageEncoderTensors {
        patch_embed,
        blocks,
        neck,
    })
}

/// Burn tensors for CP-SAM network inference.
pub struct BurnCpsamTensors {
    pub encoder: BurnImageEncoderTensors,
    pub head: BurnCpsamHeadTensors,
}

impl BurnCpsamTensors {
    pub fn forward(
        &self,
        input: burn::tensor::Tensor<4>,
        patch_size: usize,
    ) -> burn::tensor::Tensor<4> {
        let encoded = self.encoder.forward(input, patch_size);
        self.head.forward(encoded, patch_size)
    }
}

pub fn load_burn_cpsam_tensors(
    weights: &BurnCpSamWeights,
    config: &TransformerConfig,
    device: &burn::tensor::Device,
) -> Result<BurnCpsamTensors> {
    Ok(BurnCpsamTensors {
        encoder: load_burn_image_encoder_tensors(weights, config, device)?,
        head: load_burn_head_tensors(weights, device)?,
    })
}

fn layer_norm2d(
    x: burn::tensor::Tensor<4>,
    weight: burn::tensor::Tensor<1>,
    bias: burn::tensor::Tensor<1>,
    eps: f64,
) -> burn::tensor::Tensor<4> {
    let channels = x.dims()[1];
    let mean = x.clone().mean_dim(1);
    let centered = x - mean;
    let variance = centered.clone().powf_scalar(2.0).mean_dim(1);
    let normalized = centered / (variance + eps).sqrt();
    normalized * weight.reshape([1, channels, 1, 1]) + bias.reshape([1, channels, 1, 1])
}

/// Burn tensors for the MLP half of a SAM transformer block.
pub struct BurnBlockMlpTensors {
    pub norm_weight: burn::tensor::Tensor<1>,
    pub norm_bias: burn::tensor::Tensor<1>,
    pub lin1_weight: burn::tensor::Tensor<2>,
    pub lin1_bias: burn::tensor::Tensor<1>,
    pub lin2_weight: burn::tensor::Tensor<2>,
    pub lin2_bias: burn::tensor::Tensor<1>,
}

impl BurnBlockMlpTensors {
    pub fn forward(&self, input_nhwc: burn::tensor::Tensor<4>) -> burn::tensor::Tensor<4> {
        let normalized = layer_norm_last_dim(
            input_nhwc.clone(),
            self.norm_weight.clone(),
            self.norm_bias.clone(),
            1e-6,
        );
        let hidden = burn::tensor::activation::gelu(burn::tensor::module::linear(
            normalized,
            self.lin1_weight.clone(),
            Some(self.lin1_bias.clone()),
        ));
        input_nhwc
            + burn::tensor::module::linear(
                hidden,
                self.lin2_weight.clone(),
                Some(self.lin2_bias.clone()),
            )
    }
}

pub fn load_burn_block_mlp_tensors(
    weights: &BurnCpSamWeights,
    block_index: usize,
    device: &burn::tensor::Device,
) -> Result<BurnBlockMlpTensors> {
    let prefix = format!("encoder.blocks.{block_index}");
    let norm_weight = weights
        .tensor(&format!("{prefix}.norm2.weight"))
        .ok_or_else(|| {
            CellposeError::Model(format!("missing staged Burn tensor {prefix}.norm2.weight"))
        })?;
    let norm_bias = weights
        .tensor(&format!("{prefix}.norm2.bias"))
        .ok_or_else(|| {
            CellposeError::Model(format!("missing staged Burn tensor {prefix}.norm2.bias"))
        })?;
    let lin1_weight = weights
        .tensor(&format!("{prefix}.mlp.lin1.weight"))
        .ok_or_else(|| {
            CellposeError::Model(format!(
                "missing staged Burn tensor {prefix}.mlp.lin1.weight"
            ))
        })?;
    let lin1_bias = weights
        .tensor(&format!("{prefix}.mlp.lin1.bias"))
        .ok_or_else(|| {
            CellposeError::Model(format!("missing staged Burn tensor {prefix}.mlp.lin1.bias"))
        })?;
    let lin2_weight = weights
        .tensor(&format!("{prefix}.mlp.lin2.weight"))
        .ok_or_else(|| {
            CellposeError::Model(format!(
                "missing staged Burn tensor {prefix}.mlp.lin2.weight"
            ))
        })?;
    let lin2_bias = weights
        .tensor(&format!("{prefix}.mlp.lin2.bias"))
        .ok_or_else(|| {
            CellposeError::Model(format!("missing staged Burn tensor {prefix}.mlp.lin2.bias"))
        })?;

    Ok(BurnBlockMlpTensors {
        norm_weight: checkpoint_tensor_to_burn(norm_weight, device)?,
        norm_bias: checkpoint_tensor_to_burn(norm_bias, device)?,
        lin1_weight: checkpoint_linear_weight_to_burn(lin1_weight, device)?,
        lin1_bias: checkpoint_tensor_to_burn(lin1_bias, device)?,
        lin2_weight: checkpoint_linear_weight_to_burn(lin2_weight, device)?,
        lin2_bias: checkpoint_tensor_to_burn(lin2_bias, device)?,
    })
}

fn layer_norm_last_dim(
    x: burn::tensor::Tensor<4>,
    weight: burn::tensor::Tensor<1>,
    bias: burn::tensor::Tensor<1>,
    eps: f64,
) -> burn::tensor::Tensor<4> {
    let channels = x.dims()[3];
    let mean = x.clone().mean_dim(3);
    let centered = x - mean;
    let variance = centered.clone().powf_scalar(2.0).mean_dim(3);
    let normalized = centered / (variance + eps).sqrt();
    normalized * weight.reshape([1, 1, 1, channels]) + bias.reshape([1, 1, 1, channels])
}

fn layer_norm_rank3_last_dim(
    x: burn::tensor::Tensor<3>,
    weight: burn::tensor::Tensor<1>,
    bias: burn::tensor::Tensor<1>,
    eps: f64,
) -> burn::tensor::Tensor<3> {
    let channels = x.dims()[2];
    let mean = x.clone().mean_dim(2);
    let centered = x - mean;
    let variance = centered.clone().powf_scalar(2.0).mean_dim(2);
    let normalized = centered / (variance + eps).sqrt();
    normalized * weight.reshape([1, 1, channels]) + bias.reshape([1, 1, channels])
}

/// Burn tensors for the attention half of a SAM transformer block.
pub struct BurnBlockAttentionTensors {
    pub norm_weight: burn::tensor::Tensor<1>,
    pub norm_bias: burn::tensor::Tensor<1>,
    pub qkv_weight: burn::tensor::Tensor<2>,
    pub qkv_bias: burn::tensor::Tensor<1>,
    pub proj_weight: burn::tensor::Tensor<2>,
    pub proj_bias: burn::tensor::Tensor<1>,
    pub rel_pos_h: burn::tensor::Tensor<2>,
    pub rel_pos_w: burn::tensor::Tensor<2>,
    pub num_heads: usize,
}

impl BurnBlockAttentionTensors {
    pub fn qkv_projection(&self, input_nhwc: burn::tensor::Tensor<4>) -> burn::tensor::Tensor<4> {
        let [batch, height, width, channels] = input_nhwc.dims();
        let head_dim = channels / self.num_heads;
        let normalized = layer_norm_last_dim(
            input_nhwc,
            self.norm_weight.clone(),
            self.norm_bias.clone(),
            1e-6,
        );
        let qkv = burn::tensor::module::linear(
            normalized,
            self.qkv_weight.clone(),
            Some(self.qkv_bias.clone()),
        );
        let qkv: burn::tensor::Tensor<5> =
            qkv.reshape([batch, height * width, 3, self.num_heads, head_dim]);
        qkv.permute([2, 0, 3, 1, 4])
            .reshape([3, batch * self.num_heads, height * width, head_dim])
    }

    pub fn split_qkv(
        &self,
        qkv: burn::tensor::Tensor<4>,
    ) -> (
        burn::tensor::Tensor<3>,
        burn::tensor::Tensor<3>,
        burn::tensor::Tensor<3>,
    ) {
        (
            qkv.clone().narrow(0, 0, 1).squeeze_dim(0),
            qkv.clone().narrow(0, 1, 1).squeeze_dim(0),
            qkv.narrow(0, 2, 1).squeeze_dim(0),
        )
    }

    pub fn attention_scores_no_rel_pos(
        &self,
        q: burn::tensor::Tensor<3>,
        k: burn::tensor::Tensor<3>,
    ) -> burn::tensor::Tensor<3> {
        let head_dim = q.dims()[2];
        (q * (1.0 / (head_dim as f64).sqrt())).matmul(k.swap_dims(1, 2))
    }

    pub fn add_decomposed_rel_pos(
        &self,
        attn: burn::tensor::Tensor<3>,
        q: burn::tensor::Tensor<3>,
        height: usize,
        width: usize,
    ) -> burn::tensor::Tensor<3> {
        let [batch_heads, _tokens, head_dim] = q.dims();
        let r_h = burn_get_rel_pos(height, height, self.rel_pos_h.clone());
        let r_w = burn_get_rel_pos(width, width, self.rel_pos_w.clone());
        let q: burn::tensor::Tensor<4> = q.reshape([batch_heads, height, width, head_dim]);

        let rel_h = q
            .clone()
            .matmul(r_h.swap_dims(1, 2).reshape([1, height, head_dim, height]));
        let rel_w = q
            .swap_dims(1, 2)
            .matmul(r_w.swap_dims(1, 2).reshape([1, width, head_dim, width]))
            .swap_dims(1, 2);

        let attn: burn::tensor::Tensor<5> =
            attn.reshape([batch_heads, height, width, height, width]);
        let attn = attn + rel_h.reshape([batch_heads, height, width, height, 1]);
        let attn = attn + rel_w.reshape([batch_heads, height, width, 1, width]);
        attn.reshape([batch_heads, height * width, height * width])
    }

    pub fn attention_scores(
        &self,
        q: burn::tensor::Tensor<3>,
        k: burn::tensor::Tensor<3>,
        height: usize,
        width: usize,
    ) -> burn::tensor::Tensor<3> {
        let scores = self.attention_scores_no_rel_pos(q.clone(), k);
        self.add_decomposed_rel_pos(scores, q, height, width)
    }

    pub fn attention_values_no_rel_pos(
        &self,
        attn: burn::tensor::Tensor<3>,
        v: burn::tensor::Tensor<3>,
        batch: usize,
        height: usize,
        width: usize,
    ) -> burn::tensor::Tensor<3> {
        let values = attn.matmul(v);
        let head_dim = values.dims()[2];
        let values: burn::tensor::Tensor<5> =
            values.reshape([batch, self.num_heads, height, width, head_dim]);
        values
            .permute([0, 2, 3, 1, 4])
            .reshape([batch, height * width, self.num_heads * head_dim])
    }

    pub fn project_output(
        &self,
        attention_nlc: burn::tensor::Tensor<3>,
        batch: usize,
        height: usize,
        width: usize,
    ) -> burn::tensor::Tensor<4> {
        burn::tensor::module::linear(
            attention_nlc,
            self.proj_weight.clone(),
            Some(self.proj_bias.clone()),
        )
        .reshape([batch, height, width, self.proj_bias.dims()[0]])
    }

    pub fn forward_no_rel_pos(
        &self,
        input_nhwc: burn::tensor::Tensor<4>,
    ) -> burn::tensor::Tensor<4> {
        let [batch, height, width, _channels] = input_nhwc.dims();
        let qkv = self.qkv_projection(input_nhwc);
        let (q, k, v) = self.split_qkv(qkv);
        let scores = self.attention_scores_no_rel_pos(q, k);
        let attn = burn::tensor::activation::softmax(scores, 2);
        let values = self.attention_values_no_rel_pos(attn, v, batch, height, width);
        self.project_output(values, batch, height, width)
    }

    pub fn forward(&self, input_nhwc: burn::tensor::Tensor<4>) -> burn::tensor::Tensor<4> {
        let [batch, height, width, _channels] = input_nhwc.dims();
        let qkv = self.qkv_projection(input_nhwc);
        let (q, k, v) = self.split_qkv(qkv);
        let scores = self.attention_scores(q, k, height, width);
        let attn = burn::tensor::activation::softmax(scores, 2);
        let values = self.attention_values_no_rel_pos(attn, v, batch, height, width);
        self.project_output(values, batch, height, width)
    }
}

fn burn_get_rel_pos(
    q_size: usize,
    k_size: usize,
    rel_pos: burn::tensor::Tensor<2>,
) -> burn::tensor::Tensor<3> {
    let max_rel_dist = 2 * usize::max(q_size, k_size) - 1;
    let [rel_dist, head_dim] = rel_pos.dims();
    assert_eq!(
        rel_dist, max_rel_dist,
        "staged relative-position tensor length must match query/key size"
    );

    let q_scale = f64::max(1.0, k_size as f64 / q_size as f64);
    let k_scale = f64::max(1.0, q_size as f64 / k_size as f64);
    let offset = (k_size as f64 - 1.0) * k_scale;
    let mut indices = Vec::with_capacity(q_size * k_size);
    for q in 0..q_size {
        for k in 0..k_size {
            let relative = q as f64 * q_scale - k as f64 * k_scale + offset;
            indices.push(relative as i64);
        }
    }

    let device = rel_pos.device();
    let indices = burn::tensor::Tensor::<1, burn::tensor::Int>::from_ints(&indices[..], &device);
    rel_pos
        .select(0, indices)
        .reshape([q_size, k_size, head_dim])
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BurnWindowPartitionInfo {
    pub padded_height: usize,
    pub padded_width: usize,
    pub original_height: usize,
    pub original_width: usize,
}

pub fn burn_window_partition(
    input_nhwc: burn::tensor::Tensor<4>,
    window_size: usize,
) -> (burn::tensor::Tensor<4>, BurnWindowPartitionInfo) {
    let [batch, height, width, channels] = input_nhwc.dims();
    let pad_h = (window_size - height % window_size) % window_size;
    let pad_w = (window_size - width % window_size) % window_size;
    let padded = if pad_h > 0 || pad_w > 0 {
        input_nhwc.pad(
            [(0, 0), (0, pad_h), (0, pad_w), (0, 0)],
            burn::tensor::ops::PadMode::Constant(0.0),
        )
    } else {
        input_nhwc
    };
    let padded_height = height + pad_h;
    let padded_width = width + pad_w;
    let windows: burn::tensor::Tensor<6> = padded.reshape([
        batch,
        padded_height / window_size,
        window_size,
        padded_width / window_size,
        window_size,
        channels,
    ]);
    let windows = windows.permute([0, 1, 3, 2, 4, 5]).reshape([
        batch * (padded_height / window_size) * (padded_width / window_size),
        window_size,
        window_size,
        channels,
    ]);

    (
        windows,
        BurnWindowPartitionInfo {
            padded_height,
            padded_width,
            original_height: height,
            original_width: width,
        },
    )
}

pub fn burn_window_unpartition(
    windows: burn::tensor::Tensor<4>,
    window_size: usize,
    info: BurnWindowPartitionInfo,
) -> burn::tensor::Tensor<4> {
    let channels = windows.dims()[3];
    let batch = windows.dims()[0]
        / ((info.padded_height / window_size) * (info.padded_width / window_size));
    let x: burn::tensor::Tensor<6> = windows.reshape([
        batch,
        info.padded_height / window_size,
        info.padded_width / window_size,
        window_size,
        window_size,
        channels,
    ]);
    let x = x.permute([0, 1, 3, 2, 4, 5]).reshape([
        batch,
        info.padded_height,
        info.padded_width,
        channels,
    ]);
    let x = if info.padded_height > info.original_height {
        x.narrow(1, 0, info.original_height)
    } else {
        x
    };
    if info.padded_width > info.original_width {
        x.narrow(2, 0, info.original_width)
    } else {
        x
    }
}

/// Burn tensors for a SAM transformer block with relative-position attention disabled.
///
/// This is a staged implementation step: it validates the block residual structure and global/window
/// routing before the decomposed relative-position term is added to attention scores.
pub struct BurnBlockNoRelPosTensors {
    pub attention: BurnBlockAttentionTensors,
    pub mlp: BurnBlockMlpTensors,
    pub window_size: usize,
}

impl BurnBlockNoRelPosTensors {
    pub fn forward(&self, input_nhwc: burn::tensor::Tensor<4>) -> burn::tensor::Tensor<4> {
        let shortcut = input_nhwc.clone();
        let attention = if self.window_size > 0 {
            let (windows, info) = burn_window_partition(input_nhwc, self.window_size);
            let windows = self.attention.forward_no_rel_pos(windows);
            burn_window_unpartition(windows, self.window_size, info)
        } else {
            self.attention.forward_no_rel_pos(input_nhwc)
        };
        self.mlp.forward(shortcut + attention)
    }
}

/// Burn tensors for a SAM transformer block with decomposed relative-position attention.
pub struct BurnBlockTensors {
    pub attention: BurnBlockAttentionTensors,
    pub mlp: BurnBlockMlpTensors,
    pub window_size: usize,
}

impl BurnBlockTensors {
    pub fn forward(&self, input_nhwc: burn::tensor::Tensor<4>) -> burn::tensor::Tensor<4> {
        let shortcut = input_nhwc.clone();
        let attention = if self.window_size > 0 {
            let (windows, info) = burn_window_partition(input_nhwc, self.window_size);
            let windows = self.attention.forward(windows);
            burn_window_unpartition(windows, self.window_size, info)
        } else {
            self.attention.forward(input_nhwc)
        };
        self.mlp.forward(shortcut + attention)
    }
}

pub fn load_burn_block_attention_tensors(
    weights: &BurnCpSamWeights,
    block_index: usize,
    num_heads: usize,
    device: &burn::tensor::Device,
) -> Result<BurnBlockAttentionTensors> {
    let prefix = format!("encoder.blocks.{block_index}");
    let norm_weight = weights
        .tensor(&format!("{prefix}.norm1.weight"))
        .ok_or_else(|| {
            CellposeError::Model(format!("missing staged Burn tensor {prefix}.norm1.weight"))
        })?;
    let norm_bias = weights
        .tensor(&format!("{prefix}.norm1.bias"))
        .ok_or_else(|| {
            CellposeError::Model(format!("missing staged Burn tensor {prefix}.norm1.bias"))
        })?;
    let qkv_weight = weights
        .tensor(&format!("{prefix}.attn.qkv.weight"))
        .ok_or_else(|| {
            CellposeError::Model(format!(
                "missing staged Burn tensor {prefix}.attn.qkv.weight"
            ))
        })?;
    let qkv_bias = weights
        .tensor(&format!("{prefix}.attn.qkv.bias"))
        .ok_or_else(|| {
            CellposeError::Model(format!("missing staged Burn tensor {prefix}.attn.qkv.bias"))
        })?;
    let proj_weight = weights
        .tensor(&format!("{prefix}.attn.proj.weight"))
        .ok_or_else(|| {
            CellposeError::Model(format!(
                "missing staged Burn tensor {prefix}.attn.proj.weight"
            ))
        })?;
    let proj_bias = weights
        .tensor(&format!("{prefix}.attn.proj.bias"))
        .ok_or_else(|| {
            CellposeError::Model(format!(
                "missing staged Burn tensor {prefix}.attn.proj.bias"
            ))
        })?;
    let rel_pos_h = weights
        .tensor(&format!("{prefix}.attn.rel_pos_h"))
        .ok_or_else(|| {
            CellposeError::Model(format!(
                "missing staged Burn tensor {prefix}.attn.rel_pos_h"
            ))
        })?;
    let rel_pos_w = weights
        .tensor(&format!("{prefix}.attn.rel_pos_w"))
        .ok_or_else(|| {
            CellposeError::Model(format!(
                "missing staged Burn tensor {prefix}.attn.rel_pos_w"
            ))
        })?;

    Ok(BurnBlockAttentionTensors {
        norm_weight: checkpoint_tensor_to_burn(norm_weight, device)?,
        norm_bias: checkpoint_tensor_to_burn(norm_bias, device)?,
        qkv_weight: checkpoint_linear_weight_to_burn(qkv_weight, device)?,
        qkv_bias: checkpoint_tensor_to_burn(qkv_bias, device)?,
        proj_weight: checkpoint_linear_weight_to_burn(proj_weight, device)?,
        proj_bias: checkpoint_tensor_to_burn(proj_bias, device)?,
        rel_pos_h: checkpoint_tensor_to_burn(rel_pos_h, device)?,
        rel_pos_w: checkpoint_tensor_to_burn(rel_pos_w, device)?,
        num_heads,
    })
}

pub fn load_burn_block_tensors(
    weights: &BurnCpSamWeights,
    block_index: usize,
    num_heads: usize,
    window_size: usize,
    device: &burn::tensor::Device,
) -> Result<BurnBlockTensors> {
    Ok(BurnBlockTensors {
        attention: load_burn_block_attention_tensors(weights, block_index, num_heads, device)?,
        mlp: load_burn_block_mlp_tensors(weights, block_index, device)?,
        window_size,
    })
}

pub fn load_burn_block_no_rel_pos_tensors(
    weights: &BurnCpSamWeights,
    block_index: usize,
    num_heads: usize,
    window_size: usize,
    device: &burn::tensor::Device,
) -> Result<BurnBlockNoRelPosTensors> {
    Ok(BurnBlockNoRelPosTensors {
        attention: load_burn_block_attention_tensors(weights, block_index, num_heads, device)?,
        mlp: load_burn_block_mlp_tensors(weights, block_index, device)?,
        window_size,
    })
}

/// Construct the feature-gated Burn CP-SAM model prototype.
pub fn load_cpsam_model(
    model_path: impl AsRef<Path>,
    config: TransformerConfig,
) -> Result<BurnCpsamModel> {
    BurnCpsamModel::new(model_path, config)
}

#[cfg(test)]
mod tests {
    use super::{
        burn_dependency_available, BurnCpDinoWeights, BurnCpSamWeights, BurnCpdinoModel,
        BurnCpsamModel,
    };
    use crate::core::InferenceNetwork;
    #[cfg(any(feature = "burn-flex", feature = "burn-cuda"))]
    use crate::core::RunNetTiming;
    use crate::network::{
        cp_dino_block_weight_names, cp_dino_core_weight_names, cp_sam_required_weight_names,
        default_model_path, CheckpointTensorInfo, CpSamCheckpointIndex, ModelFamily,
        OwnedCheckpointTensor, TransformerConfig,
    };
    use ndarray::Array4;
    use std::collections::HashMap;
    use std::path::Path;

    fn fake_checkpoint(config: &TransformerConfig) -> CpSamCheckpointIndex {
        let tensors = cp_sam_required_weight_names(config)
            .into_iter()
            .map(|name| {
                (
                    name.clone(),
                    CheckpointTensorInfo {
                        name: name.clone(),
                        source_name: name,
                        dtype: "F32".to_string(),
                        shape: vec![1],
                        contiguous: true,
                    },
                )
            })
            .collect::<HashMap<_, _>>();
        CpSamCheckpointIndex {
            tensors,
            format: "test".to_string(),
        }
    }

    fn fake_head_weights(config: &TransformerConfig) -> BurnCpSamWeights {
        let out_channels = config.nout * config.ps * config.ps;
        let mut tensors = HashMap::new();
        tensors.insert(
            "out.weight".to_string(),
            OwnedCheckpointTensor {
                name: "out.weight".to_string(),
                source_name: "out.weight".to_string(),
                shape: vec![out_channels, 256, 1, 1],
                data: vec![0.0; out_channels * 256],
            },
        );
        tensors.insert(
            "out.bias".to_string(),
            OwnedCheckpointTensor {
                name: "out.bias".to_string(),
                source_name: "out.bias".to_string(),
                shape: vec![out_channels],
                data: vec![0.0; out_channels],
            },
        );
        tensors.insert(
            "W2".to_string(),
            OwnedCheckpointTensor {
                name: "W2".to_string(),
                source_name: "W2".to_string(),
                shape: vec![out_channels, config.nout, config.ps, config.ps],
                data: vec![0.0; out_channels * config.nout * config.ps * config.ps],
            },
        );
        BurnCpSamWeights { tensors }
    }

    fn fake_cpdino_core_weights(family: ModelFamily) -> HashMap<String, OwnedCheckpointTensor> {
        let embed_dim = family.embed_dim();
        let mut tensors = HashMap::new();
        let patch_norm = [
            "encoder.patch_embed.norm.weight".to_owned(),
            "encoder.patch_embed.norm.bias".to_owned(),
        ];
        for name in cp_dino_core_weight_names().into_iter().chain(patch_norm) {
            let shape = match name.as_str() {
                "encoder.cls_token" => vec![1, 1, embed_dim],
                "encoder.storage_tokens" => vec![1, 4, embed_dim],
                "encoder.patch_embed.proj.weight" => vec![embed_dim, 3, 16, 16],
                "encoder.patch_embed.proj.bias" => vec![embed_dim],
                "encoder.patch_embed.norm.weight"
                | "encoder.patch_embed.norm.bias"
                | "encoder.norm.weight"
                | "encoder.norm.bias" => vec![embed_dim],
                "out.weight" => vec![192, embed_dim],
                "out.bias" => vec![192],
                "W2" => vec![192, 3, 8, 8],
                _ => vec![1],
            };
            let len = shape.iter().product();
            tensors.insert(
                name.clone(),
                OwnedCheckpointTensor {
                    name: name.clone(),
                    source_name: name,
                    shape,
                    data: vec![0.0; len],
                },
            );
        }
        tensors
    }

    fn fake_cpdino_required_weights(family: ModelFamily) -> HashMap<String, OwnedCheckpointTensor> {
        let embed_dim = family.embed_dim();
        let mut tensors = fake_cpdino_core_weights(family);
        for name in cp_dino_block_weight_names(family).unwrap() {
            let shape = match name.as_str() {
                name if name.ends_with(".attn.qkv.weight") => vec![embed_dim * 3, embed_dim],
                name if name.ends_with(".attn.qkv.bias") => vec![embed_dim * 3],
                name if name.ends_with(".attn.proj.weight") => vec![embed_dim, embed_dim],
                name if name.ends_with(".attn.proj.bias") => vec![embed_dim],
                name if name.ends_with(".mlp.fc1.weight") => vec![embed_dim * 4, embed_dim],
                name if name.ends_with(".mlp.fc1.bias") => vec![embed_dim * 4],
                name if name.ends_with(".mlp.fc2.weight") => vec![embed_dim, embed_dim * 4],
                name if name.ends_with(".mlp.fc2.bias") => vec![embed_dim],
                name if name.ends_with(".norm1.weight")
                    || name.ends_with(".norm1.bias")
                    || name.ends_with(".norm2.weight")
                    || name.ends_with(".norm2.bias")
                    || name.ends_with(".ls1.gamma")
                    || name.ends_with(".ls2.gamma") =>
                {
                    vec![embed_dim]
                }
                _ => vec![1],
            };
            let len = shape.iter().product();
            tensors.insert(
                name.clone(),
                OwnedCheckpointTensor {
                    name: name.clone(),
                    source_name: name,
                    shape,
                    data: vec![0.0; len],
                },
            );
        }
        tensors
    }

    #[cfg(any(feature = "burn-flex", feature = "burn-cuda"))]
    fn fake_tiny_cpdino_weights(
        embed_dim: usize,
        patch_size: usize,
        nout: usize,
    ) -> BurnCpDinoWeights {
        let readout_channels = nout * patch_size * patch_size;
        let mut tensors = HashMap::new();
        for name in cp_dino_core_weight_names() {
            let shape = match name.as_str() {
                "encoder.cls_token" => vec![1, 1, embed_dim],
                "encoder.storage_tokens" => vec![1, 4, embed_dim],
                "encoder.patch_embed.proj.weight" => vec![embed_dim, 3, patch_size, patch_size],
                "encoder.patch_embed.proj.bias" => vec![embed_dim],
                "encoder.patch_embed.norm.weight" | "encoder.norm.weight" => vec![embed_dim],
                "encoder.patch_embed.norm.bias" | "encoder.norm.bias" => vec![embed_dim],
                "out.weight" => vec![readout_channels, embed_dim],
                "out.bias" => vec![readout_channels],
                "W2" => vec![readout_channels, nout, patch_size, patch_size],
                _ => vec![1],
            };
            let fill = match name.as_str() {
                "encoder.patch_embed.norm.weight" | "encoder.norm.weight" => 1.0,
                "encoder.norm.bias" => 0.0,
                "out.bias" => 0.0,
                _ => 0.0,
            };
            let len = shape.iter().product();
            tensors.insert(
                name.clone(),
                OwnedCheckpointTensor {
                    name: name.clone(),
                    source_name: name,
                    shape,
                    data: vec![fill; len],
                },
            );
        }
        BurnCpDinoWeights::from_core_tensors(ModelFamily::CpdinoVitb, tensors).unwrap()
    }

    #[cfg(any(feature = "burn-flex", feature = "burn-cuda"))]
    fn add_tiny_cpdino_block_weights(
        weights: &mut BurnCpDinoWeights,
        block_index: usize,
        embed_dim: usize,
        mlp_dim: usize,
    ) {
        let prefix = format!("encoder.blocks.{block_index}");
        let mut insert = |suffix: &str, shape: Vec<usize>, fill: f32| {
            let name = format!("{prefix}.{suffix}");
            let len = shape.iter().product();
            weights.tensors.insert(
                name.clone(),
                OwnedCheckpointTensor {
                    name: name.clone(),
                    source_name: name,
                    shape,
                    data: vec![fill; len],
                },
            );
        };

        insert("norm1.weight", vec![embed_dim], 1.0);
        insert("norm1.bias", vec![embed_dim], 0.0);
        insert("attn.qkv.weight", vec![embed_dim * 3, embed_dim], 0.0);
        insert("attn.qkv.bias", vec![embed_dim * 3], 0.0);
        insert("attn.proj.weight", vec![embed_dim, embed_dim], 0.0);
        insert("attn.proj.bias", vec![embed_dim], 0.0);
        insert("ls1.gamma", vec![embed_dim], 0.0);
        insert("norm2.weight", vec![embed_dim], 1.0);
        insert("norm2.bias", vec![embed_dim], 0.0);
        insert("mlp.fc1.weight", vec![mlp_dim, embed_dim], 0.0);
        insert("mlp.fc1.bias", vec![mlp_dim], 0.0);
        insert("mlp.fc2.weight", vec![embed_dim, mlp_dim], 0.0);
        insert("mlp.fc2.bias", vec![embed_dim], 0.0);
        insert("ls2.gamma", vec![embed_dim], 0.0);
    }

    #[cfg(any(feature = "burn-flex", feature = "burn-cuda"))]
    fn fake_tiny_cpdino_no_rope_weights(
        embed_dim: usize,
        patch_size: usize,
        nout: usize,
    ) -> BurnCpDinoWeights {
        let mut weights = fake_tiny_cpdino_weights(embed_dim, patch_size, nout);
        let mlp_dim = embed_dim * 4;
        for block_index in 0..weights.family.dino_depth().unwrap() {
            add_tiny_cpdino_block_weights(&mut weights, block_index, embed_dim, mlp_dim);
        }
        weights
    }

    #[cfg(any(feature = "burn-flex", feature = "burn-cuda"))]
    fn fake_patch_embed_weights(config: &TransformerConfig) -> BurnCpSamWeights {
        let img_size = config.bsize;
        let grid = img_size / config.ps;
        let embed_dim = config.backbone.embed_dim();
        let weight_len = embed_dim * 3 * config.ps * config.ps;
        let mut tensors = HashMap::new();
        tensors.insert(
            "encoder.patch_embed.proj.weight".to_string(),
            OwnedCheckpointTensor {
                name: "encoder.patch_embed.proj.weight".to_string(),
                source_name: "encoder.patch_embed.proj.weight".to_string(),
                shape: vec![embed_dim, 3, config.ps, config.ps],
                data: vec![0.0; weight_len],
            },
        );
        tensors.insert(
            "encoder.patch_embed.proj.bias".to_string(),
            OwnedCheckpointTensor {
                name: "encoder.patch_embed.proj.bias".to_string(),
                source_name: "encoder.patch_embed.proj.bias".to_string(),
                shape: vec![embed_dim],
                data: vec![0.0; embed_dim],
            },
        );
        tensors.insert(
            "encoder.pos_embed".to_string(),
            OwnedCheckpointTensor {
                name: "encoder.pos_embed".to_string(),
                source_name: "encoder.pos_embed".to_string(),
                shape: vec![1, grid, grid, embed_dim],
                data: vec![1.5; grid * grid * embed_dim],
            },
        );
        BurnCpSamWeights { tensors }
    }

    #[cfg(any(feature = "burn-flex", feature = "burn-cuda"))]
    fn fake_neck_weights(config: &TransformerConfig) -> BurnCpSamWeights {
        let embed_dim = config.backbone.embed_dim();
        let out_chans = 256;
        let mut tensors = HashMap::new();
        tensors.insert(
            "encoder.neck.0.weight".to_string(),
            OwnedCheckpointTensor {
                name: "encoder.neck.0.weight".to_string(),
                source_name: "encoder.neck.0.weight".to_string(),
                shape: vec![out_chans, embed_dim, 1, 1],
                data: vec![0.0; out_chans * embed_dim],
            },
        );
        tensors.insert(
            "encoder.neck.1.weight".to_string(),
            OwnedCheckpointTensor {
                name: "encoder.neck.1.weight".to_string(),
                source_name: "encoder.neck.1.weight".to_string(),
                shape: vec![out_chans],
                data: vec![1.0; out_chans],
            },
        );
        tensors.insert(
            "encoder.neck.1.bias".to_string(),
            OwnedCheckpointTensor {
                name: "encoder.neck.1.bias".to_string(),
                source_name: "encoder.neck.1.bias".to_string(),
                shape: vec![out_chans],
                data: vec![2.0; out_chans],
            },
        );
        tensors.insert(
            "encoder.neck.2.weight".to_string(),
            OwnedCheckpointTensor {
                name: "encoder.neck.2.weight".to_string(),
                source_name: "encoder.neck.2.weight".to_string(),
                shape: vec![out_chans, out_chans, 3, 3],
                data: vec![0.0; out_chans * out_chans * 3 * 3],
            },
        );
        tensors.insert(
            "encoder.neck.3.weight".to_string(),
            OwnedCheckpointTensor {
                name: "encoder.neck.3.weight".to_string(),
                source_name: "encoder.neck.3.weight".to_string(),
                shape: vec![out_chans],
                data: vec![1.0; out_chans],
            },
        );
        tensors.insert(
            "encoder.neck.3.bias".to_string(),
            OwnedCheckpointTensor {
                name: "encoder.neck.3.bias".to_string(),
                source_name: "encoder.neck.3.bias".to_string(),
                shape: vec![out_chans],
                data: vec![3.0; out_chans],
            },
        );
        BurnCpSamWeights { tensors }
    }

    #[cfg(any(feature = "burn-flex", feature = "burn-cuda"))]
    fn fake_block_mlp_weights(block_index: usize, dim: usize, mlp_dim: usize) -> BurnCpSamWeights {
        let prefix = format!("encoder.blocks.{block_index}");
        let mut tensors = HashMap::new();
        tensors.insert(
            format!("{prefix}.norm2.weight"),
            OwnedCheckpointTensor {
                name: format!("{prefix}.norm2.weight"),
                source_name: format!("{prefix}.norm2.weight"),
                shape: vec![dim],
                data: vec![1.0; dim],
            },
        );
        tensors.insert(
            format!("{prefix}.norm2.bias"),
            OwnedCheckpointTensor {
                name: format!("{prefix}.norm2.bias"),
                source_name: format!("{prefix}.norm2.bias"),
                shape: vec![dim],
                data: vec![0.0; dim],
            },
        );
        tensors.insert(
            format!("{prefix}.mlp.lin1.weight"),
            OwnedCheckpointTensor {
                name: format!("{prefix}.mlp.lin1.weight"),
                source_name: format!("{prefix}.mlp.lin1.weight"),
                shape: vec![mlp_dim, dim],
                data: vec![0.0; mlp_dim * dim],
            },
        );
        tensors.insert(
            format!("{prefix}.mlp.lin1.bias"),
            OwnedCheckpointTensor {
                name: format!("{prefix}.mlp.lin1.bias"),
                source_name: format!("{prefix}.mlp.lin1.bias"),
                shape: vec![mlp_dim],
                data: vec![0.0; mlp_dim],
            },
        );
        tensors.insert(
            format!("{prefix}.mlp.lin2.weight"),
            OwnedCheckpointTensor {
                name: format!("{prefix}.mlp.lin2.weight"),
                source_name: format!("{prefix}.mlp.lin2.weight"),
                shape: vec![dim, mlp_dim],
                data: vec![0.0; dim * mlp_dim],
            },
        );
        tensors.insert(
            format!("{prefix}.mlp.lin2.bias"),
            OwnedCheckpointTensor {
                name: format!("{prefix}.mlp.lin2.bias"),
                source_name: format!("{prefix}.mlp.lin2.bias"),
                shape: vec![dim],
                data: vec![2.0; dim],
            },
        );
        BurnCpSamWeights { tensors }
    }

    #[cfg(any(feature = "burn-flex", feature = "burn-cuda"))]
    fn fake_block_attention_weights(
        block_index: usize,
        dim: usize,
        num_heads: usize,
    ) -> BurnCpSamWeights {
        let prefix = format!("encoder.blocks.{block_index}");
        let head_dim = dim / num_heads;
        let mut tensors = HashMap::new();
        tensors.insert(
            format!("{prefix}.norm1.weight"),
            OwnedCheckpointTensor {
                name: format!("{prefix}.norm1.weight"),
                source_name: format!("{prefix}.norm1.weight"),
                shape: vec![dim],
                data: vec![1.0; dim],
            },
        );
        tensors.insert(
            format!("{prefix}.norm1.bias"),
            OwnedCheckpointTensor {
                name: format!("{prefix}.norm1.bias"),
                source_name: format!("{prefix}.norm1.bias"),
                shape: vec![dim],
                data: vec![0.0; dim],
            },
        );
        tensors.insert(
            format!("{prefix}.attn.qkv.weight"),
            OwnedCheckpointTensor {
                name: format!("{prefix}.attn.qkv.weight"),
                source_name: format!("{prefix}.attn.qkv.weight"),
                shape: vec![dim * 3, dim],
                data: vec![0.0; dim * 3 * dim],
            },
        );
        tensors.insert(
            format!("{prefix}.attn.qkv.bias"),
            OwnedCheckpointTensor {
                name: format!("{prefix}.attn.qkv.bias"),
                source_name: format!("{prefix}.attn.qkv.bias"),
                shape: vec![dim * 3],
                data: vec![0.0; dim * 3],
            },
        );
        tensors.insert(
            format!("{prefix}.attn.proj.weight"),
            OwnedCheckpointTensor {
                name: format!("{prefix}.attn.proj.weight"),
                source_name: format!("{prefix}.attn.proj.weight"),
                shape: vec![dim, dim],
                data: vec![0.0; dim * dim],
            },
        );
        tensors.insert(
            format!("{prefix}.attn.proj.bias"),
            OwnedCheckpointTensor {
                name: format!("{prefix}.attn.proj.bias"),
                source_name: format!("{prefix}.attn.proj.bias"),
                shape: vec![dim],
                data: vec![4.0; dim],
            },
        );
        tensors.insert(
            format!("{prefix}.attn.rel_pos_h"),
            OwnedCheckpointTensor {
                name: format!("{prefix}.attn.rel_pos_h"),
                source_name: format!("{prefix}.attn.rel_pos_h"),
                shape: vec![3, head_dim],
                data: vec![0.0; 3 * head_dim],
            },
        );
        tensors.insert(
            format!("{prefix}.attn.rel_pos_w"),
            OwnedCheckpointTensor {
                name: format!("{prefix}.attn.rel_pos_w"),
                source_name: format!("{prefix}.attn.rel_pos_w"),
                shape: vec![3, head_dim],
                data: vec![0.0; 3 * head_dim],
            },
        );
        BurnCpSamWeights { tensors }
    }

    #[cfg(any(feature = "burn-flex", feature = "burn-cuda"))]
    fn merge_fake_weights(mut left: BurnCpSamWeights, right: BurnCpSamWeights) -> BurnCpSamWeights {
        left.tensors.extend(right.tensors);
        left
    }

    #[cfg(any(feature = "burn-flex", feature = "burn-cuda"))]
    fn fake_encoder_weights(config: &TransformerConfig) -> BurnCpSamWeights {
        let mut weights =
            merge_fake_weights(fake_patch_embed_weights(config), fake_neck_weights(config));
        let dim = config.backbone.embed_dim();
        let mlp_dim = dim * 4;
        let num_heads = config.backbone.num_heads();
        for block_index in 0..config.backbone.depth() {
            weights = merge_fake_weights(
                weights,
                fake_block_attention_weights(block_index, dim, num_heads),
            );
            weights =
                merge_fake_weights(weights, fake_block_mlp_weights(block_index, dim, mlp_dim));
        }
        weights
    }

    #[cfg(any(feature = "burn-flex", feature = "burn-cuda"))]
    fn fake_cpsam_weights(config: &TransformerConfig) -> BurnCpSamWeights {
        merge_fake_weights(fake_encoder_weights(config), fake_head_weights(config))
    }

    #[test]
    fn burn_feature_links_dependency_and_constructs_model() {
        assert!(burn_dependency_available());
        let config = TransformerConfig::default();
        let model = BurnCpsamModel::from_checkpoint_index(
            Path::new("cpsam"),
            config.clone(),
            fake_checkpoint(&config),
        );
        assert_eq!(model.model_path, Path::new("cpsam"));
        assert_eq!(model.output_channels(), 3);
        assert!(model.checkpoint.tensor("W2").is_some());
        assert_eq!(model.weights.required_len(), 0);
    }

    #[test]
    fn burn_model_can_carry_staged_weights() {
        let config = TransformerConfig::default();
        let model = BurnCpsamModel::from_checkpoint_index_and_weights(
            Path::new("cpsam"),
            config.clone(),
            fake_checkpoint(&config),
            fake_head_weights(&config),
        );

        assert!(model.weights.tensor("out.weight").is_some());
        assert_eq!(model.weights.required_len(), 3);
    }

    #[test]
    fn burn_cpdino_weights_are_staged_separately_from_cpsam() {
        let weights = BurnCpDinoWeights::from_core_tensors(
            ModelFamily::CpdinoVitl,
            fake_cpdino_core_weights(ModelFamily::CpdinoVitl),
        )
        .unwrap();

        assert_eq!(weights.family, ModelFamily::CpdinoVitl);
        assert!(weights.tensor("encoder.cls_token").is_some());
        assert!(weights.tensor("encoder.neck.0.weight").is_none());
        // The fake checkpoint also carries the optional patch norm.
        assert_eq!(
            weights.required_len(),
            cp_dino_core_weight_names().len() + 2
        );
    }

    #[test]
    fn burn_cpdino_weights_report_missing_core_tensor() {
        let mut tensors = fake_cpdino_core_weights(ModelFamily::CpdinoVitb);
        tensors.remove("encoder.storage_tokens");

        let err = BurnCpDinoWeights::from_core_tensors(ModelFamily::CpdinoVitb, tensors)
            .unwrap_err()
            .to_string();
        assert!(err.contains("encoder.storage_tokens"));
    }

    #[test]
    fn burn_cpdino_weights_can_require_full_block_inventory() {
        let weights = BurnCpDinoWeights::from_required_tensors(
            ModelFamily::CpdinoVitb,
            fake_cpdino_required_weights(ModelFamily::CpdinoVitb),
        )
        .unwrap();

        assert!(weights.tensor("encoder.blocks.0.attn.qkv.weight").is_some());
        assert!(weights.tensor("encoder.blocks.11.ls2.gamma").is_some());
    }

    #[test]
    fn burn_cpdino_weights_report_missing_block_tensor_when_full_inventory_required() {
        let mut tensors = fake_cpdino_required_weights(ModelFamily::CpdinoVitb);
        tensors.remove("encoder.blocks.0.attn.qkv.weight");

        let err = BurnCpDinoWeights::from_required_tensors(ModelFamily::CpdinoVitb, tensors)
            .unwrap_err()
            .to_string();

        assert!(err.contains("required full-execution tensor"));
        assert!(err.contains("encoder.blocks.0.attn.qkv.weight"));
    }

    #[test]
    fn burn_cpdino_model_constructs_from_staged_weights() {
        let config = TransformerConfig::default();
        let weights = BurnCpDinoWeights::from_core_tensors(
            ModelFamily::CpdinoVitb,
            fake_cpdino_core_weights(ModelFamily::CpdinoVitb),
        )
        .unwrap();
        let checkpoint = CpSamCheckpointIndex {
            tensors: HashMap::new(),
            format: "test".to_string(),
        };

        let model = BurnCpdinoModel::from_checkpoint_index_and_weights(
            Path::new("cpdino_vitb"),
            config.clone(),
            checkpoint,
            weights,
        );

        assert_eq!(model.output_channels(), config.nout);
        assert_eq!(model.weights.family, ModelFamily::CpdinoVitb);
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn staged_cpdino_patch_embed_weights_convert_to_burn_flex_tensors() {
        let device = burn::tensor::Device::flex();
        let patch_size = 16;
        let weights = BurnCpDinoWeights::from_core_tensors(
            ModelFamily::CpdinoVitb,
            fake_cpdino_core_weights(ModelFamily::CpdinoVitb),
        )
        .unwrap();

        let patch =
            super::load_burn_cpdino_patch_embed_tensors(&weights, &device, patch_size).unwrap();

        assert_eq!(
            patch.proj_weight.into_data().shape().as_slice(),
            &[
                ModelFamily::CpdinoVitb.embed_dim(),
                3,
                patch_size,
                patch_size
            ]
        );
        assert_eq!(
            patch.proj_bias.into_data().shape().as_slice(),
            &[ModelFamily::CpdinoVitb.embed_dim()]
        );
        let (norm_weight, norm_bias) = patch.norm.unwrap();
        assert_eq!(
            norm_weight.into_data().shape().as_slice(),
            &[ModelFamily::CpdinoVitb.embed_dim()]
        );
        assert_eq!(
            norm_bias.into_data().shape().as_slice(),
            &[ModelFamily::CpdinoVitb.embed_dim()]
        );
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn staged_cpdino_patch_embed_uses_identity_norm_when_checkpoint_omits_it() {
        let device = burn::tensor::Device::flex();
        let mut tensors = fake_cpdino_core_weights(ModelFamily::CpdinoVitb);
        tensors.remove("encoder.patch_embed.norm.weight");
        tensors.remove("encoder.patch_embed.norm.bias");
        let weights =
            BurnCpDinoWeights::from_core_tensors(ModelFamily::CpdinoVitb, tensors).unwrap();

        let patch = super::load_burn_cpdino_patch_embed_tensors(&weights, &device, 16).unwrap();

        assert!(patch.norm.is_none());
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn burn_cpdino_patch_embed_forward_returns_patch_tokens() {
        let device = burn::tensor::Device::flex();
        let patch_size = 4;
        let embed_dim = 2;
        let weights = fake_tiny_cpdino_weights(embed_dim, patch_size, 3);
        let patch =
            super::load_burn_cpdino_patch_embed_tensors(&weights, &device, patch_size).unwrap();
        let input = burn::tensor::Tensor::<4>::zeros([1, 3, 8, 8], &device);

        let output = patch.forward_tokens(input);

        assert_eq!(output.into_data().shape().as_slice(), &[1, 9, embed_dim]);
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn burn_cpdino_patch_embed_forward_reports_grid_and_uses_no_padding_for_ps16() {
        let device = burn::tensor::Device::flex();
        let patch_size = 16;
        let embed_dim = 2;
        let weights = fake_tiny_cpdino_weights(embed_dim, patch_size, 3);
        let patch =
            super::load_burn_cpdino_patch_embed_tensors(&weights, &device, patch_size).unwrap();
        let input = burn::tensor::Tensor::<4>::zeros([1, 3, 16, 32], &device);

        let (output, grid) = patch.forward_tokens_and_grid(input);

        assert_eq!(grid, (1, 2));
        assert_eq!(output.into_data().shape().as_slice(), &[1, 2, embed_dim]);
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn burn_cpdino_patch_embed_slices_weights_to_runtime_input_channels() {
        let device = burn::tensor::Device::flex();
        let patch_size = 4;
        let embed_dim = 2;
        let weights = fake_tiny_cpdino_weights(embed_dim, patch_size, 3);
        let patch =
            super::load_burn_cpdino_patch_embed_tensors(&weights, &device, patch_size).unwrap();
        let input = burn::tensor::Tensor::<4>::zeros([1, 1, 8, 8], &device);

        let (output, grid) = patch.forward_tokens_and_grid(input);

        assert_eq!(grid, (3, 3));
        assert_eq!(output.into_data().shape().as_slice(), &[1, 9, embed_dim]);
    }

    #[test]
    fn cpdino_patch_padding_matches_upstream_stride_resolution_rule() {
        assert_eq!(super::cpdino_patch_padding(4), 2);
        assert_eq!(super::cpdino_patch_padding(8), 4);
        assert_eq!(super::cpdino_patch_padding(16), 0);
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn staged_cpdino_head_weights_convert_to_burn_flex_tensors() {
        let device = burn::tensor::Device::flex();
        let patch_size = 2;
        let nout = 3;
        let embed_dim = 4;
        let weights = fake_tiny_cpdino_weights(embed_dim, patch_size, nout);

        let head = super::load_burn_cpdino_head_tensors(&weights, &device).unwrap();

        assert_eq!(
            head.norm_weight.into_data().shape().as_slice(),
            &[embed_dim]
        );
        assert_eq!(head.norm_bias.into_data().shape().as_slice(), &[embed_dim]);
        assert_eq!(
            head.out_weight.into_data().shape().as_slice(),
            &[embed_dim, nout * patch_size * patch_size]
        );
        assert_eq!(
            head.out_bias.into_data().shape().as_slice(),
            &[nout * patch_size * patch_size]
        );
        assert_eq!(
            head.w2.into_data().shape().as_slice(),
            &[nout * patch_size * patch_size, nout, patch_size, patch_size]
        );
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn staged_cpdino_tokens_convert_and_prefix_patch_tokens() {
        let device = burn::tensor::Device::flex();
        let patch_size = 2;
        let nout = 3;
        let embed_dim = 4;
        let weights = fake_tiny_cpdino_weights(embed_dim, patch_size, nout);

        let tokens = super::load_burn_cpdino_token_tensors(&weights, &device).unwrap();
        assert_eq!(
            tokens.cls_token.clone().into_data().shape().as_slice(),
            &[1, 1, embed_dim]
        );
        assert_eq!(
            tokens.storage_tokens.clone().into_data().shape().as_slice(),
            &[1, 4, embed_dim]
        );

        let patch_tokens = burn::tensor::Tensor::<3>::zeros([2, 6, embed_dim], &device);
        let prefixed = tokens.prepend_to_patch_tokens(patch_tokens);

        assert_eq!(prefixed.into_data().shape().as_slice(), &[2, 11, embed_dim]);
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn burn_cpdino_head_forward_matches_pixel_output_shape() {
        let device = burn::tensor::Device::flex();
        let patch_size = 2;
        let nout = 3;
        let embed_dim = 4;
        let weights = fake_tiny_cpdino_weights(embed_dim, patch_size, nout);
        let head = super::load_burn_cpdino_head_tensors(&weights, &device).unwrap();
        let patch_tokens = burn::tensor::Tensor::<3>::zeros([1, 6, embed_dim], &device);

        let output = head.forward_patch_tokens(patch_tokens, (2, 3), patch_size, nout);

        assert_eq!(output.into_data().shape().as_slice(), &[1, nout, 4, 6]);
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn burn_cpdino_head_forward_drops_cls_and_storage_tokens() {
        let device = burn::tensor::Device::flex();
        let patch_size = 2;
        let nout = 3;
        let embed_dim = 4;
        let weights = fake_tiny_cpdino_weights(embed_dim, patch_size, nout);
        let tokens = super::load_burn_cpdino_token_tensors(&weights, &device).unwrap();
        let head = super::load_burn_cpdino_head_tensors(&weights, &device).unwrap();
        let patch_tokens = burn::tensor::Tensor::<3>::zeros([1, 6, embed_dim], &device);
        let prefixed = tokens.prepend_to_patch_tokens(patch_tokens);

        let output = head.forward_prefixed_tokens(prefixed, (2, 3), patch_size, nout);

        assert_eq!(output.into_data().shape().as_slice(), &[1, nout, 4, 6]);
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn staged_cpdino_tensors_load_all_non_block_components() {
        let device = burn::tensor::Device::flex();
        let patch_size = 4;
        let nout = 3;
        let embed_dim = 2;
        let weights = fake_tiny_cpdino_weights(embed_dim, patch_size, nout);

        let tensors = super::load_burn_cpdino_tensors(&weights, &device, patch_size).unwrap();

        assert_eq!(
            tensors
                .patch_embed
                .proj_weight
                .into_data()
                .shape()
                .as_slice(),
            &[embed_dim, 3, patch_size, patch_size]
        );
        assert_eq!(
            tensors.tokens.cls_token.into_data().shape().as_slice(),
            &[1, 1, embed_dim]
        );
        assert_eq!(
            tensors.head.out_weight.into_data().shape().as_slice(),
            &[embed_dim, nout * patch_size * patch_size]
        );
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn burn_cpdino_staged_forward_without_blocks_preserves_patch_grid_output_shape() {
        let device = burn::tensor::Device::flex();
        let patch_size = 4;
        let nout = 3;
        let embed_dim = 2;
        let weights = fake_tiny_cpdino_weights(embed_dim, patch_size, nout);
        let tensors = super::load_burn_cpdino_tensors(&weights, &device, patch_size).unwrap();
        let input = burn::tensor::Tensor::<4>::zeros([1, 3, 8, 8], &device);

        let output = tensors.forward_without_blocks(input, nout);

        assert_eq!(output.into_data().shape().as_slice(), &[1, nout, 12, 12]);
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn staged_cpdino_block_weights_convert_to_burn_flex_tensors() {
        let device = burn::tensor::Device::flex();
        let embed_dim = 12;
        let mut weights = fake_tiny_cpdino_weights(embed_dim, 4, 3);
        add_tiny_cpdino_block_weights(&mut weights, 0, embed_dim, embed_dim * 4);

        let block = super::load_burn_cpdino_block_tensors(&weights, 0, 3, &device).unwrap();

        assert_eq!(
            block.norm1_weight.into_data().shape().as_slice(),
            &[embed_dim]
        );
        assert_eq!(
            block.qkv_weight.into_data().shape().as_slice(),
            &[embed_dim, embed_dim * 3]
        );
        assert_eq!(
            block.proj_weight.into_data().shape().as_slice(),
            &[embed_dim, embed_dim]
        );
        assert_eq!(
            block.fc1_weight.into_data().shape().as_slice(),
            &[embed_dim, embed_dim * 4]
        );
        assert_eq!(
            block.fc2_weight.into_data().shape().as_slice(),
            &[embed_dim * 4, embed_dim]
        );
        assert_eq!(block.ls2_gamma.into_data().shape().as_slice(), &[embed_dim]);
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn staged_cpdino_block_loader_masks_k_bias_like_dinov3() {
        let device = burn::tensor::Device::flex();
        let embed_dim = 12;
        let mut weights = fake_tiny_cpdino_weights(embed_dim, 4, 3);
        add_tiny_cpdino_block_weights(&mut weights, 0, embed_dim, embed_dim * 4);
        weights
            .tensors
            .get_mut("encoder.blocks.0.attn.qkv.bias")
            .unwrap()
            .data = vec![1.0; embed_dim * 3];

        let block = super::load_burn_cpdino_block_tensors(&weights, 0, 3, &device).unwrap();
        let bias = block.qkv_bias.into_data().try_into_vec::<f32>().unwrap();

        assert!(bias[..embed_dim].iter().all(|value| *value == 1.0));
        assert!(bias[embed_dim..2 * embed_dim]
            .iter()
            .all(|value| *value == 0.0));
        assert!(bias[2 * embed_dim..].iter().all(|value| *value == 1.0));
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn burn_cpdino_block_forward_no_rope_preserves_token_shape() {
        let device = burn::tensor::Device::flex();
        let embed_dim = 12;
        let mut weights = fake_tiny_cpdino_weights(embed_dim, 4, 3);
        add_tiny_cpdino_block_weights(&mut weights, 0, embed_dim, embed_dim * 4);
        let block = super::load_burn_cpdino_block_tensors(&weights, 0, 3, &device).unwrap();
        let input = burn::tensor::Tensor::<3>::ones([2, 9, embed_dim], &device);

        let output = block.forward_no_rope(input);

        assert_eq!(output.into_data().shape().as_slice(), &[2, 9, embed_dim]);
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn cpdino_rope_sincos_matches_centered_separate_coordinates() {
        let device = burn::tensor::Device::flex();
        let rope = super::BurnCpDinoRope {
            periods: vec![1.0],
            head_dim: 4,
        };

        let (sin, cos) = rope.sincos((1, 1), &device);

        assert_eq!(sin.into_data().try_into_vec::<f32>().unwrap(), vec![0.0; 4]);
        assert_eq!(cos.into_data().try_into_vec::<f32>().unwrap(), vec![1.0; 4]);
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn cpdino_rope_apply_leaves_prefix_tokens_unrotated() {
        let device = burn::tensor::Device::flex();
        let q = burn::tensor::Tensor::<4>::from_data(
            burn::tensor::TensorData::new(
                vec![10.0, 11.0, 12.0, 13.0, 1.0, 2.0, 3.0, 4.0],
                vec![1, 1, 2, 4],
            ),
            &device,
        );
        let k = q.clone();
        let sin = burn::tensor::Tensor::<2>::from_data(
            burn::tensor::TensorData::new(vec![1.0; 4], vec![1, 4]),
            &device,
        );
        let cos = burn::tensor::Tensor::<2>::from_data(
            burn::tensor::TensorData::new(vec![0.0; 4], vec![1, 4]),
            &device,
        );

        let (q, k) = super::cpdino_apply_rope_to_qk(q, k, sin, cos);
        let expected = vec![10.0, 11.0, 12.0, 13.0, -3.0, -4.0, 1.0, 2.0];

        assert_eq!(q.into_data().try_into_vec::<f32>().unwrap(), expected);
        assert_eq!(k.into_data().try_into_vec::<f32>().unwrap(), expected);
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn burn_cpdino_no_rope_forward_runs_all_staged_blocks() {
        let device = burn::tensor::Device::flex();
        let patch_size = 4;
        let nout = 3;
        let embed_dim = 12;
        let weights = fake_tiny_cpdino_no_rope_weights(embed_dim, patch_size, nout);
        let tensors =
            super::load_burn_cpdino_no_rope_tensors(&weights, &device, patch_size).unwrap();
        let input = burn::tensor::Tensor::<4>::zeros([1, 3, 8, 8], &device);

        let output = tensors.forward_no_rope(input, nout);

        assert_eq!(
            tensors.blocks.len(),
            ModelFamily::CpdinoVitb.dino_depth().unwrap()
        );
        assert_eq!(output.into_data().shape().as_slice(), &[1, nout, 12, 12]);
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn burn_cpdino_rope_forward_runs_all_staged_blocks() {
        let device = burn::tensor::Device::flex();
        let patch_size = 4;
        let nout = 3;
        let embed_dim = 48;
        let weights = fake_tiny_cpdino_no_rope_weights(embed_dim, patch_size, nout);
        let mut tensors =
            super::load_burn_cpdino_no_rope_tensors(&weights, &device, patch_size).unwrap();
        tensors.rope = super::BurnCpDinoRope {
            periods: vec![1.0],
            head_dim: embed_dim / 12,
        };
        let input = burn::tensor::Tensor::<4>::zeros([1, 3, 8, 8], &device);

        let output = tensors.forward_with_rope(input, nout);

        assert_eq!(
            tensors.blocks.len(),
            ModelFamily::CpdinoVitb.dino_depth().unwrap()
        );
        assert_eq!(output.into_data().shape().as_slice(), &[1, nout, 12, 12]);
    }

    #[test]
    fn burn_forward_reports_missing_tensor_or_backend_status() {
        let config = TransformerConfig::default();
        let model = BurnCpsamModel::from_checkpoint_index(
            Path::new("cpsam"),
            config.clone(),
            fake_checkpoint(&config),
        );
        let tiles = Array4::<f32>::zeros((1, 3, 256, 256));
        let err = model.forward_tiles(&tiles, None).unwrap_err();
        #[cfg(any(feature = "burn-flex", feature = "burn-cuda"))]
        assert!(err
            .to_string()
            .contains("missing staged Burn tensor encoder.patch_embed.proj.weight"));
        #[cfg(not(any(feature = "burn-flex", feature = "burn-cuda")))]
        assert!(err.to_string().contains(super::STATUS));
    }

    #[test]
    fn burn_loader_validates_real_checkpoint_when_available() {
        let path = default_model_path();
        if !path.exists() {
            eprintln!(
                "Skipping Burn checkpoint inspection: model not found at {}",
                path.display()
            );
            return;
        }

        let model = super::load_cpsam_model(&path, TransformerConfig::default()).unwrap();

        assert_eq!(model.model_path, path);
        assert!(model.checkpoint.tensor("W2").is_some());
        assert_eq!(model.checkpoint.format, "pth");
        assert_eq!(
            model.weights.required_len(),
            cp_sam_required_weight_names(&model.config).len()
        );
        assert_eq!(
            model.weights.tensor("W2").unwrap().shape,
            vec![
                model.config.nout * model.config.ps * model.config.ps,
                model.config.nout,
                model.config.ps,
                model.config.ps
            ]
        );
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn owned_checkpoint_tensor_converts_to_burn_flex_tensor() {
        let device = burn::tensor::Device::flex();
        let tensor = OwnedCheckpointTensor {
            name: "test.weight".to_string(),
            source_name: "test.weight".to_string(),
            shape: vec![2, 3],
            data: vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        };

        let burn_tensor = super::checkpoint_tensor_to_burn::<2>(&tensor, &device).unwrap();
        let data = burn_tensor.into_data();

        assert_eq!(data.shape().as_slice(), &[2, 3]);
        assert_eq!(data.try_into_vec::<f32>().unwrap(), tensor.data);
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn owned_checkpoint_tensor_rejects_wrong_burn_rank() {
        let device = burn::tensor::Device::flex();
        let tensor = OwnedCheckpointTensor {
            name: "test.weight".to_string(),
            source_name: "test.weight".to_string(),
            shape: vec![2, 3],
            data: vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        };

        let err = super::checkpoint_tensor_to_burn::<4>(&tensor, &device).unwrap_err();
        assert!(err.to_string().contains("expected rank 4"));
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn checkpoint_linear_weight_transposes_for_burn_layout() {
        let device = burn::tensor::Device::flex();
        let tensor = OwnedCheckpointTensor {
            name: "linear.weight".to_string(),
            source_name: "linear.weight".to_string(),
            shape: vec![3, 2],
            data: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        };

        let burn_tensor = super::checkpoint_linear_weight_to_burn(&tensor, &device).unwrap();
        let data = burn_tensor.into_data();

        assert_eq!(data.shape().as_slice(), &[2, 3]);
        assert_eq!(
            data.try_into_vec::<f32>().unwrap(),
            vec![1.0, 3.0, 5.0, 2.0, 4.0, 6.0]
        );
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn staged_block_mlp_weights_convert_to_burn_flex_tensors() {
        let device = burn::tensor::Device::flex();
        let weights = fake_block_mlp_weights(0, 2, 4);

        let mlp = super::load_burn_block_mlp_tensors(&weights, 0, &device).unwrap();

        assert_eq!(mlp.norm_weight.into_data().shape().as_slice(), &[2]);
        assert_eq!(mlp.norm_bias.into_data().shape().as_slice(), &[2]);
        assert_eq!(mlp.lin1_weight.into_data().shape().as_slice(), &[2, 4]);
        assert_eq!(mlp.lin1_bias.into_data().shape().as_slice(), &[4]);
        assert_eq!(mlp.lin2_weight.into_data().shape().as_slice(), &[4, 2]);
        assert_eq!(mlp.lin2_bias.into_data().shape().as_slice(), &[2]);
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn staged_block_attention_weights_convert_to_burn_flex_tensors() {
        let device = burn::tensor::Device::flex();
        let weights = fake_block_attention_weights(0, 4, 2);

        let attn = super::load_burn_block_attention_tensors(&weights, 0, 2, &device).unwrap();

        assert_eq!(attn.norm_weight.into_data().shape().as_slice(), &[4]);
        assert_eq!(attn.norm_bias.into_data().shape().as_slice(), &[4]);
        assert_eq!(attn.qkv_weight.into_data().shape().as_slice(), &[4, 12]);
        assert_eq!(attn.qkv_bias.into_data().shape().as_slice(), &[12]);
        assert_eq!(attn.proj_weight.into_data().shape().as_slice(), &[4, 4]);
        assert_eq!(attn.proj_bias.into_data().shape().as_slice(), &[4]);
        assert_eq!(attn.rel_pos_h.into_data().shape().as_slice(), &[3, 2]);
        assert_eq!(attn.rel_pos_w.into_data().shape().as_slice(), &[3, 2]);
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn staged_head_weights_convert_to_burn_flex_tensors() {
        let device = burn::tensor::Device::flex();
        let config = TransformerConfig::default();
        let weights = fake_head_weights(&config);

        let head = super::load_burn_head_tensors(&weights, &device).unwrap();

        assert_eq!(
            head.out_weight.into_data().shape().as_slice(),
            &[config.nout * config.ps * config.ps, 256, 1, 1]
        );
        assert_eq!(
            head.out_bias.into_data().shape().as_slice(),
            &[config.nout * config.ps * config.ps]
        );
        assert_eq!(
            head.w2.into_data().shape().as_slice(),
            &[
                config.nout * config.ps * config.ps,
                config.nout,
                config.ps,
                config.ps
            ]
        );
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn staged_patch_embed_weights_convert_to_burn_flex_tensors() {
        let device = burn::tensor::Device::flex();
        let config = TransformerConfig::default();
        let weights = fake_patch_embed_weights(&config);

        let patch = super::load_burn_patch_embed_tensors(&weights, &device).unwrap();

        assert_eq!(
            patch.proj_weight.into_data().shape().as_slice(),
            &[config.backbone.embed_dim(), 3, config.ps, config.ps]
        );
        assert_eq!(
            patch.proj_bias.into_data().shape().as_slice(),
            &[config.backbone.embed_dim()]
        );
        assert_eq!(
            patch.pos_embed.into_data().shape().as_slice(),
            &[
                1,
                config.bsize / config.ps,
                config.bsize / config.ps,
                config.backbone.embed_dim()
            ]
        );
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn staged_neck_weights_convert_to_burn_flex_tensors() {
        let device = burn::tensor::Device::flex();
        let config = TransformerConfig::default();
        let weights = fake_neck_weights(&config);

        let neck = super::load_burn_neck_tensors(&weights, &device).unwrap();

        assert_eq!(
            neck.conv1_weight.into_data().shape().as_slice(),
            &[256, config.backbone.embed_dim(), 1, 1]
        );
        assert_eq!(neck.ln1_weight.into_data().shape().as_slice(), &[256]);
        assert_eq!(neck.ln1_bias.into_data().shape().as_slice(), &[256]);
        assert_eq!(
            neck.conv2_weight.into_data().shape().as_slice(),
            &[256, 256, 3, 3]
        );
        assert_eq!(neck.ln2_weight.into_data().shape().as_slice(), &[256]);
        assert_eq!(neck.ln2_bias.into_data().shape().as_slice(), &[256]);
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn burn_head_forward_matches_cp_sam_output_shape() {
        let device = burn::tensor::Device::flex();
        let config = TransformerConfig::default();
        let weights = fake_head_weights(&config);
        let head = super::load_burn_head_tensors(&weights, &device).unwrap();
        let encoded = burn::tensor::Tensor::<4>::zeros([2, 256, 4, 5], &device);

        let output = head.forward(encoded, config.ps);

        assert_eq!(
            output.into_data().shape().as_slice(),
            &[2, config.nout, 32, 40]
        );
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn burn_patch_embed_forward_matches_cp_sam_pre_block_shape() {
        let device = burn::tensor::Device::flex();
        let config = TransformerConfig {
            backbone: crate::network::Backbone::VitB,
            bsize: 32,
            ..Default::default()
        };
        let weights = fake_patch_embed_weights(&config);
        let patch = super::load_burn_patch_embed_tensors(&weights, &device).unwrap();
        let input = burn::tensor::Tensor::<4>::zeros([2, 3, config.bsize, config.bsize], &device);

        let output = patch.forward(input, config.ps);
        let data = output.into_data();

        assert_eq!(
            data.shape().as_slice(),
            &[
                2,
                config.bsize / config.ps,
                config.bsize / config.ps,
                config.backbone.embed_dim()
            ]
        );
        assert!(data
            .try_into_vec::<f32>()
            .unwrap()
            .iter()
            .all(|value| (*value - 1.5).abs() < f32::EPSILON));
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn burn_neck_forward_matches_cp_sam_encoded_shape() {
        let device = burn::tensor::Device::flex();
        let config = TransformerConfig {
            backbone: crate::network::Backbone::VitB,
            bsize: 32,
            ..Default::default()
        };
        let weights = fake_neck_weights(&config);
        let neck = super::load_burn_neck_tensors(&weights, &device).unwrap();
        let grid = config.bsize / config.ps;
        let pre_neck =
            burn::tensor::Tensor::<4>::ones([2, grid, grid, config.backbone.embed_dim()], &device);

        let output = neck.forward(pre_neck);
        let data = output.into_data();

        assert_eq!(data.shape().as_slice(), &[2, 256, grid, grid]);
        assert!(data
            .try_into_vec::<f32>()
            .unwrap()
            .iter()
            .all(|value| (*value - 3.0).abs() < 1e-6));
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn staged_image_encoder_weights_convert_to_burn_flex_tensors() {
        let device = burn::tensor::Device::flex();
        let config = TransformerConfig {
            backbone: crate::network::Backbone::VitB,
            bsize: 16,
            ..TransformerConfig::default()
        };
        let weights = fake_encoder_weights(&config);

        let encoder = super::load_burn_image_encoder_tensors(&weights, &config, &device).unwrap();

        assert_eq!(encoder.blocks.len(), config.backbone.depth());
        assert_eq!(
            encoder
                .patch_embed
                .proj_weight
                .into_data()
                .shape()
                .as_slice(),
            &[config.backbone.embed_dim(), 3, config.ps, config.ps]
        );
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn burn_image_encoder_forward_runs_patch_block_and_neck_flow() {
        let device = burn::tensor::Device::flex();
        let patch_embed = super::BurnPatchEmbedTensors {
            proj_weight: burn::tensor::Tensor::<4>::zeros([2, 3, 2, 2], &device),
            proj_bias: burn::tensor::Tensor::<1>::zeros([2], &device),
            pos_embed: burn::tensor::Tensor::<4>::ones([1, 2, 2, 2], &device),
        };
        let block_weights = merge_fake_weights(
            fake_block_attention_weights(0, 2, 1),
            fake_block_mlp_weights(0, 2, 4),
        );
        let block = super::load_burn_block_tensors(&block_weights, 0, 1, 0, &device).unwrap();
        let neck = super::BurnNeckTensors {
            conv1_weight: burn::tensor::Tensor::<4>::zeros([3, 2, 1, 1], &device),
            ln1_weight: burn::tensor::Tensor::<1>::ones([3], &device),
            ln1_bias: burn::tensor::Tensor::<1>::zeros([3], &device),
            conv2_weight: burn::tensor::Tensor::<4>::zeros([3, 3, 3, 3], &device),
            ln2_weight: burn::tensor::Tensor::<1>::ones([3], &device),
            ln2_bias: burn::tensor::Tensor::<1>::full([3], 3.0, &device),
        };
        let encoder = super::BurnImageEncoderTensors {
            patch_embed,
            blocks: vec![block],
            neck,
        };
        let input = burn::tensor::Tensor::<4>::zeros([1, 3, 4, 4], &device);

        let output = encoder.forward(input, 2);
        let data = output.into_data();

        assert_eq!(data.shape().as_slice(), &[1, 3, 2, 2]);
        assert!(data
            .try_into_vec::<f32>()
            .unwrap()
            .iter()
            .all(|value| (*value - 3.0).abs() < 1e-6));
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn burn_cpsam_model_forward_tiles_runs_flex_prototype_path() {
        let config = TransformerConfig {
            backbone: crate::network::Backbone::VitB,
            bsize: 16,
            ..TransformerConfig::default()
        };
        let weights = fake_cpsam_weights(&config);
        let model = BurnCpsamModel::from_checkpoint_index_and_weights(
            Path::new("cpsam"),
            config.clone(),
            fake_checkpoint(&config),
            weights,
        );
        let tiles = Array4::<f32>::zeros((1, 3, config.bsize, config.bsize));
        let mut timing = RunNetTiming::default();

        let output = model.forward_tiles(&tiles, Some(&mut timing)).unwrap();
        let first_cache_ptr = {
            let guard = model.flex_tensors.lock().unwrap();
            guard.as_ref().unwrap() as *const _
        };

        assert_eq!(
            output.predictions.dim(),
            (1, config.nout, config.bsize, config.bsize)
        );
        assert_eq!(output.styles.dim(), (1, 256));
        assert!(output.predictions.iter().all(|value| value.abs() < 1e-6));
        assert!(output.styles.iter().all(|value| value.abs() < 1e-6));
        assert_eq!(timing.tile_batches, 1);
        assert!(timing.forward_s > 0.0);

        let output = model.forward_tiles(&tiles, Some(&mut timing)).unwrap();
        let second_cache_ptr = {
            let guard = model.flex_tensors.lock().unwrap();
            guard.as_ref().unwrap() as *const _
        };
        assert_eq!(
            output.predictions.dim(),
            (1, config.nout, config.bsize, config.bsize)
        );
        assert_eq!(first_cache_ptr, second_cache_ptr);
        assert_eq!(timing.tile_batches, 2);
    }

    #[cfg(all(feature = "burn-cuda", not(feature = "burn-flex")))]
    #[test]
    fn burn_cpsam_model_forward_tiles_runs_cuda_smoke_when_enabled() {
        if std::env::var_os("CELLPOSE_BURN_CUDA_SMOKE").is_none() {
            eprintln!("skipping Burn CUDA smoke; set CELLPOSE_BURN_CUDA_SMOKE=1 to run");
            return;
        }

        let config = TransformerConfig {
            backbone: crate::network::Backbone::VitB,
            bsize: 16,
            ..TransformerConfig::default()
        };
        let weights = fake_cpsam_weights(&config);
        let model = BurnCpsamModel::from_checkpoint_index_and_weights(
            Path::new("cpsam"),
            config.clone(),
            fake_checkpoint(&config),
            weights,
        );
        let tiles = Array4::<f32>::zeros((1, 3, config.bsize, config.bsize));
        let mut timing = RunNetTiming::default();

        let output = model.forward_tiles(&tiles, Some(&mut timing)).unwrap();

        assert_eq!(
            output.predictions.dim(),
            (1, config.nout, config.bsize, config.bsize)
        );
        assert_eq!(output.styles.dim(), (1, 256));
        assert_eq!(timing.tile_batches, 1);
        assert!(timing.forward_s > 0.0);
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn burn_block_mlp_forward_matches_residual_shape() {
        let device = burn::tensor::Device::flex();
        let weights = fake_block_mlp_weights(0, 2, 4);
        let mlp = super::load_burn_block_mlp_tensors(&weights, 0, &device).unwrap();
        let input = burn::tensor::Tensor::<4>::ones([1, 2, 3, 2], &device);

        let output = mlp.forward(input);
        let data = output.into_data();

        assert_eq!(data.shape().as_slice(), &[1, 2, 3, 2]);
        assert!(data
            .try_into_vec::<f32>()
            .unwrap()
            .iter()
            .all(|value| (*value - 3.0).abs() < 1e-6));
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn burn_attention_projection_matches_qkv_shape_contract() {
        let device = burn::tensor::Device::flex();
        let weights = fake_block_attention_weights(0, 4, 2);
        let attn = super::load_burn_block_attention_tensors(&weights, 0, 2, &device).unwrap();
        let input = burn::tensor::Tensor::<4>::ones([2, 3, 5, 4], &device);

        let qkv = attn.qkv_projection(input);
        let qkv_shape = qkv.dims();
        let (q, k, v) = attn.split_qkv(qkv);

        assert_eq!(qkv_shape, [3, 4, 15, 2]);
        assert_eq!(q.dims(), [4, 15, 2]);
        assert_eq!(k.dims(), [4, 15, 2]);
        assert_eq!(v.dims(), [4, 15, 2]);
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn burn_attention_no_rel_pos_matmul_and_projection_shapes() {
        let device = burn::tensor::Device::flex();
        let weights = fake_block_attention_weights(0, 4, 2);
        let attn = super::load_burn_block_attention_tensors(&weights, 0, 2, &device).unwrap();
        let q = burn::tensor::Tensor::<3>::zeros([2, 6, 2], &device);
        let k = burn::tensor::Tensor::<3>::zeros([2, 6, 2], &device);
        let v = burn::tensor::Tensor::<3>::ones([2, 6, 2], &device);

        let scores = attn.attention_scores_no_rel_pos(q, k);
        let values = attn.attention_values_no_rel_pos(scores, v, 1, 2, 3);
        let projected = attn.project_output(values, 1, 2, 3);
        let data = projected.into_data();

        assert_eq!(data.shape().as_slice(), &[1, 2, 3, 4]);
        assert!(data
            .try_into_vec::<f32>()
            .unwrap()
            .iter()
            .all(|value| (*value - 4.0).abs() < 1e-6));
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn burn_attention_forward_no_rel_pos_matches_shape_and_projection_bias() {
        let device = burn::tensor::Device::flex();
        let weights = fake_block_attention_weights(0, 4, 2);
        let attn = super::load_burn_block_attention_tensors(&weights, 0, 2, &device).unwrap();
        let input = burn::tensor::Tensor::<4>::ones([1, 2, 3, 4], &device);

        let output = attn.forward_no_rel_pos(input);
        let data = output.into_data();

        assert_eq!(data.shape().as_slice(), &[1, 2, 3, 4]);
        assert!(data
            .try_into_vec::<f32>()
            .unwrap()
            .iter()
            .all(|value| (*value - 4.0).abs() < 1e-6));
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn burn_attention_add_decomposed_rel_pos_matches_sam_layout() {
        let device = burn::tensor::Device::flex();
        let mut weights = fake_block_attention_weights(0, 1, 1);
        weights
            .tensors
            .get_mut("encoder.blocks.0.attn.rel_pos_h")
            .unwrap()
            .data = vec![10.0, 20.0, 30.0];
        weights
            .tensors
            .get_mut("encoder.blocks.0.attn.rel_pos_w")
            .unwrap()
            .data = vec![1.0, 2.0, 3.0];
        let attn = super::load_burn_block_attention_tensors(&weights, 0, 1, &device).unwrap();
        let scores = burn::tensor::Tensor::<3>::zeros([1, 4, 4], &device);
        let q = burn::tensor::Tensor::<3>::from_data(
            burn::tensor::TensorData::new(vec![1.0, 2.0, 3.0, 4.0], vec![1, 4, 1]),
            &device,
        );

        let output = attn.add_decomposed_rel_pos(scores, q, 2, 2);
        let data = output.into_data();

        assert_eq!(data.shape().as_slice(), &[1, 4, 4]);
        assert_eq!(
            data.try_into_vec::<f32>().unwrap(),
            vec![
                22.0, 21.0, 12.0, 11.0, 46.0, 44.0, 26.0, 24.0, 96.0, 93.0, 66.0, 63.0, 132.0,
                128.0, 92.0, 88.0,
            ]
        );
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn burn_block_no_rel_pos_forward_matches_global_residual_path() {
        let device = burn::tensor::Device::flex();
        let weights = merge_fake_weights(
            fake_block_attention_weights(0, 4, 2),
            fake_block_mlp_weights(0, 4, 8),
        );
        let block = super::load_burn_block_no_rel_pos_tensors(&weights, 0, 2, 0, &device).unwrap();
        let input = burn::tensor::Tensor::<4>::ones([1, 2, 3, 4], &device);

        let output = block.forward(input);
        let data = output.into_data();

        assert_eq!(data.shape().as_slice(), &[1, 2, 3, 4]);
        assert!(data
            .try_into_vec::<f32>()
            .unwrap()
            .iter()
            .all(|value| (*value - 7.0).abs() < 1e-6));
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn burn_block_no_rel_pos_forward_matches_window_residual_path() {
        let device = burn::tensor::Device::flex();
        let weights = merge_fake_weights(
            fake_block_attention_weights(0, 4, 2),
            fake_block_mlp_weights(0, 4, 8),
        );
        let block = super::load_burn_block_no_rel_pos_tensors(&weights, 0, 2, 2, &device).unwrap();
        let input = burn::tensor::Tensor::<4>::ones([1, 3, 5, 4], &device);

        let output = block.forward(input);
        let data = output.into_data();

        assert_eq!(data.shape().as_slice(), &[1, 3, 5, 4]);
        assert!(data
            .try_into_vec::<f32>()
            .unwrap()
            .iter()
            .all(|value| (*value - 7.0).abs() < 1e-6));
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn burn_block_forward_with_rel_pos_matches_residual_path() {
        let device = burn::tensor::Device::flex();
        let weights = merge_fake_weights(
            fake_block_attention_weights(0, 4, 2),
            fake_block_mlp_weights(0, 4, 8),
        );
        let block = super::load_burn_block_tensors(&weights, 0, 2, 0, &device).unwrap();
        let input = burn::tensor::Tensor::<4>::ones([1, 2, 2, 4], &device);

        let output = block.forward(input);
        let data = output.into_data();

        assert_eq!(data.shape().as_slice(), &[1, 2, 2, 4]);
        assert!(data
            .try_into_vec::<f32>()
            .unwrap()
            .iter()
            .all(|value| (*value - 7.0).abs() < 1e-6));
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn burn_window_partition_unpartition_round_trips_without_padding() {
        let device = burn::tensor::Device::flex();
        let values = (0..16).map(|value| value as f32).collect::<Vec<_>>();
        let tensor = burn::tensor::Tensor::<4>::from_data(
            burn::tensor::TensorData::new(values.clone(), vec![1, 4, 4, 1]),
            &device,
        );

        let (windows, info) = super::burn_window_partition(tensor, 2);
        let restored = super::burn_window_unpartition(windows.clone(), 2, info);

        assert_eq!(windows.dims(), [4, 2, 2, 1]);
        assert_eq!(
            info,
            super::BurnWindowPartitionInfo {
                padded_height: 4,
                padded_width: 4,
                original_height: 4,
                original_width: 4
            }
        );
        assert_eq!(restored.into_data().try_into_vec::<f32>().unwrap(), values);
    }

    #[cfg(feature = "burn-flex")]
    #[test]
    fn burn_window_partition_unpartition_crops_padding() {
        let device = burn::tensor::Device::flex();
        let values = (0..15).map(|value| value as f32).collect::<Vec<_>>();
        let tensor = burn::tensor::Tensor::<4>::from_data(
            burn::tensor::TensorData::new(values.clone(), vec![1, 3, 5, 1]),
            &device,
        );

        let (windows, info) = super::burn_window_partition(tensor, 2);
        let restored = super::burn_window_unpartition(windows.clone(), 2, info);
        let restored_data = restored.into_data();

        assert_eq!(windows.dims(), [6, 2, 2, 1]);
        assert_eq!(
            info,
            super::BurnWindowPartitionInfo {
                padded_height: 4,
                padded_width: 6,
                original_height: 3,
                original_width: 5
            }
        );
        assert_eq!(restored_data.shape().as_slice(), &[1, 3, 5, 1]);
        assert_eq!(restored_data.try_into_vec::<f32>().unwrap(), values);
    }
}
