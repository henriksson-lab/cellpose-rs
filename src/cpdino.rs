//! CPDINO (DINOv3 ViT) inference on Candle.
//!
//! Python runs this as `vit.CPDINO`: a DINOv3 encoder with a smaller patch stride,
//! rotary position encoding in every block, and a linear readout.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

use candle_core::{bail, DType, Device, Result, Tensor, D};
use candle_nn::{LayerNorm, Linear, Module};

use crate::network::{
    load_cp_dino_required_checkpoint_tensors_f32, ModelFamily, OwnedCheckpointTensor,
    TransformerConfig, TransformerForwardTiming,
};

/// dinov3's ViT-B/16 and ViT-L/16 use `layernormbf16`, i.e. `eps=1e-5`.
const NORM_EPS: f64 = 1e-5;

/// The class token and four storage tokens precede the patch tokens.
const PREFIX_TOKENS: usize = 5;

/// Upper bound on the attention scores held at once, in elements (1 GiB of `f32`).
const MAX_SCORES: usize = 256 << 20;

/// CPDINO network with Candle tensors.
pub struct CpDinoTransformer {
    family: ModelFamily,
    patch_weight: Tensor,
    patch_bias: Tensor,
    /// `None` is Python's `nn.Identity`.
    patch_norm: Option<LayerNorm>,
    /// Class and storage tokens, `[1, 5, dim]`.
    prefix: Tensor,
    blocks: Vec<Block>,
    norm: LayerNorm,
    out: Linear,
    w2: Tensor,
    rope: Rope,
    pub config: TransformerConfig,
    pub diam_mean: f32,
}

struct Block {
    norm1: LayerNorm,
    qkv: Linear,
    proj: Linear,
    ls1: Tensor,
    norm2: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    ls2: Tensor,
    num_heads: usize,
}

struct Rope {
    periods: Vec<f32>,
    head_dim: usize,
    /// Tables for the last grid; all tiles of an image share one size.
    cache: Mutex<Option<((usize, usize), Tensor, Tensor)>>,
}

impl Rope {
    /// Sine and cosine for all tokens, `[5 + height * width, head_dim]`.
    ///
    /// The prefix tokens are not rotated, which an angle of zero expresses.
    fn sincos(&self, grid: (usize, usize), device: &Device) -> Result<(Tensor, Tensor)> {
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((cached, sin, cos)) = cache.as_ref() {
            if *cached == grid {
                return Ok((sin.clone(), cos.clone()));
            }
        }
        let (sin, cos) = self.tables(grid);
        let shape = (PREFIX_TOKENS + grid.0 * grid.1, self.head_dim);
        let sin = Tensor::from_vec(sin, shape, device)?;
        let cos = Tensor::from_vec(cos, shape, device)?;
        *cache = Some((grid, sin.clone(), cos.clone()));
        Ok((sin, cos))
    }

    fn tables(&self, (height, width): (usize, usize)) -> (Vec<f32>, Vec<f32>) {
        let mut sin = vec![0f32; PREFIX_TOKENS * self.head_dim];
        let mut cos = vec![1f32; PREFIX_TOKENS * self.head_dim];
        let coord = |i: usize, n: usize| 2.0 * ((i as f64 + 0.5) / n as f64) - 1.0;
        for y in 0..height {
            for x in 0..width {
                let angles: Vec<f64> = [coord(y, height), coord(x, width)]
                    .into_iter()
                    .flat_map(|c| {
                        self.periods
                            .iter()
                            .map(move |p| 2.0 * std::f64::consts::PI * c / f64::from(*p))
                    })
                    .collect();
                for _ in 0..2 {
                    sin.extend(angles.iter().map(|a| a.sin() as f32));
                    cos.extend(angles.iter().map(|a| a.cos() as f32));
                }
            }
        }
        (sin, cos)
    }
}

/// `x * cos + rotate_half(x) * sin` over the last dimension.
fn apply_rope(x: &Tensor, sin: &Tensor, cos: &Tensor) -> Result<Tensor> {
    let half = x.dim(D::Minus1)? / 2;
    let x1 = x.narrow(D::Minus1, 0, half)?;
    let x2 = x.narrow(D::Minus1, half, half)?;
    let rotated = Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)?;
    x.broadcast_mul(cos)? + rotated.broadcast_mul(sin)?
}

/// Scaled dot-product attention over `[heads, tokens, head_dim]` tensors.
///
/// The score matrix is quadratic in the token count, so long inputs run in slices of heads.
fn attention(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
    let (heads, tokens, head_dim) = q.dims3()?;
    let scale = 1.0 / (head_dim as f64).sqrt();
    if q.device().is_cpu() {
        return candle_nn::attention::tiled_attention_cpu(q, k, v, scale as f32, None);
    }
    let q = (q * scale)?;
    let k = k.t()?;
    let step = (MAX_SCORES / (tokens * tokens)).clamp(1, heads);
    let mut parts = Vec::with_capacity(heads.div_ceil(step));
    for start in (0..heads).step_by(step) {
        let len = step.min(heads - start);
        let scores = q.narrow(0, start, len)?.matmul(&k.narrow(0, start, len)?)?;
        parts.push(candle_nn::ops::softmax_last_dim(&scores)?.matmul(&v.narrow(0, start, len)?)?);
    }
    if parts.len() == 1 {
        return Ok(parts.remove(0));
    }
    Tensor::cat(&parts, 0)
}

/// Adds the time since `start` to `field`, once the device has caught up.
fn record(
    timing: &mut Option<&mut TransformerForwardTiming>,
    x: &Tensor,
    start: &mut Instant,
    field: impl FnOnce(&mut TransformerForwardTiming) -> &mut f64,
) -> Result<()> {
    if let Some(t) = timing.as_deref_mut() {
        x.device().synchronize()?;
        *field(t) += start.elapsed().as_secs_f64();
        *start = Instant::now();
    }
    Ok(())
}

impl Block {
    fn forward(
        &self,
        x: &Tensor,
        sin: &Tensor,
        cos: &Tensor,
        timing: &mut Option<&mut TransformerForwardTiming>,
    ) -> Result<Tensor> {
        let (batch, tokens, dim) = x.dims3()?;
        let head_dim = dim / self.num_heads;
        let heads = batch * self.num_heads;
        let mut t0 = Instant::now();

        let normed = self.norm1.forward(x)?;
        record(timing, &normed, &mut t0, |t| &mut t.cpdino_norm_s)?;

        let qkv = self
            .qkv
            .forward(&normed)?
            .reshape((batch, tokens, 3, self.num_heads, head_dim))?
            .permute((2, 0, 3, 1, 4))?
            .reshape((3, heads, tokens, head_dim))?;
        record(timing, &qkv, &mut t0, |t| &mut t.cpdino_qkv_s)?;

        // Queries and keys are neighbours in memory and get the same rotation.
        let qk = apply_rope(&qkv.narrow(0, 0, 2)?, sin, cos)?;
        record(timing, &qk, &mut t0, |t| &mut t.cpdino_rope_s)?;

        let values = attention(&qk.get(0)?, &qk.get(1)?, &qkv.get(2)?)?;
        record(timing, &values, &mut t0, |t| &mut t.cpdino_attention_core_s)?;

        let values = values
            .reshape((batch, self.num_heads, tokens, head_dim))?
            .transpose(1, 2)?
            .reshape((batch, tokens, dim))?;
        let x = (x + self.proj.forward(&values)?.broadcast_mul(&self.ls1)?)?;
        record(timing, &x, &mut t0, |t| &mut t.cpdino_projection_s)?;

        let hidden = self.fc1.forward(&self.norm2.forward(&x)?)?.gelu_erf()?;
        let x = (&x + self.fc2.forward(&hidden)?.broadcast_mul(&self.ls2)?)?;
        record(timing, &x, &mut t0, |t| &mut t.cpdino_mlp_s)?;
        Ok(x)
    }
}

/// Checkpoint tensors on their way to the device.
struct Weights<'a> {
    tensors: &'a HashMap<String, OwnedCheckpointTensor>,
    device: &'a Device,
}

impl Weights<'_> {
    fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn data(&self, name: &str) -> Result<&OwnedCheckpointTensor> {
        match self.tensors.get(name) {
            Some(tensor) => Ok(tensor),
            None => bail!("CPDINO checkpoint is missing {name}"),
        }
    }

    fn get(&self, name: &str) -> Result<Tensor> {
        let tensor = self.data(name)?;
        Tensor::from_slice(&tensor.data, tensor.shape.as_slice(), self.device)
    }

    fn linear(&self, prefix: &str) -> Result<Linear> {
        Ok(Linear::new(
            self.get(&format!("{prefix}.weight"))?,
            Some(self.get(&format!("{prefix}.bias"))?),
        ))
    }

    fn norm(&self, prefix: &str) -> Result<LayerNorm> {
        Ok(LayerNorm::new(
            self.get(&format!("{prefix}.weight"))?,
            self.get(&format!("{prefix}.bias"))?,
            NORM_EPS,
        ))
    }

    /// The `qkv` bias with its mask applied; by default the keys have no bias.
    fn qkv_bias(&self, prefix: &str) -> Result<Tensor> {
        let bias = self.data(&format!("{prefix}.bias"))?;
        let mask = format!("{prefix}.bias_mask");
        let mut data = bias.data.clone();
        if self.contains(&mask) {
            let mask = &self.data(&mask)?.data;
            if mask.len() != data.len() {
                bail!("{prefix}.bias_mask does not match the bias");
            }
            data.iter_mut().zip(mask).for_each(|(b, m)| *b *= m);
        } else {
            let dim = data.len() / 3;
            data[dim..2 * dim].fill(0.0);
        }
        let len = data.len();
        Tensor::from_vec(data, len, self.device)
    }

    fn block(&self, index: usize, num_heads: usize) -> Result<Block> {
        let name = |suffix: &str| format!("encoder.blocks.{index}.{suffix}");
        Ok(Block {
            norm1: self.norm(&name("norm1"))?,
            qkv: Linear::new(
                self.get(&name("attn.qkv.weight"))?,
                Some(self.qkv_bias(&name("attn.qkv"))?),
            ),
            proj: self.linear(&name("attn.proj"))?,
            ls1: self.get(&name("ls1.gamma"))?,
            norm2: self.norm(&name("norm2"))?,
            fc1: self.linear(&name("mlp.fc1"))?,
            fc2: self.linear(&name("mlp.fc2"))?,
            ls2: self.get(&name("ls2.gamma"))?,
            num_heads,
        })
    }
}

impl CpDinoTransformer {
    /// Load a CPDINO checkpoint (`.pth` or safetensors) onto `device`.
    pub fn load(
        path: &Path,
        family: ModelFamily,
        config: TransformerConfig,
        device: &Device,
    ) -> Result<Self> {
        let (_, tensors) = load_cp_dino_required_checkpoint_tensors_f32(path, family)?;
        Self::from_tensors(&tensors, family, config, device)
    }

    fn from_tensors(
        tensors: &HashMap<String, OwnedCheckpointTensor>,
        family: ModelFamily,
        config: TransformerConfig,
        device: &Device,
    ) -> Result<Self> {
        let weights = Weights { tensors, device };
        let num_heads = family.dino_num_heads()?;
        let head_dim = family.embed_dim() / num_heads;

        let periods_name = "encoder.rope_embed.periods";
        let periods = if weights.contains(periods_name) {
            weights.data(periods_name)?.data.clone()
        } else {
            (0..head_dim / 4)
                .map(|i| 100_f64.powf(2.0 * i as f64 / (head_dim / 2) as f64) as f32)
                .collect()
        };
        if periods.len() != head_dim / 4 {
            bail!(
                "CPDINO needs {} RoPE periods, the checkpoint has {}",
                head_dim / 4,
                periods.len()
            );
        }

        let patch_norm = if weights.contains("encoder.patch_embed.norm.weight") {
            Some(weights.norm("encoder.patch_embed.norm")?)
        } else {
            None
        };
        let diam_mean = weights
            .data("diam_mean")
            .ok()
            .and_then(|t| t.data.first().copied())
            .unwrap_or(30.0);
        Ok(Self {
            family,
            patch_weight: weights.get("encoder.patch_embed.proj.weight")?,
            patch_bias: weights.get("encoder.patch_embed.proj.bias")?,
            patch_norm,
            prefix: Tensor::cat(
                &[
                    weights.get("encoder.cls_token")?,
                    weights.get("encoder.storage_tokens")?,
                ],
                1,
            )?,
            blocks: (0..family.dino_depth()?)
                .map(|i| weights.block(i, num_heads))
                .collect::<Result<_>>()?,
            norm: weights.norm("encoder.norm")?,
            out: weights.linear("out")?,
            w2: weights.get("W2")?,
            rope: Rope {
                periods,
                head_dim,
                cache: Mutex::new(None),
            },
            config,
            diam_mean,
        })
    }

    pub fn family(&self) -> ModelFamily {
        self.family
    }

    pub fn device(&self) -> &Device {
        self.w2.device()
    }

    pub fn dtype(&self) -> DType {
        self.w2.dtype()
    }

    /// Run the network: `[batch, channels, height, width]` to `[batch, nout, height, width]`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.forward_with_timing(x, None)
    }

    /// Like [`Self::forward`], with optional stage timing.
    pub fn forward_with_timing(
        &self,
        x: &Tensor,
        mut timing: Option<&mut TransformerForwardTiming>,
    ) -> Result<Tensor> {
        let total = Instant::now();
        let (batch, channels, _, _) = x.dims4()?;
        let (ps, nout) = (self.config.ps, self.config.nout);
        if let Some(t) = timing.as_deref_mut() {
            t.samples += batch;
        }

        let encoder = Instant::now();
        let padding = if ps < 16 { ps / 2 } else { 0 };
        let weight = self.patch_weight.narrow(1, 0, channels)?.contiguous()?;
        let x = x.conv2d(&weight, padding, ps, 1, 1)?;
        let (_, dim, height, width) = x.dims4()?;
        let x = x
            .broadcast_add(&self.patch_bias.reshape((1, dim, 1, 1))?)?
            .flatten_from(2)?
            .transpose(1, 2)?
            .contiguous()?;
        let x = match &self.patch_norm {
            Some(norm) => norm.forward(&x)?,
            None => x,
        };
        let prefix = self.prefix.broadcast_as((batch, PREFIX_TOKENS, dim))?;
        let mut x = Tensor::cat(&[&prefix.contiguous()?, &x], 1)?;

        let (sin, cos) = self.rope.sincos((height, width), x.device())?;
        for block in &self.blocks {
            x = block.forward(&x, &sin, &cos, &mut timing)?;
        }
        if let Some(t) = timing.as_deref_mut() {
            t.encoder_s += encoder.elapsed().as_secs_f64();
        }

        let mut t0 = Instant::now();
        let x = x.narrow(1, PREFIX_TOKENS, height * width)?.contiguous()?;
        let x = self
            .out
            .forward(&self.norm.forward(&x)?)?
            .reshape((batch, height, width, nout * ps * ps))?
            .permute((0, 3, 1, 2))?
            .contiguous()?;
        record(&mut timing, &x, &mut t0, |t| &mut t.readout_s)?;

        let x = x.conv_transpose2d(&self.w2, 0, 0, ps, 1)?;
        record(&mut timing, &x, &mut t0, |t| &mut t.deconv_s)?;
        if let Some(t) = timing {
            t.total_s += total.elapsed().as_secs_f64();
        }
        Ok(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rope() -> Rope {
        Rope {
            periods: vec![1.0, 10.0],
            head_dim: 8,
            cache: Mutex::new(None),
        }
    }

    #[test]
    fn rope_rotates_patches_but_not_prefix_tokens() -> Result<()> {
        let dev = Device::Cpu;
        let (sin, cos) = rope().sincos((2, 3), &dev)?;
        let x = Tensor::randn(0f32, 1., (4, PREFIX_TOKENS + 6, 8), &dev)?;
        let y = apply_rope(&x, &sin, &cos)?;

        let prefix = |t: &Tensor| {
            t.narrow(1, 0, PREFIX_TOKENS)?
                .flatten_all()?
                .to_vec1::<f32>()
        };
        assert_eq!(prefix(&x)?, prefix(&y)?);
        let norm = |t: &Tensor| t.sqr()?.sum(D::Minus1)?.flatten_all()?.to_vec1::<f32>();
        for (a, b) in norm(&x)?.iter().zip(norm(&y)?) {
            assert!((a - b).abs() < 1e-4, "{a} {b}");
        }

        // First patch: y = 2 * 0.5 / 2 - 1 = -0.5 and x = 2 * 0.5 / 3 - 1 = -2/3.
        let row = sin.get(PREFIX_TOKENS)?.to_vec1::<f32>()?;
        let tau = std::f32::consts::TAU;
        let half = [-0.5, -0.05, -2.0 / 3.0, -0.2 / 3.0].map(|c: f32| (tau * c).sin());
        for (i, value) in row.iter().enumerate() {
            assert!((value - half[i % 4]).abs() < 1e-6, "{i}: {value}");
        }
        Ok(())
    }

    #[test]
    fn rope_tables_follow_the_grid() -> Result<()> {
        let rope = rope();
        for grid in [(2, 3), (2, 3), (3, 2), (4, 4)] {
            let (sin, _) = rope.sincos(grid, &Device::Cpu)?;
            assert_eq!(sin.dims(), [PREFIX_TOKENS + grid.0 * grid.1, 8]);
            assert_eq!(sin.flatten_all()?.to_vec1::<f32>()?, rope.tables(grid).0);
        }
        Ok(())
    }

    #[test]
    fn qkv_bias_is_masked() -> Result<()> {
        let device = Device::Cpu;
        let tensor = |data: Vec<f32>| OwnedCheckpointTensor {
            name: String::new(),
            source_name: String::new(),
            shape: vec![data.len()],
            data,
        };
        let mut tensors = HashMap::new();
        tensors.insert("a.bias".to_string(), tensor(vec![1., 2., 3., 4., 5., 6.]));
        let bias = |tensors: &HashMap<_, _>| {
            let device = &device;
            Weights { tensors, device }.qkv_bias("a")?.to_vec1::<f32>()
        };
        assert_eq!(bias(&tensors)?, [1., 2., 0., 0., 5., 6.]);
        let mask = tensor(vec![1., 0., 1., 0., 1., 0.]);
        tensors.insert("a.bias_mask".to_string(), mask);
        assert_eq!(bias(&tensors)?, [1., 0., 3., 0., 5., 0.]);
        tensors.insert("a.bias_mask".to_string(), tensor(vec![1.]));
        assert!(bias(&tensors).is_err());
        Ok(())
    }
}
