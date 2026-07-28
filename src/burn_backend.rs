//! Burn backend prototype for CP-SAM inference.
//!
//! Keeping it behind `--features burn-*` gives the prototype a real compile
//! surface without changing the validated Candle default path.

#[cfg(any(feature = "burn-ndarray", feature = "burn-cuda"))]
use ndarray::Array2;
use ndarray::Array4;
use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};
#[cfg(any(feature = "burn-ndarray", feature = "burn-cuda"))]
use std::sync::Mutex;
#[cfg(any(feature = "burn-ndarray", feature = "burn-cuda"))]
use std::time::Instant;

use crate::core::{InferenceBatchOutput, InferenceNetwork, RunNetTiming};
use crate::error::{CellposeError, Result};
use crate::network::{
    inspect_cp_sam_checkpoint, load_cp_sam_required_checkpoint_tensors_f32, CpSamCheckpointIndex,
    OwnedCheckpointTensor, TransformerConfig,
};
use burn as _;

/// Human-readable status for the feature-gated Burn backend.
pub const STATUS: &str =
    "Burn backend was compiled without an executable Burn tensor backend; rebuild with --features burn-ndarray or --features burn-cuda";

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
    #[cfg(feature = "burn-ndarray")]
    ndarray_tensors: Mutex<Option<BurnCpsamTensors<burn::backend::NdArray<f32>>>>,
    #[cfg(feature = "burn-cuda")]
    cuda_tensors: Mutex<Option<BurnCpsamTensors<burn::backend::Cuda>>>,
}

/// Owned CP-SAM checkpoint weights staged for Burn parameter loading.
#[derive(Clone, Debug)]
pub struct BurnCpSamWeights {
    pub tensors: HashMap<String, OwnedCheckpointTensor>,
}

impl BurnCpSamWeights {
    pub fn load(model_path: impl AsRef<Path>, config: &TransformerConfig) -> Result<Self> {
        Ok(Self {
            tensors: load_cp_sam_required_checkpoint_tensors_f32(model_path.as_ref(), config)?,
        })
    }

    pub fn tensor(&self, name: &str) -> Option<&OwnedCheckpointTensor> {
        self.tensors.get(name)
    }

    pub fn required_len(&self) -> usize {
        self.tensors.len()
    }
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
            #[cfg(feature = "burn-ndarray")]
            ndarray_tensors: Mutex::new(None),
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
            #[cfg(feature = "burn-ndarray")]
            ndarray_tensors: Mutex::new(None),
            #[cfg(feature = "burn-cuda")]
            cuda_tensors: Mutex::new(None),
        })
    }

    pub fn forward_burn_tensors<B>(
        &self,
        input: burn::tensor::Tensor<B, 4>,
        device: &B::Device,
    ) -> Result<(burn::tensor::Tensor<B, 4>, burn::tensor::Tensor<B, 2>)>
    where
        B: burn::tensor::backend::Backend,
    {
        let tensors = load_burn_cpsam_tensors::<B>(&self.weights, &self.config, device)?;
        let predictions = tensors.forward(input, self.config.ps);
        let batch = predictions.dims()[0];
        let styles = burn::tensor::Tensor::<B, 2>::zeros([batch, 256], device);
        Ok((predictions, styles))
    }

    #[cfg(any(feature = "burn-ndarray", feature = "burn-cuda"))]
    fn forward_tiles_with_backend<B>(
        &self,
        tiles: &Array4<f32>,
        device: &B::Device,
        tensors: &BurnCpsamTensors<B>,
        mut timing: Option<&mut RunNetTiming>,
    ) -> Result<InferenceBatchOutput>
    where
        B: burn::tensor::backend::Backend,
    {
        let (batch, channels, height, width) = tiles.dim();

        let t0 = Instant::now();
        let input = burn::tensor::Tensor::<B, 4>::from_data(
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
        let styles = burn::tensor::Tensor::<B, 2>::zeros([batch, 256], device);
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

    #[cfg(feature = "burn-ndarray")]
    fn with_ndarray_tensors<R>(
        &self,
        device: &burn::backend::ndarray::NdArrayDevice,
        f: impl FnOnce(&BurnCpsamTensors<burn::backend::NdArray<f32>>) -> Result<R>,
    ) -> Result<R> {
        let mut guard = self.ndarray_tensors.lock().map_err(|_| {
            CellposeError::Model("Burn ndarray tensor cache mutex was poisoned".to_string())
        })?;
        if guard.is_none() {
            *guard = Some(load_burn_cpsam_tensors::<burn::backend::NdArray<f32>>(
                &self.weights,
                &self.config,
                device,
            )?);
        }
        f(guard.as_ref().expect("Burn ndarray cache initialized"))
    }

    #[cfg(feature = "burn-cuda")]
    fn with_cuda_tensors<R>(
        &self,
        device: &burn_cuda::CudaDevice,
        f: impl FnOnce(&BurnCpsamTensors<burn::backend::Cuda>) -> Result<R>,
    ) -> Result<R> {
        let mut guard = self.cuda_tensors.lock().map_err(|_| {
            CellposeError::Model("Burn CUDA tensor cache mutex was poisoned".to_string())
        })?;
        if guard.is_none() {
            *guard = Some(load_burn_cpsam_tensors::<burn::backend::Cuda>(
                &self.weights,
                &self.config,
                device,
            )?);
        }
        f(guard.as_ref().expect("Burn CUDA cache initialized"))
    }

    #[cfg(feature = "burn-ndarray")]
    fn forward_tiles_impl(
        &self,
        tiles: &Array4<f32>,
        timing: Option<&mut RunNetTiming>,
    ) -> Result<InferenceBatchOutput> {
        type B = burn::backend::NdArray<f32>;
        let device = burn::backend::ndarray::NdArrayDevice::Cpu;
        self.with_ndarray_tensors(&device, |tensors| {
            self.forward_tiles_with_backend::<B>(tiles, &device, tensors, timing)
        })
    }

    #[cfg(all(feature = "burn-cuda", not(feature = "burn-ndarray")))]
    fn forward_tiles_impl(
        &self,
        tiles: &Array4<f32>,
        timing: Option<&mut RunNetTiming>,
    ) -> Result<InferenceBatchOutput> {
        type B = burn::backend::Cuda;
        let device = burn_cuda::CudaDevice::default();
        self.with_cuda_tensors(&device, |tensors| {
            self.forward_tiles_with_backend::<B>(tiles, &device, tensors, timing)
        })
    }

    #[cfg(not(any(feature = "burn-ndarray", feature = "burn-cuda")))]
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
            #[cfg(feature = "burn-ndarray")]
            ndarray_tensors: Mutex::new(None),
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

impl InferenceNetwork for BurnCpsamModel {
    fn output_channels(&self) -> usize {
        self.config.nout
    }

    fn forward_tiles(
        &self,
        tiles: &Array4<f32>,
        timing: Option<&mut RunNetTiming>,
    ) -> Result<InferenceBatchOutput> {
        self.forward_tiles_impl(tiles, timing)
    }
}

/// Compile-time marker that this build linked the `burn` crate.
pub fn burn_dependency_available() -> bool {
    true
}

/// Convert an owned F32 checkpoint tensor into a Burn tensor on the requested device.
pub fn checkpoint_tensor_to_burn<B, const D: usize>(
    tensor: &OwnedCheckpointTensor,
    device: &B::Device,
) -> Result<burn::tensor::Tensor<B, D>>
where
    B: burn::tensor::backend::Backend,
{
    if tensor.shape.len() != D {
        return Err(CellposeError::Shape(format!(
            "tensor {} has rank {}, expected rank {}",
            tensor.name,
            tensor.shape.len(),
            D
        )));
    }
    let data = burn::tensor::TensorData::new(tensor.data.clone(), tensor.shape.clone());
    Ok(burn::tensor::Tensor::<B, D>::from_data(data, device))
}

pub fn checkpoint_linear_weight_to_burn<B>(
    tensor: &OwnedCheckpointTensor,
    device: &B::Device,
) -> Result<burn::tensor::Tensor<B, 2>>
where
    B: burn::tensor::backend::Backend,
{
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
    Ok(burn::tensor::Tensor::<B, 2>::from_data(data, device))
}

#[cfg(any(feature = "burn-ndarray", feature = "burn-cuda"))]
fn burn_tensor4_to_array<B>(tensor: burn::tensor::Tensor<B, 4>) -> Result<Array4<f32>>
where
    B: burn::tensor::backend::Backend,
{
    let [batch, channels, height, width] = tensor.dims();
    let data = tensor
        .into_data()
        .to_vec::<f32>()
        .map_err(|e| CellposeError::Model(e.to_string()))?;
    Array4::from_shape_vec((batch, channels, height, width), data)
        .map_err(|e| CellposeError::Shape(e.to_string()))
}

#[cfg(any(feature = "burn-ndarray", feature = "burn-cuda"))]
fn burn_tensor2_to_array<B>(tensor: burn::tensor::Tensor<B, 2>) -> Result<Array2<f32>>
where
    B: burn::tensor::backend::Backend,
{
    let [batch, channels] = tensor.dims();
    let data = tensor
        .into_data()
        .to_vec::<f32>()
        .map_err(|e| CellposeError::Model(e.to_string()))?;
    Array2::from_shape_vec((batch, channels), data).map_err(|e| CellposeError::Shape(e.to_string()))
}

/// Burn tensors for the CP-SAM readout head and transposed convolution.
pub struct BurnCpsamHeadTensors<B>
where
    B: burn::tensor::backend::Backend,
{
    pub out_weight: burn::tensor::Tensor<B, 4>,
    pub out_bias: burn::tensor::Tensor<B, 1>,
    pub w2: burn::tensor::Tensor<B, 4>,
}

impl<B> BurnCpsamHeadTensors<B>
where
    B: burn::tensor::backend::Backend,
{
    pub fn forward(
        &self,
        encoded: burn::tensor::Tensor<B, 4>,
        patch_size: usize,
    ) -> burn::tensor::Tensor<B, 4> {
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

pub fn load_burn_head_tensors<B>(
    weights: &BurnCpSamWeights,
    device: &B::Device,
) -> Result<BurnCpsamHeadTensors<B>>
where
    B: burn::tensor::backend::Backend,
{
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
pub struct BurnPatchEmbedTensors<B>
where
    B: burn::tensor::backend::Backend,
{
    pub proj_weight: burn::tensor::Tensor<B, 4>,
    pub proj_bias: burn::tensor::Tensor<B, 1>,
    pub pos_embed: burn::tensor::Tensor<B, 4>,
}

impl<B> BurnPatchEmbedTensors<B>
where
    B: burn::tensor::backend::Backend,
{
    pub fn forward(
        &self,
        input: burn::tensor::Tensor<B, 4>,
        patch_size: usize,
    ) -> burn::tensor::Tensor<B, 4> {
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

pub fn load_burn_patch_embed_tensors<B>(
    weights: &BurnCpSamWeights,
    device: &B::Device,
) -> Result<BurnPatchEmbedTensors<B>>
where
    B: burn::tensor::backend::Backend,
{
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
pub struct BurnNeckTensors<B>
where
    B: burn::tensor::backend::Backend,
{
    pub conv1_weight: burn::tensor::Tensor<B, 4>,
    pub ln1_weight: burn::tensor::Tensor<B, 1>,
    pub ln1_bias: burn::tensor::Tensor<B, 1>,
    pub conv2_weight: burn::tensor::Tensor<B, 4>,
    pub ln2_weight: burn::tensor::Tensor<B, 1>,
    pub ln2_bias: burn::tensor::Tensor<B, 1>,
}

impl<B> BurnNeckTensors<B>
where
    B: burn::tensor::backend::Backend,
{
    pub fn forward(&self, pre_neck_nhwc: burn::tensor::Tensor<B, 4>) -> burn::tensor::Tensor<B, 4> {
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

pub fn load_burn_neck_tensors<B>(
    weights: &BurnCpSamWeights,
    device: &B::Device,
) -> Result<BurnNeckTensors<B>>
where
    B: burn::tensor::backend::Backend,
{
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
pub struct BurnImageEncoderTensors<B>
where
    B: burn::tensor::backend::Backend,
{
    pub patch_embed: BurnPatchEmbedTensors<B>,
    pub blocks: Vec<BurnBlockTensors<B>>,
    pub neck: BurnNeckTensors<B>,
}

impl<B> BurnImageEncoderTensors<B>
where
    B: burn::tensor::backend::Backend,
{
    pub fn forward(
        &self,
        input: burn::tensor::Tensor<B, 4>,
        patch_size: usize,
    ) -> burn::tensor::Tensor<B, 4> {
        let mut x = self.patch_embed.forward(input, patch_size);
        for block in &self.blocks {
            x = block.forward(x);
        }
        self.neck.forward(x)
    }
}

pub fn load_burn_image_encoder_tensors<B>(
    weights: &BurnCpSamWeights,
    config: &TransformerConfig,
    device: &B::Device,
) -> Result<BurnImageEncoderTensors<B>>
where
    B: burn::tensor::backend::Backend,
{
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
pub struct BurnCpsamTensors<B>
where
    B: burn::tensor::backend::Backend,
{
    pub encoder: BurnImageEncoderTensors<B>,
    pub head: BurnCpsamHeadTensors<B>,
}

impl<B> BurnCpsamTensors<B>
where
    B: burn::tensor::backend::Backend,
{
    pub fn forward(
        &self,
        input: burn::tensor::Tensor<B, 4>,
        patch_size: usize,
    ) -> burn::tensor::Tensor<B, 4> {
        let encoded = self.encoder.forward(input, patch_size);
        self.head.forward(encoded, patch_size)
    }
}

pub fn load_burn_cpsam_tensors<B>(
    weights: &BurnCpSamWeights,
    config: &TransformerConfig,
    device: &B::Device,
) -> Result<BurnCpsamTensors<B>>
where
    B: burn::tensor::backend::Backend,
{
    Ok(BurnCpsamTensors {
        encoder: load_burn_image_encoder_tensors(weights, config, device)?,
        head: load_burn_head_tensors(weights, device)?,
    })
}

fn layer_norm2d<B>(
    x: burn::tensor::Tensor<B, 4>,
    weight: burn::tensor::Tensor<B, 1>,
    bias: burn::tensor::Tensor<B, 1>,
    eps: f64,
) -> burn::tensor::Tensor<B, 4>
where
    B: burn::tensor::backend::Backend,
{
    let channels = x.dims()[1];
    let mean = x.clone().mean_dim(1);
    let centered = x - mean;
    let variance = centered.clone().powf_scalar(2.0).mean_dim(1);
    let normalized = centered / (variance + eps).sqrt();
    normalized * weight.reshape([1, channels, 1, 1]) + bias.reshape([1, channels, 1, 1])
}

/// Burn tensors for the MLP half of a SAM transformer block.
pub struct BurnBlockMlpTensors<B>
where
    B: burn::tensor::backend::Backend,
{
    pub norm_weight: burn::tensor::Tensor<B, 1>,
    pub norm_bias: burn::tensor::Tensor<B, 1>,
    pub lin1_weight: burn::tensor::Tensor<B, 2>,
    pub lin1_bias: burn::tensor::Tensor<B, 1>,
    pub lin2_weight: burn::tensor::Tensor<B, 2>,
    pub lin2_bias: burn::tensor::Tensor<B, 1>,
}

impl<B> BurnBlockMlpTensors<B>
where
    B: burn::tensor::backend::Backend,
{
    pub fn forward(&self, input_nhwc: burn::tensor::Tensor<B, 4>) -> burn::tensor::Tensor<B, 4> {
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

pub fn load_burn_block_mlp_tensors<B>(
    weights: &BurnCpSamWeights,
    block_index: usize,
    device: &B::Device,
) -> Result<BurnBlockMlpTensors<B>>
where
    B: burn::tensor::backend::Backend,
{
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

fn layer_norm_last_dim<B>(
    x: burn::tensor::Tensor<B, 4>,
    weight: burn::tensor::Tensor<B, 1>,
    bias: burn::tensor::Tensor<B, 1>,
    eps: f64,
) -> burn::tensor::Tensor<B, 4>
where
    B: burn::tensor::backend::Backend,
{
    let channels = x.dims()[3];
    let mean = x.clone().mean_dim(3);
    let centered = x - mean;
    let variance = centered.clone().powf_scalar(2.0).mean_dim(3);
    let normalized = centered / (variance + eps).sqrt();
    normalized * weight.reshape([1, 1, 1, channels]) + bias.reshape([1, 1, 1, channels])
}

/// Burn tensors for the attention half of a SAM transformer block.
pub struct BurnBlockAttentionTensors<B>
where
    B: burn::tensor::backend::Backend,
{
    pub norm_weight: burn::tensor::Tensor<B, 1>,
    pub norm_bias: burn::tensor::Tensor<B, 1>,
    pub qkv_weight: burn::tensor::Tensor<B, 2>,
    pub qkv_bias: burn::tensor::Tensor<B, 1>,
    pub proj_weight: burn::tensor::Tensor<B, 2>,
    pub proj_bias: burn::tensor::Tensor<B, 1>,
    pub rel_pos_h: burn::tensor::Tensor<B, 2>,
    pub rel_pos_w: burn::tensor::Tensor<B, 2>,
    pub num_heads: usize,
}

impl<B> BurnBlockAttentionTensors<B>
where
    B: burn::tensor::backend::Backend,
{
    pub fn qkv_projection(
        &self,
        input_nhwc: burn::tensor::Tensor<B, 4>,
    ) -> burn::tensor::Tensor<B, 4> {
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
        let qkv: burn::tensor::Tensor<B, 5> =
            qkv.reshape([batch, height * width, 3, self.num_heads, head_dim]);
        qkv.permute([2, 0, 3, 1, 4])
            .reshape([3, batch * self.num_heads, height * width, head_dim])
    }

    pub fn split_qkv(
        &self,
        qkv: burn::tensor::Tensor<B, 4>,
    ) -> (
        burn::tensor::Tensor<B, 3>,
        burn::tensor::Tensor<B, 3>,
        burn::tensor::Tensor<B, 3>,
    ) {
        (
            qkv.clone().narrow(0, 0, 1).squeeze_dim(0),
            qkv.clone().narrow(0, 1, 1).squeeze_dim(0),
            qkv.narrow(0, 2, 1).squeeze_dim(0),
        )
    }

    pub fn attention_scores_no_rel_pos(
        &self,
        q: burn::tensor::Tensor<B, 3>,
        k: burn::tensor::Tensor<B, 3>,
    ) -> burn::tensor::Tensor<B, 3> {
        let head_dim = q.dims()[2];
        (q * (1.0 / (head_dim as f64).sqrt())).matmul(k.swap_dims(1, 2))
    }

    pub fn add_decomposed_rel_pos(
        &self,
        attn: burn::tensor::Tensor<B, 3>,
        q: burn::tensor::Tensor<B, 3>,
        height: usize,
        width: usize,
    ) -> burn::tensor::Tensor<B, 3> {
        let [batch_heads, _tokens, head_dim] = q.dims();
        let r_h = burn_get_rel_pos(height, height, self.rel_pos_h.clone());
        let r_w = burn_get_rel_pos(width, width, self.rel_pos_w.clone());
        let q: burn::tensor::Tensor<B, 4> = q.reshape([batch_heads, height, width, head_dim]);

        let rel_h = q
            .clone()
            .matmul(r_h.swap_dims(1, 2).reshape([1, height, head_dim, height]));
        let rel_w = q
            .swap_dims(1, 2)
            .matmul(r_w.swap_dims(1, 2).reshape([1, width, head_dim, width]))
            .swap_dims(1, 2);

        let attn: burn::tensor::Tensor<B, 5> =
            attn.reshape([batch_heads, height, width, height, width]);
        let attn = attn + rel_h.reshape([batch_heads, height, width, height, 1]);
        let attn = attn + rel_w.reshape([batch_heads, height, width, 1, width]);
        attn.reshape([batch_heads, height * width, height * width])
    }

    pub fn attention_scores(
        &self,
        q: burn::tensor::Tensor<B, 3>,
        k: burn::tensor::Tensor<B, 3>,
        height: usize,
        width: usize,
    ) -> burn::tensor::Tensor<B, 3> {
        let scores = self.attention_scores_no_rel_pos(q.clone(), k);
        self.add_decomposed_rel_pos(scores, q, height, width)
    }

    pub fn attention_values_no_rel_pos(
        &self,
        attn: burn::tensor::Tensor<B, 3>,
        v: burn::tensor::Tensor<B, 3>,
        batch: usize,
        height: usize,
        width: usize,
    ) -> burn::tensor::Tensor<B, 3> {
        let values = attn.matmul(v);
        let head_dim = values.dims()[2];
        let values: burn::tensor::Tensor<B, 5> =
            values.reshape([batch, self.num_heads, height, width, head_dim]);
        values
            .permute([0, 2, 3, 1, 4])
            .reshape([batch, height * width, self.num_heads * head_dim])
    }

    pub fn project_output(
        &self,
        attention_nlc: burn::tensor::Tensor<B, 3>,
        batch: usize,
        height: usize,
        width: usize,
    ) -> burn::tensor::Tensor<B, 4> {
        burn::tensor::module::linear(
            attention_nlc,
            self.proj_weight.clone(),
            Some(self.proj_bias.clone()),
        )
        .reshape([batch, height, width, self.proj_bias.dims()[0]])
    }

    pub fn forward_no_rel_pos(
        &self,
        input_nhwc: burn::tensor::Tensor<B, 4>,
    ) -> burn::tensor::Tensor<B, 4> {
        let [batch, height, width, _channels] = input_nhwc.dims();
        let qkv = self.qkv_projection(input_nhwc);
        let (q, k, v) = self.split_qkv(qkv);
        let scores = self.attention_scores_no_rel_pos(q, k);
        let attn = burn::tensor::activation::softmax(scores, 2);
        let values = self.attention_values_no_rel_pos(attn, v, batch, height, width);
        self.project_output(values, batch, height, width)
    }

    pub fn forward(&self, input_nhwc: burn::tensor::Tensor<B, 4>) -> burn::tensor::Tensor<B, 4> {
        let [batch, height, width, _channels] = input_nhwc.dims();
        let qkv = self.qkv_projection(input_nhwc);
        let (q, k, v) = self.split_qkv(qkv);
        let scores = self.attention_scores(q, k, height, width);
        let attn = burn::tensor::activation::softmax(scores, 2);
        let values = self.attention_values_no_rel_pos(attn, v, batch, height, width);
        self.project_output(values, batch, height, width)
    }
}

fn burn_get_rel_pos<B>(
    q_size: usize,
    k_size: usize,
    rel_pos: burn::tensor::Tensor<B, 2>,
) -> burn::tensor::Tensor<B, 3>
where
    B: burn::tensor::backend::Backend,
{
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
    let indices = burn::tensor::Tensor::<B, 1, burn::tensor::Int>::from_ints(&indices[..], &device);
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

pub fn burn_window_partition<B>(
    input_nhwc: burn::tensor::Tensor<B, 4>,
    window_size: usize,
) -> (burn::tensor::Tensor<B, 4>, BurnWindowPartitionInfo)
where
    B: burn::tensor::backend::Backend,
{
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
    let windows: burn::tensor::Tensor<B, 6> = padded.reshape([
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

pub fn burn_window_unpartition<B>(
    windows: burn::tensor::Tensor<B, 4>,
    window_size: usize,
    info: BurnWindowPartitionInfo,
) -> burn::tensor::Tensor<B, 4>
where
    B: burn::tensor::backend::Backend,
{
    let channels = windows.dims()[3];
    let batch = windows.dims()[0]
        / ((info.padded_height / window_size) * (info.padded_width / window_size));
    let x: burn::tensor::Tensor<B, 6> = windows.reshape([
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
pub struct BurnBlockNoRelPosTensors<B>
where
    B: burn::tensor::backend::Backend,
{
    pub attention: BurnBlockAttentionTensors<B>,
    pub mlp: BurnBlockMlpTensors<B>,
    pub window_size: usize,
}

impl<B> BurnBlockNoRelPosTensors<B>
where
    B: burn::tensor::backend::Backend,
{
    pub fn forward(&self, input_nhwc: burn::tensor::Tensor<B, 4>) -> burn::tensor::Tensor<B, 4> {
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
pub struct BurnBlockTensors<B>
where
    B: burn::tensor::backend::Backend,
{
    pub attention: BurnBlockAttentionTensors<B>,
    pub mlp: BurnBlockMlpTensors<B>,
    pub window_size: usize,
}

impl<B> BurnBlockTensors<B>
where
    B: burn::tensor::backend::Backend,
{
    pub fn forward(&self, input_nhwc: burn::tensor::Tensor<B, 4>) -> burn::tensor::Tensor<B, 4> {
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

pub fn load_burn_block_attention_tensors<B>(
    weights: &BurnCpSamWeights,
    block_index: usize,
    num_heads: usize,
    device: &B::Device,
) -> Result<BurnBlockAttentionTensors<B>>
where
    B: burn::tensor::backend::Backend,
{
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

pub fn load_burn_block_tensors<B>(
    weights: &BurnCpSamWeights,
    block_index: usize,
    num_heads: usize,
    window_size: usize,
    device: &B::Device,
) -> Result<BurnBlockTensors<B>>
where
    B: burn::tensor::backend::Backend,
{
    Ok(BurnBlockTensors {
        attention: load_burn_block_attention_tensors(weights, block_index, num_heads, device)?,
        mlp: load_burn_block_mlp_tensors(weights, block_index, device)?,
        window_size,
    })
}

pub fn load_burn_block_no_rel_pos_tensors<B>(
    weights: &BurnCpSamWeights,
    block_index: usize,
    num_heads: usize,
    window_size: usize,
    device: &B::Device,
) -> Result<BurnBlockNoRelPosTensors<B>>
where
    B: burn::tensor::backend::Backend,
{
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
    use super::{burn_dependency_available, BurnCpSamWeights, BurnCpsamModel};
    use crate::core::InferenceNetwork;
    #[cfg(any(feature = "burn-ndarray", feature = "burn-cuda"))]
    use crate::core::RunNetTiming;
    use crate::network::{
        cp_sam_required_weight_names, default_model_path, CheckpointTensorInfo,
        CpSamCheckpointIndex, OwnedCheckpointTensor, TransformerConfig,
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

    #[cfg(any(feature = "burn-ndarray", feature = "burn-cuda"))]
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

    #[cfg(any(feature = "burn-ndarray", feature = "burn-cuda"))]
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

    #[cfg(any(feature = "burn-ndarray", feature = "burn-cuda"))]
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

    #[cfg(any(feature = "burn-ndarray", feature = "burn-cuda"))]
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

    #[cfg(any(feature = "burn-ndarray", feature = "burn-cuda"))]
    fn merge_fake_weights(mut left: BurnCpSamWeights, right: BurnCpSamWeights) -> BurnCpSamWeights {
        left.tensors.extend(right.tensors);
        left
    }

    #[cfg(any(feature = "burn-ndarray", feature = "burn-cuda"))]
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

    #[cfg(any(feature = "burn-ndarray", feature = "burn-cuda"))]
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
    fn burn_forward_reports_missing_tensor_or_backend_status() {
        let config = TransformerConfig::default();
        let model = BurnCpsamModel::from_checkpoint_index(
            Path::new("cpsam"),
            config.clone(),
            fake_checkpoint(&config),
        );
        let tiles = Array4::<f32>::zeros((1, 3, 256, 256));
        let err = model.forward_tiles(&tiles, None).unwrap_err();
        #[cfg(feature = "burn-ndarray")]
        assert!(err
            .to_string()
            .contains("missing staged Burn tensor encoder.patch_embed.proj.weight"));
        #[cfg(not(feature = "burn-ndarray"))]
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

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn owned_checkpoint_tensor_converts_to_burn_ndarray_tensor() {
        type B = burn::backend::NdArray<f32>;
        let device = burn::backend::ndarray::NdArrayDevice::Cpu;
        let tensor = OwnedCheckpointTensor {
            name: "test.weight".to_string(),
            source_name: "test.weight".to_string(),
            shape: vec![2, 3],
            data: vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        };

        let burn_tensor = super::checkpoint_tensor_to_burn::<B, 2>(&tensor, &device).unwrap();
        let data = burn_tensor.into_data();

        assert_eq!(data.shape.as_slice(), &[2, 3]);
        assert_eq!(data.to_vec::<f32>().unwrap(), tensor.data);
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn owned_checkpoint_tensor_rejects_wrong_burn_rank() {
        type B = burn::backend::NdArray<f32>;
        let device = burn::backend::ndarray::NdArrayDevice::Cpu;
        let tensor = OwnedCheckpointTensor {
            name: "test.weight".to_string(),
            source_name: "test.weight".to_string(),
            shape: vec![2, 3],
            data: vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        };

        let err = super::checkpoint_tensor_to_burn::<B, 4>(&tensor, &device).unwrap_err();
        assert!(err.to_string().contains("expected rank 4"));
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn checkpoint_linear_weight_transposes_for_burn_layout() {
        type B = burn::backend::NdArray<f32>;
        let device = burn::backend::ndarray::NdArrayDevice::Cpu;
        let tensor = OwnedCheckpointTensor {
            name: "linear.weight".to_string(),
            source_name: "linear.weight".to_string(),
            shape: vec![3, 2],
            data: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        };

        let burn_tensor = super::checkpoint_linear_weight_to_burn::<B>(&tensor, &device).unwrap();
        let data = burn_tensor.into_data();

        assert_eq!(data.shape.as_slice(), &[2, 3]);
        assert_eq!(
            data.to_vec::<f32>().unwrap(),
            vec![1.0, 3.0, 5.0, 2.0, 4.0, 6.0]
        );
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn staged_block_mlp_weights_convert_to_burn_ndarray_tensors() {
        type B = burn::backend::NdArray<f32>;
        let device = burn::backend::ndarray::NdArrayDevice::Cpu;
        let weights = fake_block_mlp_weights(0, 2, 4);

        let mlp = super::load_burn_block_mlp_tensors::<B>(&weights, 0, &device).unwrap();

        assert_eq!(mlp.norm_weight.into_data().shape.as_slice(), &[2]);
        assert_eq!(mlp.norm_bias.into_data().shape.as_slice(), &[2]);
        assert_eq!(mlp.lin1_weight.into_data().shape.as_slice(), &[2, 4]);
        assert_eq!(mlp.lin1_bias.into_data().shape.as_slice(), &[4]);
        assert_eq!(mlp.lin2_weight.into_data().shape.as_slice(), &[4, 2]);
        assert_eq!(mlp.lin2_bias.into_data().shape.as_slice(), &[2]);
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn staged_block_attention_weights_convert_to_burn_ndarray_tensors() {
        type B = burn::backend::NdArray<f32>;
        let device = burn::backend::ndarray::NdArrayDevice::Cpu;
        let weights = fake_block_attention_weights(0, 4, 2);

        let attn = super::load_burn_block_attention_tensors::<B>(&weights, 0, 2, &device).unwrap();

        assert_eq!(attn.norm_weight.into_data().shape.as_slice(), &[4]);
        assert_eq!(attn.norm_bias.into_data().shape.as_slice(), &[4]);
        assert_eq!(attn.qkv_weight.into_data().shape.as_slice(), &[4, 12]);
        assert_eq!(attn.qkv_bias.into_data().shape.as_slice(), &[12]);
        assert_eq!(attn.proj_weight.into_data().shape.as_slice(), &[4, 4]);
        assert_eq!(attn.proj_bias.into_data().shape.as_slice(), &[4]);
        assert_eq!(attn.rel_pos_h.into_data().shape.as_slice(), &[3, 2]);
        assert_eq!(attn.rel_pos_w.into_data().shape.as_slice(), &[3, 2]);
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn staged_head_weights_convert_to_burn_ndarray_tensors() {
        type B = burn::backend::NdArray<f32>;
        let device = burn::backend::ndarray::NdArrayDevice::Cpu;
        let config = TransformerConfig::default();
        let weights = fake_head_weights(&config);

        let head = super::load_burn_head_tensors::<B>(&weights, &device).unwrap();

        assert_eq!(
            head.out_weight.into_data().shape.as_slice(),
            &[config.nout * config.ps * config.ps, 256, 1, 1]
        );
        assert_eq!(
            head.out_bias.into_data().shape.as_slice(),
            &[config.nout * config.ps * config.ps]
        );
        assert_eq!(
            head.w2.into_data().shape.as_slice(),
            &[
                config.nout * config.ps * config.ps,
                config.nout,
                config.ps,
                config.ps
            ]
        );
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn staged_patch_embed_weights_convert_to_burn_ndarray_tensors() {
        type B = burn::backend::NdArray<f32>;
        let device = burn::backend::ndarray::NdArrayDevice::Cpu;
        let config = TransformerConfig::default();
        let weights = fake_patch_embed_weights(&config);

        let patch = super::load_burn_patch_embed_tensors::<B>(&weights, &device).unwrap();

        assert_eq!(
            patch.proj_weight.into_data().shape.as_slice(),
            &[config.backbone.embed_dim(), 3, config.ps, config.ps]
        );
        assert_eq!(
            patch.proj_bias.into_data().shape.as_slice(),
            &[config.backbone.embed_dim()]
        );
        assert_eq!(
            patch.pos_embed.into_data().shape.as_slice(),
            &[
                1,
                config.bsize / config.ps,
                config.bsize / config.ps,
                config.backbone.embed_dim()
            ]
        );
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn staged_neck_weights_convert_to_burn_ndarray_tensors() {
        type B = burn::backend::NdArray<f32>;
        let device = burn::backend::ndarray::NdArrayDevice::Cpu;
        let config = TransformerConfig::default();
        let weights = fake_neck_weights(&config);

        let neck = super::load_burn_neck_tensors::<B>(&weights, &device).unwrap();

        assert_eq!(
            neck.conv1_weight.into_data().shape.as_slice(),
            &[256, config.backbone.embed_dim(), 1, 1]
        );
        assert_eq!(neck.ln1_weight.into_data().shape.as_slice(), &[256]);
        assert_eq!(neck.ln1_bias.into_data().shape.as_slice(), &[256]);
        assert_eq!(
            neck.conv2_weight.into_data().shape.as_slice(),
            &[256, 256, 3, 3]
        );
        assert_eq!(neck.ln2_weight.into_data().shape.as_slice(), &[256]);
        assert_eq!(neck.ln2_bias.into_data().shape.as_slice(), &[256]);
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn burn_head_forward_matches_cp_sam_output_shape() {
        type B = burn::backend::NdArray<f32>;
        let device = burn::backend::ndarray::NdArrayDevice::Cpu;
        let config = TransformerConfig::default();
        let weights = fake_head_weights(&config);
        let head = super::load_burn_head_tensors::<B>(&weights, &device).unwrap();
        let encoded = burn::tensor::Tensor::<B, 4>::zeros([2, 256, 4, 5], &device);

        let output = head.forward(encoded, config.ps);

        assert_eq!(
            output.into_data().shape.as_slice(),
            &[2, config.nout, 32, 40]
        );
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn burn_patch_embed_forward_matches_cp_sam_pre_block_shape() {
        type B = burn::backend::NdArray<f32>;
        let device = burn::backend::ndarray::NdArrayDevice::Cpu;
        let config = TransformerConfig {
            backbone: crate::network::Backbone::VitB,
            bsize: 32,
            ..Default::default()
        };
        let weights = fake_patch_embed_weights(&config);
        let patch = super::load_burn_patch_embed_tensors::<B>(&weights, &device).unwrap();
        let input =
            burn::tensor::Tensor::<B, 4>::zeros([2, 3, config.bsize, config.bsize], &device);

        let output = patch.forward(input, config.ps);
        let data = output.into_data();

        assert_eq!(
            data.shape.as_slice(),
            &[
                2,
                config.bsize / config.ps,
                config.bsize / config.ps,
                config.backbone.embed_dim()
            ]
        );
        assert!(data
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .all(|value| (*value - 1.5).abs() < f32::EPSILON));
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn burn_neck_forward_matches_cp_sam_encoded_shape() {
        type B = burn::backend::NdArray<f32>;
        let device = burn::backend::ndarray::NdArrayDevice::Cpu;
        let config = TransformerConfig {
            backbone: crate::network::Backbone::VitB,
            bsize: 32,
            ..Default::default()
        };
        let weights = fake_neck_weights(&config);
        let neck = super::load_burn_neck_tensors::<B>(&weights, &device).unwrap();
        let grid = config.bsize / config.ps;
        let pre_neck = burn::tensor::Tensor::<B, 4>::ones(
            [2, grid, grid, config.backbone.embed_dim()],
            &device,
        );

        let output = neck.forward(pre_neck);
        let data = output.into_data();

        assert_eq!(data.shape.as_slice(), &[2, 256, grid, grid]);
        assert!(data
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .all(|value| (*value - 3.0).abs() < 1e-6));
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn staged_image_encoder_weights_convert_to_burn_ndarray_tensors() {
        type B = burn::backend::NdArray<f32>;
        let device = burn::backend::ndarray::NdArrayDevice::Cpu;
        let config = TransformerConfig {
            backbone: crate::network::Backbone::VitB,
            bsize: 16,
            ..TransformerConfig::default()
        };
        let weights = fake_encoder_weights(&config);

        let encoder =
            super::load_burn_image_encoder_tensors::<B>(&weights, &config, &device).unwrap();

        assert_eq!(encoder.blocks.len(), config.backbone.depth());
        assert_eq!(
            encoder.patch_embed.proj_weight.into_data().shape.as_slice(),
            &[config.backbone.embed_dim(), 3, config.ps, config.ps]
        );
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn burn_image_encoder_forward_runs_patch_block_and_neck_flow() {
        type B = burn::backend::NdArray<f32>;
        let device = burn::backend::ndarray::NdArrayDevice::Cpu;
        let patch_embed = super::BurnPatchEmbedTensors {
            proj_weight: burn::tensor::Tensor::<B, 4>::zeros([2, 3, 2, 2], &device),
            proj_bias: burn::tensor::Tensor::<B, 1>::zeros([2], &device),
            pos_embed: burn::tensor::Tensor::<B, 4>::ones([1, 2, 2, 2], &device),
        };
        let block_weights = merge_fake_weights(
            fake_block_attention_weights(0, 2, 1),
            fake_block_mlp_weights(0, 2, 4),
        );
        let block = super::load_burn_block_tensors::<B>(&block_weights, 0, 1, 0, &device).unwrap();
        let neck = super::BurnNeckTensors {
            conv1_weight: burn::tensor::Tensor::<B, 4>::zeros([3, 2, 1, 1], &device),
            ln1_weight: burn::tensor::Tensor::<B, 1>::ones([3], &device),
            ln1_bias: burn::tensor::Tensor::<B, 1>::zeros([3], &device),
            conv2_weight: burn::tensor::Tensor::<B, 4>::zeros([3, 3, 3, 3], &device),
            ln2_weight: burn::tensor::Tensor::<B, 1>::ones([3], &device),
            ln2_bias: burn::tensor::Tensor::<B, 1>::full([3], 3.0, &device),
        };
        let encoder = super::BurnImageEncoderTensors {
            patch_embed,
            blocks: vec![block],
            neck,
        };
        let input = burn::tensor::Tensor::<B, 4>::zeros([1, 3, 4, 4], &device);

        let output = encoder.forward(input, 2);
        let data = output.into_data();

        assert_eq!(data.shape.as_slice(), &[1, 3, 2, 2]);
        assert!(data
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .all(|value| (*value - 3.0).abs() < 1e-6));
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn burn_cpsam_model_forward_tiles_runs_ndarray_prototype_path() {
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
            let guard = model.ndarray_tensors.lock().unwrap();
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
            let guard = model.ndarray_tensors.lock().unwrap();
            guard.as_ref().unwrap() as *const _
        };
        assert_eq!(
            output.predictions.dim(),
            (1, config.nout, config.bsize, config.bsize)
        );
        assert_eq!(first_cache_ptr, second_cache_ptr);
        assert_eq!(timing.tile_batches, 2);
    }

    #[cfg(all(feature = "burn-cuda", not(feature = "burn-ndarray")))]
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

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn burn_block_mlp_forward_matches_residual_shape() {
        type B = burn::backend::NdArray<f32>;
        let device = burn::backend::ndarray::NdArrayDevice::Cpu;
        let weights = fake_block_mlp_weights(0, 2, 4);
        let mlp = super::load_burn_block_mlp_tensors::<B>(&weights, 0, &device).unwrap();
        let input = burn::tensor::Tensor::<B, 4>::ones([1, 2, 3, 2], &device);

        let output = mlp.forward(input);
        let data = output.into_data();

        assert_eq!(data.shape.as_slice(), &[1, 2, 3, 2]);
        assert!(data
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .all(|value| (*value - 3.0).abs() < 1e-6));
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn burn_attention_projection_matches_qkv_shape_contract() {
        type B = burn::backend::NdArray<f32>;
        let device = burn::backend::ndarray::NdArrayDevice::Cpu;
        let weights = fake_block_attention_weights(0, 4, 2);
        let attn = super::load_burn_block_attention_tensors::<B>(&weights, 0, 2, &device).unwrap();
        let input = burn::tensor::Tensor::<B, 4>::ones([2, 3, 5, 4], &device);

        let qkv = attn.qkv_projection(input);
        let qkv_shape = qkv.dims();
        let (q, k, v) = attn.split_qkv(qkv);

        assert_eq!(qkv_shape, [3, 4, 15, 2]);
        assert_eq!(q.dims(), [4, 15, 2]);
        assert_eq!(k.dims(), [4, 15, 2]);
        assert_eq!(v.dims(), [4, 15, 2]);
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn burn_attention_no_rel_pos_matmul_and_projection_shapes() {
        type B = burn::backend::NdArray<f32>;
        let device = burn::backend::ndarray::NdArrayDevice::Cpu;
        let weights = fake_block_attention_weights(0, 4, 2);
        let attn = super::load_burn_block_attention_tensors::<B>(&weights, 0, 2, &device).unwrap();
        let q = burn::tensor::Tensor::<B, 3>::zeros([2, 6, 2], &device);
        let k = burn::tensor::Tensor::<B, 3>::zeros([2, 6, 2], &device);
        let v = burn::tensor::Tensor::<B, 3>::ones([2, 6, 2], &device);

        let scores = attn.attention_scores_no_rel_pos(q, k);
        let values = attn.attention_values_no_rel_pos(scores, v, 1, 2, 3);
        let projected = attn.project_output(values, 1, 2, 3);
        let data = projected.into_data();

        assert_eq!(data.shape.as_slice(), &[1, 2, 3, 4]);
        assert!(data
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .all(|value| (*value - 4.0).abs() < 1e-6));
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn burn_attention_forward_no_rel_pos_matches_shape_and_projection_bias() {
        type B = burn::backend::NdArray<f32>;
        let device = burn::backend::ndarray::NdArrayDevice::Cpu;
        let weights = fake_block_attention_weights(0, 4, 2);
        let attn = super::load_burn_block_attention_tensors::<B>(&weights, 0, 2, &device).unwrap();
        let input = burn::tensor::Tensor::<B, 4>::ones([1, 2, 3, 4], &device);

        let output = attn.forward_no_rel_pos(input);
        let data = output.into_data();

        assert_eq!(data.shape.as_slice(), &[1, 2, 3, 4]);
        assert!(data
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .all(|value| (*value - 4.0).abs() < 1e-6));
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn burn_attention_add_decomposed_rel_pos_matches_sam_layout() {
        type B = burn::backend::NdArray<f32>;
        let device = burn::backend::ndarray::NdArrayDevice::Cpu;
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
        let attn = super::load_burn_block_attention_tensors::<B>(&weights, 0, 1, &device).unwrap();
        let scores = burn::tensor::Tensor::<B, 3>::zeros([1, 4, 4], &device);
        let q = burn::tensor::Tensor::<B, 3>::from_data(
            burn::tensor::TensorData::new(vec![1.0, 2.0, 3.0, 4.0], vec![1, 4, 1]),
            &device,
        );

        let output = attn.add_decomposed_rel_pos(scores, q, 2, 2);
        let data = output.into_data();

        assert_eq!(data.shape.as_slice(), &[1, 4, 4]);
        assert_eq!(
            data.to_vec::<f32>().unwrap(),
            vec![
                22.0, 21.0, 12.0, 11.0, 46.0, 44.0, 26.0, 24.0, 96.0, 93.0, 66.0, 63.0, 132.0,
                128.0, 92.0, 88.0,
            ]
        );
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn burn_block_no_rel_pos_forward_matches_global_residual_path() {
        type B = burn::backend::NdArray<f32>;
        let device = burn::backend::ndarray::NdArrayDevice::Cpu;
        let weights = merge_fake_weights(
            fake_block_attention_weights(0, 4, 2),
            fake_block_mlp_weights(0, 4, 8),
        );
        let block =
            super::load_burn_block_no_rel_pos_tensors::<B>(&weights, 0, 2, 0, &device).unwrap();
        let input = burn::tensor::Tensor::<B, 4>::ones([1, 2, 3, 4], &device);

        let output = block.forward(input);
        let data = output.into_data();

        assert_eq!(data.shape.as_slice(), &[1, 2, 3, 4]);
        assert!(data
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .all(|value| (*value - 7.0).abs() < 1e-6));
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn burn_block_no_rel_pos_forward_matches_window_residual_path() {
        type B = burn::backend::NdArray<f32>;
        let device = burn::backend::ndarray::NdArrayDevice::Cpu;
        let weights = merge_fake_weights(
            fake_block_attention_weights(0, 4, 2),
            fake_block_mlp_weights(0, 4, 8),
        );
        let block =
            super::load_burn_block_no_rel_pos_tensors::<B>(&weights, 0, 2, 2, &device).unwrap();
        let input = burn::tensor::Tensor::<B, 4>::ones([1, 3, 5, 4], &device);

        let output = block.forward(input);
        let data = output.into_data();

        assert_eq!(data.shape.as_slice(), &[1, 3, 5, 4]);
        assert!(data
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .all(|value| (*value - 7.0).abs() < 1e-6));
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn burn_block_forward_with_rel_pos_matches_residual_path() {
        type B = burn::backend::NdArray<f32>;
        let device = burn::backend::ndarray::NdArrayDevice::Cpu;
        let weights = merge_fake_weights(
            fake_block_attention_weights(0, 4, 2),
            fake_block_mlp_weights(0, 4, 8),
        );
        let block = super::load_burn_block_tensors::<B>(&weights, 0, 2, 0, &device).unwrap();
        let input = burn::tensor::Tensor::<B, 4>::ones([1, 2, 2, 4], &device);

        let output = block.forward(input);
        let data = output.into_data();

        assert_eq!(data.shape.as_slice(), &[1, 2, 2, 4]);
        assert!(data
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .all(|value| (*value - 7.0).abs() < 1e-6));
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn burn_window_partition_unpartition_round_trips_without_padding() {
        type B = burn::backend::NdArray<f32>;
        let device = burn::backend::ndarray::NdArrayDevice::Cpu;
        let values = (0..16).map(|value| value as f32).collect::<Vec<_>>();
        let tensor = burn::tensor::Tensor::<B, 4>::from_data(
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
        assert_eq!(restored.into_data().to_vec::<f32>().unwrap(), values);
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn burn_window_partition_unpartition_crops_padding() {
        type B = burn::backend::NdArray<f32>;
        let device = burn::backend::ndarray::NdArrayDevice::Cpu;
        let values = (0..15).map(|value| value as f32).collect::<Vec<_>>();
        let tensor = burn::tensor::Tensor::<B, 4>::from_data(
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
        assert_eq!(restored_data.shape.as_slice(), &[1, 3, 5, 1]);
        assert_eq!(restored_data.to_vec::<f32>().unwrap(), values);
    }
}
