pub mod error;
pub mod io;
pub mod transforms;

#[cfg(feature = "burn")]
pub mod burn_backend;
pub mod core;
pub mod cpdino;
pub mod dynamics;
pub mod models;
pub mod network;
#[doc(hidden)]
pub mod pickle;
pub mod plot;
pub mod utils;

// Stub modules for later phases
pub mod metrics;
pub mod train;

pub use core::{InferenceBatchOutput, InferenceNetwork, ProgressFn};
pub use error::{CellposeError, Result};
pub use models::{
    as_python_eval_batch, cache_cpsam_model_path, cache_model_path, get_user_models,
    model_list_path, model_path, CellposeModel, CellposeModelOptions, EvalOutput, EvalParams,
    EvalTiming, InferenceBackend, PythonEvalBatch, PythonEvalFlow, PythonEvalFlows,
};
pub use network::{
    Backbone, CPnetBioImageIO, CpnetBioImageIo, ModelFamily, Transformer, TransformerConfig,
};
pub use train::{
    load_train_data, train_seg, train_seg_from_files, TrainConfig, TrainFileSet, TrainSegResult,
};
pub use transforms::{
    average_tiles, convert_image, gaussian_kernel, get_pad_yx, make_tiles, move_axis, move_min_dim,
    normalize99, normalize99_downsample, normalize99_tile, normalize_img, pad_image_nd,
    random_rotate_and_resize, resize_image, resize_image_3d, resize_safe, smooth_sharpen_img,
    taper_mask, unaugment_tiles, update_axis, NormalizeParams, PadImageNd,
    RandomRotateAndResizeParams, Tiles,
};

#[cfg(test)]
mod tests {
    use super::{
        as_python_eval_batch, average_tiles, cache_cpsam_model_path, cache_model_path,
        convert_image, gaussian_kernel, get_pad_yx, get_user_models, make_tiles, model_list_path,
        model_path, move_axis, move_min_dim, normalize99, normalize99_downsample, normalize99_tile,
        normalize_img, pad_image_nd, random_rotate_and_resize, resize_image, resize_image_3d,
        resize_safe, smooth_sharpen_img, taper_mask, unaugment_tiles, update_axis, CellposeModel,
        CellposeModelOptions, EvalParams, InferenceBackend, InferenceNetwork, NormalizeParams,
        PadImageNd, RandomRotateAndResizeParams, Result, Tiles,
    };
    use crate::core::Device;
    use ndarray::{Array2, Array3, Array4, Array5, ArrayD};
    use rand::SeedableRng;
    use std::path::PathBuf;

    #[test]
    fn public_api_exports_eval_and_normalization_params() {
        let eval = EvalParams {
            normalize_params: Some(NormalizeParams {
                percentile: Some((2.0, 98.0)),
                invert: true,
                ..Default::default()
            }),
            ..Default::default()
        };

        let norm = eval.normalize_params.expect("normalization params");
        assert_eq!(norm.percentile, Some((2.0, 98.0)));
        assert!(norm.invert);
        assert_eq!(eval.batch_size, 8);
    }

    #[test]
    fn public_api_exports_python_named_model_helpers() {
        let _: fn(&str, usize) -> Result<PathBuf> = model_path;
        let _: fn() -> Result<PathBuf> = cache_cpsam_model_path;
        let _: fn(&str) -> Result<PathBuf> = cache_model_path;
        let _: fn() -> PathBuf = model_list_path;
        let _: fn() -> Result<Vec<String>> = get_user_models;
        let _ = as_python_eval_batch;
        let _ = CellposeModelOptions::default();
        let _ = InferenceBackend::Auto;
        fn assert_inference_network<T: InferenceNetwork>() {}
        assert_inference_network::<crate::network::Transformer>();
        let _: fn(Device, Option<crate::network::TransformerConfig>) -> Result<CellposeModel> =
            CellposeModel::new_default;
    }

    #[test]
    fn public_api_exports_python_named_transform_helpers() {
        let _: fn(usize, usize, f64) -> Array2<f64> = taper_mask;
        let _: fn(&mut Array5<f32>) = unaugment_tiles;
        let _: fn(&Array4<f32>, &[[usize; 2]], &[[usize; 2]], usize, usize) -> Array3<f32> =
            average_tiles;
        let _: fn(&Array3<f32>, usize, bool, f64) -> Tiles = make_tiles;
        let _: fn(&ArrayD<f32>, f64, f64) -> ArrayD<f32> = normalize99;
        let _: fn(&ArrayD<f32>, f64, f64, bool) -> ArrayD<f32> = normalize99_downsample;
        let _: fn(&ArrayD<f32>, &NormalizeParams) -> Result<ArrayD<f32>> = normalize_img;
        let _: fn(&ArrayD<f32>, Option<usize>, Option<usize>, bool) -> Result<ArrayD<f32>> =
            convert_image;
        let _: fn(&ArrayD<f32>, [usize; 3], bool) -> Result<ArrayD<f32>> = resize_image_3d;
        let _: fn(&ArrayD<f32>, isize, bool) -> Result<ArrayD<f32>> = move_axis;
        let _: fn(&ArrayD<f32>, bool) -> Result<ArrayD<f32>> = move_min_dim;
        let _: fn(isize, &[usize], usize) -> Option<usize> = update_axis;
        let _: fn(usize, usize, usize, usize, Option<[usize; 2]>) -> (usize, usize, usize, usize) =
            get_pad_yx;
        let _: fn(&ArrayD<f32>, usize, usize, Option<[usize; 2]>, bool) -> PadImageNd =
            pad_image_nd;
        let _: fn(&ArrayD<f32>, usize, usize) -> Result<ArrayD<f32>> = resize_safe;
        let _ = resize_image;
        let _ = normalize99_tile;
        let _ = gaussian_kernel;
        let _ = smooth_sharpen_img;
        let params = RandomRotateAndResizeParams::default();
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        assert!(random_rotate_and_resize(&[], None, &params, &mut rng).is_err());
    }
}
