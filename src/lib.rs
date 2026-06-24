pub mod error;
pub mod io;
pub mod transforms;

pub mod core;
pub mod dynamics;
pub mod models;
pub mod network;
pub mod utils;

// Stub modules for later phases
pub mod metrics;
pub mod train;

pub use core::ProgressFn;
pub use error::{CellposeError, Result};
pub use models::{CellposeModel, EvalOutput, EvalParams};
pub use network::{Backbone, CPnetBioImageIO, CpnetBioImageIo, Transformer, TransformerConfig};
pub use train::{
    load_train_data, train_seg, train_seg_from_files, TrainConfig, TrainFileSet, TrainSegResult,
};
pub use transforms::NormalizeParams;

#[cfg(test)]
mod tests {
    use super::{EvalParams, NormalizeParams};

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
}
