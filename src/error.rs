use thiserror::Error;

#[derive(Error, Debug)]
pub enum CellposeError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Image error: {0}")]
    Image(String),

    #[error("Model error: {0}")]
    Model(String),

    #[error("Inference error: {0}")]
    Inference(String),

    #[error("Shape error: {0}")]
    Shape(String),

    #[error("Normalization error: {0}")]
    Normalization(String),

    #[error("Compute error: {0}")]
    Compute(String),
}

impl From<image::ImageError> for CellposeError {
    fn from(e: image::ImageError) -> Self {
        CellposeError::Image(e.to_string())
    }
}

impl From<ndarray::ShapeError> for CellposeError {
    fn from(e: ndarray::ShapeError) -> Self {
        CellposeError::Shape(e.to_string())
    }
}

impl From<candle_core::Error> for CellposeError {
    fn from(e: candle_core::Error) -> Self {
        CellposeError::Model(e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, CellposeError>;
