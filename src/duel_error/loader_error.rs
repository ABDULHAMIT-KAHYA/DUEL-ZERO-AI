use thiserror::Error;

#[derive(Debug, Error)]
pub enum LoaderError {
    #[error("I/O operation failed: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON operation failed: {0}")]
    Json(#[from] serde_json::Error),

    #[error("Invalid card ID")]
    InvalidCardId,

    #[error("Card {0} was not found")]
    CardNotFound(u64),

    #[error("Expected a JSON object")]
    InvalidCardFormat,

    #[error("Expected a file, but found a directory")]
    ExpectedFile,
}
