use thiserror::Error;

#[derive(Debug, Error)]
pub enum DownloaderError {
    #[error("Error downloading data: {0}")]
    DownloadingData(#[from] reqwest::Error),

    #[error("Error parsing data: {0}")]
    ParsingData(#[from] serde_json::Error),

    #[error("File system error: {0}")]
    FileError(#[from] std::io::Error),

    #[error("Missing or invalid card data array")]
    InvalidCardData,

    #[error("Missing or invalid card ID")]
    InvalidCardId,
}
