use reqwest::blocking::Client;
use serde_json::Value;
use std::{fs, path::Path};

use crate::duel_error::DownloaderError;

pub fn download_cards() -> Result<(), DownloaderError> {
    let base = Path::new("src/duel_data/card_data_json/");

    fs::create_dir_all(base)?;

    let http_client = Client::new();

    let response = http_client
        .get("https://db.ygoprodeck.com/api/v7/cardinfo.php")
        .send()?
        .error_for_status()?;

    let body = response.text()?;

    let json: Value = serde_json::from_str(&body)?;

    let cards = json["data"]
        .as_array()
        .ok_or(DownloaderError::InvalidCardData)?;

    for card in cards {
        let id = card["id"].as_u64().ok_or(DownloaderError::InvalidCardId)?;

        let file_name = format!("{}.json", id);

        let card_pretty_json = serde_json::to_string_pretty(card)?;

        let full_path = base.join(file_name);

        fs::write(full_path, card_pretty_json)?;
    }

    println!("Successfully downloaded {} cards.", cards.len());

    Ok(())
}
