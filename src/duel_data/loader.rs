use super::raw_card::RawCard;
use std::ffi::OsStr;
use std::fs::{self, DirEntry};
use std::path::{Path, PathBuf};

use crate::duel_error::LoaderError;
const CARD_DIR: &str = "src/duel_data/card_data_json/";

fn is_card_file(entry: &DirEntry) -> Result<bool, LoaderError> {
    let file_type = entry.file_type()?;
    let regular_file = file_type.is_file();
    let path = entry.path();
    let extension = path.extension();
    let is_json = extension == Some(OsStr::new("json"));

    Ok(regular_file && is_json)
}

fn read_card_file(path: &Path) -> Result<RawCard, LoaderError> {
    if path.is_dir() {
        return Err(LoaderError::ExpectedFile);
    }
    let contents = fs::read_to_string(path)?;
    let card: RawCard = serde_json::from_str(&contents)?;

    Ok(card)
}

fn card_path(id: u64) -> PathBuf {
    Path::new(CARD_DIR).join(format!("{id}.json"))
}

pub fn load_card(id: u64) -> Result<RawCard, LoaderError> {
    read_card_file(&card_path(id))
}

pub fn load_all_cards() -> Result<Vec<RawCard>, LoaderError> {
    let mut cards = Vec::new();
    for entry in fs::read_dir(CARD_DIR)? {
        let entry = entry?;
        if !is_card_file(&entry)? {
            continue;
        }
        let path = entry.path();
        let card = read_card_file(&path)?;
        cards.push(card);
    }
    Ok(cards)
}

pub fn check_if_card_exists(id: u64) -> Result<bool, LoaderError> {
    Ok(card_path(id).try_exists()?)
}

pub fn count_cards() -> Result<usize, LoaderError> {
    let mut count = 0;
    for entry in fs::read_dir(CARD_DIR)? {
        let entry = entry?;
        if !is_card_file(&entry)? {
            continue;
        }
        count += 1;
    }
    Ok(count)
}
