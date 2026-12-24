use super::Result;
use crate::duel_ai::monitor;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

/// Exact snapshot of translation-relevant fields; price/image changes do not invalidate labels.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Card {
    pub id: u64,
    pub name: String,
    pub text: String,
    pub card_type: String,
    pub metadata: BTreeMap<String, Value>,
}
pub type CardsDb = BTreeMap<u64, Card>;

pub(crate) fn json_paths(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut paths = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        if entry.file_type()?.is_file() && entry.path().extension().is_some_and(|x| x == "json") {
            paths.push(entry.path());
        }
    }
    paths.sort();
    Ok(paths)
}
pub fn load_cards(dir: &Path) -> Result<CardsDb> {
    let mut result = BTreeMap::new();
    monitor::stage("List card JSON files", None);
    let paths = json_paths(dir)?;
    monitor::stage("Load card JSON files", Some(paths.len()));
    for (i, path) in paths.into_iter().enumerate() {
        let value: Value = serde_json::from_slice(&fs::read(&path)?)?;
        let id = value["id"]
            .as_u64()
            .filter(|id| *id != 0)
            .ok_or("missing/invalid card ID")?;
        let get = |key: &str| -> Result<String> {
            Ok(value[key]
                .as_str()
                .ok_or_else(|| format!("{}: missing {key}", path.display()))?
                .to_owned())
        };
        let mut metadata = BTreeMap::new();
        for (key, val) in value.as_object().ok_or("expected card object")? {
            if ![
                "id",
                "name",
                "desc",
                "type",
                "card_images",
                "card_prices",
                "card_sets",
                "ygoprodeck_url",
                "banlist_info",
            ]
            .contains(&key.as_str())
            {
                metadata.insert(key.clone(), val.clone());
            }
        }
        let card = Card {
            id,
            name: get("name")?,
            text: get("desc")?,
            card_type: get("type")?,
            metadata,
        };
        if card.name.trim().is_empty()
            || card.text.trim().is_empty()
            || card.card_type.trim().is_empty()
        {
            return Err(format!("{}: empty required field", path.display()).into());
        }
        if result.insert(id, card).is_some() {
            return Err(format!("duplicate card {id}").into());
        }
        monitor::advance(i + 1);
    }
    if result.is_empty() {
        return Err("empty card catalogue".into());
    }
    Ok(result)
}
