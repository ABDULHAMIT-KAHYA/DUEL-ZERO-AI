//! Official CardScripts discovery and source loading.
//! Never executes upstream Lua.

use crate::duel_ai::{extraction::Result, monitor};

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

const MAX_CONSTANT_BYTES: u64 = 2 * 1024 * 1024;

pub fn resolve_root(root: &Path) -> Result<PathBuf> {
    if root.join("official").is_dir() {
        return Ok(root.to_path_buf());
    }

    let nested = root.join("CardScripts-master");

    if nested.join("official").is_dir() {
        return Ok(nested);
    }

    Err(format!(
        "CardScripts official directory not found: {}",
        root.display()
    )
    .into())
}

pub fn constants_path(root: &Path) -> Result<PathBuf> {
    let root = resolve_root(root)?;
    let path = root.join("constant.lua");

    if !path.is_file() {
        return Err(format!("constant.lua not found: {}", path.display()).into());
    }

    Ok(path)
}

pub fn constants_source(root: &Path) -> Result<String> {
    let path = constants_path(root)?;

    let metadata = fs::metadata(&path)?;

    if metadata.len() > MAX_CONSTANT_BYTES {
        return Err("constant.lua exceeds source budget".into());
    }

    Ok(fs::read_to_string(path)?)
}

pub fn index(root: &Path) -> Result<BTreeMap<u64, PathBuf>> {
    monitor::stage("Index official Lua scripts", None);

    let root = resolve_root(root)?;
    let mut map = BTreeMap::new();

    for item in fs::read_dir(root.join("official"))? {
        let item = item?;
        let path = item.path();

        if !item.file_type()?.is_file() || path.extension().is_none_or(|e| e != "lua") {
            continue;
        }

        let Some(id) = path
            .file_stem()
            .and_then(|s| s.to_str())
            .and_then(|s| s.strip_prefix('c'))
            .and_then(|s| s.parse::<u64>().ok())
            .filter(|i| *i != 0)
        else {
            continue;
        };

        if map.insert(id, path).is_some() {
            return Err(format!("duplicate official script ID: {id}").into());
        }

        monitor::advance(map.len());
    }

    if map.is_empty() {
        return Err("no official scripts found".into());
    }

    Ok(map)
}
