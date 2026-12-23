//! Optional immutable lookup. A missing translation is distinct from a vanilla card.
use super::{CardId, Invalid, Tree};
use std::collections::BTreeMap;
#[derive(Debug, Default)]
pub struct Catalog(BTreeMap<u64, Tree>);
#[derive(Debug, thiserror::Error)]
pub enum CatalogError {
    #[error(transparent)]
    Invalid(#[from] Invalid),
    #[error("duplicate card program {0:?}")]
    Duplicate(CardId),
}
impl Catalog {
    pub fn build(programs: impl IntoIterator<Item = Tree>) -> Result<Self, CatalogError> {
        let mut catalog = Self::default();
        for tree in programs {
            tree.validate()?;
            let id = tree.card;
            if catalog.0.insert(id.0, tree).is_some() {
                return Err(CatalogError::Duplicate(id));
            }
        }
        Ok(catalog)
    }
    pub fn get(&self, id: CardId) -> Option<&Tree> {
        self.0.get(&id.0)
    }
    pub fn iter(&self) -> impl Iterator<Item = &Tree> {
        self.0.values()
    }
}
