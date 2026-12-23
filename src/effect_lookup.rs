//! Bridge both existing ID widths to the library. No changes to downloaded records.
use crate::{duel_card::cards::Card, duel_data::raw_card::RawCard};
use duel_zero_ai::duel_effect::{CardId, Catalog, Tree};

impl RawCard {
    pub fn program<'a>(&self, catalog: &'a Catalog) -> Option<&'a Tree> {
        catalog.get(CardId(self.id))
    }
}
impl Card {
    pub fn program<'a>(&self, catalog: &'a Catalog) -> Option<&'a Tree> {
        catalog.get(CardId(u64::from(self.id)))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn loaded_record_finds_sidecar() {
        let tree = Tree::decode(include_str!("../fixtures/05-6351147.json")).unwrap();
        let catalog = Catalog::build([tree]).unwrap();
        let raw = crate::duel_data::loader::load_card(6351147).unwrap();
        assert_eq!(raw.program(&catalog).unwrap().effects.len(), 2);
    }
}
