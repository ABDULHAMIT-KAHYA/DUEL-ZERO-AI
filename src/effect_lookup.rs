//! Bridge both existing ID widths to the library.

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
    fn missing_card_returns_none() {
        let catalog = Catalog::build(std::iter::empty::<Tree>()).unwrap();

        assert!(catalog.get(CardId(6351147)).is_none());
    }
}
