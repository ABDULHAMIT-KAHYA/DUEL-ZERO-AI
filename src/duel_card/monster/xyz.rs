


#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XyzData {
    pub rank: u8,
    pub def: Option<i32>,
}

use crate::duel_error::MonsterError;

impl XyzData {
    pub fn validate(&self) -> Result<(), MonsterError> {
        if self.rank == 0 || self.rank > 13 {
            return Err(MonsterError::InvalidRank);
        }

        if let Some(def) = self.def {
            if def < 0 {
                return Err(MonsterError::InvalidDefense);
            }
        }

        Ok(())
    }
}