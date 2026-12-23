#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LevelData {
    pub level: u8,
    pub def: Option<i32>,
}

use crate::duel_error::MonsterError;

impl LevelData {
    pub fn validate(&self) -> Result<(), MonsterError> {
        if self.level == 0 || self.level > 12 {
            return Err(MonsterError::InvalidLevel);
        }

        if let Some(def) = self.def {
            if def < 0 {
                return Err(MonsterError::InvalidDefense);
            }
        }

        Ok(())
    }
}
