use thiserror::Error;
use super::monster_error::MonsterError;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CardError {
    #[error("Card has an invalid ID")]
    InvalidId,

    #[error("Card name cannot be empty")]
    EmptyName,

    #[error("Invalid monster: {0}")]
    InvalidMonster(#[from] MonsterError),
}