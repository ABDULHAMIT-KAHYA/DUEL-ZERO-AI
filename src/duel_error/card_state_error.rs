use thiserror::Error;

#[derive(Debug, Error)]
pub enum CardStateError {
    #[error("Invalid zone index: {0}")]
    InvalidZoneIndex(u8),

    #[error("Invalid card orientation")]
    InvalidOrientation,

    #[error("Card orientation is missing")]
    MissingOrientation,

    #[error("Invalid battle position")]
    InvalidBattlePosition,

    #[error("Battle position is missing")]
    MissingBattlePosition,

    #[error("Invalid card role for the current location")]
    InvalidCardRole,

    #[error("Card cannot be attached to itself")]
    InvalidMaterialHost,

    #[error("Invalid card visibility")]
    InvalidVisibility,
    #[error("Monster must have at least one classification")]
    EmptyMonsterTypes,
    #[error("Invalid card owner non is owned")]
    InvalidCardOwner,
}
