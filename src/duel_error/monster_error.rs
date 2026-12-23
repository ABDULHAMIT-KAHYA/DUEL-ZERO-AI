use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum MonsterError {
    #[error("Monster must have at least one classification")]
    EmptyMonsterTypes,

    #[error("Monster contains duplicate classifications")]
    DuplicateMonsterType,

    #[error("Monster contains incompatible classifications")]
    InvalidMonsterCombination,

    #[error("Monster statistics do not match its classification")]
    InvalidMonsterStats,

    #[error("Monster has an invalid level")]
    InvalidLevel,

    #[error("Monster has an invalid rank")]
    InvalidRank,

    #[error("Monster attack cannot be negative")]
    InvalidAttack,

    #[error("Monster defense cannot be negative")]
    InvalidDefense,

    #[error("Monster has an invalid link rating")]
    InvalidLinkRating,

    #[error("Link monster must have at least one link arrow")]
    EmptyLinkArrows,

    #[error("Link monster contains duplicate arrow directions")]
    DuplicateLinkArrow,

    #[error("Pendulum monster is missing pendulum data")]
    MissingPendulumData,

    #[error("Non-pendulum monster cannot contain pendulum data")]
    UnexpectedPendulumData,

    #[error("Monster has an invalid pendulum scale")]
    InvalidPendulumScale,
}


