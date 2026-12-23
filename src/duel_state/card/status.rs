#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CardStatus {
    EffectNegated,
    CannotAttack,
    CannotChangePosition,
    CannotBeTributed,
    CannotBeDestroyedByBattle,
    CannotBeDestroyedByEffect,
    CannotBeTargeted,
    CannotBeBanished,
    CannotBeUsedAsMaterial,
}
