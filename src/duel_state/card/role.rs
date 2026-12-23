#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CardRole {
    Monster,
    Spell,
    Trap,
    PendulumSpell,
    EquipSpell,
    ContinuousSpell,
    ContinuousTrap,
    FieldSpell,
    XyzMaterial,
}
