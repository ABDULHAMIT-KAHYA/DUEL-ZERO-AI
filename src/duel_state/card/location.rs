#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Location {
    Hand,
    MainDeck,
    ExtraDeck,
    Graveyard,
    Banished,
    MainMonsterZone(u8),
    ExtraMonsterZone(u8),
    SpellTrapZone(u8),
    FieldZone,
    PendulumZone(PendulumSide),
    XyzMaterial { host_id: u64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PendulumSide {
    Left,
    Right,
}
