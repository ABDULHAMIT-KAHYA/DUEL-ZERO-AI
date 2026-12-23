#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BattleStep {
    Start,
    Battle,
    Damage,
    End,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DamageStep {
    Start,
    BeforeDamageCalculation,
    DamageCalculation,
    AfterDamageCalculation,
    End,
}
