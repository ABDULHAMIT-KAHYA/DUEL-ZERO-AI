#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpellType {
    Normal,
    Continuous,
    QuickPlay,
    Field,
    Equip,
    Ritual,
}






#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Spell {

    pub spell_type : SpellType
}


