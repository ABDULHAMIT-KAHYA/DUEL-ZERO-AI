#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TrapType {
    Normal,
    Continuous,
    Counter,
}




#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Trap {
    
    pub trap_type : TrapType
}


