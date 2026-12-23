use super::monster::Monster;
use super::spell::Spell;
use super::trap::Trap;
use crate::duel_error::CardError;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CardTypes
{
    Monster(Monster),
    Spell(Spell),
    Trap(Trap)
}


#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Card {
    pub id: u32,
    pub name: String,
    pub description: String,
    pub card_type: CardTypes,
}


impl Card {


    pub fn new(id : u32 , name : String , description : String , card_type : CardTypes) -> Self {
        Self {
            id : id,
            name : name,
            description : description,
            card_type : card_type,
        }
    }

    pub fn is_monster(&self) -> bool {
        matches!(self.card_type, CardTypes::Monster(_))
    }


     pub fn is_spell(&self) -> bool {
            matches!(self.card_type , CardTypes::Spell(_))
    }

    pub fn is_trap(&self) -> bool {
           matches!(self.card_type , CardTypes::Trap(_))
    }

        pub fn validate(&self) -> Result<(), CardError> {
        if self.id == 0 {
            return Err(CardError::InvalidId);
        }

        if self.name.trim().is_empty() {
            return Err(CardError::EmptyName);
        }

        match &self.card_type {
            CardTypes::Monster(monster) => {
                monster.validate()?;
            }

            CardTypes::Spell(_) => {}

            CardTypes::Trap(_) => {}
        }

        Ok(())
    }




}