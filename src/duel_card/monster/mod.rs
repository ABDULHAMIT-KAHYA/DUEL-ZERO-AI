pub mod level;
pub mod link;
pub mod pendulum;
pub mod types;
pub mod xyz;

pub use crate::duel_error::MonsterError;

pub use self::level::LevelData;
pub use self::link::LinkData;
pub use self::pendulum::PendulumData;
pub use self::types::MonsterType;
pub use self::xyz::XyzData;

use super::attribute::Attribute;
use super::race::Race;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MonsterStats {
    Level(LevelData),
    Xyz(XyzData),
    Link(LinkData),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Monster {
    pub monster_types: Vec<MonsterType>,
    pub attribute: Attribute,
    pub stats: MonsterStats,
    pub atk: Option<i32>,
    pub race: Race,
    pub pendulum: Option<PendulumData>,
}

impl Monster {
    // Check for what type
    pub fn has_type(&self, monster_type: &MonsterType) -> bool {
        self.monster_types.contains(monster_type)
    }

    // what monster types we have
    pub fn is_tuner(&self) -> bool {
        self.has_type(&MonsterType::Tuner)
    }

    pub fn is_effect(&self) -> bool {
        self.has_type(&MonsterType::Effect)
    }

    pub fn is_normal(&self) -> bool {
        self.has_type(&MonsterType::Normal)
    }

    pub fn is_fusion(&self) -> bool {
        self.has_type(&MonsterType::Fusion)
    }

    pub fn is_synchro(&self) -> bool {
        self.has_type(&MonsterType::Synchro)
    }

    pub fn is_xyz(&self) -> bool {
        self.has_type(&MonsterType::Xyz)
    }

    pub fn is_pendulum(&self) -> bool {
        self.has_type(&MonsterType::Pendulum)
    }

    pub fn is_link(&self) -> bool {
        self.has_type(&MonsterType::Link)
    }

    pub fn is_ritual(&self) -> bool {
        self.has_type(&MonsterType::Ritual)
    }

    // Extra deck deck check like ritual is not extra deck
    pub fn is_extra_deck(&self) -> bool {
        self.is_fusion() || self.is_xyz() || self.is_link() || self.is_synchro()
    }

    pub fn get_level(&self) -> Option<u8> {
        match &self.stats {
            MonsterStats::Level(level_data) => Some(level_data.level),
            _ => None,
        }
    }
    pub fn get_rank(&self) -> Option<u8> {
        match &self.stats {
            MonsterStats::Xyz(xyz_data) => Some(xyz_data.rank),
            _ => None,
        }
    }

    pub fn get_link_rating(&self) -> Option<u8> {
        match &self.stats {
            MonsterStats::Link(link_data) => Some(link_data.link_rating()),
            _ => None,
        }
    }

    pub fn get_def(&self) -> Option<i32> {
        match &self.stats {
            MonsterStats::Level(level_data) => level_data.def,
            MonsterStats::Xyz(xyz_data) => xyz_data.def,
            MonsterStats::Link(_) => None,
        }
    }
    pub fn get_left_scale(&self) -> Option<u8> {
        match &self.pendulum {
            Some(data) => Some(data.left_scale as u8),
            None => None,
        }
    }
    pub fn get_right_scale(&self) -> Option<u8> {
        match &self.pendulum {
            Some(data) => Some(data.right_scale as u8),
            None => None,
        }
    }

    pub fn get_pendulum_effect(&self) -> Option<&str> {
        match &self.pendulum {
            Some(data) => Some(data.pendulum_effect.as_str()),
            None => None,
        }
    }

    pub fn new(
        monster_types: Vec<MonsterType>,
        attribute: Attribute,
        stats: MonsterStats,
        atk: Option<i32>,
        race: Race,
        pendulum: Option<PendulumData>,
    ) -> Self {
        Self {
            monster_types,
            attribute,
            stats,
            atk,
            race,
            pendulum,
        }
    }

    pub fn validate(&self) -> Result<(), MonsterError> {
        // 1. Empty monster classifications
        if self.monster_types.is_empty() {
            return Err(MonsterError::EmptyMonsterTypes);
        }

        // 2. Duplicate monster classifications
        for (index, monster_type) in self.monster_types.iter().enumerate() {
            if self.monster_types[..index].contains(monster_type) {
                return Err(MonsterError::DuplicateMonsterType);
            }
        }

        // 3. Invalid attack
        if let Some(atk) = self.atk {
            if atk < 0 {
                return Err(MonsterError::InvalidAttack);
            }
        }

        // 4. Incompatible summoning classifications
        let summon_types = [
            MonsterType::Ritual,
            MonsterType::Fusion,
            MonsterType::Synchro,
            MonsterType::Xyz,
            MonsterType::Link,
        ];

        let summon_type_count = summon_types
            .iter()
            .filter(|monster_type| self.has_type(monster_type))
            .count();

        if summon_type_count > 1 {
            return Err(MonsterError::InvalidMonsterCombination);
        }

        // 5. Normal and Effect cannot both be printed classifications
        if self.is_normal() && self.is_effect() {
            return Err(MonsterError::InvalidMonsterCombination);
        }

        // 6. Validate monster statistics
        match &self.stats {
            MonsterStats::Level(data) => {
                if self.is_xyz() || self.is_link() {
                    return Err(MonsterError::InvalidMonsterStats);
                }

                data.validate()?;
            }

            MonsterStats::Xyz(data) => {
                if !self.is_xyz() {
                    return Err(MonsterError::InvalidMonsterStats);
                }

                data.validate()?;
            }

            MonsterStats::Link(data) => {
                if !self.is_link() {
                    return Err(MonsterError::InvalidMonsterStats);
                }

                data.validate()?;
            }
        }

        // 7. Missing Pendulum data
        if self.is_pendulum() && self.pendulum.is_none() {
            return Err(MonsterError::MissingPendulumData);
        }

        // 8. Unexpected Pendulum data
        if !self.is_pendulum() && self.pendulum.is_some() {
            return Err(MonsterError::UnexpectedPendulumData);
        }

        // 9. Incompatible Pendulum classification
        if self.is_link() && self.is_pendulum() {
            return Err(MonsterError::InvalidMonsterCombination);
        }

        // 10. Validate Pendulum properties
        if let Some(data) = &self.pendulum {
            data.validate()?;
        }

        Ok(())
    }

    pub fn try_new(
        monster_types: Vec<MonsterType>,
        attribute: Attribute,
        stats: MonsterStats,
        atk: Option<i32>,
        race: Race,
        pendulum: Option<PendulumData>,
    ) -> Result<Self, MonsterError> {
        let monster = Self::new(monster_types, attribute, stats, atk, race, pendulum);

        let check = monster.validate()?;

        Ok(monster)
    }
}
