use crate::duel_error::MonsterError;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArrowDirections {
    Top,
    TopLeft,
    TopRight,
    Left,
    Right,
    Bottom,
    BottomLeft,
    BottomRight,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinkData {
    pub arrow_directions: Vec<ArrowDirections>,
}

impl LinkData {
    pub fn link_rating(&self) -> u8 {
        self.arrow_directions.len() as u8
    }

    pub fn has_arrow(&self, direction: &ArrowDirections) -> bool {
        self.arrow_directions.contains(direction)
    }

    pub fn validate(&self) -> Result<(), MonsterError> {
        if self.arrow_directions.is_empty() {
            return Err(MonsterError::EmptyLinkArrows);
        }

        if self.arrow_directions.len() > 8 {
            return Err(MonsterError::InvalidLinkRating);
        }

        for (index, direction) in self.arrow_directions.iter().enumerate() {
            if self.arrow_directions[..index].contains(direction) {
                return Err(MonsterError::DuplicateLinkArrow);
            }
        }

        Ok(())
    }
}
