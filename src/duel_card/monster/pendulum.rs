#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendulumData {
    pub left_scale: u8,
    pub right_scale: u8,
    pub pendulum_effect: String,
}

use crate::duel_error::MonsterError;

impl PendulumData {
    pub fn validate(&self) -> Result<(), MonsterError> {
        if self.left_scale > 13 || self.right_scale > 13 {
            return Err(MonsterError::InvalidPendulumScale);
        }

        Ok(())
    }
}
