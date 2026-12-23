use super::location::Location;
use super::orientation::Orientation;
use super::position::BattlePosition;
use super::role::CardRole;
use super::status::CardStatus;
use super::visibility::Visibility;
use crate::duel_card::cards::Card;
use crate::duel_error::card_state_error::CardStateError;
use crate::duel_state::card::position;
use crate::duel_state::player::player_id::PlayerId::{self, Player2};

#[derive(Debug, Clone)]
pub struct CardState {
    pub instance_id: u64,
    pub card_id: u64,
    pub owner: PlayerId,
    pub controller: PlayerId,
    pub location: Location,
    pub orientation: Option<Orientation>,
    pub position: Option<BattlePosition>,
    pub role: CardRole,
    pub visibility: Visibility,
    pub statuses: Vec<CardStatus>,
}

impl CardState {
    fn new(
        instance_id: u64,
        card_id: u64,
        owner: PlayerId,
        orientation: Option<Orientation>,
        position: Option<BattlePosition>,
        location: Location,
        role: CardRole,
        visibility: Visibility,
    ) -> Self {
        Self {
            instance_id,
            card_id,
            owner,
            controller: owner,
            location,
            orientation: orientation,
            position: position,
            role,
            visibility,
            statuses: Vec::new(),
        }
    }

    pub fn validate(&self) -> Result<(), CardStateError> {
        // 1. Validate location
        match self.location {
            Location::MainMonsterZone(index) | Location::SpellTrapZone(index) if index >= 5 => {
                return Err(CardStateError::InvalidZoneIndex(index));
            }

            Location::ExtraMonsterZone(index) if index >= 2 => {
                return Err(CardStateError::InvalidZoneIndex(index));
            }

            Location::XyzMaterial { host_id } if host_id == self.instance_id => {
                return Err(CardStateError::InvalidMaterialHost);
            }

            _ => {}
        }

        // 2. Identify location categories
        let is_monster_zone = matches!(
            self.location,
            Location::MainMonsterZone(_) | Location::ExtraMonsterZone(_)
        );

        let is_field = matches!(
            self.location,
            Location::MainMonsterZone(_)
                | Location::ExtraMonsterZone(_)
                | Location::SpellTrapZone(_)
                | Location::FieldZone
                | Location::PendulumZone(_)
        );

        // 3. Validate orientation
        match self.location {
            Location::Graveyard | Location::PendulumZone(_) => {
                if self.orientation != Some(Orientation::FaceUp) {
                    return Err(CardStateError::InvalidOrientation);
                }
            }

            Location::ExtraDeck | Location::Banished => {
                if self.orientation.is_none() {
                    return Err(CardStateError::MissingOrientation);
                }
            }

            _ if is_field => {
                if self.orientation.is_none() {
                    return Err(CardStateError::MissingOrientation);
                }
            }

            _ => {}
        }

        // 4. Validate battle position
        if is_monster_zone {
            if self.position.is_none() {
                return Err(CardStateError::MissingBattlePosition);
            }

            if self.orientation == Some(Orientation::FaceDown)
                && self.position == Some(BattlePosition::Attack)
            {
                return Err(CardStateError::InvalidBattlePosition);
            }
        } else if self.position.is_some() {
            return Err(CardStateError::InvalidBattlePosition);
        }

        // 5. Validate card role
        match self.location {
            Location::MainMonsterZone(_) | Location::ExtraMonsterZone(_) => {
                if self.role != CardRole::Monster {
                    return Err(CardStateError::InvalidCardRole);
                }
            }

            Location::PendulumZone(_) => {
                if self.role != CardRole::PendulumSpell {
                    return Err(CardStateError::InvalidCardRole);
                }
            }

            Location::FieldZone => {
                if self.role != CardRole::FieldSpell {
                    return Err(CardStateError::InvalidCardRole);
                }
            }

            Location::SpellTrapZone(_) => {
                if !matches!(
                    self.role,
                    CardRole::Spell
                        | CardRole::Trap
                        | CardRole::EquipSpell
                        | CardRole::ContinuousSpell
                        | CardRole::ContinuousTrap
                ) {
                    return Err(CardStateError::InvalidCardRole);
                }
            }

            Location::XyzMaterial { .. } => {
                if self.role != CardRole::XyzMaterial {
                    return Err(CardStateError::InvalidCardRole);
                }
            }

            _ => {}
        }

        // 6. Validate visibility
        if is_field && self.orientation == Some(Orientation::FaceUp) {
            if self.visibility != Visibility::Public {
                return Err(CardStateError::InvalidVisibility);
            }
        }

        if self.location == Location::Graveyard && self.visibility != Visibility::Public {
            return Err(CardStateError::InvalidVisibility);
        }

        Ok(())
    }

    pub fn try_new(
        instance_id: u64,
        card_id: u64,
        owner: PlayerId,
        orientation: Option<Orientation>,
        position: Option<BattlePosition>,
        location: Location,
        role: CardRole,
        visibility: Visibility,
    ) -> Result<Self, CardStateError> {
        let new_card_state = Self::new(
            instance_id,
            card_id,
            owner,
            orientation,
            position,
            location,
            role,
            visibility,
        );

        new_card_state.validate()?;

        Ok(new_card_state)
    }
    pub fn is_on_field(&self) -> bool {
        matches!(
            self.location,
            Location::MainMonsterZone(_)
                | Location::ExtraMonsterZone(_)
                | Location::SpellTrapZone(_)
                | Location::FieldZone
                | Location::PendulumZone(_)
        )
    }

    pub fn is_face_up(&self) -> bool {
        self.orientation == Some(Orientation::FaceUp)
    }

    pub fn is_face_down(&self) -> bool {
        self.orientation == Some(Orientation::FaceDown)
    }

    pub fn is_in_monster_zone(&self) -> bool {
        matches!(
            self.location,
            Location::ExtraMonsterZone(_) | Location::MainMonsterZone(_)
        )
    }

    pub fn is_banished(&self) -> bool {
        matches!(self.location, Location::Banished)
    }

    pub fn is_in_graveyard(&self) -> bool {
        matches!(self.location, Location::Graveyard)
    }

    pub fn is_negated(&self) -> bool {
        self.has_status(CardStatus::EffectNegated)
    }

    pub fn has_status(&self, status: CardStatus) -> bool {
        self.statuses.contains(&status)
    }
    pub fn instance_id(&self) -> u64 {
        self.instance_id
    }

    pub fn card_id(&self) -> u64 {
        self.card_id
    }

    pub fn owner(&self) -> PlayerId {
        self.owner
    }

    pub fn controller(&self) -> PlayerId {
        self.controller
    }

    pub fn location(&self) -> Location {
        self.location
    }

    pub fn orientation(&self) -> Option<Orientation> {
        self.orientation
    }

    pub fn position(&self) -> Option<BattlePosition> {
        self.position
    }

    pub fn role(&self) -> CardRole {
        self.role
    }

    pub fn visibility(&self) -> Visibility {
        self.visibility
    }

    pub fn statuses(&self) -> &[CardStatus] {
        &self.statuses
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    // Helper: create a valid monster on the field.
    fn valid_monster() -> CardState {
        CardState::try_new(
            1,
            89631139,
            PlayerId::Player1,
            Some(Orientation::FaceUp),
            Some(BattlePosition::Attack),
            Location::MainMonsterZone(0),
            CardRole::Monster,
            Visibility::Public,
        )
        .expect("Expected a valid monster")
    }

    // ==========================================
    // Constructor tests
    // ==========================================

    #[test]
    fn test_valid_card_in_hand() {
        let card = CardState::try_new(
            1,
            89631139,
            PlayerId::Player1,
            None,
            None,
            Location::Hand,
            CardRole::Monster,
            Visibility::OwnerOnly,
        );

        assert!(card.is_ok());
    }

    #[test]
    fn test_valid_monster_on_field() {
        let card = valid_monster();

        assert!(card.validate().is_ok());
    }

    #[test]
    fn test_default_controller() {
        let card = valid_monster();

        assert_eq!(card.owner(), card.controller());
    }

    #[test]
    fn test_default_statuses() {
        let card = valid_monster();

        assert!(card.statuses().is_empty());
    }

    // ==========================================
    // Location validation
    // ==========================================

    #[test]
    fn test_invalid_main_monster_zone() {
        let mut card = valid_monster();
        card.location = Location::MainMonsterZone(5);

        assert!(matches!(
            card.validate(),
            Err(CardStateError::InvalidZoneIndex(5))
        ));
    }

    #[test]
    fn test_invalid_extra_monster_zone() {
        let mut card = valid_monster();
        card.location = Location::ExtraMonsterZone(2);

        assert!(matches!(
            card.validate(),
            Err(CardStateError::InvalidZoneIndex(2))
        ));
    }

    #[test]
    fn test_invalid_spell_trap_zone() {
        let mut card = valid_monster();
        card.location = Location::SpellTrapZone(5);

        assert!(matches!(
            card.validate(),
            Err(CardStateError::InvalidZoneIndex(5))
        ));
    }

    #[test]
    fn test_invalid_xyz_material_host() {
        let mut card = valid_monster();

        card.location = Location::XyzMaterial {
            host_id: card.instance_id,
        };

        assert!(matches!(
            card.validate(),
            Err(CardStateError::InvalidMaterialHost)
        ));
    }

    // ==========================================
    // Orientation validation
    // ==========================================

    #[test]
    fn test_missing_field_orientation() {
        let mut card = valid_monster();
        card.orientation = None;

        assert!(matches!(
            card.validate(),
            Err(CardStateError::MissingOrientation)
        ));
    }

    #[test]
    fn test_invalid_graveyard_orientation() {
        let mut card = valid_monster();

        card.location = Location::Graveyard;
        card.orientation = Some(Orientation::FaceDown);
        card.position = None;

        assert!(matches!(
            card.validate(),
            Err(CardStateError::InvalidOrientation)
        ));
    }

    #[test]
    fn test_missing_extra_deck_orientation() {
        let mut card = valid_monster();

        card.location = Location::ExtraDeck;
        card.orientation = None;
        card.position = None;

        assert!(matches!(
            card.validate(),
            Err(CardStateError::MissingOrientation)
        ));
    }

    #[test]
    fn test_missing_banished_orientation() {
        let mut card = valid_monster();

        card.location = Location::Banished;
        card.orientation = None;
        card.position = None;

        assert!(matches!(
            card.validate(),
            Err(CardStateError::MissingOrientation)
        ));
    }

    // ==========================================
    // Battle position validation
    // ==========================================

    #[test]
    fn test_missing_battle_position() {
        let mut card = valid_monster();
        card.position = None;

        assert!(matches!(
            card.validate(),
            Err(CardStateError::MissingBattlePosition)
        ));
    }

    #[test]
    fn test_face_down_attack_position() {
        let mut card = valid_monster();

        card.orientation = Some(Orientation::FaceDown);
        card.position = Some(BattlePosition::Attack);

        assert!(matches!(
            card.validate(),
            Err(CardStateError::InvalidBattlePosition)
        ));
    }

    #[test]
    fn test_battle_position_outside_monster_zone() {
        let mut card = valid_monster();
        card.location = Location::Hand;

        assert!(matches!(
            card.validate(),
            Err(CardStateError::InvalidBattlePosition)
        ));
    }

    #[test]
    fn test_valid_face_down_defense_position() {
        let mut card = valid_monster();

        card.orientation = Some(Orientation::FaceDown);
        card.position = Some(BattlePosition::Defense);
        card.visibility = Visibility::ControllerOnly;

        assert!(card.validate().is_ok());
    }

    // ==========================================
    // Card role validation
    // ==========================================

    #[test]
    fn test_invalid_monster_zone_role() {
        let mut card = valid_monster();
        card.role = CardRole::Spell;

        assert!(matches!(
            card.validate(),
            Err(CardStateError::InvalidCardRole)
        ));
    }

    #[test]
    fn test_invalid_spell_trap_zone_role() {
        let mut card = valid_monster();

        card.location = Location::SpellTrapZone(0);
        card.position = None;
        card.role = CardRole::Monster;

        assert!(matches!(
            card.validate(),
            Err(CardStateError::InvalidCardRole)
        ));
    }

    #[test]
    fn test_invalid_field_zone_role() {
        let mut card = valid_monster();

        card.location = Location::FieldZone;
        card.position = None;
        card.role = CardRole::Spell;

        assert!(matches!(
            card.validate(),
            Err(CardStateError::InvalidCardRole)
        ));
    }

    #[test]
    fn test_invalid_xyz_material_role() {
        let mut card = valid_monster();

        card.location = Location::XyzMaterial { host_id: 2 };
        card.position = None;
        card.role = CardRole::Monster;

        assert!(matches!(
            card.validate(),
            Err(CardStateError::InvalidCardRole)
        ));
    }

    // ==========================================
    // Visibility validation
    // ==========================================

    #[test]
    fn test_invalid_face_up_visibility() {
        let mut card = valid_monster();
        card.visibility = Visibility::Hidden;

        assert!(matches!(
            card.validate(),
            Err(CardStateError::InvalidVisibility)
        ));
    }

    #[test]
    fn test_invalid_graveyard_visibility() {
        let mut card = valid_monster();

        card.location = Location::Graveyard;
        card.position = None;
        card.visibility = Visibility::Hidden;

        assert!(matches!(
            card.validate(),
            Err(CardStateError::InvalidVisibility)
        ));
    }

    // ==========================================
    // Query methods
    // ==========================================

    #[test]
    fn test_is_on_field() {
        let mut card = valid_monster();

        assert!(card.is_on_field());

        card.location = Location::Hand;

        assert!(!card.is_on_field());
    }

    #[test]
    fn test_is_face_up() {
        let mut card = valid_monster();

        assert!(card.is_face_up());

        card.orientation = None;

        assert!(!card.is_face_up());
    }

    #[test]
    fn test_is_face_down() {
        let mut card = valid_monster();

        assert!(!card.is_face_down());

        card.orientation = Some(Orientation::FaceDown);

        assert!(card.is_face_down());
    }

    #[test]
    fn test_is_in_monster_zone() {
        let mut card = valid_monster();

        assert!(card.is_in_monster_zone());

        card.location = Location::ExtraMonsterZone(0);

        assert!(card.is_in_monster_zone());

        card.location = Location::SpellTrapZone(0);

        assert!(!card.is_in_monster_zone());
    }

    #[test]
    fn test_is_banished() {
        let mut card = valid_monster();

        assert!(!card.is_banished());

        card.location = Location::Banished;

        assert!(card.is_banished());
    }

    #[test]
    fn test_is_in_graveyard() {
        let mut card = valid_monster();

        assert!(!card.is_in_graveyard());

        card.location = Location::Graveyard;

        assert!(card.is_in_graveyard());
    }

    #[test]
    fn test_is_negated() {
        let mut card = valid_monster();

        assert!(!card.is_negated());

        card.statuses.push(CardStatus::EffectNegated);

        assert!(card.is_negated());
    }

    #[test]
    fn test_has_status() {
        let mut card = valid_monster();

        assert!(!card.has_status(CardStatus::CannotAttack));

        card.statuses.push(CardStatus::CannotAttack);

        assert!(card.has_status(CardStatus::CannotAttack));
        assert!(!card.has_status(CardStatus::CannotBeBanished));
    }

    // ==========================================
    // Getter tests
    // ==========================================

    #[test]
    fn test_getters() {
        let card = valid_monster();

        assert_eq!(card.instance_id(), 1);
        assert_eq!(card.card_id(), 89631139);
        assert_eq!(card.owner(), PlayerId::Player1);
        assert_eq!(card.controller(), PlayerId::Player1);
        assert_eq!(card.location(), Location::MainMonsterZone(0));
        assert_eq!(card.orientation(), Some(Orientation::FaceUp));
        assert_eq!(card.position(), Some(BattlePosition::Attack));
        assert_eq!(card.role(), CardRole::Monster);
        assert_eq!(card.visibility(), Visibility::Public);
        assert!(card.statuses().is_empty());
    }
}
