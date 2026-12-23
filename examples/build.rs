//! Build a simple, original spell program without a duel or a parser.
use duel_zero_ai::duel_effect::*;
fn main() -> Result<(), Error> {
    let effect = Effect {
        id: EffectId(1),
        face: Face::Spell,
        origin: Origin::Standard,
        damage: DamageWindow::Excluded,
        condition: Pred::Always,
        mode: Mode::Activate(
            Kind::Card,
            Window::Open,
            Choice::Optional,
            Response::Normal,
            vec![Setup::Pay(Cost::Life(Num::Const(500)))],
        ),
        limits: vec![Limit::Times(
            1,
            Key::NameEffect,
            Period::Turn,
            Accounting::Activation,
        )],
        body: Step::Do(Box::new(Action::Draw(Player::You, Num::Const(1)))),
    };
    let tree = Tree::new(CardId(9999999999), vec![effect]);
    let wire = tree.encode()?;
    assert_eq!(Tree::decode(&wire)?, tree);
    println!("{wire}");
    Ok(())
}
