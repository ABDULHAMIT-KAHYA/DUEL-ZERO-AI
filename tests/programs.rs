use duel_zero_ai::duel_effect::*;
use std::collections::BTreeSet;
use std::fs;

fn fixture(index: usize) -> Tree {
    let mut files: Vec<_> = fs::read_dir("fixtures")
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    files.sort();
    assert_eq!(files.len(), 30);
    let p = &files[index - 1];
    Tree::decode(&fs::read_to_string(p).unwrap()).unwrap_or_else(|e| panic!("{} {e}", p.display()))
}

#[derive(Default)]
struct Audit {
    depth: usize,
    nodes: usize,
    targets: usize,
    payments: usize,
    copies: usize,
    joins: Vec<Join>,
}
impl Visitor<'_> for Audit {
    fn enter(&mut self, n: Node<'_>) {
        self.depth += 1;
        self.nodes += 1;
        match n {
            Node::Setup(Setup::Pay(_)) => self.payments += 1,
            Node::Setup(Setup::Target(..)) => self.targets += 1,
            Node::Action(Action::Copy(_)) => self.copies += 1,
            Node::Join(j) => self.joins.push(j.clone()),
            _ => (),
        }
    }
    fn exit(&mut self, _: Node<'_>) {
        self.depth -= 1;
    }
}
fn audit(t: &Tree) -> Audit {
    let mut a = Audit::default();
    t.visit(&mut a);
    assert_eq!(a.depth, 0);
    a
}
#[test]
fn catalogue_and_codec() {
    let mut seen = BTreeSet::new();
    for i in 1..=30 {
        let t = fixture(i);
        assert!(seen.insert(t.card.0));
        let raw: serde_json::Value = serde_json::from_str(
            &fs::read_to_string(format!("src/duel_data/card_data_json/{}.json", t.card.0)).unwrap(),
        )
        .unwrap();
        assert_eq!(raw["id"], t.card.0);
        assert!(!raw["desc"].as_str().unwrap().is_empty());
        assert!(!t.effects.is_empty());
        let s = t.encode().unwrap();
        let u = Tree::decode(&s).unwrap();
        assert_eq!(u, t);
        assert_eq!(u.encode().unwrap(), s);
        assert!(audit(&t).nodes > 5);
    }
}
#[test]
fn conjunctions_and_costs() {
    let a = audit(&fixture(1));
    assert_eq!(a.joins[..2], [Join::Then, Join::AndIf]);
    assert_eq!((a.targets, a.payments), (0, 1));
    let b = audit(&fixture(5));
    assert_eq!((b.targets, b.payments, b.copies), (2, 3, 2));
    let k = fixture(2);
    assert!(matches!(
        k.effects[0].mode,
        Mode::ApplyOn(Event::Summoned(Method::Xyz))
    ));
    assert_eq!(audit(&fixture(4)).payments, 0);
}
#[test]
fn schema_is_current() {
    let schema: serde_json::Value =
        serde_json::from_str(include_str!("../docs/schema.json")).unwrap();
    assert_eq!(Tree::schema().as_value(), &schema);
}
#[test]
fn strict_decode() {
    let t = fixture(16);
    let s = t.encode().unwrap();
    for bad in [
        s.replace("\"version\":1", "\"version\":2"),
        s.replace("\"version\":1", "\"version\":1,\"version\":1"),
        s.replace("\"body\"", "\"unknown\":true,\"body\""),
        s.replace("\"draw\"", "\"custom\""),
        s.replace("\"open\"", "{\"open\":null}"),
        " ".repeat(1048577),
    ] {
        assert!(Tree::decode(&bad).is_err());
    }
}
fn check(body: Step) -> Result<(), Invalid> {
    let mut t = fixture(16);
    t.effects[0].body = body;
    t.validate()
}
fn join(j: Join, a: Step, b: Step) -> Step {
    Step::Join(j, Box::new(a), Box::new(b))
}
fn draw(v: Num) -> Step {
    Step::Do(Box::new(Action::Draw(Player::You, v)))
}
#[test]
fn lexical_scopes() {
    let bind = Step::Let(Slot(1), Num::Const(2));
    let read = draw(Num::Bound(Slot(1)));
    for j in [Join::And, Join::Also, Join::Sequential] {
        assert!(check(join(j, bind.clone(), read.clone())).is_err());
    }
    for j in [Join::Then, Join::AndIf] {
        check(join(j, bind.clone(), read.clone())).unwrap();
    }
    let branch = Step::If(
        Pred::Always,
        Block::Scope(Box::new(bind.clone())),
        Block::Scope(Box::new(Step::Pass)),
    );
    assert!(check(join(Join::Then, branch, read)).is_err());
    assert!(check(join(Join::Then, bind.clone(), bind)).is_err());
    assert!(check(Step::Let(Slot(1), Num::Bound(Slot(1)))).is_err());
    assert!(check(join(
        Join::Then,
        Step::Coin(Slot(1), Player::You),
        draw(Num::Count(Cards::Bound(Slot(1))))
    ))
    .is_err());
}
#[test]
fn invalid_quantities() {
    assert!(check(draw(Num::Const(-1))).is_err());
    assert!(check(draw(Num::Math(
        Op::FloorDiv,
        Box::new(Num::Const(1)),
        Box::new(Num::Const(0))
    )))
    .is_err());
    assert!(check(Step::Select(
        Slot(2),
        Pick::Choose(Player::You, Cards::Source, Num::Const(3), Num::Const(2))
    ))
    .is_err());
    assert!(check(Step::Roll(Slot(1), Player::You, 1)).is_err());
}
#[test]
fn boundaries() {
    let mut tree = fixture(5);
    if let Mode::Activate(_, _, _, _, s) = &mut tree.effects[0].mode {
        s.pop();
    }
    assert!(tree.validate().is_err());
    let mut t = fixture(1);
    t.effects[0].id = t.effects[1].id;
    assert!(t.validate().is_err());
    assert!(check(Step::Do(Box::new(Action::Copy(EffectRef::Local(
        EffectId(100)
    )))))
    .is_err());
    let mut t = fixture(16);
    t.effects[0].mode = Mode::Continuous;
    assert!(t.validate().is_err());
    assert!(Tree::new(CardId(0), vec![]).validate().is_err());
}
#[test]
fn missing_is_distinct_from_empty() {
    let t = Tree::new(CardId(42), vec![]);
    assert!(Catalog::build([t.clone(), t.clone()]).is_err());
    let c = Catalog::build([t]).unwrap();
    assert!(c.get(CardId(42)).unwrap().effects.is_empty());
    assert!(c.get(CardId(43)).is_none());
}
#[test]
fn characteristic_node_per_card() {
    // Patterns deliberately reference the public Rust API, independent of the JSON spelling.
    struct Probe(usize, bool);
    impl Visitor<'_> for Probe {
        fn enter(&mut self, n: Node<'_>) {
            self.1 |= matches!(
                (self.0, n),
                (1, Node::Cost(Cost::Remove(_, Counter(1), Num::Const(6))))
                    | (2, Node::Mode(Mode::ApplyOn(Event::Summoned(Method::Xyz))))
                    | (3, Node::Relation(Relation::EquippedBy(EffectId(3))))
                    | (4, Node::Num(Num::Sum(_, Snapshot::LastKnown, Stat::Level)))
                    | (5, Node::Setup(Setup::PrepareCopy(EffectRef::Activation(_))))
                    | (6, Node::Action(Action::DrawDuel))
                    | (7, Node::Policy(Policy::Immune(..)))
                    | (8, Node::Filter(Filter::Owner(Player::Opponent)))
                    | (
                        9,
                        Node::Limit(Limit::Times(1, _, Period::Duel, Accounting::Activation))
                    )
                    | (
                        10,
                        Node::Action(Action::SkipTo(Moment::Phase(
                            Player::You,
                            Phase::Battle,
                            Point::Start,
                            1
                        )))
                    )
                    | (11, Node::Capability(Capability::SummonFromDeck))
                    | (
                        12,
                        Node::Action(Action::Token(
                            _,
                            Player::Opponent,
                            Race::Rock,
                            Attribute::Light,
                            11,
                            ..
                        ))
                    )
                    | (13, Node::Policy(Policy::NegateInColumn(..)))
                    | (14, Node::Recipe(Recipe::Printed(_)))
                    | (15, Node::Step(Step::Require(Player::Opponent, _)))
                    | (16, Node::Cost(Cost::Move(_, Move::BanishDown)))
                    | (17, Node::Filter(Filter::AttributePaid(_, Period::Turn)))
                    | (18, Node::Num(Num::Sum(_, _, Stat::Link)))
                    | (19, Node::UseAs(UseAs::OverlayStack))
                    | (20, Node::Total(Total::TargetLevel))
                    | (
                        21,
                        Node::Moment(Moment::Phase(Player::Opponent, Phase::End, _, 3))
                    )
                    | (22, Node::Step(Step::Coin(..)))
                    | (23, Node::Step(Step::Roll(_, Player::Opponent, 6)))
                    | (
                        24,
                        Node::Moment(Moment::Phase(Player::You, Phase::Standby, _, 2))
                    )
                    | (25, Node::Filter(Filter::SameOriginalName(_)))
                    | (26, Node::Prohibition(Prohibition::AddFromDeck))
                    | (27, Node::Negation(Negation::Summon))
                    | (28, Node::Pred(Pred::Applied(EffectId(2), Period::Turn)))
                    | (
                        29,
                        Node::Mode(Mode::Replace(Event::WouldDestroyInBattle, _))
                    )
                    | (30, Node::Negation(Negation::Attack))
            );
        }
    }
    for i in 1..=30 {
        let mut p = Probe(i, false);
        fixture(i).visit(&mut p);
        assert!(p.1, "case {i}");
    }
}
#[test]
fn bounded_input_and_pending_events() {
    assert!(matches!(Tree::decode(&"[".repeat(49)), Err(Error::Depth)));
    let mut tree = fixture(29);
    tree.effects[2].mode = Mode::Replace(Event::Destroyed, Choice::Mandatory);
    assert!(tree.validate().is_err());
}

#[test]
fn other_families_round_trip() {
    let who = Player::You;
    let field = Cards::Zone(who.clone(), Zone::Monster);
    let mut t = fixture(16);
    let operations = [
        Action::Control(
            Cards::Source,
            Player::Opponent,
            Duration::Until(Moment::ChainEnd),
        ),
        Action::TransferOwnership(Cards::Source, Player::Opponent),
        Action::Reveal(Cards::Source, Player::Opponent),
        Action::Retarget(EventRef::ChainLink(1), field.clone()),
        Action::Summon(
            Pick::Choose(
                who.clone(),
                Cards::Zone(who.clone(), Zone::Hand),
                Num::Const(1),
                Num::Const(3),
            ),
            who.clone(),
            Method::Pendulum,
            Position::AnyFaceUp,
        ),
        Action::Modify(
            field,
            Stat::LeftScale,
            Change::Set,
            Num::Const(7),
            Duration::WhileFaceUp,
        ),
        Action::Shuffle(who, Zone::Deck),
    ];
    for op in operations {
        t.effects[0].body = Step::Do(Box::new(op));
        assert_eq!(Tree::decode(&t.encode().unwrap()).unwrap(), t);
    }
}
