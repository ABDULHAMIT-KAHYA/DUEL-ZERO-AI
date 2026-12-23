use super::{Deserialize, JsonSchema, Serialize};

macro_rules! grammar {
    ($( $name:ident {
        $( $variant:ident $( ( $( $field:ident : $ty:ty ),+ ) )? ),+ $(,)?
    } )+) => {
        $(
            #[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
            #[serde(rename_all = "snake_case", deny_unknown_fields)]
            pub enum $name {
                $( $variant $( ( $( $ty ),+ ) )? ),+
            }

            impl Walk for $name {
                fn walk<'a>(&'a self, v: &mut impl Visitor<'a>) {
                    let node = Node::$name(self);
                    v.enter(node);
                    match self {
                        $( Self::$variant $( ( $( $field ),+ ) )? => {
                            $( $( $field.walk(v); )+ )?
                        } ),+
                    }
                    v.exit(node);
                }
            }
        )+


        #[derive(Clone, Copy, Debug)]
        pub enum Node<'a> {
            $( $name(&'a $name), )+
            Tree(&'a Tree),
            Effect(&'a Effect),
        }
    }
}

/// Typed preorder and postorder callbacks. Scalar arguments are available on the parent.
pub trait Visitor<'a> {
    fn enter(&mut self, node: Node<'a>);
    fn exit(&mut self, _node: Node<'a>) {}
}
trait Walk {
    fn walk<'a>(&'a self, v: &mut impl Visitor<'a>);
}
impl<T: Walk> Walk for Box<T> {
    fn walk<'a>(&'a self, v: &mut impl Visitor<'a>) {
        self.as_ref().walk(v)
    }
}
impl<T: Walk> Walk for Vec<T> {
    fn walk<'a>(&'a self, v: &mut impl Visitor<'a>) {
        for child in self {
            child.walk(v)
        }
    }
}
macro_rules! leaf {
    ($($t:ty),*) => {
        $( impl Walk for $t {
             fn walk<'a>(&'a self, _: &mut impl Visitor<'a>) {}
        } )*
    }
}
leaf!(u8, u16, u32, u64, i32);

macro_rules! id {
    ($($t:ident: $base:ty),*) => {
        $(
            #[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize, JsonSchema)]
            #[serde(transparent)]
            pub struct $t(pub $base);
            leaf!($t);
        )*
    }
}
id!(CardId: u64, Archetype: u32, Counter: u32, Slot: u16, EffectId: u16, Group: u32, TokenId: u32);

/// A definition keyed by a catalogue ID, independent of individual copies in play.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Tree {
    pub version: u16,
    pub card: CardId,
    pub effects: Vec<Effect>,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Effect {
    pub id: EffectId,
    pub face: Face,
    pub origin: Origin,
    pub damage: DamageWindow,
    pub condition: Pred,
    pub mode: Mode,
    pub limits: Vec<Limit>,
    pub body: Step,
}
impl Tree {
    pub fn new(card: CardId, effects: Vec<Effect>) -> Self {
        Self {
            version: super::VERSION,
            card,
            effects,
        }
    }
    pub fn visit<'a>(&'a self, v: &mut impl Visitor<'a>) {
        v.enter(Node::Tree(self));
        for e in &self.effects {
            v.enter(Node::Effect(e));
            e.face.walk(v);
            e.origin.walk(v);
            e.damage.walk(v);
            e.condition.walk(v);
            e.mode.walk(v);
            e.limits.walk(v);
            e.body.walk(v);
            v.exit(Node::Effect(e));
        }
        v.exit(Node::Tree(self));
    }
}
grammar! {

    // Effect declarations and activation order
    Origin { Standard, In(zone: Zone), Anywhere }
    DamageWindow { Standard, Allowed, Excluded }
    Face { Monster, Spell, Trap, Pendulum }
    Mode {
        Activate(
            kind: Kind,
            window: Window,
            choice: Choice,
            response: Response,
            setup: Vec<Setup>
        ),
        Continuous,
        ApplyOn(event: Event),
        Replace(event: Event, choice: Choice),
        Procedure(method: Method, materials: Recipe),
        Rule,
    }
    Kind { Card, Ignition, Trigger, Quick, SpellTrapEffect }
    Window {
        Open,
        If(event: Event),
        When(event: Event),
        Chain(event: Event),
        ResponseTo(event: Event),
        At(moment: Moment),
    }
    Choice { Optional, Mandatory }
    Response { Normal, NoOpponent, Neither }
    Setup {
        Pay(cost: Cost),
        Target(slot: Slot, selection: Pick),
        Select(slot: Slot, selection: Pick),
        PrepareCopy(source: EffectRef),
    }
    Cost {
        Life(value: Num),
        HalfLife,
        Move(cards: Pick, how: Move),
        Detach(host: Cards, count: Num),
        Remove(pool: Cards, kind: Counter, count: Num),
        Reveal(cards: Cards, audience: Player),
    }
    Limit { Times(count: u16, key: Key, period: Period, counts: Accounting) }
    Key { Instance, NameEffect, Shared(group: Group) }
    Period { Chain, Turn, Duel, FaceUp }
    Accounting { Use, Activation, Application }

    // Duel context and temporal references
    Player {
        You,
        Opponent,
        Turn,
        Owner(cards: Box<Cards>),
        Controller(cards: Box<Cards>),
        EventActor,
    }
    Zone {
        Deck,
        Hand,
        Extra,
        Field,
        Monster,
        Backrow,
        Pendulum,
        FieldSpell,
        Grave,
        Banished,
        Material,
    }
    Phase { Draw, Standby, Main1, Battle, Main2, End }
    Point { Start, During, End, DamageStart, Calculation, AfterCalculation, DamageEnd }
    Moment {
        Phase(who: Player, phase: Phase, point: Point, occurrence: u16),
        ThisTurnEnd,
        NextTurnEnd,
        AfterResolution,
        ChainEnd,
    }
    Duration { WhileActive, Until(time: Moment), While(test: Box<Pred>), Duel, WhileFaceUp }
    Event {
        Summoned(method: Method),
        WouldSummon,
        Activated,
        CardActivated,
        Attack,
        AttackTargeted,
        Battled,
        BattleDamage,
        Destroyed,
        DestroyedInBattle,
        WouldDestroy,
        WouldDestroyInBattle,
        WouldDestroyByEffect,
        Discarded,
        Moved(from: Zone, to: Zone),
        AddedFromDeck,
        Resolved,
        AnyOf(events: Vec<Event>),
    }
    EventRef { Current, Previous, ChainLink(index: u16) }
    EffectRef {
        Activation(card: Cards),
        Local(id: EffectId),
        AtEvent(event: EventRef),
        Indexed(card: Cards, id: EffectId),
    }
    Method { Normal, Tribute, Special, Fusion, Ritual, Synchro, Xyz, Pendulum, Link, Flip }
    Snapshot { Current, Original, LastKnown, AtActivation, Before(event: EventRef) }
    Relation { Equipped, EquippedBy(id: EffectId), Materials, UsedMaterials, Linked, SameColumn }

    // Sets, per-card tests and choices
    Cards {
        Universe,
        Source,
        Bound(slot: Slot),
        Subject(event: EventRef),
        Cause(event: EventRef),
        Related(base: Box<Cards>, relation: Relation),
        Zone(who: Player, zone: Zone),
        Filter(base: Box<Cards>, test: Box<Filter>),
        Union(parts: Vec<Cards>),
        Except(base: Box<Cards>, remove: Box<Cards>),
        Top(who: Player, count: Box<Num>),
    }
    Filter {
        Is(tag: Tag),
        Was(at: Snapshot, tag: Tag),
        Named(id: CardId),
        Archetype(id: Archetype),
        Owner(who: Player),
        Controller(who: Player),
        CanHold(counter: Counter),
        PreviouslyIn(who: Player, zone: Zone),
        AttributePaid(effect: EffectId, period: Period),
        WithCounter(counter: Counter),
        SameOriginalName(cards: Cards),
        In(cards: Cards),
        Stat(at: Snapshot, stat: Stat, cmp: Cmp, rhs: Num),
        Lowest(stat: Stat, among: Cards),
        All(tests: Vec<Filter>),
        Any(tests: Vec<Filter>),
        Not(test: Box<Filter>),
    }
    Tag {
        Monster,
        Spell,
        Trap,
        NormalTrap,
        NormalSpell,
        Effect,
        Tuner,
        Token,
        FaceUp,
        FaceDown,
        Attack,
        Defense,
        SpecialSummoned,
        SetBeforeActivation,
        Negated,
        Method(method: Method),
        Race(race: Race),
        Attribute(attribute: Attribute),
    }
    Race {
        Aqua,
        Beast,
        BeastWarrior,
        CreatorGod,
        Cyberse,
        Dinosaur,
        DivineBeast,
        Dragon,
        Fairy,
        Fiend,
        Fish,
        Illusion,
        Insect,
        Machine,
        Plant,
        Psychic,
        Pyro,
        Reptile,
        Rock,
        SeaSerpent,
        Spellcaster,
        Thunder,
        Warrior,
        WingedBeast,
        Wyrm,
        Zombie,
    }
    Attribute { Dark, Light, Earth, Water, Fire, Wind, Divine }
    Pick {
        All(cards: Cards),
        Choose(who: Player, cards: Cards, min: Num, max: Num),
        Random(cards: Cards, count: Num),
        Maximum(cards: Cards),
    }

    // Numeric expressions and predicates
    Stat { Atk, Def, Level, Rank, Link, LeftScale, RightScale }
    Cmp { Eq, Ne, Lt, Le, Gt, Ge }
    Op { Add, Sub, Mul, FloorDiv, Min, Max }
    Num {
        Const(value: i32),
        Bound(slot: Slot),
        Life(who: Player),
        Count(cards: Cards),
        Sum(cards: Cards, at: Snapshot, stat: Stat),
        Counters(cards: Cards, kind: Counter),
        CounterAt(cards: Cards, kind: Counter, at: Snapshot),
        Math(op: Op, left: Box<Num>, right: Box<Num>),
        ChainSize,
        EventAmount(event: EventRef),
        History(period: Period, event: Event, who: Player),
    }
    Capability { AddFromDeck, SummonFromDeck, SendFromDeck, DestroyOnField }
    Pred {
        Recipient(who: Player),
        ByEffect,
        HistoryMatch(period: Period, event: Event, subject: Filter),
        Applied(id: EffectId, period: Period),
        InDamageStep,
        InEvent(cards: Cards),
        CausedBy(cards: Cards),
        Always,
        All(tests: Vec<Pred>),
        Any(tests: Vec<Pred>),
        Not(test: Box<Pred>),
        Compare(left: Num, cmp: Cmp, right: Num),
        Exists(cards: Cards),
        IsTurn(who: Player),
        During(phase: Phase, point: Point),
        EventIs(event: Event),
        Actor(who: Player),
        Includes(effect: EffectRef, what: Capability),
        UsedProcedure(id: EffectId),
        TargetValid(slot: Slot),
        SummonedBy(effect: EffectRef),
    }

    // Summoning constraints
    Recipe { Groups(groups: Vec<Material>, total: Total), Printed(pool: Cards) }
    Material { Take(pool: Cards, min: u16, max: u16, how: UseAs) }
    UseAs { Tribute, Banish, Send, Overlay, OverlayStack, ReturnDeck }
    Total { None, Level(value: Num), AtLeastLevel(value: Num), Link(value: Num), TargetLevel }

    // Control flow and lexical blocks
    Join { Then, And, Also, AndIf, Sequential }
    Step {
        Do(action: Box<Action>),
        Record(slot: Slot, action: Box<Action>),
        Select(slot: Slot, pick: Pick),
        Let(slot: Slot, value: Num),
        Roll(slot: Slot, who: Player, sides: u16),
        Coin(slot: Slot, who: Player),
        DeclareExcept(slot: Slot, who: Player, min: i32, max: i32, exclude: Num),
        Declare(slot: Slot, who: Player, min: i32, max: i32),
        Join(how: Join, first: Box<Step>, second: Box<Step>),
        If(test: Pred, yes: Block, no: Block),
        Choose(who: Player, options: Vec<Block>),
        Schedule(time: Moment, body: Block),
        Require(who: Player, body: Block),
        Pass,
    }
    Block { Scope(step: Box<Step>) }

    // Operations and persistent rules
    Move {
        Destroy,
        Discard,
        Tribute,
        SendGrave,
        BanishUp,
        BanishDown,
        ReturnHand,
        ShuffleDeck,
        TopDeck,
        Set,
        ToExtra,
    }
    Position { Attack, Defense, SetDefense, AnyFaceUp }
    Change { Add, Set, Multiply }
    Direction { Add, Remove }
    Prohibition {
        Activate,
        ActivateCard,
        ActivateEffect,
        Target,
        AttackTarget,
        Attack,
        Destroy,
        DestroyByEffect,
        SpecialSummon,
        NormalOrSet,
        AddFromDeck,
        Respond,
        ChangePosition,
    }
    Policy {
        NegateInColumn(anchor: Cards, which: Filter),
        Forbid(who: Player, what: Prohibition, affected: Cards),
        Negate(affected: Cards),
        NegateActivated(affected: Cards),
        Immune(affected: Cards, from: Cards),
        Protect(affected: Cards, against: Prohibition, from: Cards),
        NoBattleDamage,
        NoDamageForBattle(attacker: Cards, defender: Cards),
        AllowHandActivation,
        RemainOnField,
        ExtraNormal(who: Player, count: u16),
        OnlySummonBy(cards: Cards, methods: Vec<EffectRef>),
        OnlyProcedure(id: EffectId),
    }
    Negation { Activation, Effect, Attack, Summon }
    Action {
        Move(cards: Pick, how: Move),
        Draw(who: Player, count: Num),
        Damage(who: Player, value: Num),
        Recover(who: Player, value: Num),
        Counter(cards: Cards, kind: Counter, how: Direction, count: Num),
        Modify(cards: Cards, stat: Stat, how: Change, value: Num, duration: Duration),
        Apply(policy: Policy, duration: Duration),
        Negate(event: EventRef, what: Negation),
        Retarget(event: EventRef, to: Cards),
        Copy(effect: EffectRef),
        Equip(cards: Cards, host: Cards, maximum: u16),
        Attach(cards: Cards, host: Cards),
        Detach(host: Cards, count: Num),
        Control(cards: Cards, who: Player, duration: Duration),
        TransferOwnership(cards: Cards, who: Player),
        Reveal(cards: Cards, to: Player),
        Shuffle(who: Player, zone: Zone),
        Position(cards: Cards, position: Position),
        FlipUp(cards: Cards),
        Summon(cards: Pick, who: Player, method: Method, position: Position),
        MaterialSummon(cards: Pick, who: Player, method: Method, recipe: Recipe),
        Token(
            id: TokenId,
            who: Player,
            race: Race,
            attribute: Attribute,
            level: u8,
            atk: Num,
            def: Num
        ),
        Battle(attacker: Cards, defender: Cards),
        SkipTo(time: Moment),
        SkipPhase(who: Player, phase: Phase),
        ExtraTurn(who: Player),
        Win(who: Player),
        DrawDuel,
    }
}
