//! Static checks only. A valid program can still be illegal in a specific duel.
use super::*;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
#[error("effect {effect:?}, preorder node {node}: {reason}")]
pub struct Invalid {
    pub effect: Option<EffectId>,
    pub node: usize,
    pub reason: &'static str,
}
#[derive(Clone, Copy, PartialEq)]
enum Type {
    Cards,
    Target,
    Number,
}
type Env = BTreeMap<u16, Type>;
struct Check<'a> {
    tree: &'a Tree,
    current: Option<EffectId>,
    env: Env,
    scopes: Vec<Env>,
    siblings: Vec<(&'a Step, Env)>,
    prepared: Vec<&'a EffectRef>,
    index: usize,
    error: Option<Invalid>,
}
impl Tree {
    pub fn validate(&self) -> Result<(), Invalid> {
        let mut check = Check {
            tree: self,
            current: None,
            env: Env::new(),
            scopes: vec![],
            siblings: vec![],
            prepared: vec![],
            index: 0,
            error: None,
        };
        self.visit(&mut check);
        check.error.map_or(Ok(()), Err)
    }
    pub fn effect(&self, id: EffectId) -> Option<&Effect> {
        self.effects.iter().find(|e| e.id == id)
    }
}
fn independent(s: &Step) -> bool {
    matches!(s, Step::Join(Join::Also | Join::And | Join::Sequential, ..))
}
impl Check<'_> {
    fn fail(&mut self, reason: &'static str) {
        self.error.get_or_insert(Invalid {
            effect: self.current,
            node: self.index,
            reason,
        });
    }
    fn bind(&mut self, id: Slot, kind: Type) {
        if self.env.insert(id.0, kind).is_some() {
            self.fail("duplicate slot in scope")
        }
    }
    fn check_step(&mut self, s: &Step) {
        match s {
            Step::Roll(_, _, 0 | 1) => self.fail("need at least two die faces"),
            Step::Declare(_, _, lo, hi) | Step::DeclareExcept(_, _, lo, hi, _) if lo > hi => {
                self.fail("inverted declaration range")
            }
            Step::Choose(_, options) if options.len() < 2 => self.fail("choice needs alternatives"),
            Step::Record(_, action)
                if !matches!(
                    **action,
                    Action::Move(..)
                        | Action::Equip(..)
                        | Action::Summon(..)
                        | Action::MaterialSummon(..)
                        | Action::Detach(..)
                        | Action::Attach(..)
                        | Action::Draw(..)
                        | Action::Token(..)
                ) =>
            {
                self.fail("action has no card result")
            }
            _ => (),
        }
    }
    fn amount(&mut self, n: &Num) {
        if matches!(n,Num::Const(x) if *x<0) {
            self.fail("negative quantity")
        }
    }
    fn procedure(&mut self, id: EffectId) {
        if !matches!(
            self.tree.effect(id).map(|e| &e.mode),
            Some(Mode::Procedure(..))
        ) {
            self.fail("missing summon procedure")
        }
    }
}
impl<'a> Visitor<'a> for Check<'a> {
    fn enter(&mut self, node: Node<'a>) {
        self.index += 1;
        if self.index > 16384 {
            self.fail("program exceeds node budget")
        }
        match node {
            Node::Tree(t) => {
                if t.version != VERSION {
                    self.fail("unsupported schema version")
                }
                if t.card.0 == 0 {
                    self.fail("zero card id")
                }
                let mut ids = BTreeSet::new();
                for e in &t.effects {
                    if !ids.insert(e.id.0) {
                        self.fail("duplicate effect id")
                    }
                }
            }
            Node::Effect(e) => {
                self.env.clear();
                self.prepared.clear();
                self.current = Some(e.id);
                match (&e.mode, &e.face) {
                    (Mode::Activate(Kind::Card, ..), Face::Monster | Face::Pendulum) => {
                        self.fail("invalid card activation face")
                    }
                    (Mode::Activate(Kind::SpellTrapEffect, ..), Face::Monster) => {
                        self.fail("spell or trap effect on a monster")
                    }
                    (Mode::Replace(event, _), _)
                        if !matches!(
                            event,
                            Event::WouldSummon
                                | Event::WouldDestroy
                                | Event::WouldDestroyByEffect
                                | Event::WouldDestroyInBattle
                        ) =>
                    {
                        self.fail("replacement requires a pending event")
                    }
                    (Mode::Activate(Kind::Trigger, Window::Open, ..), _) => {
                        self.fail("trigger needs an event or timing")
                    }
                    (Mode::Activate(Kind::Ignition, w, ..), _) if *w != Window::Open => {
                        self.fail("ignition needs an open state")
                    }
                    (Mode::Procedure(..), f) if *f != Face::Monster => {
                        self.fail("procedure needs monster face")
                    }
                    (Mode::Procedure(..), _) if e.body != Step::Pass => {
                        self.fail("procedure has implicit summon")
                    }
                    (Mode::Continuous, _) if !continuous(&e.body) => {
                        self.fail("continuous body requires persistent operations")
                    }
                    _ => (),
                }
            }
            Node::Setup(Setup::PrepareCopy(r)) if !matches!(r,EffectRef::Activation(Cards::Bound(id)) if self.env.get(&id.0)==Some(&Type::Target)) => {
                self.fail("copy preparation requires an activation target")
            }
            Node::Block(_) => self.scopes.push(self.env.clone()),
            Node::Step(s) => {
                // Independent siblings must observe the same lexical environment.
                if self
                    .siblings
                    .last()
                    .is_some_and(|(next, _)| std::ptr::eq(*next, s))
                {
                    self.env = self.siblings.pop().unwrap().1;
                }
                if let Step::Join(Join::Also | Join::And | Join::Sequential, _, second) = s {
                    self.scopes.push(self.env.clone());
                    self.siblings.push((second, self.env.clone()));
                }
                self.check_step(s);
            }
            Node::Cards(Cards::Bound(id))
                if !matches!(self.env.get(&id.0), Some(Type::Cards | Type::Target)) =>
            {
                self.fail("expected bound cards")
            }
            Node::Pred(Pred::TargetValid(id)) if self.env.get(&id.0) != Some(&Type::Target) => {
                self.fail("expected activation target")
            }
            Node::Num(Num::Bound(id)) if self.env.get(&id.0) != Some(&Type::Number) => {
                self.fail("expected bound number")
            }
            Node::Num(Num::Math(Op::FloorDiv, _, rhs)) if **rhs == Num::Const(0) => {
                self.fail("division by zero")
            }
            Node::Policy(Policy::ExtraNormal(_, 0)) => self.fail("zero normal summons"),
            Node::Setup(Setup::Target(_, Pick::Random(..))) => {
                self.fail("random selection cannot designate targets")
            }
            Node::Limit(Limit::Times(0, ..)) => self.fail("zero limit"),
            Node::EventRef(EventRef::ChainLink(0)) => self.fail("chain links start at one"),
            Node::Moment(Moment::Phase(_, _, _, 0)) => self.fail("occurrences start at one"),
            Node::Moment(Moment::Phase(_, p, pt, _)) | Node::Pred(Pred::During(p, pt))
                if *p != Phase::Battle
                    && !matches!(pt, Point::Start | Point::During | Point::End) =>
            {
                self.fail("damage timing outside battle")
            }
            Node::Pred(Pred::Applied(id, _))
            | Node::Filter(Filter::AttributePaid(id, _))
            | Node::EffectRef(EffectRef::Local(id))
            | Node::Relation(Relation::EquippedBy(id))
                if self.tree.effect(*id).is_none() =>
            {
                self.fail("unknown local effect")
            }
            Node::Pred(Pred::UsedProcedure(id)) | Node::Policy(Policy::OnlyProcedure(id)) => {
                self.procedure(*id)
            }
            Node::Action(Action::Copy(r @ EffectRef::Activation(_)))
                if !self.prepared.contains(&r) =>
            {
                self.fail("activation copy must be prepared")
            }
            Node::Action(Action::Copy(EffectRef::Local(id))) if Some(*id) == self.current => {
                self.fail("direct self copy")
            }
            Node::Action(Action::Token(TokenId(0), ..))
            | Node::Filter(Filter::Named(CardId(0))) => self.fail("zero card id"),
            Node::Action(Action::Token(_, _, _, _, 0, ..)) => self.fail("zero token level"),
            Node::Action(Action::Equip(_, _, 0)) => self.fail("zero equip capacity"),
            Node::Material(Material::Take(_, min, max, _)) if min > max || *max == 0 => {
                self.fail("impossible material range")
            }
            Node::Recipe(Recipe::Groups(g, _)) if g.is_empty() => {
                self.fail("empty material recipe")
            }
            Node::Policy(Policy::OnlySummonBy(_, v)) if v.is_empty() => {
                self.fail("empty permitted methods")
            }
            Node::Pred(Pred::All(v) | Pred::Any(v)) if v.len() < 2 => {
                self.fail("logical connective needs two operands")
            }
            Node::Filter(Filter::All(v) | Filter::Any(v)) if v.len() < 2 => {
                self.fail("filter needs two operands")
            }
            Node::Event(Event::AnyOf(v)) if v.len() < 2 => {
                self.fail("event union needs two operands")
            }
            Node::Cards(Cards::Union(v)) if v.len() < 2 => self.fail("union needs two operands"),
            Node::Cards(Cards::Top(_, n)) => self.amount(n),
            Node::Pick(Pick::Choose(_, _, a, b)) => {
                self.amount(a);
                self.amount(b);
                if matches!((a,b),(Num::Const(lo),Num::Const(hi)) if lo>hi) {
                    self.fail("inverted selection range")
                }
            }
            Node::Pick(Pick::Random(_, n))
            | Node::Cost(Cost::Remove(_, _, n) | Cost::Detach(_, n) | Cost::Life(n))
            | Node::Action(
                Action::Draw(_, n)
                | Action::Detach(_, n)
                | Action::Damage(_, n)
                | Action::Recover(_, n)
                | Action::Counter(_, _, _, n),
            ) => self.amount(n),
            _ => (),
        }
    }
    fn exit(&mut self, node: Node<'a>) {
        match node {
            Node::Setup(Setup::Target(id, _)) => self.bind(*id, Type::Target),
            Node::Setup(Setup::Select(id, _))
            | Node::Step(Step::Select(id, _) | Step::Record(id, _)) => self.bind(*id, Type::Cards),
            Node::Setup(Setup::PrepareCopy(r)) => self.prepared.push(r),
            Node::Step(
                Step::Let(id, _)
                | Step::Roll(id, ..)
                | Step::Coin(id, _)
                | Step::Declare(id, ..)
                | Step::DeclareExcept(id, ..),
            ) => self.bind(*id, Type::Number),
            Node::Block(_) => self.env = self.scopes.pop().unwrap(),
            Node::Step(s) if independent(s) => self.env = self.scopes.pop().unwrap(),
            _ => (),
        }
    }
}
fn continuous(s: &Step) -> bool {
    match s {
        Step::Do(a) => matches!(
            **a,
            Action::Apply(_, Duration::WhileActive)
                | Action::Modify(_, _, _, _, Duration::WhileActive)
        ),
        Step::Join(Join::Also | Join::And, a, b) => continuous(a) && continuous(b),
        _ => false,
    }
}
