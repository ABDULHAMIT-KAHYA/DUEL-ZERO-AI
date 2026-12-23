use duel_zero_ai::{
    duel_ai::{effect_parser::dataset::Dataset, extraction::*},
    duel_effect::*,
};
use serde_json::json;
use std::{
    collections::BTreeMap,
    fs,
    io::Write,
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
};
static NEXT: AtomicUsize = AtomicUsize::new(0);
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!(
            "duelzero-extraction-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn card(id: u64, text: &str) -> Card {
    Card {
        id,
        name: format!("Synthetic {id}"),
        text: text.into(),
        card_type: "Spell Card".into(),
        metadata: BTreeMap::from([("race".into(), json!("Normal"))]),
    }
}
fn db(cards: Vec<Card>) -> CardsDb {
    cards.into_iter().map(|c| (c.id, c)).collect()
}
fn fixture(id: u64) -> Tree {
    Tree::new(CardId(id), vec![])
}
#[test]
fn rules_require_full_text_and_correct_type() {
    for text in [
        "Draw 2 cards.",
        "Gain 1,000 LP.",
        "Inflict 300 damage to your opponent.",
        "Target 1 monster on the field; destroy it.",
        "Destroy all monsters on the field.",
        "Draw 3 cards, then discard 2 cards.",
        "Discard 1 card, then target 1 monster on the field; destroy it.",
        "Discard 1 card; destroy all face-up monsters your opponent controls.",
        "Target 1 monster in your GY; add it to your hand.",
    ] {
        let RuleResult::Candidate { tree, .. } = parse_rule(&card(42, text)) else {
            panic!("missing rule: {text}")
        };
        assert_eq!(Tree::decode(&tree.encode().unwrap()).unwrap(), tree);
    }
    for text in [
        "Draw 2 cards. Then discard 1 card.",
        "Draw 0 cards.",
        "Draw 01 cards.",
        "Gain 1,00 LP.",
        "Draw 1 cards.",
        "Draw 2 card.",
        "Draw -2 cards.",
    ] {
        assert!(matches!(
            parse_rule(&card(1, text)),
            RuleResult::Unsupported(_)
        ));
    }
    let RuleResult::Candidate { tree, .. } = parse_rule(&card(
        7,
        "Discard 1 card, then target 1 monster on the field; destroy it.",
    )) else {
        panic!()
    };
    assert!(
        matches!(&tree.effects[0].mode,Mode::Activate(_,_,_,_,setup) if matches!(setup.as_slice(),[Setup::Pay(_),Setup::Target(Slot(1),_)]))
    );
    assert!(
        matches!(&tree.effects[0].body,Step::Do(action) if matches!(action.as_ref(),Action::Move(Pick::All(Cards::Bound(Slot(1))),Move::Destroy)))
    );
    let mut c = card(1, "Draw 2 cards.");
    c.metadata.insert("race".into(), json!("Quick-Play"));
    assert!(matches!(parse_rule(&c), RuleResult::Unsupported(_)));
    c.card_type = "Normal Monster".into();
    c.metadata.insert("frameType".into(), json!("normal"));
    assert!(matches!(parse_rule(&c),RuleResult::Candidate{tree,..} if tree.effects.is_empty()));
}
#[test]
fn load_catalog_and_reject_duplicates() {
    let t = Temp::new();
    let p = t.0.join("1.json");
    fs::write(&p,r#"{"id":1,"name":"Example","desc":"Draw 2 cards.","type":"Spell Card","race":"Normal","card_prices":[]}"#).unwrap();
    let cards = load_cards(&t.0).unwrap();
    assert_eq!(cards[&1].metadata["race"], "Normal");
    assert!(!cards[&1].metadata.contains_key("card_prices"));
    fs::copy(&p, t.0.join("duplicate.json")).unwrap();
    assert!(load_cards(&t.0).is_err());
}
#[test]
fn journal_resume_review_staleness_and_lock() {
    let t = Temp::new();
    let mut cards = db(vec![card(1, "Draw 2 cards."), card(2, "Unknown text.")]);
    let mut s = Store::open(&t.0).unwrap();
    assert!(Store::open(&t.0).is_err());
    assert_eq!(s.populate(&cards, &BTreeMap::new(), false).unwrap(), 2);
    let rev = s.get(1).unwrap().revision;
    assert!(s
        .approve(&cards[&1], rev + 1, None, "reviewer", "checked")
        .is_err());
    s.approve(&cards[&1], rev, None, "reviewer", "checked all clauses")
        .unwrap();
    assert_eq!(counts(&s, &cards).approved, 1);
    drop(s);
    let mut log = fs::OpenOptions::new()
        .append(true)
        .open(t.0.join("journal.jsonl"))
        .unwrap();
    log.write_all(b"{partial").unwrap();
    drop(log);
    let mut s = Store::open(&t.0).unwrap();
    assert_eq!(s.populate(&cards, &BTreeMap::new(), false).unwrap(), 0);
    cards.get_mut(&1).unwrap().text = "Draw 3 cards.".into();
    assert_eq!(counts(&s, &cards).stale_or_missing, 1);
    assert_eq!(s.populate(&cards, &BTreeMap::new(), false).unwrap(), 1);
    assert_eq!(s.get(1).unwrap().status, Status::Pending);
    assert_eq!(counts(&s, &cards).approved, 0);
}
#[test]
fn fixture_reuse_is_pending_and_wrong_id_rejected() {
    let t = Temp::new();
    let cards = db(vec![card(1, "Unknown text.")]);
    let mut s = Store::open(&t.0).unwrap();
    s.populate(
        &cards,
        &BTreeMap::from([(1, ("existing.json".into(), fixture(1)))]),
        false,
    )
    .unwrap();
    let entry = s.get(1).unwrap();
    assert_eq!(entry.status, Status::Pending);
    assert_eq!(entry.checked_tree().unwrap(), fixture(1));
    let rev = entry.revision;
    assert!(s
        .approve(&cards[&1], rev, Some(fixture(2)), "reviewer", "checked")
        .is_err());
    s.reject(&cards[&1], rev, "reviewer", "incorrect tree")
        .unwrap();
    assert_eq!(s.get(1).unwrap().status, Status::Rejected);
}
#[test]
fn teacher_never_auto_approves_and_rejects_stale_and_invalid() {
    let t = Temp::new();
    let cards = db(vec![card(1, "Unknown text."), card(2, "Another unknown.")]);
    let mut s = Store::open(&t.0).unwrap();
    s.populate(&cards, &BTreeMap::new(), false).unwrap();
    let req = requests(&s, &cards, 1).pop().unwrap();
    let response = |tree| TeacherResponse {
        request: req.clone(),
        teacher: "offline".into(),
        answer: Answer::Candidate {
            tree,
            note: "needs review".into(),
        },
    };
    assert!(import_response(&mut s, &cards, response(json!(fixture(2)))).is_err());
    assert!(import_response(&mut s, &cards, response(json!({"broken":true}))).is_err());
    assert!(import_response(&mut s, &cards, response(json!(fixture(1)))).unwrap());
    assert_eq!(s.get(1).unwrap().status, Status::Pending);
    assert!(import_response(&mut s, &cards, response(json!(fixture(1)))).is_err());
    let req = requests(&s, &cards, 1).pop().unwrap();
    assert!(!import_response(
        &mut s,
        &cards,
        TeacherResponse {
            request: req,
            teacher: "offline".into(),
            answer: Answer::Unsupported {
                note: "cannot translate".into()
            }
        }
    )
    .unwrap());
    assert!(requests(&s, &cards, 10).is_empty());
    assert!(HttpTeacher::new("https://example.invalid", "model", None, &t.0, false).is_err());
}
#[test]
fn export_only_approved_and_transformer_compatible() {
    let t = Temp::new();
    let mut cards = db((1..=80)
        .map(|i| card(i, &format!("Draw {i} cards.")))
        .collect());
    cards.get_mut(&2).unwrap().name = cards[&3].name.clone();
    cards.get_mut(&3).unwrap().text = cards[&4].text.clone();
    let mut s = Store::open(&t.0.join("state")).unwrap();
    s.populate(&cards, &BTreeMap::new(), false).unwrap();
    for id in 2..80 {
        let rev = s.get(id).unwrap().revision;
        s.approve(&cards[&id], rev, None, "test", "synthetic reviewed")
            .unwrap();
    }
    let dir = t.0.join("export");
    let m = export(&s, &cards, &dir, 42).unwrap();
    assert_eq!(m.train + m.validation + m.test, 78);
    assert!(m.train > 0 && m.validation > 0 && m.test > 0);
    let mut split_map = BTreeMap::new();
    for name in ["train", "validation", "test"] {
        let data = Dataset::load_jsonl(&dir.join(format!("{name}.jsonl"))).unwrap();
        for e in data.examples {
            assert!(split_map.insert(e.tree.card.0, name).is_none());
        }
    }
    assert_eq!(split_map[&2], split_map[&4]);
    assert!(!split_map.contains_key(&80));
    assert!(!split_map.contains_key(&1));
    assert!(export(&s, &cards, &dir, 42).is_err());
}
#[test]
fn complete_corrupt_journal_is_not_silently_recovered() {
    let t = Temp::new();
    fs::write(t.0.join("journal.jsonl"), b"not-json\n").unwrap();
    assert!(Store::open(&t.0).is_err());
    assert!(!t.0.join("writer.lock").exists());
}
