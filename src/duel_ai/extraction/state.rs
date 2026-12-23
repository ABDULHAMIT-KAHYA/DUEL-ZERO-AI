use super::{cards::json_paths, parse_rule, Card, CardsDb, Result, RuleResult, RULE_VERSION};
use crate::duel_effect::{Tree, VERSION};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
};

const JOURNAL_VERSION: u16 = 1;
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Pending,
    Unsupported,
    Approved,
    Rejected,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    Rule(String),
    Fixture(String),
    Teacher(String),
    Manual,
    None,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    pub journal_version: u16,
    pub revision: u64,
    pub card: Card,
    pub schema_version: u16,
    pub rules_version: u16,
    pub status: Status,
    pub source: Source,
    pub tree: Option<Value>,
    pub note: String,
    pub reviewer: Option<String>,
}
impl Entry {
    pub fn checked_tree(&self) -> Result<Tree> {
        let t = Tree::decode(&self.tree.as_ref().ok_or("entry has no tree")?.to_string())?;
        if t.card.0 != self.card.id {
            return Err("tree/card ID mismatch".into());
        }
        Ok(t)
    }
    pub fn current(&self, card: &Card) -> bool {
        self.schema_version == VERSION && &self.card == card
    }
}
struct Lock(PathBuf);
impl Drop for Lock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// Single writer append-only log. Complete lines are durable checkpoints.
pub struct Store {
    _lock: Lock,
    file: File,
    records: BTreeMap<u64, Entry>,
    revision: u64,
    poisoned: bool,
}
impl Store {
    pub fn open(dir: &Path) -> Result<Self> {
        fs::create_dir_all(dir)?;
        let lock_path = dir.join("writer.lock");
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock_path)
            .map_err(|e| {
                format!(
                    "cannot acquire {}: {e}; remove stale lock only when no process is running",
                    lock_path.display()
                )
            })?;
        let lock = Lock(lock_path);
        let path = dir.join("journal.jsonl");
        let mut file = OpenOptions::new()
            .read(true)
            .append(true)
            .create(true)
            .open(path)?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;
        let complete = bytes.iter().rposition(|b| *b == b'\n').map_or(0, |i| i + 1);
        let mut records = BTreeMap::new();
        let mut revision = 0u64;
        for line in bytes[..complete].split_terminator_lines() {
            let entry: Entry = serde_json::from_slice(line)?;
            if entry.journal_version != JOURNAL_VERSION || entry.revision != revision + 1 {
                return Err("invalid journal version or revision sequence".into());
            }
            if matches!(entry.status, Status::Approved | Status::Pending) {
                if entry.schema_version == VERSION {
                    entry.checked_tree()?;
                }
                if entry.status == Status::Approved
                    && entry.reviewer.as_ref().is_none_or(|x| x.trim().is_empty())
                {
                    return Err("approved entry has no reviewer".into());
                }
            }
            revision = entry.revision;
            records.insert(entry.card.id, entry);
        }
        // An incomplete last line was never committed. Never ignore a malformed complete line.
        if complete < bytes.len() {
            file.set_len(complete as u64)?;
            file.sync_data()?;
        }
        Ok(Self {
            _lock: lock,
            file,
            records,
            revision,
            poisoned: false,
        })
    }
    pub fn entries(&self) -> impl Iterator<Item = &Entry> {
        self.records.values()
    }
    pub fn get(&self, id: u64) -> Option<&Entry> {
        self.records.get(&id)
    }
    fn commit(&mut self, mut entry: Entry) -> Result<()> {
        if self.poisoned {
            return Err("journal write previously failed; reopen store".into());
        }
        entry.revision = self.revision.checked_add(1).ok_or("revision overflow")?;
        if matches!(entry.status, Status::Pending | Status::Approved) {
            entry.checked_tree()?;
        }
        let mut line = serde_json::to_vec(&entry)?;
        line.push(b'\n');
        if let Err(e) = self
            .file
            .write_all(&line)
            .and_then(|_| self.file.sync_data())
        {
            self.poisoned = true;
            return Err(e.into());
        }
        self.revision = entry.revision;
        self.records.insert(entry.card.id, entry);
        Ok(())
    }
    pub fn populate(
        &mut self,
        db: &CardsDb,
        fixtures: &BTreeMap<u64, (String, Tree)>,
        retry: bool,
    ) -> Result<usize> {
        let mut count = 0;
        for card in db.values() {
            if let Some(old) = self.get(card.id) {
                if old.current(card)
                    && (old.status == Status::Approved
                        || old.status == Status::Pending
                        || (!retry && old.rules_version == RULE_VERSION))
                {
                    continue;
                }
            }
            let (status, source, tree, note) = if let Some((name, tree)) = fixtures.get(&card.id) {
                (
                    Status::Pending,
                    Source::Fixture(name.clone()),
                    Some(serde_json::from_str(&tree.encode()?)?),
                    "existing fixture: static validation only".into(),
                )
            } else {
                match parse_rule(card) {
                    RuleResult::Candidate { rule, tree } => (
                        Status::Pending,
                        Source::Rule(rule.into()),
                        Some(serde_json::from_str(&tree.encode()?)?),
                        "exact rule candidate; semantic review required".into(),
                    ),
                    RuleResult::Unsupported(reason) => {
                        (Status::Unsupported, Source::None, None, reason.into())
                    }
                }
            };
            self.commit(Entry {
                journal_version: JOURNAL_VERSION,
                revision: 0,
                card: card.clone(),
                schema_version: VERSION,
                rules_version: RULE_VERSION,
                status,
                source,
                tree,
                note,
                reviewer: None,
            })?;
            count += 1;
        }
        Ok(count)
    }
    pub(crate) fn at_revision(&self, card: &Card, revision: u64) -> Result<Entry> {
        let entry = self.get(card.id).ok_or("card has not been scanned")?;
        if !entry.current(card) || entry.revision != revision {
            return Err("stale card or revision; scan and review again".into());
        }
        Ok(entry.clone())
    }
    pub fn approve(
        &mut self,
        card: &Card,
        revision: u64,
        corrected: Option<Tree>,
        reviewer: &str,
        note: &str,
    ) -> Result<()> {
        if reviewer.trim().is_empty() || note.trim().is_empty() {
            return Err("reviewer and reasoning required".into());
        }
        let mut entry = self.at_revision(card, revision)?;
        if let Some(tree) = corrected {
            entry.tree = Some(serde_json::from_str(&tree.encode()?)?);
            entry.source = Source::Manual;
        } else if entry.status != Status::Pending {
            return Err("only pending candidates can be approved without a corrected tree".into());
        }
        entry.status = Status::Approved;
        entry.reviewer = Some(reviewer.into());
        entry.note = note.into();
        self.commit(entry)
    }
    pub fn reject(&mut self, card: &Card, revision: u64, reviewer: &str, note: &str) -> Result<()> {
        if reviewer.trim().is_empty() || note.trim().is_empty() {
            return Err("reviewer and reasoning required".into());
        }
        let mut entry = self.at_revision(card, revision)?;
        entry.status = Status::Rejected;
        entry.note = note.into();
        entry.reviewer = Some(reviewer.into());
        self.commit(entry)
    }
    pub(crate) fn record_teacher_unsupported(
        &mut self,
        card: &Card,
        revision: u64,
        teacher: &str,
        note: &str,
    ) -> Result<()> {
        if teacher.trim().is_empty() || note.trim().is_empty() {
            return Err("missing teacher identity or diagnostic".into());
        }
        let mut entry = self.at_revision(card, revision)?;
        if !matches!(entry.status, Status::Unsupported | Status::Rejected) {
            return Err("teacher request no longer eligible".into());
        }
        entry.status = Status::Unsupported;
        entry.source = Source::Teacher(teacher.into());
        entry.tree = None;
        entry.note = note.into();
        entry.reviewer = None;
        self.commit(entry)
    }
    pub fn submit_teacher(
        &mut self,
        card: &Card,
        revision: u64,
        teacher: &str,
        tree: Tree,
        note: &str,
    ) -> Result<()> {
        let mut entry = self.at_revision(card, revision)?;
        if !matches!(entry.status, Status::Unsupported | Status::Rejected) {
            return Err("teacher cannot overwrite a pending or approved tree".into());
        }
        if teacher.trim().is_empty() {
            return Err("missing teacher identity".into());
        }
        entry.status = Status::Pending;
        entry.source = Source::Teacher(teacher.into());
        entry.tree = Some(serde_json::from_str(&tree.encode()?)?);
        entry.note = note.into();
        entry.reviewer = None;
        self.commit(entry)
    }
}
// split by complete newlines without creating a final empty record.
trait Lines {
    fn split_terminator_lines(&self) -> impl Iterator<Item = &[u8]>;
}
impl Lines for [u8] {
    fn split_terminator_lines(&self) -> impl Iterator<Item = &[u8]> {
        self.split_inclusive(|b| *b == b'\n')
            .map(|l| &l[..l.len() - 1])
    }
}
pub fn load_fixtures(dir: &Path) -> Result<BTreeMap<u64, (String, Tree)>> {
    let mut result = BTreeMap::new();
    for path in json_paths(dir)? {
        let tree = Tree::decode(&fs::read_to_string(&path)?)?;
        let id = tree.card.0;
        if result
            .insert(
                id,
                (
                    path.file_name()
                        .ok_or("missing filename")?
                        .to_string_lossy()
                        .into_owned(),
                    tree,
                ),
            )
            .is_some()
        {
            return Err(format!("duplicate fixture {id}").into());
        }
    }
    Ok(result)
}
