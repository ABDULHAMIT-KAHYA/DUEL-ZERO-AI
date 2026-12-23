//! Lossless structural output tokenizer and incremental grammar constraint.
//! Dynamic numbers use digit tokens. Enum labels and object keys are atomic tokens.
use super::vocabulary::{Vocabulary, BOS_ID, EOS_ID, PAD_ID};
use crate::duel_effect::Tree;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

type Rule = usize;
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Symbol {
    Token(u32),
    Rule(Rule),
}
type Stack = Vec<Symbol>;

#[derive(Clone, Debug)]
struct Grammar {
    rules: Vec<Vec<Vec<Symbol>>>,
    root: Rule,
    vocabulary: Vocabulary,
}
impl Grammar {
    fn allocate(&mut self) -> Rule {
        let r = self.rules.len();
        self.rules.push(vec![]);
        r
    }
    fn terminal(&mut self, text: &str) -> Symbol {
        Symbol::Token(self.vocabulary.add_token(text))
    }
    fn literal(&mut self, value: &Value) -> Result<Vec<Symbol>, String> {
        match value {
            Value::String(_) => Ok(vec![self.terminal(&value.to_string())]),
            Value::Number(n) if n.is_i64() || n.is_u64() => Ok(n
                .to_string()
                .chars()
                .map(|c| self.terminal(&c.to_string()))
                .collect()),
            _ => Err(format!("unsupported schema literal {value}")),
        }
    }
    fn compile(&mut self, schema: &Value, defs: &BTreeMap<String, Rule>) -> Result<Rule, String> {
        if let Some(reference) = schema["$ref"].as_str() {
            let name = reference
                .strip_prefix("#/$defs/")
                .ok_or("external schema reference")?;
            return defs
                .get(name)
                .copied()
                .ok_or_else(|| format!("unknown schema definition {name}"));
        }
        let id = self.allocate();
        self.rules[id] = if let Some(choices) = schema["oneOf"].as_array() {
            let mut alternatives = vec![];
            for choice in choices {
                alternatives.push(vec![Symbol::Rule(self.compile(choice, defs)?)]);
            }
            alternatives
        } else if let Some(choices) = schema["enum"].as_array() {
            let mut alternatives = vec![];
            for choice in choices {
                alternatives.push(self.literal(choice)?);
            }
            alternatives
        } else if let Some(constant) = schema.get("const") {
            vec![self.literal(constant)?]
        } else {
            match schema["type"].as_str() {
                Some("object") => {
                    let props = schema["properties"]
                        .as_object()
                        .ok_or("object lacks properties")?;
                    let required = schema["required"]
                        .as_array()
                        .ok_or("object lacks required array")?;
                    if props.len() != required.len()
                        || !props
                            .keys()
                            .all(|k| required.contains(&Value::String(k.clone())))
                        || schema["additionalProperties"] != Value::Bool(false)
                    {
                        return Err("only closed required-property objects are supported".into());
                    }
                    let mut keys: Vec<_> = props.keys().collect();
                    keys.sort();
                    let mut body = vec![self.terminal("{")];
                    for (i, key) in keys.into_iter().enumerate() {
                        if i > 0 {
                            body.push(self.terminal(","));
                        }
                        body.extend(self.literal(&Value::String(key.clone()))?);
                        body.push(self.terminal(":"));
                        body.push(Symbol::Rule(self.compile(&props[key], defs)?));
                    }
                    body.push(self.terminal("}"));
                    vec![body]
                }
                Some("array") => {
                    let open = self.terminal("[");
                    let close = self.terminal("]");
                    let comma = self.terminal(",");
                    if let Some(items) = schema["prefixItems"].as_array() {
                        let n = items.len() as u64;
                        if schema["minItems"].as_u64() != Some(n)
                            || schema["maxItems"].as_u64() != Some(n)
                        {
                            return Err("non-fixed tuple schema".into());
                        }
                        let mut body = vec![open];
                        for (i, item) in items.iter().enumerate() {
                            if i > 0 {
                                body.push(comma);
                            }
                            body.push(Symbol::Rule(self.compile(item, defs)?));
                        }
                        body.push(close);
                        vec![body]
                    } else {
                        let item = Symbol::Rule(
                            self.compile(schema.get("items").ok_or("array lacks items")?, defs)?,
                        );
                        if schema.get("minItems").is_some() || schema.get("maxItems").is_some() {
                            return Err("bounded variable arrays not implemented".into());
                        }
                        let tail = self.allocate();
                        self.rules[tail] = vec![vec![close], vec![comma, item, Symbol::Rule(tail)]];
                        vec![vec![open, close], vec![open, item, Symbol::Rule(tail)]]
                    }
                }
                Some("integer") => {
                    // Constrain sign, leading zero and length. Exact bounds are checked
                    // when Tree::decode deserializes the number into its Rust type.
                    let (digits, signed) = match schema["format"].as_str() {
                        Some("uint8") => (3, false),
                        Some("uint16") => (5, false),
                        Some("uint32") => (10, false),
                        Some("uint64") => (20, false),
                        Some("int32") => (10, true),
                        Some("int64") => (19, true),
                        other => return Err(format!("unrecognized integer format {other:?}")),
                    };
                    let numbers: Vec<_> = (0..10).map(|n| self.terminal(&n.to_string())).collect();
                    let mut previous = self.allocate();
                    self.rules[previous] = vec![vec![]];
                    for _ in 1..digits {
                        let next = self.allocate();
                        let mut alternatives = vec![vec![]];
                        alternatives
                            .extend(numbers.iter().map(|&d| vec![d, Symbol::Rule(previous)]));
                        self.rules[next] = alternatives;
                        previous = next;
                    }
                    let mut alternatives = vec![vec![numbers[0]]];
                    let minus = self.terminal("-");
                    for &d in &numbers[1..] {
                        alternatives.push(vec![d, Symbol::Rule(previous)]);
                        if signed {
                            alternatives.push(vec![minus, d, Symbol::Rule(previous)]);
                        }
                    }
                    alternatives
                }
                other => return Err(format!("unsupported schema type {other:?}")),
            }
        };
        Ok(id)
    }
    fn from_schema(schema: &Value) -> Result<Self, String> {
        let mut g = Self {
            rules: vec![],
            root: 0,
            vocabulary: Vocabulary::with_special_tokens(),
        };
        // Keep basic lexical tokens stable across schema versions when possible.
        for token in [
            "{", "}", "[", "]", ":", ",", "-", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
        ] {
            g.vocabulary.add_token(token);
        }
        let mut defs = BTreeMap::new();
        let values = schema["$defs"]
            .as_object()
            .ok_or("schema has no definitions")?;
        let mut keys: Vec<_> = values.keys().collect();
        keys.sort();
        for &key in &keys {
            defs.insert(key.clone(), g.allocate());
        }
        for key in keys {
            let target = g.compile(&values[key], &defs)?;
            g.rules[defs[key]] = vec![vec![Symbol::Rule(target)]];
        }
        g.root = g.compile(schema, &defs)?;
        Ok(g)
    }
    fn expand(&self, initial: Vec<Stack>) -> Result<Vec<Stack>, String> {
        let mut pending = initial;
        let mut seen = BTreeSet::new();
        let mut ready = BTreeSet::new();
        while let Some(stack) = pending.pop() {
            if stack.len() > 1024 {
                return Err("grammar stack limit exceeded".into());
            }
            if !seen.insert(stack.clone()) {
                continue;
            }
            if seen.len() > 16384 {
                return Err("grammar ambiguity limit exceeded".into());
            }
            match stack.last() {
                Some(Symbol::Rule(id)) => {
                    let mut base = stack.clone();
                    base.pop();
                    for production in &self.rules[*id] {
                        let mut next = base.clone();
                        next.extend(production.iter().rev().copied());
                        pending.push(next);
                    }
                }
                _ => {
                    ready.insert(stack);
                }
            }
        }
        Ok(ready.into_iter().collect())
    }
}

/// Cursor begins after BOS. EOS is admitted exactly when the syntax has completed.
pub struct GrammarCursor<'a> {
    grammar: &'a Grammar,
    stacks: Vec<Stack>,
}
impl GrammarCursor<'_> {
    pub fn allowed(&self) -> Vec<u32> {
        self.stacks
            .iter()
            .filter_map(|s| match s.last() {
                Some(Symbol::Token(id)) => Some(*id),
                _ => None,
            })
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }
    pub fn advance(&mut self, id: u32) -> Result<(), String> {
        let mut next = vec![];
        for stack in &self.stacks {
            if stack.last() == Some(&Symbol::Token(id)) {
                let mut s = stack.clone();
                s.pop();
                next.push(s);
            }
        }
        if next.is_empty() {
            return Err(format!("token {id} not legal at grammar position"));
        }
        self.stacks = self.grammar.expand(next)?;
        Ok(())
    }
    pub fn finished(&self) -> bool {
        self.stacks.iter().any(Vec::is_empty)
    }
}

#[derive(Clone, Debug)]
pub struct TreeTokenizer {
    grammar: Grammar,
}
impl TreeTokenizer {
    pub fn new() -> Result<Self, String> {
        Ok(Self {
            grammar: Grammar::from_schema(Tree::schema().as_value())?,
        })
    }
    pub fn vocab_size(&self) -> usize {
        self.grammar.vocabulary.len()
    }
    pub fn tokens(&self) -> &[String] {
        self.grammar.vocabulary.tokens()
    }
    pub fn cursor(&self) -> Result<GrammarCursor<'_>, String> {
        let mut stacks = vec![vec![Symbol::Token(EOS_ID), Symbol::Rule(self.grammar.root)]];
        stacks = self.grammar.expand(stacks)?;
        Ok(GrammarCursor {
            grammar: &self.grammar,
            stacks,
        })
    }
    fn id(&self, token: &str) -> Result<u32, String> {
        self.grammar
            .vocabulary
            .get_id(token)
            .ok_or_else(|| format!("unknown output symbol {token:?}"))
    }
    fn emit(&self, value: &Value, out: &mut Vec<u32>) -> Result<(), String> {
        match value {
            Value::Object(props) => {
                out.push(self.id("{")?);
                let mut keys: Vec<_> = props.keys().collect();
                keys.sort();
                for (i, key) in keys.into_iter().enumerate() {
                    if i > 0 {
                        out.push(self.id(",")?);
                    }
                    out.push(self.id(&Value::String(key.clone()).to_string())?);
                    out.push(self.id(":")?);
                    self.emit(&props[key], out)?;
                }
                out.push(self.id("}")?);
            }
            Value::Array(items) => {
                out.push(self.id("[")?);
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(self.id(",")?);
                    }
                    self.emit(item, out)?;
                }
                out.push(self.id("]")?);
            }
            Value::String(_) => out.push(self.id(&value.to_string())?),
            Value::Number(_) => {
                for c in value.to_string().chars() {
                    out.push(self.id(&c.to_string())?);
                }
            }
            _ => return Err("unsupported JSON value in tree".into()),
        }
        Ok(())
    }
    pub fn encode(&self, tree: &Tree) -> Result<Vec<u32>, String> {
        let json = tree.encode().map_err(|e| e.to_string())?;
        let value = serde_json::from_str(&json).map_err(|e| format!("{e}"))?;
        let mut out = vec![BOS_ID];
        self.emit(&value, &mut out)?;
        out.push(EOS_ID);
        self.check_syntax(&out)?;
        Ok(out)
    }
    pub fn check_syntax(&self, ids: &[u32]) -> Result<(), String> {
        if ids.first() != Some(&BOS_ID) {
            return Err("missing BOS".into());
        }
        let mut cursor = self.cursor()?;
        for &id in &ids[1..] {
            if cursor.finished() {
                if id != PAD_ID {
                    return Err("non-padding after EOS".into());
                }
            } else {
                cursor.advance(id)?;
            }
        }
        if !cursor.finished() {
            return Err("incomplete tree token sequence".into());
        }
        Ok(())
    }
    pub fn decode(&self, ids: &[u32]) -> Result<Tree, String> {
        self.check_syntax(ids)?;
        let mut json = String::new();
        for &id in &ids[1..] {
            if id == EOS_ID {
                break;
            }
            json.push_str(
                self.grammar
                    .vocabulary
                    .get_token(id)
                    .ok_or("invalid symbol ID")?,
            );
            if json.len() > 1 << 20 {
                return Err("decoded tree too large".into());
            }
        }
        Tree::decode(&json).map_err(|e| e.to_string())
    }
    /// The caller supplies the catalogue ID. The model generates the effects.
    pub fn card_prefix(&self, card_id: u64) -> Result<Vec<u32>, String> {
        if card_id == 0 {
            return Err("card ID must be nonzero".into());
        }
        let mut ids = vec![BOS_ID, self.id("{")?, self.id("\"card\"")?, self.id(":")?];
        for c in card_id.to_string().chars() {
            ids.push(self.id(&c.to_string())?);
        }
        ids.extend([self.id(",")?, self.id("\"effects\"")?, self.id(":")?]);
        Ok(ids)
    }
}
