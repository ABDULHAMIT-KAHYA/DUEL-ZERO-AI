//! Lossless structural output tokenizer with numerical references.
//! Preserves schema-derived grammar constraints and literal encoding.

use super::{
    numeric::{
        negated_reference_token, reference_index, reference_token, NumericContext, MAX_NUMERIC_REFS,
    },
    vocabulary::{Vocabulary, BOS_ID, EOS_ID, PAD_ID},
};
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
        self.compile_inner(schema, defs, false)
    }

    fn compile_inner(
        &mut self,
        schema: &Value,
        defs: &BTreeMap<String, Rule>,
        allow_reference: bool,
    ) -> Result<Rule, String> {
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
                alternatives.push(vec![Symbol::Rule(self.compile_inner(
                    choice,
                    defs,
                    allow_reference,
                )?)]);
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

                        // Numerical copying is restricted to
                        // Num::Const payloads.
                        let copyable = key == "const"
                            && props[key]["type"].as_str() == Some("integer")
                            && props[key]["format"].as_str() == Some("int32");

                        body.push(Symbol::Rule(self.compile_inner(
                            &props[key],
                            defs,
                            copyable,
                        )?));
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
                    let (digits, signed) = match schema["format"].as_str() {
                        Some("uint8") => (3, false),
                        Some("uint16") => (5, false),
                        Some("uint32") => (10, false),
                        Some("uint64") => (20, false),
                        Some("int32") => (10, true),
                        Some("int64") => (19, true),

                        other => {
                            return Err(format!("unrecognized integer format {other:?}"));
                        }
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

                    // Each numerical reference represents one
                    // complete integer, never a partial digit.
                    if allow_reference {
                        for index in 0..MAX_NUMERIC_REFS {
                            alternatives.push(vec![self.terminal(&reference_token(index))]);

                            if signed {
                                alternatives
                                    .push(vec![self.terminal(&negated_reference_token(index))]);
                            }
                        }
                    }

                    alternatives
                }

                other => {
                    return Err(format!("unsupported schema type {other:?}"));
                }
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

        // Reserve all reference IDs even if a particular schema
        // does not expose a copyable integer position.
        for index in 0..MAX_NUMERIC_REFS {
            g.vocabulary.add_token(&reference_token(index));

            g.vocabulary.add_token(&negated_reference_token(index));
        }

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

/// Cursor begins after BOS. EOS is admitted only after completion.
pub struct GrammarCursor<'a> {
    grammar: &'a Grammar,
    stacks: Vec<Stack>,
}

impl GrammarCursor<'_> {
    /// All syntactically legal tokens.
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

    /// Exclude numerical references absent from the description.
    /// Exclude unavailable numerical references and
    /// transformations that would overflow.
    pub fn allowed_with_context(&self, context: &NumericContext) -> Vec<u32> {
        self.allowed()
            .into_iter()
            .filter(|&id| {
                self.grammar.vocabulary.get_token(id).is_some_and(|token| {
                    if reference_index(token).is_some() {
                        context.can_resolve(token)
                    } else {
                        true
                    }
                })
            })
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

    fn emit(
        &self,
        value: &Value,
        out: &mut Vec<u32>,
        context: Option<&NumericContext>,
        allow_reference: bool,
    ) -> Result<(), String> {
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

                    let copyable = key == "const" && props[key].is_number();

                    self.emit(&props[key], out, context, copyable)?;
                }

                out.push(self.id("}")?);
            }

            Value::Array(items) => {
                out.push(self.id("[")?);

                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(self.id(",")?);
                    }

                    self.emit(item, out, context, false)?;
                }

                out.push(self.id("]")?);
            }

            Value::String(_) => {
                out.push(self.id(&value.to_string())?);
            }

            Value::Number(number) => {
                if allow_reference {
                    if let Some(context) = context {
                        if let Some(n) = number.as_i64().and_then(|n| i32::try_from(n).ok()) {
                            if let Some(token) = context.token_for(n) {
                                out.push(self.id(&token)?);

                                return Ok(());
                            }
                        }
                    }
                }

                // Preserve literal generation for implicit values,
                // structural IDs and unmatched numbers.
                for c in value.to_string().chars() {
                    out.push(self.id(&c.to_string())?);
                }
            }

            _ => {
                return Err("unsupported JSON value in tree".into());
            }
        }

        Ok(())
    }

    fn encode_inner(
        &self,
        tree: &Tree,
        context: Option<&NumericContext>,
    ) -> Result<Vec<u32>, String> {
        let json = tree.encode().map_err(|e| e.to_string())?;

        let value: Value = serde_json::from_str(&json).map_err(|e| e.to_string())?;

        let mut out = vec![BOS_ID];

        self.emit(&value, &mut out, context, false)?;

        out.push(EOS_ID);

        self.check_syntax(&out)?;

        Ok(out)
    }

    /// Original literal-only encoding API.
    pub fn encode(&self, tree: &Tree) -> Result<Vec<u32>, String> {
        self.encode_inner(tree, None)
    }

    /// Encode matching Num::Const values as numerical references.
    pub fn encode_with_context(
        &self,
        tree: &Tree,
        context: &NumericContext,
    ) -> Result<Vec<u32>, String> {
        self.encode_inner(tree, Some(context))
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

    fn decode_inner(&self, ids: &[u32], context: Option<&NumericContext>) -> Result<Tree, String> {
        self.check_syntax(ids)?;

        let mut json = String::new();

        for &id in &ids[1..] {
            if id == EOS_ID {
                break;
            }

            let token = self
                .grammar
                .vocabulary
                .get_token(id)
                .ok_or("invalid symbol ID")?;

            if reference_index(token).is_some() {
                let context = context.ok_or("numerical reference requires source context")?;

                let value = context.resolve(token)?;

                json.push_str(&value.to_string());
            } else {
                json.push_str(token);
            }

            if json.len() > 1 << 20 {
                return Err("decoded tree too large".into());
            }
        }

        Tree::decode(&json).map_err(|e| e.to_string())
    }

    /// Original literal-only decoding API.
    pub fn decode(&self, ids: &[u32]) -> Result<Tree, String> {
        self.decode_inner(ids, None)
    }

    /// Resolve numerical references before final AST validation.
    pub fn decode_with_context(
        &self,
        ids: &[u32],
        context: &NumericContext,
    ) -> Result<Tree, String> {
        self.decode_inner(ids, Some(context))
    }

    /// The caller supplies the catalogue ID.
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::duel_effect::CardId;

    #[test]
    fn literal_roundtrip_is_preserved() {
        let codec = TreeTokenizer::new().unwrap();

        let tree = Tree::new(CardId(12345), vec![]);

        let ids = codec.encode(&tree).unwrap();

        let decoded = codec.decode(&ids).unwrap();

        assert_eq!(tree.encode().unwrap(), decoded.encode().unwrap());
    }

    #[test]
    fn reference_tokens_are_reserved() {
        let codec = TreeTokenizer::new().unwrap();

        for index in 0..MAX_NUMERIC_REFS {
            assert!(codec.id(&reference_token(index)).is_ok());
        }
    }

    #[test]
    fn structural_card_id_cannot_use_reference() {
        let codec = TreeTokenizer::new().unwrap();

        let (_, context) = NumericContext::extract("Draw 2 cards.");

        let mut cursor = codec.cursor().unwrap();

        for token in ["{", "\"card\"", ":"] {
            cursor.advance(codec.id(token).unwrap()).unwrap();
        }

        let reference = codec.id("<num_0>").unwrap();

        assert!(!cursor.allowed_with_context(&context).contains(&reference));

        assert!(cursor.advance(reference).is_err());
    }

    #[test]
    fn numerical_context_masks_missing_references() {
        let schema = serde_json::json!({
            "$defs": {},
            "type": "object",
            "properties": {
                "const": {
                    "type": "integer",
                    "format": "int32"
                }
            },
            "required": ["const"],
            "additionalProperties": false
        });

        let codec = TreeTokenizer {
            grammar: Grammar::from_schema(&schema).unwrap(),
        };

        let (_, context) = NumericContext::extract("Gain 9876 LP.");

        let mut cursor = codec.cursor().unwrap();

        for token in ["{", "\"const\"", ":"] {
            cursor.advance(codec.id(token).unwrap()).unwrap();
        }

        let available = cursor.allowed_with_context(&context);

        assert!(available.contains(&codec.id("<num_0>").unwrap()));

        assert!(!available.contains(&codec.id("<num_1>").unwrap()));

        cursor.advance(codec.id("<num_0>").unwrap()).unwrap();

        // A reference is a complete integer.
        assert!(!cursor.allowed().contains(&codec.id("1").unwrap()));

        cursor.advance(codec.id("}").unwrap()).unwrap();
        cursor.advance(EOS_ID).unwrap();

        assert!(cursor.finished());
    }
}

#[test]
fn signed_reference_tree_roundtrip() {
    let codec = TreeTokenizer::new().unwrap();

    let json = serde_json::json!({
        "version": 1,
        "card": 12345,
        "effects": [{
            "id": 1,
            "face": "spell",
            "origin": "standard",
            "damage": "excluded",
            "condition": "always",
            "mode": {
                "activate": [
                    "card",
                    "open",
                    "optional",
                    "normal",
                    [{
                        "target": [
                            1,
                            {
                                "choose": [
                                    "you",
                                    {
                                        "zone": [
                                            "opponent",
                                            "monster"
                                        ]
                                    },
                                    {"const": 3},
                                    {"const": 3}
                                ]
                            }
                        ]
                    }]
                ]
            },
            "limits": [],
            "body": {
                "do": {
                    "modify": [
                        {"bound": 1},
                        "atk",
                        "add",
                        {"const": -9876},
                        {
                            "until": "this_turn_end"
                        }
                    ]
                }
            }
        }]
    });

    let tree = Tree::decode(&json.to_string()).unwrap();

    let (_, context) = NumericContext::extract(
        "Target 3 monsters your opponent controls; \
         they lose 9876 ATK until the end of this turn.",
    );

    let ids = codec.encode_with_context(&tree, &context).unwrap();

    let direct_id = codec.id("<num_0>").unwrap();

    let negated_id = codec.id("<neg_num_1>").unwrap();

    assert!(ids.contains(&direct_id));
    assert!(ids.contains(&negated_id));

    // Every encoded token must be available under
    // the same constraints used during inference.
    let mut cursor = codec.cursor().unwrap();

    for &id in &ids[1..] {
        assert!(cursor.allowed_with_context(&context).contains(&id));

        cursor.advance(id).unwrap();
    }

    assert!(cursor.finished());

    let decoded = codec.decode_with_context(&ids, &context).unwrap();

    assert_eq!(tree.encode().unwrap(), decoded.encode().unwrap());

    // Reference sequences require source context.
    assert!(codec.decode(&ids).is_err());

    // Canonical literal encoding remains supported.
    let literal_ids = codec.encode(&tree).unwrap();

    assert!(!literal_ids.contains(&negated_id));

    assert_eq!(
        codec.decode(&literal_ids).unwrap().encode().unwrap(),
        tree.encode().unwrap()
    );
}
