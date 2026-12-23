# Duel Zero AI · Effect Tree v1

This Rust crate describes card mechanics as typed data. It includes a working compiler-checked language definition, static validation, a visitor, JSON interchange and catalogue lookup. It does not translate English, play a duel or train a model.

## Start here

Use Rust 1.88 or newer and run from the extracted project root. The first build downloads dependencies from crates.io. No card download is required.

```sh
cargo test --locked
cargo run --locked
cargo run --example build
cargo run --example inspect -- fixtures/05-6351147.json
cargo doc --no-deps --open
```

The default binary still loads 14,735 records. The build example constructs an original pay-and-draw effect. The inspect example visits Transaction Rollback and prints setup separately from resolution. Read [the language guide](docs/grammar.md) alongside [the card study](docs/cards.md). The [wire schema](docs/schema.json) is generated, and [verification notes](docs/verification.md) record the checks performed.

## Architecture and changes

The supplied archive started at src and lacked Cargo.toml, Cargo.lock and a library root. The original main loaded raw records, and the converter, AI modules, effect files and parts of the runtime were empty. Card already had a u32 definition ID, RawCard a u64 ID, and CardState separate u64 instance and definition IDs. Pendulum text was stored separately in the monster data. The program uses u64 definition IDs and separate face tags. This avoids rewriting records, truncating IDs or baking mutable instance IDs into training data.

| File | Responsibility |
|---|---|
| Cargo.toml and Cargo.lock | Reconstructed package duel_zero_ai, edition 2021. Original imports require Serde, serde_json, thiserror and blocking reqwest. Schemars provides the wire schema. |
| src/lib.rs and src/duel_effect/mod.rs | Public API and VERSION. The original nine empty sibling placeholders were consolidated into the modules below. |
| src/duel_effect/grammar.rs | Root structures, ID newtypes, recursive enums and typed traversal. The grammar macro emits a visitor match from the same declarations as the enums. Named arguments in the table explain tuple position. |
| src/duel_effect/validate.rs | Static checks with effect ID, one-based preorder position and first reason. Setup and body share typed bindings. Independent siblings and nested blocks have isolated environments. |
| src/duel_effect/codec.rs | Strict JSON boundary, size and structural depth checks, canonical serialization and schema export. |
| src/duel_effect/catalog.rs | Validated ordered lookup with duplicate detection. The catalogue is immutable after construction. |
| src/main.rs and src/effect_lookup.rs | One new module declaration and a bridge for RawCard and Card. Both expose program(&catalog). Existing loader behavior is unchanged. |
| examples, tests, fixtures and docs | Construction, inspection, schema generator, negative tests, card cases and reference material. |

### Lookup and inspection

```rust
use duel_zero_ai::duel_effect::{CardId, Catalog, Tree};
let program = Tree::decode(include_str!("../fixtures/05-6351147.json"))?;
let catalog = Catalog::build([program])?;
let effects = &catalog.get(CardId(6351147)).unwrap().effects;
assert_eq!(effects.len(), 2);
```

This snippet assumes a source file under examples and a function returning Result with a boxed error. The binary bridge supports raw.program(&catalog) after loading the record. A runtime starting from CardState must use card_id, never instance_id. Keep a separate mapping from runtime occurrences to definitions. No fixtures are installed automatically.

Tree::visit calls enter before children and exit afterwards. Within each effect the order is face, origin, damage, condition, mode including setup, limits, body. Primitive values and IDs appear on parent nodes. A visitor sees both arms of every branch. A search index can therefore report potential actions without treating each as guaranteed.

### Decisions and trade-offs

The separate wire enums keep the AST independent of the existing private binary modules. Race and Attribute mirror those domains and should be reconciled if the card types become a shared library. Recursive Box edges give finite Rust types. Vectors express repetitions and tuple variants fix arity. The declaration macro reduces visitor drift at the cost of a little Rust macro syntax. Dynamic identifiers remain data. One Move carries a reason instead of requiring an action per destination and per card. Specific mechanics such as replacement, copy preparation and player obligations remain distinct because flattening them changes timing or what can respond.

## Future parser integration

1. Pin VERSION, the schema, the card text revision and the registry mapping together. Match input to the catalogue ID and preserve Pendulum text boundaries.
2. Start from Tree. Follow schema references recursively. For a oneOf, permit a variant only in its expected type. Use prefixItems for argument order. Close a tuple after its final argument. Keep integer data separate from constructor names. Preserve unsigned 64-bit values losslessly.
3. Track slot types, local references and nested scopes while generating. Emit stable IDs in order of introduction. Use declaration order for object fields and keep source order for effects. Use Tree::decode followed by Tree::encode for a canonical target.
4. On failure record the input, schema version and diagnostic outside the tree. If the language lacks a mechanic, mark the example unsupported outside the training set. Never encode a partial translation as an empty program. The 30 fixtures are design probes and require editorial and ruling review before training.

## Extension procedure

First try composing existing operators. For genuinely new semantics, write a positive case and an invalid counterexample. Add the variant in the grammar table with typed arguments, using Box on a recursive cycle. Document timing, output, failure and scope. Update validation and relevant visitor clients. Add tests under tests/programs.rs. Regenerate with the command below, then run the test suite.

```sh
cargo run --quiet --example schema > docs/schema.json
cargo test --locked
```

Before publishing incompatible syntax or meaning, increment VERSION, preserve the old schema and write an explicit migration. Readers currently accept only v1. Even additive variants require version coordination because old readers reject unknown tags.

## Known limits

- Static validation covers types, common shape errors, local references, binding order, some quantities, procedure references and selected mode constraints. It cannot prove satisfiability or legal play. Cross-card copies, indirect cycles, event availability, player cardinality, target continuity, full cost legality, material combinations and registry membership require further checks.
- The AST has no scheduler, priority system, simultaneous trigger ordering, replacement arbitration, stat layering engine, visibility enforcement, replay log or material solver. The runtime must supply them. Arbitrary chain editing, column geometry beyond the listed relations, complex multi-zone placement, general loops, unrestricted text substitution and exotic victory comparisons remain unsupported.
- The fixture registry is illustrative. The local catalogue lacks validated programs for the rest of the card pool. There is no fallback interpreter or English instruction node. See the case notes for approximations, especially Last Turn and copied effects.
- JSON input is limited to 1 MiB and 48 nested containers. Static validation reports over 16,384 visited nodes. In-memory constructors assume trusted, reasonably sized Rust values. Externally generated inputs must go through decode. These are transport and implementation limits, independent of game rules.
