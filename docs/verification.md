# Verification

Linux x86-64, rustc 1.88.0. The reconstructed manifest compiled the original code and all 31 original tests passed before adding the library.

| Check | Result |
|---|---|
| cargo check --locked --all-targets | Passed |
| cargo test --locked | 43 passed, comprising 31 existing, one catalogue bridge test and 11 integration tests |
| cargo run --locked | Loaded all 14,735 local cards |
| cargo run --example build and inspect | Both passed, with the latter using case 05 |
| cargo clippy --locked --lib --examples -- -D warnings | Passed |
| cargo clippy --all-targets --locked | Completed with 16 warnings in original card, downloader and state files, duplicated in the binary test target |
| rustfmt --edition 2021 --check src/lib.rs src/effect_lookup.rs examples/*.rs tests/*.rs | Passed, including library submodules |
| cargo fmt --check | Reports legacy formatting differences. No blanket reformat was applied. |
| cargo doc --no-deps --locked with warnings denied | Passed |
| Schema regeneration | Byte-for-byte match after regeneration |
| JSON Schema Draft 2020-12 | External Python jsonschema check of schema and all 30 fixtures passed |

The 30 different catalogue IDs cover 73 effect entries. The tests verify deterministic JSON round trips, typed node presence per case, catalogue correspondence, selected phase and setup distinctions, negative cases, lexical isolation and schema consistency. These checks do not establish duel outcomes or complete card translations. No AI, external duel service account or online card refresh was used by the test suite.
