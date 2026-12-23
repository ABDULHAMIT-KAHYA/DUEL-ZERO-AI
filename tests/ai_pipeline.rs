use duel_zero_ai::{
    duel_ai::effect_parser::{
        bpe::BpeTokenizer,
        dataset::{Batch, Dataset, Example},
        decoder::TreeTokenizer,
        inference::generate,
        model::{Config, Transformer},
        training::{load_checkpoint, mean_loss, save_checkpoint, train_epoch, Adam},
        vocabulary::{BOS_ID, EOS_ID, PAD_ID},
    },
    duel_effect::*,
};
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
};

fn spell(id: u64, n: i32) -> Tree {
    Tree::new(
        CardId(id),
        vec![Effect {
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
                vec![],
            ),
            limits: vec![],
            body: Step::Do(Box::new(Action::Draw(Player::You, Num::Const(n)))),
        }],
    )
}
fn tiny_dataset() -> Dataset {
    Dataset::new(vec![
        Example {
            text: "Draw one card.".into(),
            tree: spell(101, 1),
        },
        Example {
            text: "Draw two cards.".into(),
            tree: spell(102, 2),
        },
    ])
    .unwrap()
}
#[test]
fn all_existing_trees_round_trip_and_follow_grammar() {
    let codec = TreeTokenizer::new().unwrap();
    let mut count = 0;
    for file in fs::read_dir("fixtures").unwrap() {
        let file = file.unwrap();
        if file.path().extension().is_none_or(|e| e != "json") {
            continue;
        }
        let tree = Tree::decode(&fs::read_to_string(file.path()).unwrap()).unwrap();
        let ids = codec
            .encode(&tree)
            .unwrap_or_else(|e| panic!("{}: {e}", file.path().display()));
        assert_eq!(codec.decode(&ids).unwrap(), tree);
        assert_eq!(
            codec.card_prefix(tree.card.0).unwrap(),
            ids[..codec.card_prefix(tree.card.0).unwrap().len()]
        );
        count += 1;
    }
    assert_eq!(count, 30);
}
#[test]
fn grammar_rejects_illegal_tokens_and_incomplete_output() {
    let codec = TreeTokenizer::new().unwrap();
    let mut ids = codec.encode(&spell(1, 2)).unwrap();
    assert!(codec.decode(&[BOS_ID, EOS_ID]).is_err());
    assert!(codec.decode(&[BOS_ID, 3, EOS_ID]).is_err());
    ids.pop();
    assert!(codec.decode(&ids).is_err());
    ids.extend([EOS_ID, PAD_ID]);
    assert!(codec.decode(&ids).is_ok());
    ids.push(BOS_ID);
    assert!(codec.decode(&ids).is_err());
    // u64 identity is digit-tokenized, so large IDs never become unknown words.
    assert_eq!(
        codec
            .decode(&codec.encode(&spell(u64::MAX, 2)).unwrap())
            .unwrap()
            .card,
        CardId(u64::MAX)
    );
}
#[test]
fn dataset_split_fit_and_batch() {
    let data = tiny_dataset();
    let (train, val) = data.split(1, 7).unwrap();
    assert_ne!(train.examples[0].tree.card, val.examples[0].tree.card);
    let input = train.fit_input(10, 1);
    let codec = TreeTokenizer::new().unwrap();
    let a = train.encode(&input, &codec, 512, 2048).unwrap();
    let b = val.encode(&input, &codec, 512, 2048).unwrap();
    let batch = Batch::new(&[a[0].clone(), b[0].clone()]).unwrap();
    assert_eq!(batch.source[0].len(), batch.source[1].len());
    assert_eq!(batch.target[0].len(), batch.target[1].len());
    assert!(train.encode(&input, &codec, 1, 2048).is_err());
}
#[test]
fn transformer_causal_and_padding_masks() {
    let model = Transformer::new(Config::tiny(16, 20), 9).unwrap();
    let a = model.logits(&[BOS_ID, 4, EOS_ID], &[BOS_ID, 5, 6]).unwrap();
    let b = model
        .logits(&[BOS_ID, 4, EOS_ID, PAD_ID], &[BOS_ID, 5, 7])
        .unwrap();
    for i in 0..2 {
        for j in 0..20 {
            assert!((a[(i, j)] - b[(i, j)]).abs() < 1e-5);
        }
    }
}
#[test]
fn tiny_training_and_checkpoint() {
    let data = tiny_dataset();
    let input = data.fit_input(10, 1);
    let output = TreeTokenizer::new().unwrap();
    let encoded = data.encode(&input, &output, 512, 2048).unwrap();
    let mut model =
        Transformer::new(Config::tiny(input.vocab_size(), output.vocab_size()), 42).unwrap();
    let mut adam = Adam::new(&model, 0.01, 1.).unwrap();
    let before = mean_loss(&model, &encoded).unwrap();
    for epoch in 0..10 {
        train_epoch(&mut model, &mut adam, &encoded, 2, epoch).unwrap();
    }
    let after = mean_loss(&model, &encoded).unwrap();
    assert!(after < before * 0.9, "loss {before} -> {after}");
    let p = temporary_path();
    save_checkpoint(&p, &input, &output, &model, &adam, 10).unwrap();
    assert!(save_checkpoint(&p, &input, &output, &model, &adam, 10).is_err());
    let saved = load_checkpoint(&p).unwrap();
    fs::remove_file(&p).unwrap();
    assert_eq!(saved.completed_epochs, 10);
    assert_eq!(saved.optimizer.steps(), 10);
    assert_eq!(
        saved.input.encode("Draw one card."),
        input.encode("Draw one card.")
    );
    let a = model
        .logits(&encoded[0].source, &encoded[0].target[..10])
        .unwrap();
    let b = saved
        .model
        .logits(&encoded[0].source, &encoded[0].target[..10])
        .unwrap();
    assert_eq!(a, b);
    assert!(generate(
        &saved.model,
        &saved.input,
        &saved.output,
        CardId(101),
        "Draw one card.",
        1
    )
    .is_err());
}
#[test]
fn bpe_is_deterministic() {
    let mut a = BpeTokenizer::new();
    let mut b = BpeTokenizer::new();
    a.fit(&["car cat", "dog"], 10, 1);
    b.fit(&["dog", "cat car"], 10, 1);
    assert_eq!(a.state().tokens, b.state().tokens);
    assert_eq!(a.merges(), b.merges());
}
fn temporary_path() -> PathBuf {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    std::env::temp_dir().join(format!(
        "duelzero-ai-{}-{}.json",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ))
}

#[test]
fn model_gradients_match_numerical_check() {
    let mut c = Config::tiny(12, 13);
    c.d_model = 8;
    c.d_ff = 12;
    let model = Transformer::new(c, 19).unwrap();
    let source = [BOS_ID, 4, 5, EOS_ID];
    let target = [BOS_ID, 8, 9, EOS_ID];
    let (_, grads) = model.loss_and_gradients(&source, &target).unwrap();
    for name in [
        "source_embed.table",
        "encoder.0.self.q.weight",
        "decoder.0.cross.k.weight",
        "decoder.0.norm2.gamma",
        "projection.weight",
    ] {
        let i = model
            .parameters()
            .iter()
            .position(|p| p.name == name)
            .unwrap();
        let (j, &analytical) = grads[i]
            .values()
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
            .unwrap();
        let epsilon = 0.001;
        let evaluate = |delta| {
            let mut state = model.state();
            state.parameters[i].value.values_mut()[j] += delta;
            Transformer::from_state(state)
                .unwrap()
                .loss(&source, &target)
                .unwrap()
        };
        let numerical = (evaluate(epsilon) - evaluate(-epsilon)) / (2.0 * epsilon);
        assert!(analytical.abs() > 1e-7, "missing gradient {name}");
        assert!(
            (analytical - numerical).abs() < 0.003 + 0.02 * analytical.abs(),
            "{name}: {analytical} vs {numerical}"
        );
    }
}

#[test]
fn original_fixture_dataset_loads_and_encodes() {
    let data = Dataset::load_fixtures(
        std::path::Path::new("fixtures"),
        std::path::Path::new("src/duel_data/card_data_json"),
    )
    .unwrap();
    assert_eq!(data.examples.len(), 30);
    let (train, held_out) = data.split(6, 42).unwrap();
    let input = train.fit_input(100, 2);
    let output = TreeTokenizer::new().unwrap();
    let a = train.encode(&input, &output, 4096, 4096).unwrap();
    let b = held_out.encode(&input, &output, 4096, 4096).unwrap();
    assert_eq!(a.len(), 24);
    assert_eq!(b.len(), 6);
}
