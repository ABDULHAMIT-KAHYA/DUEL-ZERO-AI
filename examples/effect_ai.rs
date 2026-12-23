//! Runnable end-to-end prototype. Run from project root with --release.
use duel_zero_ai::{
    duel_ai::effect_parser::{
        dataset::{Dataset, Example},
        decoder::TreeTokenizer,
        inference::generate,
        model::{Config, Transformer},
        training::{load_checkpoint, mean_loss, save_checkpoint, train_epoch, Adam},
    },
    duel_effect::*,
};
use std::path::Path;

fn original_spell(id: u64, n: i32, draw: bool) -> Tree {
    let action = if draw {
        Action::Draw(Player::You, Num::Const(n))
    } else {
        Action::Recover(Player::You, Num::Const(n))
    };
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
            body: Step::Do(Box::new(action)),
        }],
    )
}
fn demo() -> Result<Dataset, String> {
    Dataset::new(vec![
        Example {
            text: "Draw one card.".into(),
            tree: original_spell(101, 1, true),
        },
        Example {
            text: "Draw two cards.".into(),
            tree: original_spell(102, 2, true),
        },
        Example {
            text: "Recover 100 life points.".into(),
            tree: original_spell(103, 100, false),
        },
        Example {
            text: "Recover 200 life points.".into(),
            tree: original_spell(104, 200, false),
        },
    ])
}
fn epochs(arg: Option<&String>, default: usize) -> Result<usize, String> {
    arg.map_or(Ok(default), |x| {
        x.parse::<usize>().map_err(|e| e.to_string())
    })
}
fn train(data: Dataset, path: &Path, count: usize, demo_mode: bool) -> Result<(), String> {
    if count == 0 {
        return Err("epochs must be positive".into());
    }
    let (train, heldout) = if demo_mode {
        (data, None)
    } else {
        let n = (data.examples.len() / 5).max(1);
        let (a, b) = data.split(n, 42)?;
        (a, Some(b))
    };
    train_splits(train, heldout, path, count, demo_mode)
}
fn train_splits(
    train: Dataset,
    heldout: Option<Dataset>,
    path: &Path,
    count: usize,
    demo_mode: bool,
) -> Result<(), String> {
    if count == 0 {
        return Err("epochs must be positive".into());
    }
    let input = train.fit_input(
        if demo_mode { 128 } else { 1000 },
        if demo_mode { 1 } else { 2 },
    );
    let output = TreeTokenizer::new()?;
    let mut config = Config::tiny(input.vocab_size(), output.vocab_size());
    if demo_mode {
        config.d_model = 32;
        config.d_ff = 64;
        config.heads = 4;
    }
    let training = train.encode(
        &input,
        &output,
        config.max_source_len,
        config.max_target_len,
    )?;
    let evaluation = heldout
        .as_ref()
        .map(|d| {
            d.encode(
                &input,
                &output,
                config.max_source_len,
                config.max_target_len,
            )
        })
        .transpose()?;
    let mut model = Transformer::new(config, 7)?;
    let mut adam = Adam::new(&model, if demo_mode { 0.005 } else { 0.001 }, 1.)?;
    println!(
        "Parameters: {}, input vocabulary: {}, output vocabulary: {}",
        model.parameter_count(),
        input.vocab_size(),
        output.vocab_size()
    );
    println!(
        "Training records: {}, initial loss: {:.5}",
        training.len(),
        mean_loss(&model, &training)?
    );
    for epoch in 0..count {
        let stats = train_epoch(
            &mut model,
            &mut adam,
            &training,
            if demo_mode { 4 } else { 2 },
            42 + epoch as u64,
        )?;
        if epoch == 0 || (epoch + 1) % 10 == 0 || epoch + 1 == count {
            print!(
                "Epoch {:>4} | teacher-forced loss {:.5}",
                epoch + 1,
                stats.mean_loss
            );
            if let Some(valid) = &evaluation {
                print!(" | held-out loss {:.5}", mean_loss(&model, valid)?);
            }
            println!();
        }
    }
    println!("Final training loss: {:.5}", mean_loss(&model, &training)?);
    save_checkpoint(path, &input, &output, &model, &adam, count as u64)?;
    let probe = heldout.as_ref().unwrap_or(&train);
    let mut correct = 0;
    let mut valid = 0;
    for example in probe.examples.iter().take(if demo_mode { 4 } else { 3 }) {
        match generate(
            &model,
            &input,
            &output,
            example.tree.card,
            &example.text,
            if demo_mode { 160 } else { 512 },
        ) {
            Ok(prediction) => {
                valid += 1;
                let exact = prediction.tree == example.tree;
                if exact {
                    correct += 1;
                }
                println!(
                    "Card {} | static validity: yes | exact tree: {exact}",
                    example.tree.card.0
                );
            }
            Err(e) => println!("Card {} | generation failed: {e}", example.tree.card.0),
        }
    }
    println!("Generated {valid} statically valid programs; {correct} exact matches.");
    if demo_mode {
        println!("Demo used its own training examples. This is an overfitting check, not generalization evidence.");
    }
    println!("Saved {}", path.display());
    Ok(())
}
fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str){
        Some("demo")=>train(demo()?,Path::new(args.get(1).ok_or("provide a new checkpoint path")?),epochs(args.get(2),200)?,true),
        Some("train")=>train(Dataset::load_jsonl(Path::new(args.get(1).ok_or("provide reviewed JSONL dataset")?))?,Path::new(args.get(2).ok_or("provide a new checkpoint path")?),epochs(args.get(3),20)?,false),
        Some("train-splits")=>{
            let dir=Path::new(args.get(1).ok_or("provide exported dataset directory")?);
            let manifest: duel_zero_ai::duel_ai::extraction::Manifest=serde_json::from_str(&std::fs::read_to_string(dir.join("manifest.json")).map_err(|e|e.to_string())?).map_err(|e|e.to_string())?;
            if manifest.schema_version!=VERSION {return Err("dataset schema version mismatch".into());}
            let train_set=Dataset::load_jsonl(&dir.join("train.jsonl"))?;
            let validation=Dataset::load_jsonl(&dir.join("validation.jsonl"))?;
            if manifest.train!=train_set.examples.len() || manifest.validation!=validation.examples.len() {return Err("dataset counts do not match manifest".into());}
            let training_ids:std::collections::BTreeSet<_>=train_set.examples.iter().map(|e|e.tree.card.0).collect();
            if validation.examples.iter().any(|e|training_ids.contains(&e.tree.card.0)) {return Err("card ID overlap across splits".into());}
            train_splits(train_set,Some(validation),Path::new(args.get(2).ok_or("provide checkpoint path")?),epochs(args.get(3),20)?,false)
        }
        Some("research-fixtures")=>{
            println!("WARNING: Original fixture trees are provisional research labels. Results are not authoritative card translations.");
            train(Dataset::load_fixtures(Path::new("fixtures"),Path::new("src/duel_data/card_data_json"))?,Path::new(args.get(1).ok_or("provide a new checkpoint path")?),epochs(args.get(2),10)?,false)
        }
        Some("predict")=>{
            let saved=load_checkpoint(Path::new(args.get(1).ok_or("provide checkpoint path")?))?;
            let id=args.get(2).ok_or("provide card ID")?.parse::<u64>().map_err(|e|e.to_string())?;
            let text=args.get(3).ok_or("provide quoted description")?;
            let budget=epochs(args.get(4),512)?;
            let prediction=generate(&saved.model,&saved.input,&saved.output,CardId(id),text,budget)?;
            println!("{}",serde_json::to_string_pretty(&prediction.tree).map_err(|e|e.to_string())?);Ok(())
        }
        _=>Err("Usage: effect_ai demo CHECKPOINT [EPOCHS] | train REVIEWED.jsonl CHECKPOINT [EPOCHS] | train-splits DATASET_DIR CHECKPOINT [EPOCHS] | research-fixtures CHECKPOINT [EPOCHS] | predict CHECKPOINT CARD_ID \"description\" [MAX_TOKENS]".into())
    }
}
