//! Run from project root. No network unless explicitly using teacher-http.
use duel_zero_ai::{duel_ai::extraction::*, duel_effect::Tree};
use std::{
    collections::BTreeMap,
    fs,
    io::{BufRead, BufReader},
    path::Path,
};

fn arg(args: &[String], i: usize) -> Result<&str> {
    Ok(args.get(i).ok_or("missing argument; run with help")?)
}
fn number(args: &[String], i: usize) -> Result<u64> {
    Ok(arg(args, i)?.parse()?)
}
fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().is_none_or(|s| s == "help" || s == "--help") {
        println!("Usage: extract_effects CARDS_DIR STATE_DIR COMMAND [ARGS]\nscan FIXTURES_DIR|- [--retry]\nstatus\nqueue OUTPUT.jsonl [pending|unsupported|rejected|all]\nshow CARD_ID\napprove CARD_ID REVISION REVIEWER NOTE [CORRECTED_TREE.json]\nreject CARD_ID REVISION REVIEWER NOTE\nteacher-requests OUTPUT.jsonl LIMIT\nteacher-prompt OUTPUT.txt\nteacher-import RESPONSES.jsonl\nteacher-http ENDPOINT MODEL LIMIT --allow-network\nexport NEW_DIR [SEED]");
        return Ok(());
    }
    let db = load_cards(Path::new(arg(&args, 0)?))?;
    let mut store = Store::open(Path::new(arg(&args, 1)?))?;
    let command = arg(&args, 2)?;
    match command {
        "scan" => {
            let fixtures = if arg(&args, 3)? == "-" {
                BTreeMap::new()
            } else {
                load_fixtures(Path::new(arg(&args, 3)?))?
            };
            println!(
                "checkpointed {} new/retried cards",
                store.populate(&db, &fixtures, args.get(4).is_some_and(|s| s == "--retry"))?
            );
            println!("{}", serde_json::to_string_pretty(&counts(&store, &db))?);
        }
        "status" => println!("{}", serde_json::to_string_pretty(&counts(&store, &db))?),
        "queue" => {
            let filter = match args.get(4).map(String::as_str).unwrap_or("pending") {
                "pending" => Some(Status::Pending),
                "unsupported" => Some(Status::Unsupported),
                "rejected" => Some(Status::Rejected),
                "all" => None,
                _ => return Err("unknown queue status".into()),
            };
            write_jsonl(
                Path::new(arg(&args, 3)?),
                review_queue(&store, &db)
                    .into_iter()
                    .filter(|e| filter.as_ref().is_none_or(|f| *f == e.status)),
            )?;
        }
        "show" => {
            let id = number(&args, 3)?;
            println!(
                "{}",
                serde_json::to_string_pretty(store.get(id).ok_or("unknown card")?)?
            );
        }
        "approve" | "reject" => {
            let card = db.get(&number(&args, 3)?).ok_or("unknown card ID")?;
            let rev = number(&args, 4)?;
            let reviewer = arg(&args, 5)?;
            let note = arg(&args, 6)?;
            if command == "approve" {
                let tree = args
                    .get(7)
                    .map(|p| -> Result<Tree> { Ok(Tree::decode(&fs::read_to_string(p)?)?) })
                    .transpose()?;
                store.approve(card, rev, tree, reviewer, note)?;
            } else {
                store.reject(card, rev, reviewer, note)?;
            }
        }
        "teacher-requests" => write_jsonl(
            Path::new(arg(&args, 3)?),
            requests(&store, &db, number(&args, 4)?.try_into()?),
        )?,
        "teacher-prompt" => {
            use std::io::Write;
            let mut file = fs::OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(arg(&args, 3)?)?;
            file.write_all(system_prompt(&fs::read_to_string("docs/grammar.md")?)?.as_bytes())?;
        }
        "teacher-import" => {
            let file = fs::File::open(arg(&args, 3)?)?;
            let mut failures = 0;
            for (i, line) in BufReader::new(file).lines().enumerate() {
                let line = line?;
                if line.trim().is_empty() {
                    continue;
                }
                let result = serde_json::from_str(&line)
                    .map_err(Into::into)
                    .and_then(|response| import_response(&mut store, &db, response));
                match result {
                    Ok(true) => println!("line {}: pending review", i + 1),
                    Ok(false) => println!("line {}: unsupported", i + 1),
                    Err(e) => {
                        failures += 1;
                        eprintln!("line {}: {e}", i + 1);
                    }
                }
            }
            if failures > 0 {
                return Err(format!("{failures} responses not imported").into());
            }
        }
        "teacher-http" => {
            if args.len() != 7 || arg(&args, 6)? != "--allow-network" {
                return Err(
                    "explicit --allow-network required; remote requests may incur charges".into(),
                );
            }
            let limit: usize = number(&args, 5)?.try_into()?;
            if !(1..=100).contains(&limit) {
                return Err("limit must be 1..=100".into());
            }
            let teacher = HttpTeacher::new(
                arg(&args, 3)?,
                arg(&args, 4)?,
                std::env::var("DUELZERO_TEACHER_TOKEN").ok(),
                Path::new("docs/grammar.md"),
                true,
            )?;
            for req in requests(&store, &db, limit) {
                let id = req.card.id;
                let response = teacher.generate(req)?;
                let pending = import_response(&mut store, &db, response)?;
                println!(
                    "card {id}: {}",
                    if pending {
                        "pending review"
                    } else {
                        "unsupported"
                    }
                );
            }
        }
        "export" => {
            let manifest = export(
                &store,
                &db,
                Path::new(arg(&args, 3)?),
                args.get(4).map(|s| s.parse()).transpose()?.unwrap_or(42),
            )?;
            println!("{}", serde_json::to_string_pretty(&manifest)?);
            if manifest.train == 0 || manifest.validation == 0 || manifest.test == 0 {
                eprintln!("Warning: at least one split is empty; approve more cards before training/evaluating.");
            }
        }
        _ => return Err("unknown command; run help".into()),
    }
    Ok(())
}
