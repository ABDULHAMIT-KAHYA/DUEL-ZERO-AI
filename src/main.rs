#![allow(dead_code)]
#![allow(unused_imports)]
#![allow(unused_variables)]

use std::result;
mod duel_card;
mod duel_data;
mod duel_error;
mod duel_state;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if !args.is_empty() {
        if let Err(error) = duel_zero_ai::duel_ai::local::run(&args) {
            eprintln!("DuelZero AI: {error}");
            std::process::exit(1);
        }
        return;
    }
    println!("DUEL ZERO AI");

    // duel_data::downloader::download_cards();
    // duel_data::loader::load_card(483);
    // duel_data::loader::load_all_cards();
    // let result = duel_data::loader::check_if_card_exists(483);
    match duel_data::loader::load_all_cards() {
        Ok(cards) => println!("Loaded {} cards", cards.len()),
        Err(error) => eprintln!("Loading failed: {error}"),
    }
}

mod effect_lookup;
