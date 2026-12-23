use duel_zero_ai::duel_effect::Tree;
fn main() {
    println!("{}", serde_json::to_string_pretty(&Tree::schema()).unwrap());
}
