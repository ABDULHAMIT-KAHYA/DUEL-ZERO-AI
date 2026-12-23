//! Run with cargo run --example inspect -- fixtures/05-6351147.json
use duel_zero_ai::duel_effect::*;
struct Inspect;
impl Visitor<'_> for Inspect {
    fn enter(&mut self, node: Node<'_>) {
        match node {
            Node::Effect(e) => println!("Effect {} ({:?})", e.id.0, e.face),
            Node::Setup(s) => println!("  Activation step {s:?}"),
            Node::Action(a) => println!("  Operation {a:?}"),
            _ => (),
        }
    }
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("provide a JSON file")?;
    let tree = Tree::decode(&std::fs::read_to_string(path)?)?;
    tree.visit(&mut Inspect);
    Ok(())
}
