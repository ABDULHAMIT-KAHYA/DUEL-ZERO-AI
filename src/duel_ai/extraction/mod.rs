//! Offline-first card-program candidate generation and explicit semantic approval.
mod cards;
mod export;
mod rules;
mod state;
mod teacher;
pub use cards::*;
pub use export::*;
pub use rules::*;
pub use state::*;
pub use teacher::*;
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
