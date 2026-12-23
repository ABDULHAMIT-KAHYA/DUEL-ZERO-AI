use super::*;
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Invalid(#[from] Invalid),
    #[error("program exceeds 1 MiB")]
    TooLarge,
    #[error("more than 48 nested containers")]
    Depth,
    #[error("noncanonical node shape")]
    Shape,
}
const MAX: usize = 1 << 20;
// Bound structural depth before recursively deserializing Rust enums.
fn check_input(s: &str) -> Result<(), Error> {
    if s.len() > MAX {
        return Err(Error::TooLarge);
    }
    let mut depth = 0usize;
    let mut quoted = false;
    let mut escape = false;
    for b in s.bytes() {
        if escape {
            escape = false;
            continue;
        }
        match b {
            b'\\' if quoted => escape = true,
            b'"' => quoted = !quoted,
            b'{' | b'[' if !quoted => {
                depth += 1;
                if depth > 48 {
                    return Err(Error::Depth);
                }
            }
            b'}' | b']' if !quoted => depth = depth.saturating_sub(1),
            _ => (),
        }
    }
    Ok(())
}
impl Tree {
    /// Accept object key reordering and whitespace, but reject alternate enum forms.
    pub fn decode(input: &str) -> Result<Self, Error> {
        check_input(input)?;
        let tree: Self = serde_json::from_str(input)?;
        tree.validate()?;
        if serde_json::to_value(&tree)? != serde_json::from_str::<serde_json::Value>(input)? {
            return Err(Error::Shape);
        }
        Ok(tree)
    }
    // Check decoder depth.
    pub fn encode(&self) -> Result<String, Error> {
        self.validate()?;
        let json = serde_json::to_string(self)?;
        check_input(&json)?;

        Ok(json)
    }
    pub fn schema() -> schemars::Schema {
        let mut schema = schemars::schema_for!(Tree);
        schema.ensure_object()["properties"]["version"]["const"] = VERSION.into();
        schema
    }
}
