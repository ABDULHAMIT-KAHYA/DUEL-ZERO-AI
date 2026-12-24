use crate::duel_ai::effect_parser::model::Config;
/// Presets deliberately fit the original CPU reference implementation's 10M guard.
/// Increase only after benchmarking local memory and speed.
pub fn model(preset: &str, source: usize, target: usize) -> Result<Config, String> {
    let mut c = Config::tiny(source, target);
    let (d, heads, ff, depth) = match preset {
        "tiny" => (16, 2, 32, 1),
        "compact" => (32, 4, 96, 2),
        "small" => (64, 4, 192, 3),
        "medium" => (128, 4, 384, 4),
        _ => return Err("preset must be tiny, compact, small, or medium".into()),
    };
    c.d_model = d;
    c.heads = heads;
    c.d_ff = ff;
    c.encoder_layers = depth;
    c.decoder_layers = depth;
    c.validate()?;
    Ok(c)
}
