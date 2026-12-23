use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct RawCard {
    pub id: u64,
    pub name: String,

    #[serde(rename = "type")]
    pub card_type: String,

    #[serde(rename = "frameType")]
    pub frame_type: String,

    #[serde(rename = "humanReadableCardType")]
    pub human_readable_card_type: Option<String>,

    pub desc: String,
    pub race: String,
    pub archetype: Option<String>,
    pub typeline: Option<Vec<String>>,

    // Monster stats
    pub atk: Option<i32>,
    pub def: Option<i32>,
    pub level: Option<u8>,
    pub attribute: Option<String>,

    // Pendulum
    pub scale: Option<u8>,

    // Link
    pub linkval: Option<u8>,
    pub linkmarkers: Option<Vec<String>>,

    // Banlist
    pub banlist_info: Option<RawBanlist>,

    // Metadata
    pub card_images: Vec<RawCardImage>,
    pub card_prices: Vec<RawCardPrice>,
    pub card_sets: Option<Vec<RawCardSet>>,
    pub ygoprodeck_url: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RawBanlist {
    pub ban_tcg: Option<String>,
    pub ban_ocg: Option<String>,
    pub ban_goat: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RawCardImage {
    pub id: u64,
    pub image_url: String,
    pub image_url_small: String,
    pub image_url_cropped: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RawCardPrice {
    pub cardmarket_price: String,
    pub tcgplayer_price: String,
    pub ebay_price: String,
    pub amazon_price: String,
    pub coolstuffinc_price: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RawCardSet {
    pub set_name: String,
    pub set_code: String,
    pub set_rarity: String,
    pub set_rarity_code: String,
    pub set_price: String,
}
