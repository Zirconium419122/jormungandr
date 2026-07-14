#[cfg(feature = "spsa")]
use chessframe::uci::{OptionType, UciOption};

pub struct EngineConfig {
    pub hash_size_mb: usize,
    pub _threads: usize,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            hash_size_mb: 256,
            _threads: 1,
        }
    }
}

pub const PARAMS: &SearchParams = unsafe { &*(&raw const SEARCH_PARAMS) };

macro_rules! search_params {
    ($($name:ident: $type:ident = $default:expr, $min:expr, $max:expr;)*) => {
        pub struct SearchParams {
            $($name: $type,)*
        }

        pub static mut SEARCH_PARAMS: SearchParams = SearchParams {
            $($name: $default,)*
        };

        impl SearchParams {
            $(
                pub fn $name(&self) -> $type {
                    self.$name
                }
            )*

            #[cfg(feature = "spsa")]
            pub fn set(&self, name: &str, value: &str) {
                match name {
                    $(stringify!($name) => unsafe { SEARCH_PARAMS.$name = value.parse().unwrap() },)*
                    _ => panic!("Unknown option: {}", name),
                }
            }

            #[cfg(feature = "spsa")]
            pub fn print_options(&self) {
                $(
                    println!("{}", UciOption {
                        name: stringify!($name).to_string(),
                        option_type: OptionType::Spin,
                        default: Some(stringify!($default).to_string()),
                        min: Some($min),
                        max: Some($max),
                        ..Default::default()
                    });
                )*
            }
        }
    };
}

search_params! {
    nmp_offset: i32 = 135, 100, 200;
    nmp_margin_per_depth: i32 = 15, 10, 20;
    rfp_max_depth: u8 = 8, 5, 10;
    rfp_margin: i32 = 75, 50, 150;
    futility_margin: i32 = 170, 100, 200;
}
