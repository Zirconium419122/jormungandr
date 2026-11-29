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
    nmp_offset: i32 = 117, 100, 200;
    nmp_margin_per_depth: i32 = 15, 10, 20;
    nmp_reduction_base: i32 = 4, 2, 6;
    nmp_reduction_depth_div: i32 = 5, 2, 8;
    nmp_eval_divisor: i32 = 244, 100, 400;

    rfp_margin: i32 = 94, 50, 150;

    razoring_margin_per_depth: i32 = 145, 100, 400;

    lmr_base_reduction: i32 = 92, 50, 150;
    lmr_reduction_divisor: i32 = 215, 100, 400;
    lmr_bad_history_threshold: i32 = -1421, -6000, -1;

    futility_margin: i32 = 168, 100, 200;
}
