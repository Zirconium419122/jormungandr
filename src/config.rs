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

    futility_margin: i32 = 168, 100, 200;
}

#[cfg(feature = "tune")]
pub mod param {
    use crate::eval::*;

    pub const PIECE_VALUE_INDEX: usize = 0;

    pub const DOUBLED_PAWN_1_INDEX: usize = PIECE_VALUE_INDEX + PIECE_VALUES.len();
    pub const DOUBLED_PAWN_2_INDEX: usize = DOUBLED_PAWN_1_INDEX + 1;

    pub const ISOLATED_PAWN_INDEX: usize = DOUBLED_PAWN_2_INDEX + 1;

    pub const PAWN_PASSED_INDEX: usize = ISOLATED_PAWN_INDEX + 1;

    pub const BISHOP_PAIR_INDEX: usize = PAWN_PASSED_INDEX + PAWN_PASSED.len();

    pub const ROOK_OPEN_FILE_INDEX: usize = BISHOP_PAIR_INDEX + 1;
    pub const ROOK_HALF_OPEN_FILE_INDEX: usize = ROOK_OPEN_FILE_INDEX + 1;

    pub const KING_NO_SHIELD_INDEX: usize = ROOK_HALF_OPEN_FILE_INDEX + 1;
    pub const KING_OPEN_FILE_INDEX: usize = KING_NO_SHIELD_INDEX + 1;
    pub const KING_OPEN_FILE_MAJOR_INDEX: usize = KING_OPEN_FILE_INDEX + 1;
    pub const KING_HALF_OPEN_FILE_INDEX: usize = KING_OPEN_FILE_MAJOR_INDEX + 1;
    pub const KING_HALF_OPEN_FILE_MAJOR_INDEX: usize = KING_HALF_OPEN_FILE_INDEX + 1;

    pub const TEMPO_INDEX: usize = KING_HALF_OPEN_FILE_MAJOR_INDEX + 1;

    pub const KNIGHT_MOBILITY_INDEX: usize = TEMPO_INDEX + 1;
    pub const BISHOP_MOBILITY_INDEX: usize = KNIGHT_MOBILITY_INDEX + KNIGHT_MOBILITY.len();
    pub const ROOK_MOBILITY_INDEX: usize = BISHOP_MOBILITY_INDEX + BISHOP_MOBILITY.len();
    pub const QUEEN_MOBILITY_INDEX: usize = ROOK_MOBILITY_INDEX + ROOK_MOBILITY.len();

    pub const PSQT_INDEX: usize = QUEEN_MOBILITY_INDEX + QUEEN_MOBILITY.len();
    pub const PSQT_COUNT: usize = 6 * 64;

    pub const COUNT: usize = PSQT_INDEX + PSQT_COUNT;
}

#[cfg(feature = "tune")]
pub struct Trace {
    pub coefficients: [i32; param::COUNT],
}

#[cfg(feature = "tune")]
impl Trace {
    pub fn new() -> Trace {
        Trace {
            coefficients: [0; param::COUNT],
        }
    }

    #[inline]
    pub fn add(&mut self, index: usize, coefficient: i32) {
        self.coefficients[index] += coefficient;
    }

    pub fn reconstruct(&self, weights: &[i32; param::COUNT]) -> (i32, i32) {
        let mut mg_score = 0;
        let mut eg_score = 0;

        for (&coefficient, &weight) in self.coefficients.iter().zip(weights.iter()) {
            use crate::eval::{eg, mg};

            mg_score += coefficient * mg(weight) as i32;
            eg_score += coefficient * eg(weight) as i32;
        }

        (mg_score, eg_score)
    }
}

macro_rules! trace {
    ($trace:expr, $id:expr, $value:expr, $count:expr, $sign:expr) => {{
        let count = $count as i32;

        #[cfg(feature = "tune")]
        $trace.add($id, count * $sign);

        count * $value
    }};
}

pub(crate) use trace;
