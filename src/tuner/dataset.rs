use std::{
    fs::File,
    io::{self, BufRead, BufReader, Write},
};

use chessframe::{board::Board, color::Color};
use jormungandr::{
    config::{Trace, param},
    eval::Eval,
};

use crate::{Weight, evaluate_features};

pub struct Feature {
    pub index: u16,
    pub coefficient: i16,
}

pub struct Entry {
    pub result: f64,
    pub phase: f64,
    pub base_eval: f64,
    pub features: Vec<Feature>,
}

impl Entry {
    fn from_board(board: &Board, result: f64) -> Entry {
        let mut trace = Trace::new();

        let original_eval = Eval::new(board).eval(&mut trace) as f64;
        let base_eval = match board.side_to_move {
            Color::White => original_eval,
            Color::Black => -original_eval,
        };

        let phase = 1.0 - Eval::calculate_game_phase(board) as f64 / 256.0;

        let features = trace
            .coefficients
            .iter()
            .enumerate()
            .filter(|&(_, &coefficient)| coefficient != 0)
            .map(|(index, &coefficient)| Feature {
                index: index as u16,
                coefficient: coefficient as i16,
            })
            .collect();

        Entry {
            result,
            phase,
            base_eval,
            features,
        }
    }

    pub fn write_entry(&self, writer: &mut impl Write, fen: &str) -> io::Result<()> {
        write!(writer, "{} {}", self.result, self.phase)?;

        for feature in &self.features {
            write!(writer, " {}:{}", feature.index, feature.coefficient,)?;
        }

        writeln!(writer, " {fen}")
    }
}

// Dataset formats, one position per line:
//
//   <result> <fen>
//   <result> <phase> [<index>:<coefficient> ...] <fen>
//   <result> <phase> [<index>:<coefficient> ...]
//
// Result is relative to White: 1.0, 0.5 or 0.0.
// Phase is the middlegame contribution in [0, 1].
// Coefficients are signed and relative to White.
//
// Empty lines and lines beginning with '#' are ignored.
pub fn load_dataset(path: &str, original_weights: &[Weight]) -> Vec<Entry> {
    let file = File::open(path).unwrap_or_else(|err| panic!("failed to open '{path}': {err}"));

    let mut warned = false;

    BufReader::new(file)
        .lines()
        .enumerate()
        .filter_map(|(line_index, line)| {
            let line_number = line_index + 1;

            let line =
                line.unwrap_or_else(|err| panic!("failed to read line {line_number}: {err}"));

            let line = line.trim();

            if line.is_empty() || line.starts_with('#') {
                return None;
            }

            let mut fields = line.split_whitespace().peekable();

            let result: f64 = fields
                .next()
                .expect("missing result")
                .parse()
                .unwrap_or_else(|err| panic!("invalid result on line {line_number}: {err}"));

            assert!(
                matches!(result, 0.0 | 0.5 | 1.0),
                "invalid result on line {line_number}"
            );

            // Raw FEN format: the next field is the board placement.
            if fields.peek().is_some_and(|field| field.contains('/')) {
                let fen = fields.collect::<Vec<_>>().join(" ");
                let board = Board::from_fen(&fen);

                return Some(Entry::from_board(&board, result));
            }

            // Precomputed feature format.
            let phase: f64 = fields
                .next()
                .expect("missing phase")
                .parse()
                .unwrap_or_else(|err| panic!("invalid phase on line {line_number}: {err}"));

            assert!(
                (0.0..=1.0).contains(&phase),
                "phase out of range on line {line_number}"
            );

            let mut features = Vec::new();

            while let Some(field) = fields.next_if(|field| field.contains(':')) {
                let (index, coefficient) = field.split_once(':').unwrap();

                let index: u16 = index
                    .parse()
                    .unwrap_or_else(|err| panic!("invalid index on line {line_number}: {err}"));

                let coefficient: i16 = coefficient.parse().unwrap_or_else(|err| {
                    panic!("invalid coefficient on line {line_number}: {err}")
                });

                assert!(
                    (index as usize) < param::COUNT,
                    "parameter index out of range on line {line_number}"
                );

                if coefficient != 0 {
                    features.push(Feature { index, coefficient });
                }
            }

            // Everything remaining is the optional FEN.
            let fen = fields.collect::<Vec<_>>().join(" ");

            if !fen.is_empty() {
                assert!(
                    fen.split_whitespace().count() == 6 && fen.contains('/'),
                    "invalid FEN format on line {line_number}"
                );
                let board = Board::from_fen(&fen);
                return Some(Entry::from_board(&board, result));
            }

            if !warned {
                eprintln!(
                    "Warning: '{path}' contains cached entries without a FEN; \
                     assuming a complete linear trace for their base evaluation."
                );
                warned = true;
            }

            let mut entry = Entry {
                result,
                phase,
                base_eval: 0.0,
                features,
            };

            entry.base_eval = evaluate_features(&entry, original_weights);

            Some(entry)
        })
        .collect()
}
