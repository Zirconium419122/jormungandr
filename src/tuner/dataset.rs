use std::{fs::File, io::{self, BufRead, BufReader, Write}};

use chessframe::{board::Board, color::Color};
use jormungandr::{config::{param, Trace}, eval::Eval};

use super::{evaluate, Weight};

pub(super) struct Feature {
    pub(super) index: usize,
    pub(super) coefficient: i32,
}

pub(super) struct Entry {
    pub(super) result: f64,
    pub(super) phase: f64,
    pub(super) features: Vec<Feature>,
}

impl Entry {
    pub(super) fn from_board(board: &Board, result: f64, weights: &[Weight]) -> Entry {
        let mut trace = Trace::new();

        let original_eval = Eval::new(board).eval(&mut trace);

        let phase =
            1.0 - Eval::calculate_game_phase(board) as f64 / 256.0;

        let features = trace
            .coefficients
            .iter()
            .enumerate()
            .filter(|&(_, &coefficient)| coefficient != 0)
            .map(|(index, &coefficient)| Feature {
                index,
                coefficient,
            })
            .collect();

        let entry = Entry {
            result,
            phase,
            features,
        };

        let reconstructed = evaluate(&entry, weights);

        let expected = match board.side_to_move {
            Color::White => original_eval,
            Color::Black => -original_eval,
        };

        assert!(
            (reconstructed - expected as f64).abs() <= 1.0,
            "Evaluation mismatch: original={expected}, \
             reconstructed={reconstructed}"
        );

        entry
    }

    pub(super) fn write_entry(&self, writer: &mut impl Write, fen: &str) -> io::Result<()> {
        write!(writer, "{} {}", self.result, self.phase)?;

        for feature in &self.features {
            write!(
                writer,
                " {}:{}",
                feature.index,
                feature.coefficient,
            )?;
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
pub(super) fn load_dataset(path: &str, weights: &[Weight]) -> Vec<Entry> {
    let file = File::open(path)
        .unwrap_or_else(|err| panic!("failed to open '{path}': {err}"));

    BufReader::new(file)
        .lines()
        .enumerate()
        .filter_map(|(line_index, line)| {
            let line_number = line_index + 1;

            let line = line.unwrap_or_else(|err| {
                panic!("failed to read line {line_number}: {err}")
            });

            let line = line.trim();

            if line.is_empty() || line.starts_with('#') {
                return None;
            }

            let mut fields = line.split_whitespace().peekable();

            let result: f64 = fields
                .next()
                .expect("missing result")
                .parse()
                .unwrap_or_else(|err| {
                    panic!("invalid result on line {line_number}: {err}")
                });

            assert!(
                matches!(result, 0.0 | 0.5 | 1.0),
                "invalid result on line {line_number}"
            );

            // Raw FEN format: the next field is the board placement.
            if fields.peek().is_some_and(|field| field.contains('/')) {
                let fen = fields.collect::<Vec<_>>().join(" ");
                let board = Board::from_fen(&fen);

                return Some(Entry::from_board(&board, result, weights));
            }

            // Precomputed feature format.
            let phase: f64 = fields
                .next()
                .expect("missing phase")
                .parse()
                .unwrap_or_else(|err| {
                    panic!("invalid phase on line {line_number}: {err}")
                });

            assert!(
                (0.0..=1.0).contains(&phase),
                "phase out of range on line {line_number}"
            );

            let mut features = Vec::new();

            while let Some(field) =
                fields.next_if(|field| field.contains(':'))
            {
                let (index, coefficient) = field.split_once(':').unwrap();

                let index: usize = index.parse().unwrap_or_else(|err| {
                    panic!("invalid index on line {line_number}: {err}")
                });

                let coefficient: i32 = coefficient.parse().unwrap_or_else(|err| {
                    panic!("invalid coefficient on line {line_number}: {err}")
                });

                assert!(
                    index < param::COUNT,
                    "parameter index out of range on line {line_number}"
                );

                if coefficient != 0 {
                    features.push(Feature {
                        index,
                        coefficient,
                    });
                }
            }

            // Everything remaining is the optional FEN.
            let fen = fields.collect::<Vec<_>>().join(" ");

            if !fen.is_empty() {
                assert!(
                    fen.split_whitespace().count() == 6
                        && fen.contains('/'),
                    "invalid FEN format on line {line_number}"
                );
            }

            Some(Entry {
                result,
                phase,
                features,
            })
        })
        .collect()
}
