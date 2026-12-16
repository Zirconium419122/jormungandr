use jormungandr::{config::param, eval::*, piecesquaretable::PieceSquareTable};

use crate::{
    dataset::{load_dataset, Entry},
    export::export_weights,
    statistics::{
        mean_squared_error, report_dataset, report_epoch, report_final, report_initial, report_k,
    },
};

mod dataset;
mod export;
mod statistics;

#[derive(Debug, Clone, Copy, Default)]
struct Weight {
    mg: f64,
    eg: f64,
}

#[rustfmt::skip]
fn initial_weights() -> [Weight; param::COUNT] {
    let mut weights = [0; param::COUNT];

    weights[param::PIECE_VALUE_INDEX
        ..param::PIECE_VALUE_INDEX + PIECE_VALUES.len()]
        .copy_from_slice(&PIECE_VALUES);

    weights[param::DOUBLED_PAWN_1_INDEX] = DOUBLED_PAWN_1;
    weights[param::DOUBLED_PAWN_2_INDEX] = DOUBLED_PAWN_2;

    weights[param::ISOLATED_PAWN_INDEX] = ISOLATED_PAWN;

    weights[param::PAWN_PASSED_INDEX
        ..param::PAWN_PASSED_INDEX + PAWN_PASSED.len()]
        .copy_from_slice(&PAWN_PASSED);

    weights[param::BISHOP_PAIR_INDEX] = BISHOP_PAIR;

    weights[param::ROOK_OPEN_FILE_INDEX] = ROOK_OPEN_FILE;
    weights[param::ROOK_HALF_OPEN_FILE_INDEX] = ROOK_HALF_OPEN_FILE;

    weights[param::KING_NO_SHIELD_INDEX] = KING_NO_SHIELD;
    weights[param::KING_OPEN_FILE_INDEX] = KING_OPEN_FILE;
    weights[param::KING_OPEN_FILE_MAJOR_INDEX] = KING_OPEN_FILE_MAJOR;
    weights[param::KING_HALF_OPEN_FILE_INDEX] = KING_HALF_OPEN_FILE;
    weights[param::KING_HALF_OPEN_FILE_MAJOR_INDEX] = KING_HALF_OPEN_FILE_MAJOR;

    weights[param::TEMPO_INDEX] = TEMPO;

    weights[param::KNIGHT_MOBILITY_INDEX
        ..param::KNIGHT_MOBILITY_INDEX + KNIGHT_MOBILITY.len()]
        .copy_from_slice(&KNIGHT_MOBILITY);
    weights[param::BISHOP_MOBILITY_INDEX
        ..param::BISHOP_MOBILITY_INDEX + BISHOP_MOBILITY.len()]
        .copy_from_slice(&BISHOP_MOBILITY);
    weights[param::ROOK_MOBILITY_INDEX
        ..param::ROOK_MOBILITY_INDEX + ROOK_MOBILITY.len()]
        .copy_from_slice(&ROOK_MOBILITY);
    weights[param::QUEEN_MOBILITY_INDEX
        ..param::QUEEN_MOBILITY_INDEX + QUEEN_MOBILITY.len()]
        .copy_from_slice(&QUEEN_MOBILITY);

    for piece in 0..6 {
        for square in 0..64 {
            let index = param::PSQT_INDEX + piece * 64 + square;

            weights[index] = s(
                PieceSquareTable::TABLES_MG[piece][square] as i32,
                PieceSquareTable::TABLES_EG[piece][square] as i32,
            );
        }
    }

    weights.map(|score| Weight {
        mg: mg(score) as f64,
        eg: eg(score) as f64,
    })
}

fn evaluate_features(entry: &Entry, weights: &[Weight]) -> f64 {
    let mut mg = 0.0;
    let mut eg = 0.0;

    for feature in &entry.features {
        let weight = weights[feature.index as usize];

        mg += weight.mg * feature.coefficient as f64;
        eg += weight.eg * feature.coefficient as f64;
    }

    mg * entry.phase + eg * (1.0 - entry.phase)
}

fn evaluate(entry: &Entry, adjustments: &[Weight]) -> f64 {
    entry.base_eval + evaluate_features(entry, adjustments)
}

#[inline]
fn sigmoid(eval: f64, k: f64) -> f64 {
    1.0 / (1.0 + std::f64::consts::E.powf(-k * eval))
}

fn optimal_k(dataset: &[Entry], weights: &[Weight]) -> f64 {
    assert!(!dataset.is_empty());

    let positions: Vec<(f64, f64)> = dataset
        .iter()
        .map(|entry| (evaluate(entry, weights), entry.result))
        .collect();

    let error = |k: f64| -> f64 {
        positions
            .iter()
            .map(|&(eval, result)| {
                let diff = result - sigmoid(eval, k);
                diff * diff
            })
            .sum::<f64>() / positions.len() as f64
    };

    let mut lower: f64 = 0.0;
    let mut upper: f64 = 0.02;

    let mut best_k = 0.0;

    for _ in 0..10 {
        let step = (upper - lower) / 10.0;
        let mut best_error = f64::INFINITY;

        for i in 0..=10 {
            let k = lower + step * i as f64;
            let current_error = error(k);

            if current_error < best_error {
                best_error = current_error;
                best_k = k;
            }
        }

        lower = (best_k - step).max(0.0);
        upper = (best_k + step).min(0.02);
    }

    best_k
}

fn update_single_gradient(
    entry: &Entry,
    gradients: &mut [Weight],
    weights: &[Weight],
    k: f64,
) {
    let eval = evaluate(entry, weights);
    let p = sigmoid(eval, k);

    let delta = 2.0 * k * (p - entry.result) * p * (1.0 - p);

    let mg_base = delta * entry.phase;
    let eg_base = delta * (1.0 - entry.phase);

    for feature in &entry.features {
        gradients[feature.index as usize].mg += mg_base * feature.coefficient as f64;
        gradients[feature.index as usize].eg += eg_base * feature.coefficient as f64;
    }
}

fn compute_gradient(
    dataset: &[Entry],
    weights: &[Weight],
    gradients: &mut [Weight],
    k: f64,
    threads: usize,
) {
    assert!(!dataset.is_empty());

    gradients.fill(Weight::default());

    let threads = threads.max(1).min(dataset.len());
    let chunk_size = dataset.len().div_ceil(threads);

    std::thread::scope(|scope| {
        let handles = dataset
            .chunks(chunk_size)
            .map(|chunk| {
                scope.spawn(move || {
                    let mut local = [Weight::default(); param::COUNT];

                    for entry in chunk {
                        update_single_gradient(
                            entry,
                            &mut local,
                            weights,
                            k,
                        );
                    }

                    local
                })
            })
            .collect::<Vec<_>>();

        for handle in handles {
            let local = handle.join().unwrap();

            for (gradient, local) in gradients.iter_mut().zip(local) {
                gradient.mg += local.mg;
                gradient.eg += local.eg;
            }
        }
    });

    for gradient in gradients {
        gradient.mg /= dataset.len() as f64;
        gradient.eg /= dataset.len() as f64;
    }
}

fn is_tunable(index: usize) -> bool {
    index != param::PIECE_VALUE_INDEX
        && index != param::PIECE_VALUE_INDEX + 5
        && index != param::TEMPO_INDEX
}

fn update_weights(
    weights: &mut [Weight],
    gradients: &[Weight],
    accumulated: &mut [Weight],
    learning_rate: f64,
) {
    const EPSILON: f64 = 1e-8;

    for i in 0..weights.len() {
        if !is_tunable(i) {
            continue;
        }

        let g = gradients[i];
        let a = &mut accumulated[i];
        let w = &mut weights[i];

        a.mg += g.mg * g.mg;
        a.eg += g.eg * g.eg;

        w.mg -= learning_rate * g.mg / (a.mg + EPSILON).sqrt();

        w.eg -= learning_rate * g.eg / (a.eg + EPSILON).sqrt();
    }
}

fn main() {
    const EPOCHS: usize = 10_000;
    const LEARNING_RATE: f64 = 1.0;
    const REPORT_INTERVAL: usize = 100;

    let original_weights = initial_weights();

    let mut weights = [Weight::default(); param::COUNT];

    let mut gradients = [Weight::default(); param::COUNT];
    let mut accumulated = [Weight::default(); param::COUNT];

    let threads = std::thread::available_parallelism()
        .map_or(1, |threads| threads.get());

    let mut args = std::env::args().skip(1);

    let train_path = args.next().expect("missing training dataset");
    let validation_path = args.next().expect("missing validation dataset");

    let dataset = load_dataset(&train_path, &original_weights);
    let validation = load_dataset(&validation_path, &original_weights);

    assert!(!dataset.is_empty());
    assert!(!validation.is_empty());

    report_dataset(&dataset, &validation);

    let k = optimal_k(&dataset, &weights);

    assert!(k > 0.0 && k < 0.02, "K search hit a boundary");

    report_k(k);

    let initial_error = mean_squared_error(&dataset, &weights, k);
    let initial_validation = mean_squared_error(&validation, &weights, k);

    let mut report = report_initial(initial_error, initial_validation);

    let mut best_weights = weights;
    let mut best_error = initial_validation;

    for epoch in 1..=EPOCHS {
        compute_gradient(
            &dataset,
            &weights,
            &mut gradients,
            k,
            threads,
        );

        update_weights(
            &mut weights,
            &gradients,
            &mut accumulated,
            LEARNING_RATE,
        );

        if epoch % REPORT_INTERVAL == 0 || epoch == EPOCHS {
            let error = mean_squared_error(&dataset, &weights, k);

            let validation_error = mean_squared_error(&validation, &weights, k);

            if validation_error < best_error {
                best_error = validation_error;
                best_weights = weights;
            }

            report_epoch(&mut report, epoch, error, validation_error);
        }
    }

    let rounded_weights: [Weight; param::COUNT] = std::array::from_fn(|i| Weight {
        mg: (original_weights[i].mg + best_weights[i].mg).round(),
        eg: (original_weights[i].eg + best_weights[i].eg).round(),
    });

    let rounded_adjustments: [Weight; param::COUNT] = std::array::from_fn(|i| Weight {
        mg: rounded_weights[i].mg - original_weights[i].mg,
        eg: rounded_weights[i].eg - original_weights[i].eg,
    });

    let rounded_error = mean_squared_error(&validation, &rounded_adjustments, k);

    report_final(&report, best_error, rounded_error);

    export_weights(&rounded_weights);
}
