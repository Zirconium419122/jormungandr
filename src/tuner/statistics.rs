use jormungandr::config::param;

use super::{dataset::Entry, evaluate, is_tunable, sigmoid, Weight};

pub(super) fn mean_squared_error(
    dataset: &[Entry],
    weights: &[Weight],
    k: f64,
) -> f64 {
    assert!(!dataset.is_empty());

    let total: f64 = dataset
        .iter()
        .map(|entry| {
            let error = entry.result - sigmoid(evaluate(entry, weights), k);

            error * error
        })
        .sum();

    total / dataset.len() as f64
}

fn format_count(value: usize) -> String {
    let digits = value.to_string();
    let mut formatted = String::new();

    for (i, digit) in digits.chars().enumerate() {
        if i != 0 && (digits.len() - i) % 3 == 0 {
            formatted.push(',');
        }
        formatted.push(digit);
    }

    formatted
}

fn format_ranges(indices: &[usize]) -> String {
    let mut ranges = Vec::new();
    let mut i = 0;

    while i < indices.len() {
        let start = indices[i];
        let mut end = start;
        i += 1;

        while i < indices.len() && indices[i] == end + 1 {
            end = indices[i];
            i += 1;
        }

        if start == end {
            ranges.push(start.to_string());
        } else {
            ranges.push(format!("{start}-{end}"));
        }
    }

    if ranges.is_empty() {
        String::from("none")
    } else {
        ranges.join(", ")
    }
}

pub(super) fn report_coverage(dataset: &[Entry]) {
    let mut coverage = [0usize; param::COUNT];

    for entry in dataset {
        for feature in &entry.features {
            if feature.coefficient != 0 {
                coverage[feature.index] += 1;
            }
        }
    }

    let tunable = (0..param::COUNT).filter(|&index| is_tunable(index)).count();
    let unused: Vec<usize> = coverage
        .iter()
        .enumerate()
        .filter_map(|(index, &count)| {
            (count == 0 && is_tunable(index)).then_some(index)
        })
        .collect();
    let used = tunable - unused.len();
    let percent = if tunable == 0 {
        0.0
    } else {
        100.0 * used as f64 / tunable as f64
    };

    eprintln!("  Tunable pairs:        {}", format_count(tunable));
    eprintln!("  Frozen pairs:         {}", format_count(param::COUNT - tunable));
    eprintln!("  Observed pairs:       {used}/{tunable} ({percent:.2}%)");
    eprintln!("  Unused tunable pairs: {}", unused.len());
    eprintln!("  Unused indices:       {}", format_ranges(&unused));
}

pub(super) fn report_dataset(dataset: &[Entry], validation: &[Entry]) {
    let total = dataset.len() + validation.len();
    let train_pct = 100.0 * dataset.len() as f64 / total as f64;
    let valid_pct = 100.0 * validation.len() as f64 / total as f64;

    eprintln!("\n=== Jormungandr | Texel tuner ===");
    eprintln!("\nDataset");
    eprintln!("  Training positions:   {} ({train_pct:.2}%)", format_count(dataset.len()));
    eprintln!("  Validation positions: {} ({valid_pct:.2}%)", format_count(validation.len()));
    eprintln!("  Total positions:      {}", format_count(total));
    eprintln!("  MG/EG weights:        {} ({} pairs)", format_count(param::COUNT * 2), param::COUNT);
    report_coverage(dataset);
}

pub(super) fn report_k(k: f64) {
    eprintln!("\nCalibration");
    eprintln!("  Optimal K: {k:.10}");
}

pub(super) struct TrainingReport {
    started: std::time::Instant,
    initial_training: f64,
    initial_validation: f64,
    previous_training: f64,
    previous_validation: f64,
    previous_epoch: usize,
    best_validation: f64,
    best_epoch: usize,
}

pub(super) fn report_initial(initial_error: f64, initial_validation: f64) -> TrainingReport {
    eprintln!("\nTraining loss (MSE; delta = current - previous report)");
    eprintln!("{:>6}  {:>12}  {:>13}  {:>12}  {:>13}  {:>9}  {}",
        "Epoch", "Train MSE", "Train delta", "Valid MSE", "Valid delta", "Elapsed", "Best");
    eprintln!("{}", "-".repeat(87));
    eprintln!("{:>6}  {:>12.10}  {:>13}  {:>12.10}  {:>13}  {:>8.1}s  *",
        0, initial_error, "-", initial_validation, "-", 0.0);

    TrainingReport {
        started: std::time::Instant::now(),
        initial_training: initial_error,
        initial_validation,
        previous_training: initial_error,
        previous_validation: initial_validation,
        previous_epoch: 0,
        best_validation: initial_validation,
        best_epoch: 0,
    }
}

pub(super) fn report_epoch(
    report: &mut TrainingReport,
    epoch: usize,
    error: f64,
    validation_error: f64,
) {
    let training_delta = error - report.previous_training;
    let validation_delta = validation_error - report.previous_validation;
    let is_best = validation_error < report.best_validation;

    if is_best {
        report.best_validation = validation_error;
        report.best_epoch = epoch;
    }

    eprintln!("{epoch:>6}  {error:>12.10}  {training_delta:>+13.10}  {validation_error:>12.10}  {validation_delta:>+13.10}  {:>8.1}s  {}",
        report.started.elapsed().as_secs_f64(), if is_best { "*" } else { "" });

    report.previous_training = error;
    report.previous_validation = validation_error;
    report.previous_epoch = epoch;
}

pub(super) fn report_final(report: &TrainingReport, best_error: f64, rounded_error: f64) {
    let improvement = report.initial_validation - best_error;
    let improvement_pct = if report.initial_validation > 0.0 {
        100.0 * improvement / report.initial_validation
    } else {
        0.0
    };

    eprintln!("\nSummary");
    eprintln!("  Final reported epoch:    {}", report.previous_epoch);
    eprintln!("  Best validation epoch:   {}", report.best_epoch);
    eprintln!("  Initial training MSE:    {:.10}", report.initial_training);
    eprintln!("  Final training MSE:      {:.10}", report.previous_training);
    eprintln!("  Initial validation MSE:  {:.10}", report.initial_validation);
    eprintln!("  Best validation MSE:     {best_error:.10}");
    eprintln!("  Validation improvement:  {improvement:.10} ({improvement_pct:.2}%)");
    eprintln!("  Rounded validation MSE:  {rounded_error:.10}");
    eprintln!("  Rounding delta:          {:+.10}", rounded_error - best_error);
    eprintln!("  Training elapsed:        {:.1}s", report.started.elapsed().as_secs_f64());
}
