use std::collections::HashMap;

use rand::RngExt;

use crate::params::{Param, ParamSet};

const ALPHA: f64 = 0.602;
const GAMMA: f64 = 0.101;

fn gain_sequences(k: usize, total_iterations: usize, param: &Param) -> (f64, f64) {
    let a_stab = total_iterations as f64 * 0.1;
    let a = param.r_end * (a_stab + 1.0).powf(ALPHA);
    let c = param.c_end;

    let a_k = a / (k as f64 + 1.0 + a_stab).powf(ALPHA);
    let c_k = c / (k as f64 + 1.0).powf(GAMMA);

    (a_k, c_k)
}

pub struct Perturbation {
    delta: f64,
    c_k: f64,
    a_k: f64,
}

pub fn perturb(
    params: &ParamSet,
    k: usize,
    total_iterations: usize,
) -> (
    HashMap<String, Perturbation>,
    HashMap<String, isize>,
    HashMap<String, isize>,
) {
    let mut rng = rand::rng();
    let mut deltas = HashMap::new();
    let mut plus_options = HashMap::new();
    let mut minus_options = HashMap::new();

    for (name, p) in params {
        let (a_k, c_k) = gain_sequences(k, total_iterations, p);
        let delta = if rng.random_bool(0.5) { 1.0 } else { -1.0 };

        let plus_value = (p.value + c_k * delta).clamp(p.min, p.max);
        let minus_value = (p.value - c_k * delta).clamp(p.min, p.max);

        plus_options.insert(name.clone(), plus_value.round() as isize);
        minus_options.insert(name.clone(), minus_value.round() as isize);

        deltas.insert(name.clone(), Perturbation { delta, c_k, a_k });
    }

    (deltas, plus_options, minus_options)
}

pub fn update(params: &mut ParamSet, deltas: &HashMap<String, Perturbation>, score: f64) {
    let centered_score = 2.0 * (score - 0.5);

    for (name, p) in params.iter_mut() {
        let d = &deltas[name];
        let gradient_estimate = centered_score / (2.0 * d.delta * d.c_k);
        p.value = (p.value + d.a_k * gradient_estimate).clamp(p.min, p.max);
    }
}
