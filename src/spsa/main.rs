use crate::params::build_param_set;

mod uci;
mod params;

fn main() {
    let engine = "./target/release/ferrischess";
    let params = build_param_set(engine).unwrap();

    println!("Found {} tunable parameters:", params.len());
    for (name, p) in &params {
        println!(
            "  {}: default={} min={} max={}",
            name,
            p.value,
            p.min,
            p.max,
        );
    }
}
