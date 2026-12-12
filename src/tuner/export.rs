use crate::Weight;

fn print_weight(name: &str, weight: Weight) {
    println!(
        "pub const {name}: i32 = s({}, {});",
        weight.mg.round() as i32,
        weight.eg.round() as i32,
    );
}

fn print_table(name: &str, weights: &[Weight]) {
    println!("pub const {name}: [i32; {}] = [", weights.len());

    for row in weights.chunks(4) {
        print!("    ");

        for weight in row {
            print!(
                "s({:4}, {:4}), ",
                weight.mg.round() as i32,
                weight.eg.round() as i32,
            );
        }

        println!();
    }

    println!("];\n");
}

fn print_psqt(name: &str, weights: &[Weight], midgame: bool) {
    println!("pub const {name}: [i16; 64] = [");

    for rank in weights.chunks(8) {
        print!("    ");

        for weight in rank {
            let value = if midgame {
                weight.mg
            } else {
                weight.eg
            };

            print!("{:4}, ", value.round() as i32);
        }

        println!();
    }

    println!("];\n");
}

pub fn export_weights(weights: &[Weight]) {
    use jormungandr::{config::param::*, eval::*};

    let tables = [
        ("PIECE_VALUES", PIECE_VALUE_INDEX, PIECE_VALUES.len()),
        ("PAWN_PASSED", PAWN_PASSED_INDEX, PAWN_PASSED.len()),
        ("KNIGHT_MOBILITY", KNIGHT_MOBILITY_INDEX, KNIGHT_MOBILITY.len()),
        ("BISHOP_MOBILITY", BISHOP_MOBILITY_INDEX, BISHOP_MOBILITY.len()),
        ("ROOK_MOBILITY", ROOK_MOBILITY_INDEX, ROOK_MOBILITY.len()),
        ("QUEEN_MOBILITY", QUEEN_MOBILITY_INDEX, QUEEN_MOBILITY.len()),
    ];

    for (name, index, len) in tables {
        print_table(name, &weights[index..index + len]);
    }

    let scalars = [
        ("DOUBLED_PAWN_1", DOUBLED_PAWN_1_INDEX),
        ("DOUBLED_PAWN_2", DOUBLED_PAWN_2_INDEX),
        ("ISOLATED_PAWN", ISOLATED_PAWN_INDEX),
        ("BISHOP_PAIR", BISHOP_PAIR_INDEX),
        ("ROOK_OPEN_FILE", ROOK_OPEN_FILE_INDEX),
        ("ROOK_HALF_OPEN_FILE", ROOK_HALF_OPEN_FILE_INDEX),
        ("KING_NO_SHIELD", KING_NO_SHIELD_INDEX),
        ("KING_OPEN_FILE", KING_OPEN_FILE_INDEX),
        ("KING_OPEN_FILE_MAJOR", KING_OPEN_FILE_MAJOR_INDEX),
        ("KING_HALF_OPEN_FILE", KING_HALF_OPEN_FILE_INDEX),
        ("KING_HALF_OPEN_FILE_MAJOR", KING_HALF_OPEN_FILE_MAJOR_INDEX),
    ];

    for (name, index) in scalars {
        print_weight(name, weights[index]);
    }

    let pieces = [
        "PAWN", "KNIGHT", "BISHOP",
        "ROOK", "QUEEN", "KING",
    ];

    for (piece, name) in pieces.iter().enumerate() {
        let index = PSQT_INDEX + piece * 64;
        let table = &weights[index..index + 64];

        print_psqt(&format!("{name}_MG"), table, true);
        print_psqt(&format!("{name}_EG"), table, false);
    }
}
