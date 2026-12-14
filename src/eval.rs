use chessframe::{
    bitboard::{BitBoard, EMPTY},
    board::Board,
    color::Color,
    file::File,
    magic::{PASSED_PAWN, get_bishop_moves, get_knight_moves, get_rank, get_rook_moves},
    piece::{PIECES, Piece},
    square::Square,
};

use crate::config::trace;
#[cfg(feature = "tune")]
use crate::config::{Trace, param};
use crate::piecesquaretable::PieceSquareTable;

#[derive(PartialEq, Eq)]
enum FileStatus {
    Closed,
    HalfOpen,
    Open,
}

#[inline(always)]
pub const fn s(mg: i32, eg: i32) -> i32 {
    mg + (eg << 16)
}

#[inline(always)]
pub const fn mg(score: i32) -> i16 {
    score as u16 as i16
}

#[inline(always)]
pub const fn eg(score: i32) -> i16 {
    (((score + 0x8000) as u32) >> 16) as u16 as i16
}

pub const PIECE_VALUES: [i32; 6] = [
    s(100, 100), s(345, 299), s(355, 318), s(493, 542), s(1011, 1004), s(0, 0),
];

pub const DOUBLED_PAWN_1: i32 = s(-9, -43);
pub const DOUBLED_PAWN_2: i32 = s(-3, -24);

pub const ISOLATED_PAWN: i32 = s(-10, -11);

pub const PAWN_PASSED: [i32; 8] = [
    s(  0,   0), s(-27,  -1), s(-32,   4), s(-24,  22),
    s( 10,  48), s( 14,  97), s(105, 182), s(  0,   0),
];

pub const BISHOP_PAIR: i32 = s(23, 55);

pub const ROOK_OPEN_FILE: i32 = s(40, 9);
pub const ROOK_HALF_OPEN_FILE: i32 = s(20, 18);

pub const KING_NO_SHIELD: i32 = s(-31, 19);
pub const KING_OPEN_FILE: i32 = s(-20, -7);
pub const KING_OPEN_FILE_MAJOR: i32 = s(-11, -2);
pub const KING_HALF_OPEN_FILE: i32 = s(-13, 13);
pub const KING_HALF_OPEN_FILE_MAJOR: i32 = s(-9, 5);

pub const KNIGHT_MOBILITY: [i32; 9] = [
    s( 0,  0), s( 4,  4), s( 8,  8),
    s(12, 12), s(16, 16), s(20, 20),
    s(24, 24), s(28, 28), s(32, 32),
];

pub const BISHOP_MOBILITY: [i32; 14] = [
    s(-18,  0), s(-11,  5), s( 6, 10),
    s( 14, 15), s( 25, 20), s(28, 25),
    s( 33, 30), s( 32, 35), s(38, 40),
    s( 40, 45), s( 43, 50), s(46, 55),
    s( 52, 60), s( 49, 65),
];

pub const ROOK_MOBILITY: [i32; 15] = [
    s( 0,  0), s( 2,  4), s( 4,  8),
    s( 6, 12), s( 8, 16), s(10, 20),
    s(12, 24), s(14, 28), s(16, 32),
    s(18, 36), s(20, 40), s(22, 44),
    s(24, 48), s(26, 52), s(28, 56),
];

pub const QUEEN_MOBILITY: [i32; 28] = [
    s( 0,  0), s( 1,  2), s( 2,  4), s( 3,  6),
    s( 4,  8), s( 5, 10), s( 6, 12), s( 7, 14),
    s( 8, 16), s( 9, 18), s(10, 20), s(11, 22),
    s(12, 24), s(13, 26), s(14, 28), s(15, 30),
    s(16, 32), s(17, 34), s(18, 36), s(19, 38),
    s(20, 40), s(21, 42), s(22, 44), s(23, 46),
    s(24, 48), s(25, 50), s(26, 52), s(27, 54),
];

pub struct Eval<'a> {
    board: &'a Board,
    pawn_files: [u8; 2],
}

impl Eval<'_> {
    pub const MATE_SCORE: i32 = 100_000_000;

    pub fn new(board: &Board) -> Eval<'_> {
        let mut pawn_files = [0; 2];

        for color in [Color::White, Color::Black] {
            pawn_files[color.to_index()] =
                Self::pawn_file_mask(board.pieces_color(Piece::Pawn, color));
        }

        Eval { board, pawn_files }
    }

    pub fn eval(&self, #[cfg(feature = "tune")] trace: &mut Trace) -> i32 {
        let mut score = 0;
        let mut mobility_score = 0;

        let game_phase = Self::calculate_game_phase(self.board);

        if game_phase > 200 && self.insufficient_material() {
            return 0;
        }

        for piece in PIECES {
            for square in self.board.pieces_color(piece, Color::White) {
                score += trace!(
                    trace,
                    param::PIECE_VALUE_INDEX + piece.to_index(),
                    PIECE_VALUES[piece.to_index()],
                    1,
                    1
                ) + PieceSquareTable::read(square, piece, Color::White, #[cfg(feature = "tune")] trace);

                mobility_score += self.mobility_score(square, piece, Color::White, #[cfg(feature = "tune")] trace);
            }

            for square in self.board.pieces_color(piece, Color::Black) {
                score -= trace!(
                    trace,
                    param::PIECE_VALUE_INDEX + piece.to_index(),
                    PIECE_VALUES[piece.to_index()],
                    1,
                    -1
                ) + PieceSquareTable::read(square, piece, Color::Black, #[cfg(feature = "tune")] trace);

                mobility_score -= self.mobility_score(square, piece, Color::Black, #[cfg(feature = "tune")] trace);
            }
        }

        score += self.pawn_structure_score(Color::White, #[cfg(feature = "tune")] trace);
        score += self.pawn_structure_score(Color::Black, #[cfg(feature = "tune")] trace);

        score += self.piece_combination_score(Color::White, #[cfg(feature = "tune")] trace);
        score += self.piece_combination_score(Color::Black, #[cfg(feature = "tune")] trace);

        score += self.rook_file_score(Color::White, #[cfg(feature = "tune")] trace);
        score += self.rook_file_score(Color::Black, #[cfg(feature = "tune")] trace);

        score += self.king_safety_score(Color::White, #[cfg(feature = "tune")] trace);
        score += self.king_safety_score(Color::Black, #[cfg(feature = "tune")] trace);

        score += mobility_score;

        score = (mg(score) as i32 * (256 - game_phase) + eg(score) as i32 * game_phase) / 256;

        if self.board.side_to_move == Color::White {
            score
        } else {
            -score
        }
    }

    fn pawn_file_mask(pawns: BitBoard) -> u8 {
        let files = pawns | (pawns >> 32);
        let files = files | (files >> 16);
        (files | (files >> 8)).0 as u8
    }

    pub fn pawn_structure_score(
        &self,
        color: Color,
        #[cfg(feature = "tune")] trace: &mut Trace,
    ) -> i32 {
        let pawns = self.board.pieces_color(Piece::Pawn, color);
        let enemy_pawns = self.board.pieces_color(Piece::Pawn, !color);

        #[cfg(feature = "tune")]
        let sign = if color == Color::White { 1 } else { -1 };

        let mut score = 0;

        let doubled = |ranks_apart: usize| {
            let shifted = match color {
                Color::White => pawns << (ranks_apart * 8),
                Color::Black => pawns >> (ranks_apart * 8),
            };
            (shifted & pawns).count_ones()
        };

        score += trace!(
            trace,
            param::DOUBLED_PAWN_1_INDEX,
            DOUBLED_PAWN_1,
            doubled(1),
            sign
        );
        score += trace!(
            trace,
            param::DOUBLED_PAWN_2_INDEX,
            DOUBLED_PAWN_2,
            doubled(2),
            sign
        );

        let occupied_files = self.pawn_files[color.to_index()];
        let files_without_neighbors = occupied_files & !((occupied_files << 1) | (occupied_files >> 1));
        score += trace!(
            trace,
            param::ISOLATED_PAWN_INDEX,
            ISOLATED_PAWN,
            files_without_neighbors.count_ones(),
            sign
        );

        for pawn in pawns {
            if PASSED_PAWN[color.to_index()][pawn.to_index()] & enemy_pawns == EMPTY {
                let index = pawn
                    .rank()
                    .to_index()
                    .abs_diff(color.to_backrank().to_index());
                score += trace!(
                    trace,
                    param::PAWN_PASSED_INDEX + index,
                    PAWN_PASSED[index],
                    1,
                    sign
                );
            }
        }

        if color == Color::White { score } else { -score }
    }

    pub fn piece_combination_score(
        &self,
        color: Color,
        #[cfg(feature = "tune")] trace: &mut Trace,
    ) -> i32 {
        #[cfg(feature = "tune")]
        let sign = if color == Color::White { 1 } else { -1 };

        let mut score = 0;

        if self.board.pieces_color(Piece::Bishop, color).count_ones() >= 2 {
            score += trace!(trace, param::BISHOP_PAIR_INDEX, BISHOP_PAIR, 1, sign);
        }

        if color == Color::White { score } else { -score }
    }

    fn file_status(&self, color: Color, file: File) -> FileStatus {
        let file = 1 << file.to_index();

        if self.pawn_files[color.to_index()] & file != 0 {
            FileStatus::Closed
        } else if self.pawn_files[(!color).to_index()] & file != 0 {
            FileStatus::HalfOpen
        } else {
            FileStatus::Open
        }
    }

    pub fn rook_file_score(
        &self,
        color: Color,
        #[cfg(feature = "tune")] trace: &mut Trace,
    ) -> i32 {
        let rooks = self.board.pieces_color(Piece::Rook, color);
        #[cfg(feature = "tune")]
        let sign = if color == Color::White { 1 } else { -1 };

        let mut score = 0;

        for rook_square in rooks {
            match self.file_status(color, rook_square.file()) {
                FileStatus::Open => {
                    score += trace!(
                        trace,
                        param::ROOK_OPEN_FILE_INDEX,
                        ROOK_OPEN_FILE,
                        1,
                        sign
                    );
                }
                FileStatus::HalfOpen => {
                    score += trace!(
                        trace,
                        param::ROOK_HALF_OPEN_FILE_INDEX,
                        ROOK_HALF_OPEN_FILE,
                        1,
                        sign
                    );
                }
                FileStatus::Closed => {}
            }
        }

        if color == Color::White { score } else { -score }
    }

    pub fn king_safety_score(
        &self,
        color: Color,
        #[cfg(feature = "tune")] trace: &mut Trace,
    ) -> i32 {
        let king_square = match self
            .board
            .pieces_color(Piece::King, color)
            .into_iter()
            .next()
        {
            Some(square) => square,
            None => return 0,
        };

        let friendly_pawns = self.board.pieces_color(Piece::Pawn, color);
        let enemy_major_pieces = self.board.pieces_color(Piece::Rook, !color) != EMPTY
            || self.board.pieces_color(Piece::Queen, !color) != EMPTY;

        let mut shield_mask = EMPTY;

        if let Some(one_ahead) = king_square.forward(color) {
            shield_mask |= get_rank(one_ahead.rank());

            if let Some(two_ahead) = one_ahead.forward(color) {
                shield_mask |= get_rank(two_ahead.rank());
            }
        }

        #[cfg(feature = "tune")]
        let sign = if color == Color::White { 1 } else { -1 };

        let mut score = 0;

        let files: &[File] = match king_square.file() {
            File::A => &[File::A, File::B],
            File::H => &[File::G, File::H],
            f => &[f.left(), f, f.right()],
        };

        let shield_files = Self::pawn_file_mask(friendly_pawns & shield_mask);
        for &file in files {
            if shield_files & (1 << file.to_index()) == 0 {
                score += trace!(
                    trace,
                    param::KING_NO_SHIELD_INDEX,
                    KING_NO_SHIELD,
                    1,
                    sign
                );
            }

            match self.file_status(color, file) {
                FileStatus::Open => {
                    score += trace!(
                        trace,
                        param::KING_OPEN_FILE_INDEX,
                        KING_OPEN_FILE,
                        1,
                        sign
                    );
                    if enemy_major_pieces {
                        score += trace!(
                            trace,
                            param::KING_OPEN_FILE_MAJOR_INDEX,
                            KING_OPEN_FILE_MAJOR,
                            1,
                            sign
                        );
                    }
                }
                FileStatus::HalfOpen => {
                    score += trace!(
                        trace,
                        param::KING_HALF_OPEN_FILE_INDEX,
                        KING_HALF_OPEN_FILE,
                        1,
                        sign
                    );
                    if enemy_major_pieces {
                        score += trace!(
                            trace,
                            param::KING_HALF_OPEN_FILE_MAJOR_INDEX,
                            KING_HALF_OPEN_FILE_MAJOR,
                            1,
                            sign
                        );
                    }
                }
                FileStatus::Closed => {}
            }
        }

        if color == Color::White { score } else { -score }
    }

    pub fn insufficient_material(&self) -> bool {
        if self.board.pieces(Piece::Pawn).count_ones() != 0
            || self.board.pieces(Piece::Rook).count_ones() != 0
            || self.board.pieces(Piece::Queen).count_ones() != 0
        {
            return false;
        }

        let knight_count = self.board.pieces(Piece::Knight).count_ones();
        let bishop_count = self.board.pieces(Piece::Bishop).count_ones();
        let minors_count = knight_count + bishop_count;

        if minors_count < 2 {
            return true;
        }

        false
    }

    #[inline(always)]
    pub fn mobility_score(&self, square: Square, piece: Piece, color: Color, #[cfg(feature = "tune")] trace: &mut Trace) -> i32 {
        if piece == Piece::Pawn || piece == Piece::King {
            return 0;
        }

        #[cfg(feature = "tune")]
        let sign = if color == Color::White { 1 } else { -1 };

        let allied_pieces = self.board.occupancy(color);
        let combined = self.board.combined();

        let pawn_attacks = self.pawn_attacks(!color);

        let mobility = (match piece {
            Piece::Knight => get_knight_moves(square),
            Piece::Bishop => get_bishop_moves(square, combined),
            Piece::Rook => get_rook_moves(square, combined),
            Piece::Queen => get_bishop_moves(square, combined) | get_rook_moves(square, combined),
            _ => unreachable!(),
        } & !allied_pieces & !pawn_attacks).count_ones() as usize;

        match piece {
            Piece::Knight => trace!(trace, param::KNIGHT_MOBILITY_INDEX + mobility, KNIGHT_MOBILITY[mobility], 1, sign),
            Piece::Bishop => trace!(trace, param::BISHOP_MOBILITY_INDEX + mobility, BISHOP_MOBILITY[mobility], 1, sign),
            Piece::Rook => trace!(trace, param::ROOK_MOBILITY_INDEX + mobility, ROOK_MOBILITY[mobility], 1, sign),
            Piece::Queen => trace!(trace, param::QUEEN_MOBILITY_INDEX + mobility, QUEEN_MOBILITY[mobility], 1, sign),
            _ => unreachable!(),
        }
    }

    pub fn calculate_game_phase(board: &Board) -> i32 {
        const TOTAL_PHASE: i32 = 24;

        let mut phase = 0;

        phase += board.pieces(Piece::Knight).count_ones() as i32;
        phase += board.pieces(Piece::Bishop).count_ones() as i32;
        phase += 2 * board.pieces(Piece::Rook).count_ones() as i32;
        phase += 4 * board.pieces(Piece::Queen).count_ones() as i32;

        let clamped = phase.min(TOTAL_PHASE);
        (256 * (TOTAL_PHASE - clamped) + 12) / TOTAL_PHASE
    }

    pub fn mate_score(score: i32) -> bool {
        score.abs() >= Eval::MATE_SCORE - 1000
    }

    fn pawn_attacks(&self, color: Color) -> BitBoard {
        match color {
            Color::White => {
                ((self.board.pieces_color(Piece::Pawn, color) << 7) & !BitBoard(0x8080808080808080))
                    | ((self.board.pieces_color(Piece::Pawn, color) << 9)
                        & !BitBoard(0x0101010101010101))
            }
            Color::Black => {
                ((self.board.pieces_color(Piece::Pawn, color) >> 7) & !BitBoard(0x0101010101010101))
                    | ((self.board.pieces_color(Piece::Pawn, color) >> 9)
                        & !BitBoard(0x8080808080808080))
            }
        }
    }
}
