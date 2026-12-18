use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

use chessframe::{
    bitboard::EMPTY,
    board::Board,
    chess_move::ChessMove,
    piece::Piece,
    uci::{Info, Score},
};

use crate::{
    config::PARAMS, eval::{Eval, PIECE_VALUES, eg}, move_sorter::MoveSorter, time_management::TimeManagement, transposition_table::{Bound, TranspositionTable},
};
#[cfg(feature = "tune")]
use crate::config::Trace;

pub type ReductionTable = [[u8; 32]; 32];

pub fn init_reductions() -> ReductionTable {
    let mut reductions = [[0; 32]; 32];

    let base = PARAMS.lmr_base_reduction() as f64 / 100.0;
    let divisor = PARAMS.lmr_reduction_divisor() as f64 / 100.0;

    for depth in 1..32 {
        for moves in 1..32 {
            let reduction = base + (depth as f64).log(3.0) * (moves as f64).log(3.0) / divisor;

            reductions[depth][moves] = reduction as u8;
        }
    }

    reductions
}

pub struct SearchInfo {
    pub depth: usize,
    pub seldepth: usize,

    pub time: usize,
    pub nodes: usize,
    pub nps: usize,

    pub evaluation: isize,
    pub _best_move: ChessMove,
    pub pv: Vec<ChessMove>,
}

impl SearchInfo {
    pub fn print(&self) {
        let score = if Eval::mate_score(self.evaluation as i32) {
            let moves_to_mate = Eval::MATE_SCORE - self.evaluation.abs() as i32;
            let mate_in_moves = (moves_to_mate + 1) / 2;

            Score {
                mate: Some(self.evaluation.signum() * mate_in_moves as isize),
                ..Default::default()
            }
        } else {
            Score {
                cp: Some(self.evaluation),
                ..Default::default()
            }
        };

        let pv = self
            .pv
            .iter()
            .map(|mv| mv.to_string())
            .collect::<Vec<String>>()
            .join(" ");

        let info = Info {
            depth: Some(self.depth),
            seldepth: Some(self.seldepth),
            pv: Some(pv),
            score: Some(score),
            time: Some(self.time),
            nodes: Some(self.nodes),
            nps: Some(self.nps),
            ..Default::default()
        };

        println!("{}", info);
    }
}

pub struct Search {
    board: Board,
    search_depth: u8,

    position_history: Vec<u64>,
    root_history_index: usize,
    repetition_floor: usize,
    transposition_table: Arc<TranspositionTable>,
    move_sorter: Arc<Mutex<MoveSorter>>,

    evaluation: i32,
    pv: Vec<ChessMove>,

    evaluation_iteration: i32,
    pv_iteration: Vec<ChessMove>,

    reductions: ReductionTable,
    eval_stack: [i32; Search::MAX_PLY as usize + 1],

    pub nodes: usize,
    pub seldepth: u8,

    pub think_timer: Instant,
    pub time_management: TimeManagement,

    pub cancelled: Arc<AtomicBool>,
    aborted: bool,
}

impl Search {
    pub const MAX_PLY: u8 = 255;

    pub fn new(
        board: Board,
        depth: Option<u8>,
        time_management: TimeManagement,
        think_timer: Instant,
        mut position_history: Vec<u64>,
        transposition_table: Arc<TranspositionTable>,
        move_sorter: Arc<Mutex<MoveSorter>>,
        cancelled: Arc<AtomicBool>,
    ) -> Search {
        let root_history_index = position_history.len() - 1;
        position_history.resize(position_history.len() + Self::MAX_PLY as usize, 0);

        Search {
            board,
            search_depth: depth.unwrap_or(Search::MAX_PLY),

            position_history,
            root_history_index,
            repetition_floor: 0,
            transposition_table,
            move_sorter,

            evaluation: 1234567890,
            pv: Vec::new(),

            evaluation_iteration: 1234567890,
            pv_iteration: Vec::new(),

            reductions: init_reductions(),
            eval_stack: [0; Search::MAX_PLY as usize + 1],

            nodes: 0,
            seldepth: 0,

            think_timer,
            time_management,

            cancelled,
            aborted: false,
        }
    }

    pub fn start_search(&mut self) {
        let mut evaluation = 0;

        self.reductions = init_reductions();

        let Some(fallback_move) = self
            .board
            .generate_moves_vec(!EMPTY)
            .into_iter()
            .find(|&mv| self.board.make_move_new(mv).is_ok())
        else {
            println!("bestmove 0000");
            return;
        };

        'deepening: for depth in 1..=self.search_depth {
            let mut delta = 16;

            let (mut alpha, mut beta) = if depth >= 6 {
                (evaluation - delta, evaluation + delta)
            } else {
                (-i32::MAX, i32::MAX)
            };

            loop {
                if self.should_cancel_search() {
                    break 'deepening;
                }

                self.move_sorter.lock().unwrap().age_history();

                let board = self.board;
                let mut root_pv = [ChessMove::NULL_MOVE; 32];

                self.evaluation_iteration =
                    self.search::<true, true>(&board, alpha, beta, depth, 0, false, &mut root_pv);

                if self.aborted {
                    break 'deepening;
                }

                self.pv_iteration = root_pv
                    .into_iter()
                    .take_while(|mv| *mv != ChessMove::NULL_MOVE)
                    .collect();

                evaluation = self.evaluation_iteration;

                if evaluation <= alpha {
                    alpha = alpha.saturating_sub(delta);
                    delta += delta / 3;

                    continue;
                }
                if evaluation >= beta {
                    beta = beta.saturating_add(delta);
                    delta += delta / 3;

                    continue;
                }

                if !self.pv_iteration.is_empty() {
                    self.pv = self.pv_iteration.clone();
                    self.evaluation = self.evaluation_iteration;
                }

                break;
            }

            let elapsed = self.think_timer.elapsed();

            let search_info = SearchInfo {
                depth: depth as usize,
                seldepth: self.seldepth as usize,
                time: elapsed.as_millis() as usize,
                nodes: self.nodes,
                nps: (self.nodes as f32 * 1000.0 / (elapsed.as_millis() as usize).max(1) as f32).round() as usize,
                evaluation: self.evaluation as isize,
                _best_move: self.pv[0],
                pv: self.pv.clone(),
            };

            search_info.print();

            if self.time_management.soft_limit_reached(elapsed) || self.should_cancel_search() {
                break;
            }
        }

        println!(
            "bestmove {}",
            self.pv.first().copied().unwrap_or(fallback_move)
        );
    }

    pub fn should_cancel_search(&mut self) -> bool {
        self.aborted = self.aborted
            || self.cancelled.load(Ordering::Relaxed)
            || self.time_management.hard_limit_reached(self.think_timer);
        self.aborted
    }

    fn search<const IS_ROOT: bool, const IS_PV: bool>(
        &mut self,
        board: &Board,
        mut alpha: i32,
        mut beta: i32,
        depth: u8,
        ply: u8,
        cut_node: bool,
        pv: &mut [ChessMove],
    ) -> i32 {
        if depth == 0 {
            return self.search_captures::<IS_PV>(board, alpha, beta, ply, pv);
        }

        self.nodes += 1;
        if self.nodes & 1023 == 0 && self.should_cancel_search() {
            return 0;
        }

        let in_check = board.in_check();

        let zobrist_hash = board.hash();

        if !IS_ROOT {
            if board.is_fifty_move()
                || self.record_and_check_repetition(zobrist_hash, board.half_moves, ply)
            {
                return 0;
            }

            alpha = alpha.max(-Eval::MATE_SCORE + ply as i32);
            beta = beta.min(Eval::MATE_SCORE - ply as i32 - 1);

            if alpha >= beta {
                return alpha;
            }
        }

        let original_alpha = alpha;
        let mut legal_moves: u8 = 0;
        let mut max = -i32::MAX;
        let mut best_move = ChessMove::NULL_MOVE;

        let entry = self.transposition_table.probe(zobrist_hash);

        let tt_mv = entry.map_or(ChessMove::NULL_MOVE, |entry| entry.mv);
        let is_quiet = |mv: ChessMove| {
            !board.combined().is_set(mv.to)
                && mv.promotion().is_none()
                && (board.en_passant_square() != Some(mv.to)
                    || board.get_piece(mv.from) != Some(Piece::Pawn))
        };

        if let Some(entry) = entry
            && entry.depth >= depth
            && !IS_PV
            && !IS_ROOT
        {
            let corrected_score = Self::correct_mate_score(entry.score, ply);

            match entry.bound {
                Bound::Exact => {
                    return corrected_score;
                }
                Bound::Lower if corrected_score >= beta => {
                    if is_quiet(tt_mv)
                        && let Some(piece) = board.get_piece(tt_mv.from)
                    {
                        self.move_sorter.lock().unwrap().update_history(
                            tt_mv.to,
                            piece,
                            depth as i16 * depth as i16,
                        );
                    }

                    return corrected_score;
                }
                Bound::Upper if corrected_score <= alpha => {
                    return corrected_score;
                }
                _ => {}
            }
        }

        let eval = if let Some(entry) = entry {
            entry.eval
        } else {
            Eval::new(board).eval(#[cfg(feature = "tune")] &mut Trace::new())
        };
        self.eval_stack[ply as usize] = eval;

        let improving = if in_check {
            false
        } else if ply >= 2 {
            eval > self.eval_stack[(ply - 2) as usize]
        } else {
            false
        };

        if !IS_PV && !in_check {
            if eval >= beta + PARAMS.rfp_margin() * (depth as i32 - improving as i32) {
                return eval;
            }

            if eval >= beta
                && eval >= beta + PARAMS.nmp_offset() - PARAMS.nmp_margin_per_depth() * depth as i32
                && (board.occupancy(board.side_to_move)
                    ^ board.pieces_color(Piece::Pawn, board.side_to_move))
                .count_ones()
                    != 1
            {
                if let Ok(node_board) = board.make_null_move_new() {
                    let reduction = (PARAMS.nmp_reduction_base()
                        + depth as i32 / PARAMS.nmp_reduction_depth_div()
                        + 3.min((eval - beta) / PARAMS.nmp_eval_divisor())) as u8;

                    let previous_floor = self.repetition_floor;
                    self.repetition_floor = self.root_history_index + ply as usize + 1;

                    let mut score = -self.search::<false, false>(&node_board, -beta, -beta + 1, depth.saturating_sub(reduction), ply + 1, !cut_node, &mut []);

                    self.repetition_floor = previous_floor;

                    if score >= beta || self.aborted {
                        if Eval::mate_score(score) {
                            score = beta;
                        }

                        return score;
                    }
                }
            }

            if eval < alpha - PARAMS.razoring_margin_per_depth() * depth as i32 {
                let score = self.search_captures::<false>(board, alpha - 1, alpha, ply, &mut []);

                if score <= alpha || self.aborted {
                    return score;
                }
            }
        }

        let mut quiets = Vec::with_capacity(8);

        let can_prune_quiets = !IS_ROOT && !IS_PV && !in_check;

        // Weiss's move-count thresholds
        let depth_squared = (depth as u16).pow(2);
        let lmp_move_limit = if improving { 2 + depth_squared } else { depth_squared / 2 };
        let mut skip_quiets = false;

        let mut moves = board.generate_moves_vec(!EMPTY);
        if moves.len() > 1 {
            self.move_sorter.lock().unwrap().sort_moves(board, &mut moves, tt_mv, ply);
        }
        for mv in moves {
            let quiet = is_quiet(mv);

            if skip_quiets
                && quiet
                && !board.gives_check(mv)
                && mv != tt_mv
            {
                continue;
            }

            if let Ok(node_board) = board.make_move_new(mv) {
                legal_moves += 1;

                if !skip_quiets
                    && can_prune_quiets
                    && legal_moves as u16 > lmp_move_limit
                    && !Eval::mate_score(max)
                {
                    skip_quiets = true;
                }

                if quiet {
                    quiets.push(mv);
                }

                let new_depth = depth - 1 + node_board.in_check() as u8;
                let mut score = -i32::MAX;

                // Don't reduce on captures, promotions and checks, because of instabilities.
                if depth >= 3
                    && legal_moves >= 3
                    && quiet
                    && !node_board.in_check()
                {
                    // reduction quiet:   1 + log_3(depth) * log_3(legal_moves) * 1 / 2
                    // reduction capture: 0 + log_3(depth) * log_3(legal_moves) * 2 / 5

                    let mut reduction = self.reductions[depth.min(31) as usize][legal_moves.min(31) as usize];
                    reduction = reduction.saturating_sub(IS_PV as u8);
                    reduction = reduction.saturating_sub(IS_ROOT as u8);
                    reduction += (!improving) as u8;
                    reduction += cut_node as u8;

                    let lmr_depth = new_depth.saturating_sub(reduction).clamp(1, new_depth);

                    score = -self.search::<false, false>(&node_board, -alpha - 1, -alpha, lmr_depth, ply + 1, true, &mut []);

                    if score > alpha && lmr_depth < new_depth && !self.aborted {
                        score = -self.search::<false, false>(&node_board, -alpha - 1, -alpha, new_depth, ply + 1, !cut_node, &mut []);
                    }
                } else if !IS_PV || legal_moves > 1 {
                    score = -self.search::<false, false>(&node_board, -alpha - 1, -alpha, new_depth, ply + 1, !cut_node, &mut []);
                }

                let mut node_pv = [ChessMove::NULL_MOVE; 32];

                if IS_PV && (legal_moves == 1 || score > alpha) && !self.aborted {
                    score = if alpha == beta - 1 {
                        -self.search::<false, false>(&node_board, -beta, -alpha, new_depth, ply + 1, false, &mut [])
                    } else {
                        -self.search::<false, true>(&node_board, -beta, -alpha, new_depth, ply + 1, false, &mut node_pv)
                    }
                }

                if self.aborted {
                    return 0;
                }

                if score > max {
                    max = score;
                    best_move = mv;

                    if score > alpha {
                        alpha = score;

                        if IS_PV {
                            pv[0] = mv;
                            pv[1..].copy_from_slice(&node_pv[..31]);
                        }
                    }
                }
                if score >= beta {
                    self.transposition_table.store(
                        zobrist_hash,
                        depth,
                        ply,
                        score,
                        eval,
                        mv,
                        Bound::Lower,
                    );

                    if quiet {
                        self.move_sorter.lock().unwrap().update_history(
                            mv.to,
                            unsafe { board.get_piece(mv.from).unwrap_unchecked() },
                            depth as i16 * depth as i16,
                        );

                        quiets.pop();
                        for quiet in quiets {
                            self.move_sorter.lock().unwrap().update_history(
                                quiet.to,
                                unsafe { board.get_piece(quiet.from).unwrap_unchecked() },
                                -2 * depth as i16,
                            );
                        }

                        self.move_sorter.lock().unwrap().add_killer_move(mv, ply);
                    }

                    return score;
                }
            }
        }

        if legal_moves == 0 {
            if in_check {
                return -Eval::MATE_SCORE + ply as i32;
            } else {
                return 0;
            }
        }

        if best_move != ChessMove::NULL_MOVE {
            if max <= original_alpha {
                self.transposition_table.store(
                    zobrist_hash,
                    depth,
                    ply,
                    max,
                    eval,
                    best_move,
                    Bound::Upper,
                );
            } else {
                self.transposition_table.store(
                    zobrist_hash,
                    depth,
                    ply,
                    max,
                    eval,
                    best_move,
                    Bound::Exact,
                );
            }
        }

        max
    }

    fn search_captures<const IS_PV: bool>(&mut self, board: &Board, mut alpha: i32, mut beta: i32, ply: u8, pv: &mut [ChessMove]) -> i32 {
        self.seldepth = self.seldepth.max(ply);
        self.nodes += 1;
        if self.nodes & 1023 == 0 && self.should_cancel_search() {
            return 0;
        }

        let is_root = ply == 0;
        let in_check = board.in_check();

        let zobrist_hash = board.hash();

        if !is_root {
            if board.is_fifty_move()
                || self.record_and_check_repetition(zobrist_hash, board.half_moves, ply)
            {
                return 0;
            }

            alpha = alpha.max(-Eval::MATE_SCORE + ply as i32);
            beta = beta.min(Eval::MATE_SCORE - ply as i32 - 1);

            if alpha >= beta {
                return alpha;
            }
        }

        let entry = self.transposition_table.probe(zobrist_hash);

        let tt_mv = entry.map_or(ChessMove::NULL_MOVE, |entry| entry.mv);

        if let Some(entry) = entry
            && !IS_PV
        {
            let corrected_score = Self::correct_mate_score(entry.score, ply);

            match entry.bound {
                Bound::Exact => return corrected_score,
                Bound::Lower if corrected_score >= beta => return corrected_score,
                Bound::Upper if corrected_score <= alpha => return corrected_score,
                _ => {}
            }
        }

        let eval = if let Some(entry) = entry {
            entry.eval
        } else {
            Eval::new(board).eval(#[cfg(feature = "tune")] &mut Trace::new())
        };

        let stand_pat = if in_check {
            -i32::MAX
        } else {
            eval
        };

        if !in_check {
            if stand_pat >= beta {
                return stand_pat;
            }
            if stand_pat > alpha {
                alpha = stand_pat;
            }
        }

        let original_alpha = alpha;
        let mut legal_moves = 0;
        let mut max = stand_pat;
        let mut best_move = ChessMove::NULL_MOVE;

        let futility_base = stand_pat + PARAMS.futility_margin();

        // const DELTA: i32 = 1000;
        // if stand_pat + DELTA < alpha {
        //     return stand_pat;
        // }

        let mut moves = if in_check {
            board.generate_moves_vec(!EMPTY)
        } else {
            board.generate_moves_vec(board.occupancy(!board.side_to_move))
        };
        if moves.len() > 1 {
            self.move_sorter.lock().unwrap().sort_moves(board, &mut moves, tt_mv, ply);
        }
        for mv in moves {
            if !in_check {
                // if legal_moves > 5
                //     && !board.gives_check(mv)
                //     && mv.promotion().is_none()
                // {
                //     continue;
                // }

                if let Some(captured) = board.get_piece(mv.to)
                    && !board.gives_check(mv)
                    && mv.promotion().is_none()
                {
                    let futility_score = futility_base + eg(PIECE_VALUES[captured.to_index()]) as i32;

                    if futility_score <= alpha {
                        continue;
                    }

                    if MoveSorter::see(board, mv) < 0 {
                        continue;
                    }
                }
            }

            if let Ok(node_board) = board.make_move_new(mv) {
                let mut node_pv = [ChessMove::NULL_MOVE; 32];

                legal_moves += 1;

                let score = if alpha == beta - 1 {
                    -self.search_captures::<false>(&node_board, -beta, -alpha, ply + 1, &mut [])
                } else {
                    -self.search_captures::<true>(&node_board, -beta, -alpha, ply + 1, &mut node_pv)
                };

                if self.aborted {
                    return 0;
                }

                if score > max {
                    max = score;
                    best_move = mv;

                    if score > alpha {
                        alpha = score;

                        if IS_PV {
                            pv[0] = mv;
                            pv[1..].copy_from_slice(&node_pv[..31]);
                        }
                    }
                }
                if score >= beta {
                    self.transposition_table.store(
                        zobrist_hash,
                        0,
                        ply,
                        score,
                        eval,
                        mv,
                        Bound::Lower,
                    );

                    return score;
                }
            }
        }

        if legal_moves == 0 && in_check {
            return -Eval::MATE_SCORE + ply as i32;
        }

        if best_move != ChessMove::NULL_MOVE {
            if max <= original_alpha {
                self.transposition_table.store(
                    zobrist_hash,
                    0,
                    ply,
                    max,
                    eval,
                    best_move,
                    Bound::Upper,
                );
            } else {
                self.transposition_table.store(
                    zobrist_hash,
                    0,
                    ply,
                    max,
                    eval,
                    best_move,
                    Bound::Exact,
                );
            }
        }

        max
    }

    fn record_and_check_repetition(&mut self, hash: u64, half_moves: u8, ply: u8) -> bool {
        let index = self.root_history_index + ply as usize;
        self.position_history[index] = hash;

        let max_distance = (half_moves as usize).min(index - self.repetition_floor);
        let mut matched_once = false;

        for distance in (4..=max_distance).step_by(2) {
            let previous = index - distance;
            if self.position_history[previous] == hash {
                // Cycle inside the search scored as a draw.
                if previous > self.root_history_index || matched_once {
                    return true;
                }
                matched_once = true;
            }
        }

        false
    }

    fn correct_mate_score(score: i32, ply: u8) -> i32 {
        if Eval::mate_score(score) {
            let sign = score.signum();
            return score - sign * ply as i32;
        }
        score
    }
}
