# Jormungandr

Jormungandr is a chess engine written in Rust. It speaks the Universal Chess Interface (UCI) protocol and works with UCI-compatible chess GUIs.

## Features

- Bitboard move generation provided by chessframe.
- Iterative deepening with principal variation search, aspiration windows, and quiescence search.
- Null-move pruning, reverse futility pruning, razoring, late move pruning and reductions, and check extensions.
- A transposition table and move ordering based on static exchange evaluation, killer moves, and move history.
- Tapered middlegame and endgame evaluation using material, piece-square tables, mobility, pawn structure, and king safety.
- Fixed-depth and fixed-move-time analysis, plus clock-based time management with increments.

## Build and run

With a stable Rust toolchain installed, run the following from the repository root. Cargo fetches the [chessframe](https://github.com/Zirconium419122/chessframe) dependency from GitHub.

```sh
cargo build --release
```

Add `target/release/jormungandr` (`jormungandr.exe` on Windows) as a UCI engine in your chess GUI, or run it in a terminal and enter `uci` to check that it responds with `uciok`.

## UCI options

| Option    | Default | Range    | Description                              |
| --------- | ------: | -------: | ---------------------------------------- |
| `Hash`    | 256     | 1–65,535 | Transposition table size in MiB.         |
| `Threads` | 1       | 1        | Jormungandr searches on a single thread. |

For automated tuning, build with `cargo build --release --features spsa`. The resulting binary lists extra UCI options for pruning and reduction parameters in its `uci` response.

## License

Licensed under the [GNU General Public License v3.0](LICENSE).
