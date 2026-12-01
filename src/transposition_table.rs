use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};

use chessframe::chess_move::ChessMove;

use crate::{config::EngineConfig, eval::Eval};

const MEGABYTE: usize = 1024 * 1024;

fn allocate(num_entries: usize) -> *mut Entry {
    #[cfg(target_os = "linux")]
    use libc::{MADV_HUGEPAGE, MADV_POPULATE_WRITE, MAP_ANONYMOUS, MAP_PRIVATE, PROT_READ, PROT_WRITE, madvise, mmap};

    let size = num_entries * std::mem::size_of::<Entry>();

    #[cfg(target_os = "linux")]
    let ptr = unsafe {
        let ptr = mmap(std::ptr::null_mut(), size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        madvise(ptr, size, MADV_HUGEPAGE);
        madvise(ptr, size, MADV_POPULATE_WRITE);
        ptr.cast()
    };

    #[cfg(not(target_os = "linux"))]
    let ptr = unsafe {
        let layout = std::alloc::Layout::from_size_align(size, std::mem::align_of::<Entry>()).unwrap();
        std::alloc::alloc_zeroed(layout).cast()
    };

    ptr
}

fn deallocate(ptr: *mut Entry, num_entries: usize) {
    #[cfg(target_os = "linux")]
    use libc::munmap;

    let size = num_entries * std::mem::size_of::<Entry>();

    #[cfg(target_os = "linux")]
    unsafe {
        munmap(ptr.cast(), size);
    }

    #[cfg(not(target_os = "linux"))]
    unsafe {
        let layout = std::alloc::Layout::from_size_align(size, std::mem::align_of::<Entry>()).unwrap();
        std::alloc::dealloc(ptr.cast(), layout);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Hash, Default)]
pub enum Bound {
    #[default]
    None,
    Exact,
    Upper,
    Lower,
}

#[derive(Clone, Copy, PartialEq, PartialOrd)]
pub struct Entry {
    pub zobrist: u64,
    pub depth: u8,
    pub score: i32,
    pub eval: i32,
    pub mv: ChessMove,
    pub bound: Bound,
}

impl Entry {
    pub fn empty() -> Entry {
        Entry {
            zobrist: 0,
            depth: 0,
            score: 0,
            eval: 0,
            bound: Bound::None,
            mv: ChessMove::NULL_MOVE,
        }
    }
}

pub struct TranspositionTable {
    entries: AtomicPtr<Entry>,
    len: AtomicUsize,
}

impl Default for TranspositionTable {
    fn default() -> Self {
        let size_mb = EngineConfig::default().hash_size_mb;
        Self::with_size_mb(size_mb)
    }
}

impl Drop for TranspositionTable {
    fn drop(&mut self) {
        deallocate(self.ptr(), self.len());
    }
}

impl TranspositionTable {
    pub fn with_capacity(num_entries: usize) -> TranspositionTable {
        let ptr = allocate(num_entries);

        TranspositionTable {
            entries: AtomicPtr::new(ptr),
            len: AtomicUsize::new(num_entries),
        }
    }

    pub fn with_size_mb(size_mb: usize) -> TranspositionTable {
        let entry_size = std::mem::size_of::<Entry>();
        let num_entries = (size_mb * 1024 * 1024) / entry_size;

        Self::with_capacity(num_entries)
    }

    pub fn resize(&self, size_mb: usize) {
        let entry_size = std::mem::size_of::<Entry>();
        let num_entries = size_mb * MEGABYTE / entry_size;

        deallocate(self.ptr(), self.len());

        let ptr = allocate(num_entries);

        self.entries.store(ptr, Ordering::Release);
        self.len.store(num_entries, Ordering::Release);
    }

    const fn index(zobrist: u64, len: usize) -> usize {
        (((zobrist as u128) * (len as u128)) >> 64) as usize
    }

    fn len(&self) -> usize {
        self.len.load(Ordering::Relaxed)
    }

    fn ptr(&self) -> *mut Entry {
        self.entries.load(Ordering::Relaxed)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn store(
        &self,
        zobrist: u64,
        depth: u8,
        ply: u8,
        mut score: i32,
        eval: i32,
        mv: ChessMove,
        bound: Bound,
    ) {
        let index = Self::index(zobrist, self.len());

        if Eval::mate_score(score) {
            let sign = score.signum();
            score += sign * ply as i32;
        }

        unsafe {
            let entry = self.ptr().add(index);
            let replacement_entry = Entry {
                zobrist,
                depth,
                score,
                eval,
                mv,
                bound,
            };

            if (*entry).zobrist == zobrist {
                if (*entry).depth <= depth {
                    *entry = replacement_entry;
                }
            } else {
                *entry = replacement_entry;
            }
        }
    }

    pub fn probe(&self, zobrist: u64) -> Option<Entry> {
        let index = Self::index(zobrist, self.len());

        unsafe {
            let entry = *self.ptr().add(index);
            if entry != Entry::empty() && entry.zobrist == zobrist {
                Some(entry)
            } else {
                None
            }
        }
    }
}
