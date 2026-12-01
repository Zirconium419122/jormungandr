use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Hash, Default)]
pub enum TimeManagement {
    #[default]
    None,
    MoveTime { time: usize },
    TimeLeft { soft: usize, hard: usize },
}

impl TimeManagement {
    pub fn new(
        move_time: Option<usize>,
        time: Option<usize>,
        time_inc: Option<usize>,
        moves_to_go: Option<usize>,
    ) -> TimeManagement {
        if let Some(move_time) = move_time {
            TimeManagement::MoveTime {
                time: move_time.max(1),
            }
        } else if let Some(time) = time {
            let available = time.saturating_sub(1);
            let horizon = moves_to_go.filter(|&moves| moves > 0).unwrap_or(20);

            let soft = (available / horizon)
                .saturating_add(time_inc.unwrap_or(0) / 2)
                .max(1)
                .min(available);
            let hard = soft.saturating_mul(3).min(available);

            TimeManagement::TimeLeft { soft, hard }
        } else {
            TimeManagement::None
        }
    }

    pub fn soft_limit_reached(&self, elapsed: Duration) -> bool {
        matches!(self, Self::TimeLeft { soft, .. } if elapsed.as_millis() >= *soft as u128)
    }

    pub fn hard_limit_reached(&self, timer: Instant) -> bool {
        let hard = match *self {
            Self::None => return false,
            Self::MoveTime { time } => time,
            Self::TimeLeft { hard, .. } => hard,
        };

        timer.elapsed().as_millis() >= hard as u128
    }
}
