//! Additional fixed-position forks on independently replayed parent trajectories.
#[allow(dead_code)]
#[path = "v8_fork.rs"]
mod standard;

fn main() -> std::io::Result<()> {
    let offsets: Vec<usize> = std::env::args()
        .nth(7)
        .unwrap()
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();
    standard::run(Some(offsets.try_into().unwrap()))
}
