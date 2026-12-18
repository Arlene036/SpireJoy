// Synchronous provenance at the resource API boundary. Occupying the
// play stack is not proof of causing a nested gain or draw.
use std::cell::Cell;
use std::panic::Location;

type Origin = (&'static str, u32, u32);
thread_local! {
    static SOURCE: Cell<Option<Origin>> = const { Cell::new(None) };
}

#[derive(Debug)]
pub struct Restore(Option<Origin>);

impl Drop for Restore {
    fn drop(&mut self) {
        SOURCE.set(self.0);
    }
}

pub fn scope(s: &crate::CombatState, loc: &'static Location<'static>) -> Restore {
    let file = loc
        .file()
        .rsplit_once("/src/")
        .map_or("unresolved", |p| p.1);
    let uid = s.resolving_card.map_or(0, |u| u.get());
    Restore(SOURCE.replace(Some((file, loc.line(), uid))))
}

pub fn current() -> Origin {
    SOURCE.get().unwrap_or(("unresolved", 0, 0))
}
