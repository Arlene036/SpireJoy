//! Check the instrumented simulator's resource scope without constructing a full run.
//!
//! ```
//! assert_eq!(sts2_core::event_log::origin::current(), ("unresolved", 0, 0));
//! ```

#[cfg(test)]
mod tests {
    use std::panic::Location;
    use sts2_core::event_log::origin::{current, scope};
    use sts2_core::CombatState;

    #[test]
    fn nested_calls_restore_the_real_caller() {
        let state = CombatState::default();
        let empty = current();
        let outer = scope(&state, Location::caller());
        let saved = current();
        assert_ne!(saved, empty);
        {
            let _nested = scope(&state, Location::caller());
            assert_ne!(current(), saved);
        }
        assert_eq!(current(), saved);
        drop(outer);
        assert_eq!(current(), empty);
    }

    #[test]
    fn workers_do_not_inherit_sources() {
        let state = CombatState::default();
        let empty = current();
        let _active = scope(&state, Location::caller());
        assert_ne!(current(), empty);
        assert_eq!(std::thread::spawn(current).join().unwrap(), empty);
    }
}
