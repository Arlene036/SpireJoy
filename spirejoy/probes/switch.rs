// Instrumentation in the disposable simulation copy. Only a real step can arm it.
use std::cell::RefCell;
#[derive(Default, Clone, Debug)]
pub struct Switch {
    pending: bool,
    active: bool,
    cards: [u32; 2],
    slot: u32,
    pub order: Vec<u32>,
    pub masked: bool,
    pub attempted: Vec<u32>,
    pub blocked: Vec<u32>,
}
thread_local!(static SWITCH: RefCell<Switch> = RefCell::new(Switch::default()));
fn stepping() -> bool {
    super::OBSERVER.with(|o| o.get().is_some())
}
pub fn configure(cards: [u32; 2], slot: u32) {
    SWITCH.with(|s| {
        s.replace(Switch {
            pending: true,
            cards,
            slot,
            ..Switch::default()
        });
    });
}
pub fn enter(order: impl Iterator<Item = u32>) {
    if stepping() {
        SWITCH.with_borrow_mut(|s| {
            s.active = std::mem::take(&mut s.pending);
            if s.active {
                s.order = order.collect();
            }
        });
    }
}
pub fn disable_slot(slot: u32) -> bool {
    stepping()
        && SWITCH.with_borrow_mut(|s| {
            if s.active && s.slot == slot {
                s.masked = true;
                return true;
            }
            false
        })
}
pub fn block(uid: u32) -> bool {
    stepping()
        && SWITCH.with_borrow_mut(|s| {
            if s.active {
                s.attempted.push(uid);
                if s.cards.contains(&uid) {
                    s.blocked.push(uid);
                    return true;
                }
            }
            false
        })
}
pub fn take() -> Switch {
    SWITCH.with(|s| s.take())
}
