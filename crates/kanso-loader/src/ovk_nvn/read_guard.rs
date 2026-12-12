//! Read guard for game memory (`sdmc:/kanso/guard_reads`), a measurement.
//!
//! Super Smash Bros. Ultimate dies with a data abort (2168-0002) soon after "Smash" is chosen in its menu (runs
//! 2026-12-12-ssbu48 to ssbu51). The last samples before the end show the main thread replaying NVN commands and
//! copying from game memory. Every such read gets its pointer from [`super::ovk_cpu_ptr_range`]. With this switch
//! the pointer is checked with `svcQueryMemory` before it is handed out: memory that is not mapped readable is
//! not given to the caller (null, or a shorter span), and the event is kept for the heartbeat to log.
//!
//! Reading the result: the game survives and `[guard]` lines name the GPU address, the source (pool or virtual
//! space) and the memory block, so the cause is named; or the game still dies, and Kanso's reads of game memory
//! through this function are ruled out.

use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use crate::ffi_switch::{svcQueryMemory, MemoryInfo};

/// Set from the switch file at start.
pub static ON: AtomicBool = AtomicBool::new(false);

/// Where a pointer came from.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Source {
    Pool,
    Vspace,
}

/// Events kept for the log at most.
const KEPT: usize = 16;
/// Blocks looked at past the first one, for a span over adjacent mappings.
const MAX_BLOCKS: u32 = 8;

static EVENTS: AtomicU32 = AtomicU32::new(0);
static LOGGED: AtomicU32 = AtomicU32::new(0);
static LAST_TOTAL: AtomicU32 = AtomicU32::new(0);
static CHECKS: AtomicU64 = AtomicU64::new(0);
/// Per event: gpu address, cpu pointer, span asked, span readable, block (addr), block type/perm/source packed.
static KEPT_EVENTS: [[AtomicU64; 6]; KEPT] = [const { [const { AtomicU64::new(0) }; 6] }; KEPT];

/// How many bytes from `ptr` on are mapped readable, up to `want`.
///
/// # Safety
/// Calls `svcQueryMemory`.
unsafe fn readable_span(ptr: u64, want: u64, first: &mut MemoryInfo) -> u64 {
    let mut pi = 0u32;
    if svcQueryMemory(first, &mut pi, ptr) != 0 || first.type_ == 0 || first.perm & 1 == 0 {
        return 0;
    }
    let end = ptr.saturating_add(want);
    let mut ok_end = first.addr.saturating_add(first.size);
    let mut blocks = 0;
    while ok_end < end && blocks < MAX_BLOCKS {
        let mut next = MemoryInfo::default();
        if svcQueryMemory(&mut next, &mut pi, ok_end) != 0 || next.type_ == 0 || next.perm & 1 == 0 {
            break;
        }
        ok_end = next.addr.saturating_add(next.size);
        blocks += 1;
    }
    // Past MAX_BLOCKS adjacent readable blocks the rest is taken as readable: only an unmapped block shortens.
    if blocks == MAX_BLOCKS && ok_end < end {
        return want;
    }
    ok_end.min(end) - ptr
}

/// Packs what the log needs of a block and the source.
pub(crate) const fn pack_block(type_: u32, perm: u32, source: Source) -> u64 {
    (type_ as u64) | ((perm as u64) << 32) | ((matches!(source, Source::Vspace) as u64) << 63)
}

/// Checks a pointer that [`super::ovk_cpu_ptr_range`] is about to return; gives the pointer and the span to hand
/// out. Unchanged when the switch is off.
///
/// # Safety
/// Calls `svcQueryMemory`; logs nothing (the caller may hold the shim lock or be a game thread outside it).
pub(crate) unsafe fn check(gpu: u64, ptr: *const u8, avail: usize, source: Source) -> (*const u8, usize) {
    if !ON.load(Ordering::Relaxed) || ptr.is_null() || avail == 0 {
        return (ptr, avail);
    }
    CHECKS.fetch_add(1, Ordering::Relaxed);
    let mut block = MemoryInfo::default();
    let ok = readable_span(ptr as u64, avail as u64, &mut block) as usize;
    if ok == avail {
        return (ptr, avail);
    }
    let i = EVENTS.fetch_add(1, Ordering::AcqRel) as usize;
    if i < KEPT {
        let e = &KEPT_EVENTS[i];
        e[0].store(gpu, Ordering::Relaxed);
        e[1].store(ptr as u64, Ordering::Relaxed);
        e[2].store(avail as u64, Ordering::Relaxed);
        e[3].store(ok as u64, Ordering::Relaxed);
        e[4].store(block.addr, Ordering::Relaxed);
        e[5].store(pack_block(block.type_, block.perm, source), Ordering::Release);
    }
    if ok == 0 {
        (core::ptr::null(), 0)
    } else {
        (ptr, ok)
    }
}

/// Logs the events since the last call and a count. Called by the heartbeat thread.
pub fn log_new(sink: &mut dyn FnMut(core::fmt::Arguments<'_>)) {
    if !ON.load(Ordering::Relaxed) {
        return;
    }
    let total = EVENTS.load(Ordering::Acquire);
    let done = LOGGED.load(Ordering::Relaxed);
    let upto = total.min(KEPT as u32);
    for i in done..upto {
        let e = &KEPT_EVENTS[i as usize];
        let packed = e[5].load(Ordering::Acquire);
        sink(format_args!(
            "[guard] #{i} gpu=0x{:x} cpu=0x{:x} span asked=0x{:x} readable=0x{:x} block at 0x{:x} type=0x{:x} perm=0x{:x} from {}",
            e[0].load(Ordering::Relaxed),
            e[1].load(Ordering::Relaxed),
            e[2].load(Ordering::Relaxed),
            e[3].load(Ordering::Relaxed),
            e[4].load(Ordering::Relaxed),
            packed & 0xffff_ffff,
            (packed >> 32) & 0x7fff_ffff,
            if packed >> 63 != 0 { "virtual space" } else { "pool" }
        ));
    }
    if upto > done {
        LOGGED.store(upto, Ordering::Relaxed);
    }
    if LAST_TOTAL.swap(total, Ordering::Relaxed) != total {
        sink(format_args!("[guard] {total} unreadable spans so far in {} checks", CHECKS.load(Ordering::Relaxed)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_packed_block_keeps_type_perm_and_source() {
        let p = pack_block(0x4, 0x3, Source::Vspace);
        assert_eq!(p & 0xffff_ffff, 0x4);
        assert_eq!((p >> 32) & 0x7fff_ffff, 0x3);
        assert_eq!(p >> 63, 1);
        assert_eq!(pack_block(0x5, 0x1, Source::Pool) >> 63, 0);
    }

    #[test]
    fn the_guard_leaves_pointers_alone_when_off() {
        let x = 7u8;
        let (p, n) = unsafe { check(0x1000, &x, 1, Source::Pool) };
        assert_eq!((p, n), (&x as *const u8, 1));
    }
}
