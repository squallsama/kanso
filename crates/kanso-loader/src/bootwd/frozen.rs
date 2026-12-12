//! Frozen-thread watch (`sdmc:/kanso/wd_frozen`), for a game that dies late without a report.
//!
//! On Switch 2 a thread that faults stays where it faulted, with all its registers, until the system ends the
//! process some seconds later (Super Smash Bros. Ultimate: 2.8 s, run 2026-12-09-ssbu09). The dense phase finds
//! that thread but slows the game so much that a late death takes minutes and the game goes another way (run
//! ssbu14). This watch samples every game thread only every [`STEP_MS`] ms after the first frame, at full game
//! speed, and logs a thread whose registers did not change for [`FROZEN_MS`] ms while it is not in a kernel call:
//! its registers, the instructions at its pc, its callers, and which of its registers point at no memory, to
//! `sdmc:/kanso/wd_frozen.log`.
//!
//! A thread that faulted may also refuse to be paused, and then its registers cannot be read (Ori, run
//! 2026-12-11-ori3: rc=0xfa01 for both). So the watch keeps each thread's last good sample and logs it with a
//! refusal: where the thread was at most [`STEP_MS`] ms before, and the code addresses on its stack below and
//! above that sp as they are now, which hold the frames of the calls it made since. A closed handle (rc=0xe401,
//! a thread that ended and was closed) is logged in one short line and not counted, so that threads which end
//! normally cannot use up the reports (run 2026-12-09-ssbu18: eight such lines and then no more reports).
//!
//! Run 2026-12-12-ssbu49 (Smash dies when "Smash" is chosen in its menu) logged no thread at all, so this watch
//! now also:
//! - logs a refusal at once, not after [`FROZEN_MS`] ms, in case the process ends sooner;
//! - counts a thread as waiting in the kernel only when its pc is the `svc` itself (as every waiting thread shows
//!   on Switch 2); a pc right after an `svc` is a thread that came back and stopped there, for example on a
//!   store of the call's result through a bad pointer;
//! - writes a line each second with how many threads it paused and how many refused, so the log shows how long
//!   the watch ran and what it saw.
//!
//! Run 2026-12-12-ssbu50 showed the watch alive until about a second before the end and still no frozen or
//! refusing thread: the process is most likely ended within one step after the fault. So each step also writes
//! every listed thread that is not waiting in the kernel (pc, lr and callers) to `sdmc:/kanso/wd_trail.log`. The
//! last step in that file gives where each running thread was at most [`STEP_MS`] ms before the end.

use core::fmt::Write as _;
use core::sync::atomic::{AtomicBool, Ordering};

use super::{frame_chain, get_thread_context3, read_u64_checked, set_thread_activity, ThreadContext, MAX_THREADS};
use crate::ffi_switch::{arm_get_system_tick, arm_get_system_tick_freq, svcQueryMemory, svcSleepThread, MemoryInfo};
use crate::prof::StackBuf;
use crate::shims::core::log_rust;

/// How often the threads are sampled.
const STEP_MS: u64 = 20;
/// How long a thread must stay unchanged outside a kernel call to be logged.
const FROZEN_MS: u64 = 200;
/// Threads logged at most.
const MAX_REPORTS: u32 = 16;
/// Refusals logged at most; they do not end the watch.
const MAX_REFUSAL_REPORTS: u32 = 32;
/// Short lines for closed handles at most.
const MAX_CLOSED_LINES: u32 = 32;
/// The kernel's answer for a closed handle.
const RC_INVALID_HANDLE: u32 = 0xe401;
/// How far below the last sampled sp the stack is scanned for the frames of later calls.
const BELOW_SP: u64 = 0x1000;
/// Code addresses logged at most per scan.
const SCAN_CODE: usize = 32;

/// One step of the trail; only the watchdog thread touches it.
static mut TRAIL: StackBuf<16384> = StackBuf::new();

/// A thread's last good sample: when it was taken and the registers that locate the thread.
#[derive(Clone, Copy, Default)]
struct Last {
    at_ms: u64,
    pc: u64,
    lr: u64,
    sp: u64,
    fp: u64,
    x: [u64; 29],
    frames: [u64; 12],
    n_frames: usize,
}

/// The last good sample of each thread; only the watchdog thread touches it.
static mut LAST: [Last; MAX_THREADS] =
    [Last { at_ms: 0, pc: 0, lr: 0, sp: 0, fp: 0, x: [0; 29], frames: [0; 12], n_frames: 0 }; MAX_THREADS];

static ARMED: AtomicBool = AtomicBool::new(false);

/// Arms the watch when the switch file exists. Called at the watchdog's start.
///
/// # Safety
/// Call when the card's file system is usable.
pub unsafe fn arm_from_file() {
    if crate::nso_loader::file_exists_non_dir("sdmc:/kanso/wd_frozen") {
        ARMED.store(true, Ordering::Release);
        log_rust(format_args!(
            "[boot-wd] frozen watch: on (sdmc:/kanso/wd_frozen); after the first frame each thread is sampled every {STEP_MS} ms"
        ));
    }
}

/// Whether a word is an `svc`: at or right before a sampled pc, the thread waits in the kernel and the same
/// registers mean nothing.
const fn is_svc(word: u32) -> bool {
    word & 0xffe0_001f == 0xd400_0001
}

/// What stays the same while a thread does not run: pc, sp, lr and all general registers.
fn fingerprint(ctx: &ThreadContext) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for v in ctx.x.iter().chain([ctx.fp, ctx.lr, ctx.sp, ctx.pc].iter()) {
        h = (h ^ v).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Per thread: the fingerprint, since when it is unchanged, and whether the thread was logged already.
#[derive(Clone, Copy, Default)]
struct Track {
    print: u64,
    since_ms: u64,
    logged: bool,
}

impl Track {
    /// Takes a new sample at `now_ms`; true when the thread is frozen now and was not logged before.
    fn step(&mut self, print: u64, in_kernel: bool, now_ms: u64) -> bool {
        if print != self.print || in_kernel {
            *self = Track { print, since_ms: now_ms, logged: self.logged && print == self.print };
            return false;
        }
        if self.logged || now_ms.saturating_sub(self.since_ms) < FROZEN_MS {
            return false;
        }
        self.logged = true;
        true
    }
}

/// The 32-bit word at `addr`, when it is mapped readable.
unsafe fn read_u32(addr: u64) -> Option<u32> {
    let w = read_u64_checked(addr & !7)?;
    Some((w >> ((addr & 4) * 8)) as u32)
}

/// Writes one frozen thread to `out`.
unsafe fn report(out: &mut StackBuf<4096>, handle: u32, ctx: &ThreadContext, frozen_ms: u64) {
    let mut frames = [0u64; 12];
    let k = frame_chain(ctx, &mut frames);
    let _ = writeln!(
        out,
        "thread 0x{handle:x} unchanged for {frozen_ms} ms outside a kernel call: pc=0x{:x} lr=0x{:x} sp=0x{:x} fp=0x{:x} ret={:x?}",
        ctx.pc,
        super::return_address(ctx.lr),
        ctx.sp,
        ctx.fp,
        &frames[..k]
    );
    let _ = writeln!(out, "  x0..x28={:x?}", &ctx.x);
    let code: [Option<u32>; 5] = core::array::from_fn(|i| read_u32(ctx.pc.wrapping_sub(8).wrapping_add(4 * i as u64)));
    let _ = writeln!(out, "  code at pc-8..pc+8={code:x?}");
    for (r, &v) in ctx.x.iter().enumerate() {
        if !(0x1000_0000..1u64 << 39).contains(&v) {
            continue;
        }
        let mut mi = MemoryInfo::default();
        let mut pi = 0u32;
        if svcQueryMemory(&mut mi, &mut pi, v) == 0 && (mi.type_ == 0 || mi.perm & 3 != 3) {
            let _ = writeln!(
                out,
                "  x{r}=0x{v:x} in block 0x{:x}+0x{:x} type=0x{:x} perm=0x{:x}",
                mi.addr, mi.size, mi.type_, mi.perm
            );
        }
    }
}

/// The code addresses in the words from `from` to `to` (inside the memory block of `from`), each with its offset
/// from `base`.
unsafe fn scan_code(from: u64, to: u64, base: u64, out: &mut [(u64, i64); SCAN_CODE]) -> usize {
    let from = from & !7;
    let mut block = MemoryInfo::default();
    let mut pi = 0u32;
    if from == 0 || svcQueryMemory(&mut block, &mut pi, from) != 0 || block.perm & 1 == 0 {
        return 0;
    }
    let end = to.min(block.addr + block.size);
    let mut seen = MemoryInfo::default();
    let mut n = 0;
    let mut at = from;
    while at + 8 <= end && n < out.len() {
        let word = super::return_address(core::ptr::read_volatile(at as *const u64));
        if super::is_code(word, &mut seen) {
            out[n] = (word, at.wrapping_sub(base) as i64);
            n += 1;
        }
        at += 8;
    }
    n
}

/// Writes a thread's last good sample and the code on its stack around that sp, as it is now.
unsafe fn report_last(out: &mut StackBuf<4096>, last: &Last, now_ms: u64) {
    if last.sp == 0 {
        let _ = writeln!(out, "  no good sample of this thread");
        return;
    }
    let _ = writeln!(
        out,
        "  last good sample {} ms before: pc=0x{:x} lr=0x{:x} sp=0x{:x} fp=0x{:x} ret={:x?}",
        now_ms.saturating_sub(last.at_ms),
        last.pc,
        super::return_address(last.lr),
        last.sp,
        last.fp,
        &last.frames[..last.n_frames]
    );
    let _ = writeln!(out, "  x0..x28 then={:x?}", &last.x);
    let mut code = [(0u64, 0i64); SCAN_CODE];
    let below = last.sp.saturating_sub(BELOW_SP);
    let k = scan_code(below, last.sp, last.sp, &mut code);
    let _ = writeln!(out, "  code on the stack now, below that sp (addr, offset): {:x?}", &code[..k]);
    let k = scan_code(last.sp, last.sp + 0x2000, last.sp, &mut code);
    let _ = writeln!(out, "  code on the stack now, from that sp up (addr, offset): {:x?}", &code[..k]);
}

/// Runs the watch until the process ends, when it is armed. Call from the watchdog thread after the first frame.
///
/// # Safety
/// Call from the watchdog thread only.
pub unsafe fn watch_if_armed() {
    if !ARMED.load(Ordering::Acquire) {
        return;
    }
    // The report goes through an fs session of its own: the frozen thread can hold the shim lock that
    // `log_rust` takes (Smash's main thread replays NVN commands under it).
    let mut file = match super::rawfile::RawFile::create(c"/kanso/wd_frozen.log") {
        Ok(f) => f,
        Err(why) => {
            log_rust(format_args!("[boot-wd] frozen watch: cannot make the report file ({why})"));
            return;
        }
    };
    let mut trail_file = super::rawfile::RawFile::create(c"/kanso/wd_trail.log").ok();
    log_rust(format_args!(
        "[boot-wd] frozen watch: running, reports go to sdmc:/kanso/wd_frozen.log, the trail to sdmc:/kanso/wd_trail.log ({})",
        if trail_file.is_some() { "open" } else { "cannot make it" }
    ));
    let trail = &mut *core::ptr::addr_of_mut!(TRAIL);
    let mut out = StackBuf::<4096>::new();
    let freq = arm_get_system_tick_freq().max(1);
    let mut tracks = [Track::default(); MAX_THREADS];
    let mut refusals = [Track::default(); MAX_THREADS];
    let mut ctx = core::mem::MaybeUninit::<ThreadContext>::zeroed();
    let mut reports = 0u32;
    let mut closed_lines = 0u32;
    let mut refusal_reports = 0u32;
    let start_ms = arm_get_system_tick() * 1000 / freq;
    let mut refusal_logged = [false; MAX_THREADS];
    let (mut paused_ok, mut refused, mut last_alive_ms) = (0u32, 0u32, start_ms);
    while reports < MAX_REPORTS {
        let tick_ms = arm_get_system_tick() * 1000 / freq;
        if tick_ms.saturating_sub(last_alive_ms) >= 1000 {
            out.clear();
            let n = super::N_THREADS.load(Ordering::Acquire).min(MAX_THREADS);
            let _ = writeln!(
                out,
                "{} ms: alive, {n} threads listed, paused {paused_ok} times, refused {refused} times since the last line",
                tick_ms - start_ms
            );
            let _ = file.write(out.as_bytes());
            (paused_ok, refused, last_alive_ms) = (0, 0, tick_ms);
        }
        svcSleepThread((STEP_MS * 1_000_000) as i64);
        let n = super::N_THREADS.load(Ordering::Acquire).min(MAX_THREADS);
        trail.clear();
        for i in 0..n {
            let track = &mut tracks[i];
            let h = super::THREADS[i].load(Ordering::Acquire);
            if h == 0 {
                continue;
            }
            let section = super::pause_section();
            let pause_rc = set_thread_activity(h, true);
            if pause_rc != 0 {
                // A thread that faulted may no longer be paused: its registers are read anyway, once it was
                // refused for long enough.
                drop(section);
                let now_ms = arm_get_system_tick() * 1000 / freq;
                refused += 1;
                let _ = refusals[i].step(u64::from(pause_rc), false, now_ms);
                if !refusal_logged[i] && refusal_reports < MAX_REFUSAL_REPORTS {
                    refusal_logged[i] = true;
                    out.clear();
                    let refused_ms = now_ms - refusals[i].since_ms;
                    let at_ms = now_ms - start_ms;
                    if pause_rc == RC_INVALID_HANDLE {
                        if closed_lines < MAX_CLOSED_LINES {
                            closed_lines += 1;
                            let _ = writeln!(
                                out,
                                "{at_ms} ms: thread 0x{h:x} handle closed (rc=0x{pause_rc:x}), not counted"
                            );
                            let _ = file.write(out.as_bytes());
                        }
                        continue;
                    }
                    let ctx_rc = get_thread_context3(ctx.as_mut_ptr(), h);
                    let _ = writeln!(
                        out,
                        "{at_ms} ms: thread 0x{h:x} refused to pause for {refused_ms} ms: rc=0x{pause_rc:x}; reading its registers anyway: rc=0x{ctx_rc:x}",
                    );
                    if ctx_rc == 0 {
                        report(&mut out, h, ctx.assume_init_ref(), 0);
                    }
                    report_last(&mut out, &(*core::ptr::addr_of!(LAST))[i], now_ms);
                    let _ = file.write(out.as_bytes());
                    refusal_reports += 1;
                }
                continue;
            }
            refusals[i] = Track::default();
            refusal_logged[i] = false;
            paused_ok += 1;
            let ok = get_thread_context3(ctx.as_mut_ptr(), h) == 0;
            let _ = set_thread_activity(h, false);
            drop(section);
            if !ok {
                continue;
            }
            let c = ctx.assume_init_ref();
            let now_ms = arm_get_system_tick() * 1000 / freq;
            {
                let last = &mut (*core::ptr::addr_of_mut!(LAST))[i];
                let mut frames = [0u64; 12];
                let k = frame_chain(c, &mut frames);
                *last = Last { at_ms: now_ms, pc: c.pc, lr: c.lr, sp: c.sp, fp: c.fp, x: c.x, frames, n_frames: k };
            }
            // A waiting thread's pc is the `svc` itself on Switch 2 (run 2026-12-09-ssbu15: every thread in Kanso's
            // SVC stubs was reported before this check). A pc right after an `svc` is a thread that is back from
            // the kernel, so it is not counted as waiting.
            let in_kernel = read_u32(c.pc).is_some_and(is_svc);
            if !in_kernel {
                let last = &(*core::ptr::addr_of!(LAST))[i];
                let _ = writeln!(
                    trail,
                    "{} {h:x} pc={:x} lr={:x} ret={:x?}",
                    now_ms - start_ms,
                    c.pc,
                    super::return_address(c.lr),
                    &last.frames[..last.n_frames.min(6)]
                );
            }
            if track.step(fingerprint(c), in_kernel, now_ms) {
                out.clear();
                report(&mut out, h, c, now_ms - track.since_ms);
                let _ = file.write(out.as_bytes());
                reports += 1;
            }
        }
        if let Some(f) = trail_file.as_mut() {
            if !trail.as_bytes().is_empty() {
                let _ = f.write(trail.as_bytes());
            }
        }
    }
    file.close();
    if let Some(f) = trail_file {
        f.close();
    }
    log_rust(format_args!(
        "[boot-wd] frozen watch: {reports} frozen threads and {refusal_reports} refusals logged, done"
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_svc_instruction_is_recognised() {
        assert!(is_svc(0xd400_0001));
        assert!(is_svc(0xd400_0661)); // svc 0x33
        assert!(!is_svc(0xd65f_03c0)); // ret
        assert!(!is_svc(0xd400_0002)); // hvc
    }

    #[test]
    fn a_thread_is_logged_once_after_it_stayed_unchanged_outside_the_kernel() {
        let mut t = Track::default();
        assert!(!t.step(7, false, 0));
        assert!(!t.step(7, false, FROZEN_MS - 1));
        assert!(t.step(7, false, FROZEN_MS));
        assert!(!t.step(7, false, FROZEN_MS * 3));
        let mut w = Track::default();
        assert!(!w.step(9, true, 0));
        assert!(!w.step(9, true, FROZEN_MS * 5));
        let mut m = Track::default();
        assert!(!m.step(1, false, 0));
        assert!(!m.step(2, false, FROZEN_MS));
        assert!(!m.step(2, false, FROZEN_MS + 10));
        assert!(m.step(2, false, FROZEN_MS * 2));
    }
}
