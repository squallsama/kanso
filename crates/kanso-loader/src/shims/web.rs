//! `nn::web` take-over for Switch 1 games: offline HTML, web, YouTube, lobby, and share applets.
//!
//! The Switch 1 SDK's `nn::web::Show*` functions open the web or offline-web library applet via
//! `nn::applet::CreateLibraryApplet`, which calls `nn::am::GetSelfController` / `GetLibraryAppletCreator`
//! and dereferences the SDK's `nn::am` applet proxy singleton created by `nn::oe::Initialize`. Because Kanso
//! replaces `nn::oe::Initialize` for Switch 1 games (`shims::sys`), that singleton is null and dereferencing
//! it faults with console error `2168-0002` (Super Smash Bros. Ultimate when selecting Smash, run
//! `2026-12-12-ssbu61`).
//!
//! These shims log the requested document path or URL and return cleanly with a valid closed/canceled
//! return value so the game continues without entering the uninitialized SDK applet client.

#![allow(non_snake_case)]

use core::ffi::c_void;

use crate::elf_link::Linker;
use crate::shims::core::log_rust;

const WEB_ARG_BYTES: usize = 0x2000;
const OFFLINE_RET_BYTES: usize = 0x1010;
const WEB_RET_BYTES: usize = 0x2000;
/// `nn::web::OfflineExitReason::OfflineExitReason_ExitButtonPressed`.
const EXIT_BUTTON_PRESSED: u64 = 3;
/// `nn::web::ResultCanceled` (module 210, description 1).
const RESULT_CANCELED: u32 = 0x2d2;
const TLV_URL: u16 = 1;
const TLV_DOCUMENT_PATH: u16 = 6;
const LOG_TEXT_MAX: usize = 256;

/// Reads a NUL-terminated UTF-8 prefix from a `kind` entry inside an `nn::web` TLV argument buffer.
pub(crate) fn tlv_cstr(buf: &[u8], want_kind: u16) -> Option<&str> {
    if buf.len() < 8 {
        return None;
    }
    let count = u16::from_le_bytes([buf[0], buf[1]]) as usize;
    let mut off = 8usize;
    for _ in 0..count {
        if off + 8 > buf.len() {
            break;
        }
        let kind = u16::from_le_bytes([buf[off], buf[off + 1]]);
        let size = u16::from_le_bytes([buf[off + 2], buf[off + 3]]) as usize;
        let val_start = off + 8;
        let val_end = val_start.checked_add(size)?;
        if val_end > buf.len() {
            break;
        }
        if kind == want_kind {
            let raw = &buf[val_start..val_end];
            let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len()).min(LOG_TEXT_MAX);
            let s = &raw[..end];
            return Some(match core::str::from_utf8(s) {
                Ok(v) => v,
                Err(e) => core::str::from_utf8(&s[..e.valid_up_to()]).unwrap_or(""),
            });
        }
        off = val_end;
    }
    None
}

unsafe fn arg_tlv_text<'a>(arg: *const u8, kind: u16) -> &'a str {
    if arg.is_null() {
        return "(null)";
    }
    let slice = core::slice::from_raw_parts(arg, WEB_ARG_BYTES);
    tlv_cstr(slice, kind).unwrap_or("")
}

unsafe fn write_offline_return(out: *mut u8) {
    if out.is_null() {
        return;
    }
    core::ptr::write_bytes(out, 0, OFFLINE_RET_BYTES);
    core::ptr::write_unaligned(out as *mut u64, EXIT_BUTTON_PRESSED);
}

unsafe fn write_tlv_return(out: *mut u8) {
    if out.is_null() {
        return;
    }
    core::ptr::write_bytes(out, 0, WEB_RET_BYTES);
}

unsafe extern "C" fn shim_web_ShowOfflineHtmlPage(out: *mut u8, arg: *const u8) -> u32 {
    let path = arg_tlv_text(arg, TLV_DOCUMENT_PATH);
    log_rust(format_args!("[web] ShowOfflineHtmlPage path=\"{}\" -> closed", path));
    write_offline_return(out);
    0
}

unsafe extern "C" fn shim_web_ShowApplicationLegalInformationPage(out: *mut u8, arg: *const u8) -> u32 {
    let path = arg_tlv_text(arg, TLV_DOCUMENT_PATH);
    log_rust(format_args!(
        "[web] ShowApplicationLegalInformationPage path=\"{}\" -> closed",
        path
    ));
    write_offline_return(out);
    0
}

unsafe extern "C" fn shim_web_ShowSystemDataPage(out: *mut u8, arg: *const u8) -> u32 {
    let path = arg_tlv_text(arg, TLV_DOCUMENT_PATH);
    log_rust(format_args!("[web] ShowSystemDataPage path=\"{}\" -> closed", path));
    write_offline_return(out);
    0
}

unsafe extern "C" fn shim_web_ShowWebPage(out: *mut u8, arg: *const u8) -> u32 {
    let url = arg_tlv_text(arg, TLV_URL);
    log_rust(format_args!("[web] ShowWebPage url=\"{}\" -> canceled", url));
    write_tlv_return(out);
    RESULT_CANCELED
}

unsafe extern "C" fn shim_web_ShowYouTubeVideo(out: *mut u8, arg: *const u8) -> u32 {
    let url = arg_tlv_text(arg, TLV_URL);
    log_rust(format_args!("[web] ShowYouTubeVideo url=\"{}\" -> canceled", url));
    write_tlv_return(out);
    RESULT_CANCELED
}

unsafe extern "C" fn shim_web_ShowLobbyPage(out: *mut u8, _arg: *const c_void) -> u32 {
    log_rust(format_args!("[web] ShowLobbyPage -> canceled"));
    write_offline_return(out);
    RESULT_CANCELED
}

unsafe extern "C" fn shim_web_ShowSharePage(out: *mut u8, _arg: *const c_void) -> u32 {
    log_rust(format_args!("[web] ShowSharePage -> canceled"));
    write_tlv_return(out);
    RESULT_CANCELED
}

unsafe extern "C" fn shim_web_RequestExit() {}

/// For Switch 1 games only, where Kanso replaces `nn::oe::Initialize` (see `shims::sys`).
pub fn register_web(linker: &mut Linker) {
    let mut reg = |sym: &str, addr: usize| {
        linker.register_shim(sym, addr);
    };
    reg(
        "_ZN2nn3web19ShowOfflineHtmlPageEPNS0_26OfflineHtmlPageReturnValueERKNS0_22ShowOfflineHtmlPageArgE",
        shim_web_ShowOfflineHtmlPage as *const () as usize,
    );
    reg(
        "_ZN2nn3web35ShowApplicationLegalInformationPageEPNS0_26OfflineHtmlPageReturnValueERKNS0_38ShowApplicationLegalInformationPageArgE",
        shim_web_ShowApplicationLegalInformationPage as *const () as usize,
    );
    reg(
        "_ZN2nn3web18ShowSystemDataPageEPNS0_26OfflineHtmlPageReturnValueERKNS0_21ShowSystemDataPageArgE",
        shim_web_ShowSystemDataPage as *const () as usize,
    );
    reg(
        "_ZN2nn3web11ShowWebPageEPNS0_18WebPageReturnValueERKNS0_14ShowWebPageArgE",
        shim_web_ShowWebPage as *const () as usize,
    );
    reg(
        "_ZN2nn3web16ShowYouTubeVideoEPNS0_18WebPageReturnValueERKNS0_19ShowYouTubeVideoArgE",
        shim_web_ShowYouTubeVideo as *const () as usize,
    );
    reg(
        "_ZN2nn3web13ShowLobbyPageEPNS0_20LobbyPageReturnValueERKNS0_16ShowLobbyPageArgE",
        shim_web_ShowLobbyPage as *const () as usize,
    );
    reg(
        "_ZN2nn3web13ShowSharePageEPNS0_20SharePageReturnValueERKNS0_16ShowSharePageArgE",
        shim_web_ShowSharePage as *const () as usize,
    );
    reg("_ZN2nn3web26RequestExitOfflineHtmlPageEv", shim_web_RequestExit as *const () as usize);
    reg("_ZN2nn3web18RequestExitWebPageEv", shim_web_RequestExit as *const () as usize);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_tlv(buf: &mut Vec<u8>, kind: u16, val: &[u8]) {
        buf.extend_from_slice(&kind.to_le_bytes());
        buf.extend_from_slice(&(val.len() as u16).to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(val);
    }

    #[test]
    fn tlv_cstr_extracts_document_path_and_url() {
        let mut buf = vec![0u8; 8];
        buf[0..2].copy_from_slice(&2u16.to_le_bytes());
        push_tlv(&mut buf, 7, &1u32.to_le_bytes());
        push_tlv(&mut buf, TLV_DOCUMENT_PATH, b"manual/index.html\0\0");
        assert_eq!(tlv_cstr(&buf, TLV_DOCUMENT_PATH), Some("manual/index.html"));
        assert_eq!(tlv_cstr(&buf, TLV_URL), None);

        let mut web = vec![0u8; 8];
        web[0..2].copy_from_slice(&1u16.to_le_bytes());
        push_tlv(&mut web, TLV_URL, b"https://example.invalid/\0");
        assert_eq!(tlv_cstr(&web, TLV_URL), Some("https://example.invalid/"));
    }

    #[test]
    fn tlv_cstr_handles_short_and_corrupt_buffers_safely() {
        assert_eq!(tlv_cstr(&[], TLV_URL), None);
        assert_eq!(tlv_cstr(&[1, 0, 0, 0], TLV_URL), None);
        let mut truncated = vec![0u8; 16];
        truncated[0..2].copy_from_slice(&5u16.to_le_bytes());
        truncated[8..10].copy_from_slice(&TLV_URL.to_le_bytes());
        truncated[10..12].copy_from_slice(&100u16.to_le_bytes());
        assert_eq!(tlv_cstr(&truncated, TLV_URL), None);
    }

    #[test]
    fn write_offline_return_sets_exit_reason_and_zeros_rest() {
        let mut out = vec![0xAAu8; OFFLINE_RET_BYTES];
        unsafe { write_offline_return(out.as_mut_ptr()) };
        assert_eq!(u64::from_le_bytes(out[0..8].try_into().unwrap()), EXIT_BUTTON_PRESSED);
        assert!(out[8..].iter().all(|&b| b == 0));
        unsafe { write_offline_return(core::ptr::null_mut()) };
    }

    #[test]
    fn write_tlv_return_zeros_buffer() {
        let mut out = vec![0x55u8; WEB_RET_BYTES];
        unsafe { write_tlv_return(out.as_mut_ptr()) };
        assert!(out.iter().all(|&b| b == 0));
        unsafe { write_tlv_return(core::ptr::null_mut()) };
    }

    #[test]
    fn every_web_shim_resolves_as_a_shim() {
        let mut linker = Linker::new();
        register_web(&mut linker);
        for sym in [
            "_ZN2nn3web19ShowOfflineHtmlPageEPNS0_26OfflineHtmlPageReturnValueERKNS0_22ShowOfflineHtmlPageArgE",
            "_ZN2nn3web35ShowApplicationLegalInformationPageEPNS0_26OfflineHtmlPageReturnValueERKNS0_38ShowApplicationLegalInformationPageArgE",
            "_ZN2nn3web18ShowSystemDataPageEPNS0_26OfflineHtmlPageReturnValueERKNS0_21ShowSystemDataPageArgE",
            "_ZN2nn3web11ShowWebPageEPNS0_18WebPageReturnValueERKNS0_14ShowWebPageArgE",
            "_ZN2nn3web16ShowYouTubeVideoEPNS0_18WebPageReturnValueERKNS0_19ShowYouTubeVideoArgE",
            "_ZN2nn3web13ShowLobbyPageEPNS0_20LobbyPageReturnValueERKNS0_16ShowLobbyPageArgE",
            "_ZN2nn3web13ShowSharePageEPNS0_20SharePageReturnValueERKNS0_16ShowSharePageArgE",
            "_ZN2nn3web26RequestExitOfflineHtmlPageEv",
            "_ZN2nn3web18RequestExitWebPageEv",
        ] {
            assert!(linker.resolve_symbol(sym).1, "missing shim {sym}");
        }
    }
}
