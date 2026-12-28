//! Routed console output.
//!
//! Compute crates (r2-stats, …) print formatted results but cannot reach
//! the engine's OutputSink. They emit through this thread-local hook
//! instead of writing straight to stdout, so a frontend can capture the
//! output:
//!   * GUI  — installs a hook forwarding each line to its ConsoleBuffer
//!            (otherwise the output is lost: a windowed app has no console).
//!   * CLI  — leaves the hook unset → falls back to stdout / stderr.
//!
//! Output is line-buffered: text is accumulated and only *complete* lines
//! (split on '\n') are dispatched, each WITHOUT the trailing newline —
//! matching `ConsoleBuffer::push_output` and correctly reassembling
//! piecewise `print!` + `println!` sequences (e.g. table rows).

use std::cell::RefCell;

thread_local! {
    static HOOK: RefCell<Option<Box<dyn FnMut(&str, bool)>>> = RefCell::new(None);
    static LINEBUF: RefCell<String> = RefCell::new(String::new());
}

/// Install (or clear, with `None`) the per-thread output hook. The
/// closure receives one complete line (no trailing newline) and a
/// flag: `true` = error stream, `false` = standard output.
pub fn set_output_hook(hook: Option<Box<dyn FnMut(&str, bool)>>) {
    HOOK.with(|h| *h.borrow_mut() = hook);
}

fn dispatch(line: &str, is_err: bool) {
    HOOK.with(|h| {
        let mut slot = h.borrow_mut();
        if let Some(f) = slot.as_mut() {
            f(line, is_err);
        } else if is_err {
            eprintln!("{}", line);
        } else {
            println!("{}", line);
        }
    });
}

thread_local! {
    /// Open captures, innermost last: while one is open, standard
    /// output goes into it instead of to the console.
    static CAPTURE: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

/// Run `f` with its standard output collected instead of printed, and
/// return that text with `f`'s result. Nested captures each get their
/// own text; error output is never captured.
pub fn capture<R>(f: impl FnOnce() -> R) -> (R, String) {
    CAPTURE.with(|c| c.borrow_mut().push(String::new()));
    // pop even if `f` panics, so one failure cannot swallow later output
    struct Pop;
    impl Drop for Pop { fn drop(&mut self) { CAPTURE.with(|c| { c.borrow_mut().pop(); }); } }
    let guard = Pop;
    let r = f();
    let text = CAPTURE.with(|c| c.borrow_mut().last_mut().map(std::mem::take).unwrap_or_default());
    drop(guard);
    (r, text)
}

fn write_routed(s: &str, is_err: bool) {
    if !is_err {
        let captured = CAPTURE.with(|c| {
            let mut c = c.borrow_mut();
            match c.last_mut() { Some(buf) => { buf.push_str(s); true } None => false }
        });
        if captured { return; }
    }
    LINEBUF.with(|lb| {
        let mut buf = lb.borrow_mut();
        buf.push_str(s);
        while let Some(pos) = buf.find('\n') {
            let line: String = buf[..pos].to_string();
            buf.drain(..=pos);
            dispatch(&line, is_err);
        }
    });
}

/// Emit what is still buffered without a newline: a script that ends in
/// `cat("x")`, or a REPL line before the next prompt. Without this the
/// last partial line was never printed.
pub fn flush() {
    let rest = LINEBUF.with(|lb| std::mem::take(&mut *lb.borrow_mut()));
    if rest.is_empty() { return; }
    HOOK.with(|h| {
        let mut slot = h.borrow_mut();
        if let Some(f) = slot.as_mut() { f(&rest, false); }
        else { print!("{rest}"); let _ = std::io::Write::flush(&mut std::io::stdout()); }
    });
}

/// Emit standard output through the routed sink (line-buffered).
pub fn rout(s: &str) { write_routed(s, false); }
/// Emit error output through the routed sink (line-buffered).
pub fn rerr(s: &str) { write_routed(s, true); }

thread_local! {
    static CLEAR_HOOK: RefCell<Option<Box<dyn FnMut()>>> = RefCell::new(None);
    static VIEW_HOOK: RefCell<Option<Box<dyn FnMut(&str, &super::RVal)>>> = RefCell::new(None);
}

/// Install (or clear) the per-thread `View()` hook. The GUI installs one
/// that opens its data viewer; without one `View()` prints the value.
pub fn set_view_hook(hook: Option<Box<dyn FnMut(&str, &super::RVal)>>) {
    VIEW_HOOK.with(|h| *h.borrow_mut() = hook);
}

/// Hand `val` to the installed `View()` hook under `title`. False when
/// no hook is installed (a terminal), so the caller prints instead.
pub fn request_view(title: &str, val: &super::RVal) -> bool {
    VIEW_HOOK.with(|h| match h.borrow_mut().as_mut() {
        Some(f) => { f(title, val); true }
        None => false,
    })
}

/// Install (or clear) the per-thread "clear console" hook. The GUI
/// installs one that empties its `ConsoleBuffer`; the CLI leaves it
/// unset and falls back to an ANSI clear-screen sequence.
pub fn set_clear_hook(hook: Option<Box<dyn FnMut()>>) {
    CLEAR_HOOK.with(|h| *h.borrow_mut() = hook);
}

/// Clear the console — invoked by the `clear()` / `cls()` builtin.
/// Routes to the installed hook (GUI buffer); otherwise emits the
/// ANSI "clear screen + scrollback + home" sequence for terminals.
pub fn request_clear() {
    CLEAR_HOOK.with(|h| {
        let mut slot = h.borrow_mut();
        if let Some(f) = slot.as_mut() {
            f();
        } else {
            // \x1b[2J clear screen, \x1b[3J scrollback, \x1b[H home.
            print!("\x1b[2J\x1b[3J\x1b[H");
            use std::io::Write;
            let _ = std::io::stdout().flush();
        }
    });
}
