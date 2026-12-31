//! `SIGINT`, `SIGTERM` and `SIGHUP` to a running `nixvm run` or `restore`:
//! the machine is stopped, which gives the host back what it holds there (the
//! hidden names of removed files a guest still had open in a host directory),
//! and then the process dies of the signal, as it did at once before.

use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use nixvm::sandbox::Controller;
use oscall::process::unix::SignalExt;
use oscall::process::unix::signals::{Disposition, disposition, raise};
use oscall::process::{Signal, Signals};

/// How long the machine may take to stop. (Between two slices of the guest's
/// it takes no time; a CPU may be out in a slow host call.)
const GRACE: Duration = Duration::from_secs(5);
/// How long the end of the run may take where there is no machine to stop:
/// it's being made, or is over already.
const ENDING: Duration = Duration::from_millis(200);

/// `run` the machine `ctl` controls, ending it when a signal says so: then
/// this doesn't return.
pub(super) fn ending(ctl: Controller, run: impl FnOnce() -> ExitCode) -> ExitCode {
    // (What `nohup` or a shell's `&` has the process ignore stays ignored.)
    let set: Vec<Signal> = [Signal::INTERRUPT, Signal::TERMINATE, Signal::HANGUP]
        .into_iter()
        .filter(|s| disposition(s.as_raw()).is_ok_and(|d| d == Disposition::Default))
        .collect();
    let Ok(signals) = Signals::new(&set) else {
        return run();
    };
    static CAUGHT: AtomicBool = AtomicBool::new(false);
    static OVER: AtomicBool = AtomicBool::new(false);
    std::thread::spawn(move || {
        let sig = loop {
            if let Ok(Some(sig)) = signals.wait(None) {
                break sig;
            }
        };
        CAUGHT.store(true, Ordering::SeqCst);
        let mut until = Instant::now() + GRACE;
        let stop = std::thread::spawn(move || ctl.stop().is_ok());
        let mut stop = Some(stop);
        // Until the run is over, a second signal, or no more patience.
        while !OVER.load(Ordering::SeqCst) && Instant::now() < until {
            if let Ok(Some(_)) = signals.wait(Some(Duration::from_millis(5))) {
                break;
            }
            if let Some(s) = stop.take_if(|s| s.is_finished())
                && !s.join().unwrap_or(false)
            {
                until = Instant::now() + ENDING;
            }
        }
        // What it does by default, which is to end the process.
        drop(signals);
        let _ = raise(sig.as_raw());
        std::process::exit(128 + sig.as_raw());
    });
    let code = run();
    OVER.store(true, Ordering::SeqCst);
    if CAUGHT.load(Ordering::SeqCst) {
        loop {
            std::thread::park();
        }
    }
    code
}
