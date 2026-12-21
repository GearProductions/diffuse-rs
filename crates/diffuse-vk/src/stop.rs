//! Work on the card asked to stop: a flag any thread may set, looked at before each piece of work is given to the
//! card.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::Result;

/// The error of work that was asked to stop (`Stop::stop`): `error.is::<Cancelled>()` tells it from a failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cancelled;

impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("stopped, as asked")
    }
}

impl std::error::Error for Cancelled {}

/// A GPU's flag to stop (`Gpu::stop`), cloned to the thread that may set it. Once set, the work given to the card
/// next ends in `Cancelled`, whichever model gives it, and what that model held of the card's memory is freed as
/// the error passes: within a pass, or a batch of weights as they load. It stays set until `again`.
#[derive(Clone, Debug, Default)]
pub struct Stop(Arc<AtomicBool>);

impl Stop {
    pub fn stop(&self) {
        self.0.store(true, Ordering::Relaxed);
    }

    /// Lets the GPU be used again.
    pub fn again(&self) {
        self.0.store(false, Ordering::Relaxed);
    }

    pub fn asked(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }

    /// `Cancelled` if it is set.
    pub fn check(&self) -> Result<()> {
        if self.asked() { Err(Cancelled.into()) } else { Ok(()) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_clone_stops_the_work_and_the_error_says_so() {
        let stop = Stop::default();
        assert!(stop.check().is_ok());
        let other = stop.clone();
        std::thread::spawn(move || other.stop()).join().expect("a thread");
        let error = stop.check().expect_err("stopped").context("the decoder");
        assert!(error.is::<Cancelled>());
        stop.again();
        assert!(stop.check().is_ok());
    }
}
