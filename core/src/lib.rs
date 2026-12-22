// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#![forbid(unsafe_code)]

mod resolver;
pub use resolver::{Catalog, Device, Route};

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    Invalid(String),
    Unavailable(String),
    Backend(String),
    Memory(Budget),
}

pub type Result<T> = std::result::Result<T, Error>;
pub type Token = u32;

/// Where a session computes. A session whose placement the request's [`Mode`] does not accept
/// fails before loading.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placement {
    /// Scripted IDs. Model files, if any, are parsed but no model math runs.
    Mock,
    /// A vendor runtime's host reference simulator for the NPU arithmetic. No device opens.
    Simulator,
    /// Every model operation on the accelerator.
    OnDevice,
    /// The model's matrix products on the accelerator, the rest of each step on the host.
    Hybrid,
}

impl Placement {
    /// Parse a session's declaration. Anything else is unavailable.
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "mock" => Ok(Self::Mock),
            "sim" => Ok(Self::Simulator),
            "on_device" => Ok(Self::OnDevice),
            "hybrid" => Ok(Self::Hybrid),
            _ => Err(Error::Unavailable(format!("unknown placement {name:?}"))),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Mock => "mock",
            Self::Simulator => "sim",
            Self::OnDevice => "on_device",
            Self::Hybrid => "hybrid",
        }
    }
}

/// What a request asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Mock,
    Simulator,
    Device,
}

impl Mode {
    /// Parse a request mode: `mock`, `sim` or `device`.
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "mock" => Ok(Self::Mock),
            "sim" => Ok(Self::Simulator),
            "device" => Ok(Self::Device),
            _ => Err(Error::Invalid("mode must be mock, sim or device".into())),
        }
    }

    /// A device request accepts only sessions that run the model on an accelerator.
    pub fn accepts(self, placement: Placement) -> bool {
        match self {
            Self::Mock => placement == Placement::Mock,
            Self::Simulator => placement == Placement::Simulator,
            Self::Device => matches!(placement, Placement::OnDevice | Placement::Hybrid),
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct Budget {
    pub available: u64,
    pub packed_weights: u64,
    pub kv_cache: u64,
    pub workspace: u64,
}

impl Budget {
    pub fn fits(&self) -> bool {
        self.packed_weights
            .checked_add(self.kv_cache)
            .and_then(|n| n.checked_add(self.workspace))
            .is_some_and(|n| n > 0 && n <= self.available)
    }
}

/// One exclusive session. The implementation owns all inference state, including KV and
/// token selection. A runtime with its own token loop implements `generate`; others implement
/// the three step methods.
pub trait Backend {
    fn device(&self) -> Result<Device>;
    fn health(&self) -> Result<bool>;
    fn placement(&self) -> Result<Placement>;
    fn memory_budget(&self, repo: &str) -> Result<Budget>;
    fn load_artifact(&mut self, repo: &str) -> Result<()>;

    fn prefill(&mut self, _prompt: &[Token], _stops: &[Token], _max_new: u32) -> Result<Token> {
        Err(Error::Invalid("this session has no step interface".into()))
    }
    fn decode_step(&mut self) -> Result<Token> {
        Err(Error::Invalid("this session has no step interface".into()))
    }
    fn finish(&mut self) -> Result<()> {
        Err(Error::Invalid("this session has no step interface".into()))
    }

    /// Generate greedily and return every selected ID, a final stop ID included. `emit` gets
    /// each other ID as soon as it is selected; its error ends the generation.
    fn generate(&mut self, prompt: &Prompt, max_new: u32, emit: Sink<'_>) -> Result<Vec<Token>> {
        let mut token = self.prefill(&prompt.tokens, &prompt.stops, max_new)?;
        let mut ids = vec![token];
        while !prompt.stops.contains(&token) {
            emit(token)?;
            if ids.len() == max_new as usize {
                break;
            }
            token = self.decode_step()?;
            ids.push(token);
        }
        self.finish()?;
        Ok(ids)
    }
}

/// Receives the IDs that become text.
pub type Sink<'a> = &'a mut dyn FnMut(Token) -> Result<()>;

pub struct Prompt {
    pub tokens: Vec<Token>,
    pub stops: Vec<Token>,
    pub context: usize,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Finish {
    Stop,
    Length,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Completion {
    pub reason: Finish,
    pub prompt_tokens: usize,
    pub generated_tokens: u32,
}

/// Check a metadata-only session without loading weights or starting a worker.
pub fn preflight<B: Backend + ?Sized>(backend: &B, route: &Route, mode: Mode) -> Result<Budget> {
    if backend.device()? != route.device {
        return Err(Error::Unavailable(
            "session device differs from inventory".into(),
        ));
    }
    let placement = backend.placement()?;
    if !mode.accepts(placement) {
        return Err(Error::Unavailable(format!(
            "session placement {} differs from the request mode",
            placement.name()
        )));
    }
    if !backend.health()? {
        return Err(Error::Unavailable("backend health check failed".into()));
    }
    let budget = backend.memory_budget(&route.repo)?;
    if !budget.fits() {
        return Err(Error::Memory(budget));
    }
    Ok(budget)
}

/// Preflight, load and prepare. The template and tokenizer can depend on the loaded export.
pub fn admit<B: Backend + ?Sized>(
    backend: &mut B,
    route: &Route,
    mode: Mode,
    max_new: u32,
    prepare: impl FnOnce(&B) -> Result<Prompt>,
) -> Result<Prompt> {
    if max_new == 0 {
        return Err(Error::Invalid("max_new must be positive".into()));
    }
    preflight(backend, route, mode)?;
    backend.load_artifact(&route.repo)?;
    let prompt = prepare(backend)?;
    let n = prompt.tokens.len();
    if n == 0 || n > prompt.context || max_new as usize - 1 > prompt.context - n {
        return Err(Error::Invalid(
            "empty prompt or request exceeds context".into(),
        ));
    }
    Ok(prompt)
}

/// Check the IDs a session selected. A stop ID can only be the last one, and without one the
/// session must have used the whole limit. It counts as generated but never becomes text.
pub fn complete(prompt: &Prompt, max_new: u32, ids: &[Token]) -> Result<Completion> {
    let stop = ids.iter().position(|id| prompt.stops.contains(id));
    let reason = match stop {
        Some(at) if at + 1 == ids.len() && ids.len() <= max_new as usize => Finish::Stop,
        None if ids.len() == max_new as usize => Finish::Length,
        _ => {
            return Err(Error::Backend(format!(
                "session returned {} IDs for a limit of {max_new} (first stop ID: {stop:?})",
                ids.len()
            )));
        }
    };
    Ok(Completion {
        reason,
        prompt_tokens: prompt.tokens.len(),
        generated_tokens: ids.len() as u32,
    })
}

pub fn generate<B: Backend + ?Sized>(
    backend: &mut B,
    route: &Route,
    mode: Mode,
    max_new: u32,
    prepare: impl FnOnce(&B) -> Result<Prompt>,
    mut emit: impl FnMut(Token) -> Result<()>,
) -> Result<Completion> {
    let prompt = admit(backend, route, mode, max_new, prepare)?;
    let ids = backend.generate(&prompt, max_new, &mut emit)?;
    complete(&prompt, max_new, &ids)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admission_rejects_overcommit_unknown_size_and_integer_wraparound() {
        let mut budget = Budget {
            available: 10,
            packed_weights: 5,
            kv_cache: 3,
            workspace: 2,
        };
        assert!(budget.fits());
        budget.workspace = 3;
        assert!(!budget.fits());
        budget.packed_weights = u64::MAX;
        assert!(!budget.fits());
        budget.packed_weights = 0;
        budget.kv_cache = 0;
        budget.workspace = 0;
        assert!(!budget.fits());
    }

    #[test]
    fn a_mode_accepts_only_its_placements() {
        let all = [
            Placement::Mock,
            Placement::Simulator,
            Placement::OnDevice,
            Placement::Hybrid,
        ];
        for placement in all {
            assert_eq!(Placement::parse(placement.name()), Ok(placement));
        }
        for name in ["device", "cpu", ""] {
            assert!(matches!(Placement::parse(name), Err(Error::Unavailable(_))));
        }
        for (name, accepted) in [
            ("mock", &all[..1]),
            ("sim", &all[1..2]),
            ("device", &all[2..]),
        ] {
            let mode = Mode::parse(name).unwrap();
            assert_eq!(
                all.map(|p| mode.accepts(p)),
                all.map(|p| accepted.contains(&p))
            );
        }
        for mode in ["on_device", "hybrid", "Mock"] {
            assert!(matches!(Mode::parse(mode), Err(Error::Invalid(_))));
        }
    }

    #[test]
    fn completion_checks_the_returned_ids() {
        let prompt = Prompt {
            tokens: vec![1, 2],
            stops: vec![9],
            context: 8,
        };
        let done =
            |ids: &[Token]| complete(&prompt, 3, ids).map(|c| (c.reason, c.generated_tokens));
        assert_eq!(done(&[4, 9]), Ok((Finish::Stop, 2)));
        assert_eq!(done(&[4, 5, 9]), Ok((Finish::Stop, 3)));
        assert_eq!(done(&[4, 5, 6]), Ok((Finish::Length, 3)));
        for bad in [&[][..], &[4], &[9, 4], &[4, 5, 6, 7], &[4, 5, 6, 9]] {
            assert!(matches!(done(bad), Err(Error::Backend(_))), "{bad:?}");
        }
    }
}
