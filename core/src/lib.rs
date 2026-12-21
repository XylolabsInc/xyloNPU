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

/// Where a session computes. A request names the placement it accepts, and a session
/// that declares any other placement fails before loading.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placement {
    /// Scripted IDs. Model files, if any, are parsed but no model math runs.
    Mock,
    /// A vendor runtime's host reference simulator for the NPU arithmetic. No device opens.
    Simulator,
    /// Every model operation on the accelerator.
    OnDevice,
}

impl Placement {
    /// Parse a session's declaration. Anything else, such as `hybrid`, is unavailable.
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "mock" => Ok(Self::Mock),
            "sim" => Ok(Self::Simulator),
            "on_device" => Ok(Self::OnDevice),
            _ => Err(Error::Unavailable("requires device-only inference".into())),
        }
    }

    /// Parse a request mode: `mock`, `sim` or `device`.
    pub fn for_mode(mode: &str) -> Result<Self> {
        match mode {
            "mock" => Ok(Self::Mock),
            "sim" => Ok(Self::Simulator),
            "device" => Ok(Self::OnDevice),
            _ => Err(Error::Invalid("mode must be mock, sim or device".into())),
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
/// token selection. A caller drops the session on any error, including a failed sink.
pub trait Backend {
    fn device(&self) -> Result<Device>;
    fn health(&self) -> Result<bool>;
    fn placement(&self) -> Result<Placement>;
    fn memory_budget(&self, repo: &str) -> Result<Budget>;
    fn load_artifact(&mut self, repo: &str) -> Result<()>;
    fn prefill(&mut self, prompt: &[Token], stops: &[Token], max_new: u32) -> Result<Token>;
    fn decode_step(&mut self) -> Result<Token>;
    fn finish(&mut self) -> Result<()>;
}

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
pub fn preflight<B: Backend + ?Sized>(
    backend: &B,
    route: &Route,
    required: Placement,
) -> Result<Budget> {
    if backend.device()? != route.device {
        return Err(Error::Unavailable(
            "session device differs from inventory".into(),
        ));
    }
    if backend.placement()? != required {
        return Err(Error::Unavailable(
            "session placement differs from request mode".into(),
        ));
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

/// The template and tokenizer can depend on the loaded export. Prefill emits token one.
/// A stop ID consumes a generation slot but is never sent to the text decoder.
pub fn generate<B: Backend + ?Sized>(
    backend: &mut B,
    route: &Route,
    required: Placement,
    max_new: u32,
    prepare: impl FnOnce(&B) -> Result<Prompt>,
    mut emit: impl FnMut(Token) -> Result<()>,
) -> Result<Completion> {
    if max_new == 0 {
        return Err(Error::Invalid("max_new must be positive".into()));
    }
    preflight(backend, route, required)?;
    backend.load_artifact(&route.repo)?;
    let prompt = prepare(backend)?;
    let n = prompt.tokens.len();
    if n == 0 || n > prompt.context || max_new as usize - 1 > prompt.context - n {
        return Err(Error::Invalid(
            "empty prompt or request exceeds context".into(),
        ));
    }
    let mut token = backend.prefill(&prompt.tokens, &prompt.stops, max_new)?;
    let mut generated = 1;
    let reason = loop {
        if prompt.stops.contains(&token) {
            break Finish::Stop;
        }
        emit(token)?;
        if generated == max_new {
            break Finish::Length;
        }
        token = backend.decode_step()?;
        generated += 1;
    };
    backend.finish()?;
    Ok(Completion {
        reason,
        prompt_tokens: n,
        generated_tokens: generated,
    })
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
    fn placement_declarations_and_modes_are_exact() {
        assert_eq!(Placement::parse("sim"), Ok(Placement::Simulator));
        assert_eq!(Placement::for_mode("device"), Ok(Placement::OnDevice));
        for name in ["hybrid", "device", "cpu", ""] {
            assert!(matches!(Placement::parse(name), Err(Error::Unavailable(_))));
        }
        for mode in ["on_device", "hybrid", "Mock"] {
            assert!(matches!(Placement::for_mode(mode), Err(Error::Invalid(_))));
        }
    }
}
