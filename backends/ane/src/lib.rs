// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#![cfg(target_os = "macos")]

mod limits;
mod model;
mod plan;
mod prompt;
mod tensors;

use std::{
    path::{Path, PathBuf},
    sync::mpsc,
};

use block2::RcBlock;
use limits::{MAX_ACCOUNTED_BYTES, MAX_DIMENSION, MAX_FEATURES, MAX_PARTS};
use model::{CacheWindows, LoadQueue, LoadWait, PartLayout, PartModels, predict};
use objc2::{
    ClassType,
    rc::{Retained, autoreleasepool},
    runtime::NSObjectProtocol,
};
use objc2_core_ml::{MLModel, MLNeuralEngineComputeDevice};
use objc2_foundation::{NSError, NSOperatingSystemVersion, NSProcessInfo, NSString, NSURL};
use prompt::{Phase, cache_index, calls, fits_context, next_decode_window};
use xylo_npu_core::{Backend, Budget, Device, Error, Placement, Prompt, Result, Sink, Token};

pub use plan::ComputePlan;
pub use tensors::{InputPolicy, TensorSpec};

pub const DEVICE: &str = "coreml:0";

pub fn available() -> bool {
    unavailable_reason().is_none()
}

pub fn unavailable_reason() -> Option<&'static str> {
    if !NSProcessInfo::processInfo().isOperatingSystemAtLeastVersion(NSOperatingSystemVersion {
        majorVersion: 15,
        minorVersion: 0,
        patchVersion: 0,
    }) {
        return Some("The native ane backend requires macOS 15 or later.");
    }
    let has_engine = autoreleasepool(|_| {
        // SAFETY: Core ML exposes this inventory on macOS 14 and later.
        unsafe { MLModel::availableComputeDevices() }
            .iter()
            .any(|device| device.isKindOfClass(MLNeuralEngineComputeDevice::class()))
    });
    (!has_engine).then_some("Core ML reports no available Neural Engine.")
}

pub fn physical_memory() -> u64 {
    NSProcessInfo::processInfo().physicalMemory()
}

fn require_core_ml() -> Result<()> {
    unavailable_reason().map_or(Ok(()), |reason| Err(Error::Unavailable(reason.into())))
}

fn file_url(path: &Path) -> Result<Retained<NSURL>> {
    let string = path
        .to_str()
        .ok_or_else(|| Error::Invalid(format!("Core ML needs a UTF-8 path: {}", path.display())))?;
    Ok(NSURL::fileURLWithPath(&NSString::from_str(string)))
}

fn framework_message(action: &str, error: &NSError) -> String {
    format!("Core ML {action}: {}", error.localizedDescription())
}

fn framework_error(action: &str, error: &NSError) -> Error {
    Error::Backend(framework_message(action, error))
}

#[derive(Debug)]
pub enum LoadError {
    Compiled { path: PathBuf, message: String },
    Other(Error),
}

type LoadResult<T> = std::result::Result<T, LoadError>;

impl From<Error> for LoadError {
    fn from(error: Error) -> Self {
        Self::Other(error)
    }
}

impl LoadError {
    fn into_backend(self) -> Error {
        match self {
            Self::Compiled { message, .. } => Error::Backend(message),
            Self::Other(error) => error,
        }
    }
}

/// Core ML returns a temporary `.mlmodelc` directory. The caller must move it to keep it.
pub fn compile_package(path: &Path) -> Result<PathBuf> {
    require_core_ml()?;
    autoreleasepool(|_| {
        let url = file_url(path)?;
        let action = format!("compile {}", path.display());
        let (send, receive) = mpsc::channel();
        let callback = RcBlock::new(move |compiled: *mut NSURL, error: *mut NSError| {
            let path = autoreleasepool(|_| {
                // SAFETY: Core ML owns both nullable objects for the duration of this callback.
                unsafe { compiled.as_ref() }
                    .and_then(NSURL::path)
                    .map(|path| PathBuf::from(path.to_string()))
                    .ok_or_else(|| match unsafe { error.as_ref() } {
                        Some(error) => framework_error(&action, error),
                        None => Error::Backend("Core ML returned no compiled package path".into()),
                    })
            });
            let _ = send.send(path);
        });
        // SAFETY: The URL is retained and the escaping block owns its captures.
        unsafe { MLModel::compileModelAtURL_completionHandler(&url, &callback) };
        // Let the receiver detect when Core ML discards the callback.
        drop(callback);
        receive
            .recv()
            .map_err(|error| Error::Backend(error.to_string()))?
    })
}

pub struct Part {
    pub compiled: PathBuf,
    pub input: String,
    pub output: String,
    pub prefill: FunctionSpec,
    pub decode: FunctionSpec,
    pub state: bool,
}

pub struct FunctionSpec {
    pub name: String,
    pub inputs: Option<Vec<TensorSpec>>,
    pub outputs: Option<Vec<TensorSpec>>,
}

pub type FunctionPair = (FunctionSpec, FunctionSpec);

struct BlockCache {
    width: usize,
    windows: Vec<Vec<FunctionPair>>,
    state_factories: Vec<bool>,
}

/// A model may stay loaded between replies. Its `MLState`s belong to individual replies.
pub struct Ane {
    parts: Vec<Part>,
    context: usize,
    block: usize,
    budget: Budget,
    inputs: InputPolicy,
    cache: Option<BlockCache>,
    models: Vec<PartModels>,
    vocab: usize,
    ahead: Option<LoadQueue>,
    queued: bool,
}

impl Ane {
    pub fn new(
        parts: Vec<Part>,
        context: usize,
        block: usize,
        mut budget: Budget,
        inputs: InputPolicy,
    ) -> Result<Self> {
        require_core_ml()?;
        if !(1..=MAX_PARTS).contains(&parts.len())
            || block == 0
            || block > context
            || context > MAX_DIMENSION
        {
            return Err(Error::Invalid(
                "invalid ane parts, context or block size".into(),
            ));
        }
        if inputs.partial_prefill() && (parts.len() < 2 || context + block - 1 > MAX_DIMENSION) {
            return Err(Error::Invalid(
                "invalid partial-prefill layout or cache size".into(),
            ));
        }
        if !parts.iter().any(|part| part.state) {
            return Err(Error::Invalid(
                "the export has no Core ML state for the KV cache".into(),
            ));
        }
        inputs.check_positions(context)?;
        budget.available = budget
            .available
            .min(physical_memory())
            .min(MAX_ACCOUNTED_BYTES);
        if !budget.fits() {
            return Err(Error::Memory(budget));
        }
        Ok(Self {
            parts,
            context,
            block,
            budget,
            inputs,
            cache: None,
            models: Vec::new(),
            vocab: 0,
            ahead: None,
            queued: false,
        })
    }

    pub fn with_block_cache(
        mut self,
        cache_block: usize,
        windows: Vec<Vec<FunctionPair>>,
        state_factories: Vec<bool>,
    ) -> Result<Self> {
        let blocks = self.context.checked_div(cache_block).unwrap_or(0);
        if !(1..=MAX_FEATURES).contains(&blocks)
            || !cache_block.is_multiple_of(self.block)
            || !self.inputs.partial_prefill()
            || !self.context.is_multiple_of(cache_block)
            || windows.len() != self.parts.len()
            || state_factories.len() != self.parts.len()
        {
            return Err(Error::Invalid(
                "invalid Core ML cache block configuration".into(),
            ));
        }
        for (index, (part, short)) in self.parts.iter().zip(&windows).enumerate() {
            let head = index + 1 == self.parts.len();
            let invalid =
                || Error::Invalid(format!("invalid Core ML cache functions in part {index}"));
            if part.state == head
                || (head && state_factories[index])
                || short.len() != if head { 0 } else { blocks - 1 }
            {
                return Err(invalid());
            }
            if head {
                continue;
            }
            let full = std::iter::once((&part.prefill, &part.decode));
            for (index, (prefill, decode)) in
                short.iter().map(|(p, d)| (p, d)).chain(full).enumerate()
            {
                let width = (index + 1) * cache_block;
                if prefill.name != format!("prefill_{width}")
                    || decode.name != format!("decode_{width}")
                {
                    return Err(invalid());
                }
            }
        }
        self.cache = Some(BlockCache {
            width: cache_block,
            windows,
            state_factories,
        });
        Ok(self)
    }

    /// Load the other cache windows in the background, one function after the
    /// other, once the first reply has its first token.
    pub fn prepare_ahead(&mut self) {
        self.ahead.get_or_insert_with(LoadQueue::default);
    }

    fn queue_windows(&mut self, current: usize) {
        let (Some(queue), Some(cache), false) = (&self.ahead, &self.cache, self.queued) else {
            return;
        };
        let blocks = self.context / cache.width;
        // A long reply needs the next decode function first. The prefill
        // functions follow for later prompts.
        for phase in [Phase::Decode, Phase::Prefill] {
            for index in (current..blocks).chain(0..current) {
                for part in &mut self.models {
                    part.enqueue(phase, index, queue);
                }
            }
        }
        self.queued = queue.run();
    }

    pub fn context(&self) -> usize {
        self.context
    }

    pub fn plans(&self) -> impl Iterator<Item = (&ComputePlan, &ComputePlan)> {
        self.models.iter().filter_map(PartModels::plans)
    }

    pub fn loaded_plans(&self) -> impl Iterator<Item = (usize, &'static str, &ComputePlan)> {
        self.models.iter().enumerate().flat_map(|(index, part)| {
            part.loaded_plans()
                .map(move |(phase, plan)| (index, phase, plan))
        })
    }

    fn call_cache_index(&self, phase: Phase, pos: usize, valid: usize) -> Result<usize> {
        let Some(cache) = &self.cache else {
            return Ok(0);
        };
        cache_index(self.context, cache.width, self.block, phase, pos, valid).ok_or_else(|| {
            Error::Invalid(format!(
                "invalid Core ML {phase:?} at slot {pos} with {valid} valid rows"
            ))
        })
    }

    fn predict(
        &mut self,
        phase: Phase,
        tokens: &[Token],
        pos: usize,
        wait: &mut LoadWait<'_>,
    ) -> Result<Option<Token>> {
        let index = self.call_cache_index(phase, pos, tokens.len())?;
        let token = predict(
            &mut self.models,
            phase,
            tokens,
            pos,
            &self.inputs,
            index,
            wait,
        )?;
        wait.reset();
        Ok(token)
    }

    pub fn load(&mut self, repo: &str) -> LoadResult<()> {
        if self.models.is_empty() {
            require_core_ml()?;
            autoreleasepool(|_| -> LoadResult<()> {
                let layouts: Vec<_> = self
                    .parts
                    .iter()
                    .enumerate()
                    .map(|(index, spec)| {
                        PartLayout::read(
                            spec,
                            self.context,
                            self.block,
                            &self.inputs,
                            index == 0,
                            index + 1 == self.parts.len(),
                            self.cache.as_ref().map(|cache| CacheWindows {
                                width: cache.width,
                                short: &cache.windows[index],
                                state_factory: cache.state_factories[index],
                            }),
                        )
                    })
                    .collect::<LoadResult<_>>()?;
                let vocab = layouts.last().and_then(PartLayout::vocab).ok_or_else(|| {
                    Error::Invalid("the Core ML model has no output vocabulary".into())
                })?;
                let mut budget = self.memory_budget(repo)?;
                budget.kv_cache = layouts.iter().map(PartLayout::state_bytes).sum();
                let workspace = layouts.iter().map(PartLayout::workspace).sum::<u64>()
                    + self.inputs.frequency_bytes()
                    + (self.context * size_of::<Token>()) as u64;
                budget.workspace = budget.workspace.max(workspace);
                if !budget.fits() {
                    return Err(Error::Memory(budget).into());
                }
                self.inputs.allocate_frequencies()?;
                let models = layouts
                    .into_iter()
                    .zip(&self.parts)
                    .enumerate()
                    .map(|(index, (layout, part))| layout.allocate(&part.compiled, index))
                    .collect::<LoadResult<_>>()?;
                self.models = models;
                self.vocab = vocab;
                self.budget = budget;
                Ok(())
            })?;
        }
        Ok(())
    }

    pub fn close(&mut self) {
        if let Some(queue) = &mut self.ahead {
            std::mem::take(queue).clear();
        }
        self.queued = false;
        // Drain model releases while every part's input providers, output providers,
        // state and backing arrays are still alive.
        autoreleasepool(|_| {
            for part in &mut self.models {
                part.unload_models();
            }
        });
        autoreleasepool(|_| self.models.clear());
    }
}

impl Drop for Ane {
    fn drop(&mut self) {
        self.close();
    }
}

impl Backend for Ane {
    fn device(&self) -> Result<Device> {
        Ok(Device {
            backend: "ane".into(),
            id: DEVICE.into(),
        })
    }

    fn health(&self) -> Result<bool> {
        Ok(available())
    }

    fn placement(&self) -> Result<Placement> {
        Ok(Placement::Hybrid)
    }

    fn memory_budget(&self, _repo: &str) -> Result<Budget> {
        let &Budget {
            available,
            packed_weights,
            kv_cache,
            workspace,
        } = &self.budget;
        Ok(Budget {
            available,
            packed_weights,
            kv_cache,
            workspace,
        })
    }

    fn load_artifact(&mut self, repo: &str) -> Result<()> {
        self.load(repo).map_err(LoadError::into_backend)
    }

    fn generate(&mut self, prompt: &Prompt, max_new: u32, emit: Sink<'_>) -> Result<Vec<Token>> {
        self.generate_with_load_check(prompt, max_new, emit, &|| Ok(()))
    }
}

impl Ane {
    /// Generate a reply and check for interruption while waiting for a required function.
    pub fn generate_with_load_check(
        &mut self,
        prompt: &Prompt,
        max_new: u32,
        emit: Sink<'_>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Vec<Token>> {
        let tokens = prompt.tokens.as_slice();
        if !fits_context(self.context, tokens.len(), max_new) {
            return Err(Error::Invalid("request exceeds ane context".into()));
        }
        if self.models.is_empty() {
            return Err(Error::Backend("load the ane artifact first".into()));
        }
        if let Some(id) = tokens
            .iter()
            .chain(&prompt.stops)
            .find(|&&id| id as usize >= self.vocab)
        {
            return Err(Error::Invalid(format!(
                "token ID {id} is outside Core ML vocabulary of {}",
                self.vocab
            )));
        }
        // Release the previous block cache before allocating the new reply's state.
        // The functions keep their prediction providers and backing arrays.
        autoreleasepool(|_| {
            for part in &mut self.models {
                part.clear_state();
            }
        });
        let mut wait = LoadWait::new(check);
        let result = autoreleasepool(|_| {
            let decode_end = tokens.len() + max_new as usize - 1;
            if let Some(cache) = &self.cache {
                for part in &mut self.models {
                    part.prefetch_state();
                    part.prefetch(Phase::Prefill, 0);
                    if tokens.len() < decode_end {
                        part.prefetch(Phase::Decode, tokens.len() / cache.width);
                    }
                }
            }
            for part in &mut self.models {
                part.new_state(&mut wait).map_err(LoadError::into_backend)?;
            }
            let partial = self.inputs.partial_prefill();
            let mut token = None;
            for (phase, chunk, pos) in calls(tokens, self.block, partial) {
                token = self.predict(phase, chunk, pos, &mut wait)?;
                if token.is_none() && (partial || phase == Phase::Decode) {
                    return Err(Error::Backend(format!(
                        "Core ML {phase:?} returned no token"
                    )));
                }
            }
            let mut token =
                token.ok_or_else(|| Error::Backend("Core ML returned no prompt token".into()))?;
            let mut pos = tokens.len();
            if let Some(cache) = &self.cache {
                self.queue_windows((pos - 1) / cache.width);
            }
            let mut prefetched = None;
            let mut ids = Vec::with_capacity(max_new as usize);
            for step in 1..=max_new {
                ids.push(token);
                if prompt.stops.contains(&token) {
                    break;
                }
                if step < max_new
                    && let Some(next) = self
                        .cache
                        .as_ref()
                        .and_then(|cache| next_decode_window(cache.width, pos, decode_end))
                    && prefetched != Some(next)
                {
                    for part in &mut self.models {
                        part.prefetch(Phase::Decode, next);
                    }
                    prefetched = Some(next);
                }
                emit(token)?;
                if step < max_new {
                    token = self
                        .predict(Phase::Decode, &[token], pos, &mut wait)?
                        .ok_or_else(|| Error::Backend("Core ML decode returned no token".into()))?;
                    pos += 1;
                }
            }
            Ok(ids)
        });
        if self.cache.is_none() {
            autoreleasepool(|_| {
                for part in &mut self.models {
                    part.clear_state();
                }
            });
        }
        result
    }
}
