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
use limits::{MAX_ACCOUNTED_BYTES, MAX_DIMENSION, MAX_PARTS};
use model::{PartLayout, PartModels, predict};
use objc2::{
    ClassType,
    rc::{Retained, autoreleasepool},
    runtime::NSObjectProtocol,
};
use objc2_core_ml::{MLModel, MLNeuralEngineComputeDevice};
use objc2_foundation::{NSError, NSOperatingSystemVersion, NSProcessInfo, NSString, NSURL};
use prompt::{Phase, calls, fits_context};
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

/// A model may stay loaded between replies. Its `MLState`s belong to individual replies.
pub struct Ane {
    parts: Vec<Part>,
    context: usize,
    block: usize,
    budget: Budget,
    inputs: InputPolicy,
    models: Vec<PartModels>,
    vocab: usize,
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
            models: Vec::new(),
            vocab: 0,
        })
    }

    pub fn context(&self) -> usize {
        self.context
    }

    pub fn plans(&self) -> impl Iterator<Item = (&ComputePlan, &ComputePlan)> {
        self.models.iter().map(PartModels::plans)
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
                    .map(|(layout, part)| layout.allocate(&part.compiled))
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
        self.load(repo).map_err(|error| match error {
            LoadError::Compiled { message, .. } => Error::Backend(message),
            LoadError::Other(error) => error,
        })
    }

    fn generate(&mut self, prompt: &Prompt, max_new: u32, emit: Sink<'_>) -> Result<Vec<Token>> {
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
        autoreleasepool(|_| {
            let states: Vec<_> = self.models.iter().map(PartModels::new_state).collect();
            let partial = self.inputs.partial_prefill();
            let mut token = None;
            for (phase, chunk, pos) in calls(tokens, self.block, partial) {
                token = predict(&mut self.models, &states, phase, chunk, pos, &self.inputs)?;
                if token.is_none() && (partial || phase == Phase::Decode) {
                    return Err(Error::Backend(format!(
                        "Core ML {phase:?} returned no token"
                    )));
                }
            }
            let mut token =
                token.ok_or_else(|| Error::Backend("Core ML returned no prompt token".into()))?;
            let mut pos = tokens.len();
            let mut decode_one = |id| {
                let token = predict(
                    &mut self.models,
                    &states,
                    Phase::Decode,
                    &[id],
                    pos,
                    &self.inputs,
                )?;
                pos += 1;
                token.ok_or_else(|| Error::Backend("Core ML decode returned no token".into()))
            };
            let mut ids = Vec::with_capacity(max_new as usize);
            for step in 1..=max_new {
                ids.push(token);
                if prompt.stops.contains(&token) {
                    break;
                }
                emit(token)?;
                if step < max_new {
                    token = decode_one(token)?;
                }
            }
            Ok(ids)
        })
    }
}
