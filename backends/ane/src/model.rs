// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use std::{
    collections::{BTreeMap, VecDeque},
    io::{self, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex, PoisonError, mpsc},
    thread,
    time::{Duration, Instant},
};

use block2::RcBlock;
use objc2::{
    AnyThread,
    rc::{Retained, autoreleasepool},
    runtime::{AnyObject, ProtocolObject},
};
use objc2_core_ml::{
    MLComputeUnits, MLDictionaryFeatureProvider, MLFeatureDescription, MLFeatureProvider,
    MLFeatureValue, MLModel, MLModelAsset, MLModelConfiguration, MLModelDescription,
    MLMultiArrayShapeConstraintType, MLPredictionOptions, MLState,
};
use objc2_foundation::{NSDictionary, NSError, NSString};
use xylo_npu_core::{Error, Result, Token};

use crate::{
    ComputePlan, FunctionPair, FunctionSpec, InputPolicy, LoadError, LoadResult, Part, TensorSpec,
    file_url, framework_error, framework_message,
    limits::{MAX_FEATURES, tensor_bytes},
    plan::plan_requested,
    prompt::Phase,
    tensors::{Buffer, DType, Role, all_finite, array, cpu_argmax, dimensions},
};

type Descriptions = NSDictionary<NSString, MLFeatureDescription>;
type FeatureLayouts = BTreeMap<String, ArrayLayout>;
type Provider = ProtocolObject<dyn MLFeatureProvider>;

const STATE_FACTORY: &str = "init_state";
// The first load on a Mac compiles for the Neural Engine and can take minutes.
const MODEL_LOAD_TIMEOUT: Duration = Duration::from_secs(600);
const QUIET_WAIT: Duration = Duration::from_millis(500);

#[derive(Clone, PartialEq, Eq)]
struct ArrayLayout {
    dtype: DType,
    shape: Vec<usize>,
    bytes: u64,
}

impl ArrayLayout {
    fn new(name: &str, dtype: DType, shape: Option<Vec<usize>>) -> Result<Self> {
        let invalid = || {
            Error::Invalid(format!(
                "Core ML array {name} has an unsupported type or size"
            ))
        };
        let scalar = match dtype {
            DType::Float16 => 2,
            DType::Int32 => 4,
            _ => return Err(invalid()),
        };
        let shape = shape.ok_or_else(invalid)?;
        let bytes = tensor_bytes(&shape, scalar).ok_or_else(invalid)?;
        Ok(Self {
            dtype,
            shape,
            bytes,
        })
    }
}

struct CallLayout<'a> {
    width: usize,
    context: usize,
    first: bool,
    last: bool,
    select_last: bool,
    segmented: bool,
    block_cache: bool,
    policy: &'a InputPolicy,
}

pub(crate) struct CacheWindows<'a> {
    pub width: usize,
    pub short: &'a [FunctionPair],
    pub state_factory: bool,
}

pub(crate) struct PartLayout {
    functions: Vec<[FunctionLayout; 2]>,
    segmented: bool,
    state_factory: bool,
    state_bytes: u64,
}

impl PartLayout {
    pub(crate) fn read(
        spec: &Part,
        context: usize,
        block: usize,
        policy: &InputPolicy,
        first: bool,
        last: bool,
        windows: Option<CacheWindows<'_>>,
    ) -> LoadResult<Self> {
        let url = file_url(&spec.compiled)?;
        // SAFETY: The URL stays live and the caller requires macOS 15 or later.
        let asset = unsafe { MLModelAsset::modelAssetWithURL_error(&url) }.map_err(|error| {
            LoadError::Compiled {
                path: spec.compiled.clone(),
                message: framework_message(
                    &format!("open asset {}", spec.compiled.display()),
                    &error,
                ),
            }
        })?;
        let block_cache = windows.is_some();
        let names = function_names(&asset);
        let names = if block_cache {
            Some(names.map_err(|message| LoadError::Compiled {
                path: spec.compiled.clone(),
                message: format!(
                    "Core ML could not list functions in {}: {message}",
                    spec.compiled.display()
                ),
            })?)
        } else {
            names.ok().filter(|names| !names.is_empty())
        };
        let names = names.as_deref();
        let windows = windows.filter(|_| spec.state);
        let segmented = windows.is_some();
        let mut state_factory = false;
        let read_pair = |prefill: &FunctionSpec, decode: &FunctionSpec, context| -> LoadResult<_> {
            let layout = CallLayout {
                width: block,
                context,
                first,
                last,
                select_last: policy.partial_prefill() && last,
                segmented,
                block_cache,
                policy,
            };
            let (pre, prefill_states) =
                FunctionLayout::read(&asset, names, spec, prefill, &layout, Phase::Prefill)?;
            let decode_layout = CallLayout {
                width: 1,
                select_last: false,
                ..layout
            };
            let (dec, decode_states) =
                FunctionLayout::read(&asset, names, spec, decode, &decode_layout, Phase::Decode)?;
            if prefill_states != decode_states {
                return Err(Error::Invalid(format!(
                    "{} needs matching Core ML state in {} and {}",
                    spec.compiled.display(),
                    prefill.name,
                    decode.name
                ))
                .into());
            }
            if spec.state == decode_states.is_empty() {
                return Err(Error::Invalid(format!(
                    "{} declares state: {}, but the Core ML state layout disagrees",
                    spec.compiled.display(),
                    spec.state
                ))
                .into());
            }
            Ok(([pre, dec], decode_states))
        };
        let (full, full_states) = read_pair(&spec.prefill, &spec.decode, context)?;
        let mut functions = Vec::new();
        if let Some(windows) = windows {
            let invalid = |name: &str| {
                Error::Invalid(format!(
                    "{} function {name} needs the declared prefix of {}-slot FP16 cache states",
                    spec.compiled.display(),
                    windows.width
                ))
            };
            if !valid_full_cache(&full_states, windows.short.len() + 1, windows.width) {
                return Err(invalid(&spec.decode.name).into());
            }
            for (index, (prefill, decode)) in windows.short.iter().enumerate() {
                let (pair, states) = read_pair(prefill, decode, (index + 1) * windows.width)?;
                if !has_cache_prefix(&full_states, &states, index + 1) {
                    return Err(invalid(&decode.name).into());
                }
                functions.push(pair);
            }
            if windows.state_factory {
                let (inputs, outputs, states) =
                    describe(&asset, names, spec, STATE_FACTORY, block_cache)?;
                if states != full_states {
                    return Err(invalid(STATE_FACTORY).into());
                }
                check_factory_feature(&inputs, "seed")?;
                check_factory_feature(&outputs, "state_ready")?;
                state_factory = true;
            }
        } else if policy.partial_prefill() {
            let valid = if last {
                full_states.is_empty()
            } else {
                full_states.len() == 1
                    && full_states.get("cache").is_some_and(|cache| {
                        cache.dtype == DType::Float16
                            && matches!(cache.shape.as_slice(), [_, _, slots, _] if *slots == context + block - 1)
                    })
            };
            if !valid {
                return Err(Error::Invalid(format!(
                    "{} has the wrong Core ML state layout for partial prefill",
                    spec.compiled.display()
                ))
                .into());
            }
            if full[0].vocab() != full[1].vocab() {
                return Err(Error::Invalid(
                    "Core ML prefill and decode vocabularies differ".into(),
                )
                .into());
            }
        }
        functions.push(full);
        Ok(Self {
            functions,
            segmented,
            state_factory,
            state_bytes: full_states.values().map(|state| state.bytes).sum(),
        })
    }

    pub(crate) fn vocab(&self) -> Option<usize> {
        self.functions.last().and_then(|pair| pair[1].vocab())
    }

    pub(crate) fn state_bytes(&self) -> u64 {
        self.state_bytes
    }

    pub(crate) fn workspace(&self) -> u64 {
        let tensors = self
            .functions
            .iter()
            .flatten()
            .map(|function| function.workspace)
            .sum::<u64>();
        // Contiguous-cache functions keep state with their last success and failure.
        if self.segmented {
            tensors
        } else {
            tensors + 4 * self.state_bytes
        }
    }

    pub(crate) fn allocate(self, path: &Path, index: usize) -> LoadResult<PartModels> {
        let mut models = PartModels {
            path: path.to_owned(),
            functions: self
                .functions
                .into_iter()
                .map(|[prefill, decode]| {
                    [
                        FunctionSlot::new(prefill, self.segmented.then_some((index, "prefill"))),
                        FunctionSlot::new(decode, self.segmented.then_some((index, "decode"))),
                    ]
                })
                .collect(),
            factory: self
                .state_factory
                .then(|| ModelSlot::new(STATE_FACTORY, Some((index, "state")))),
            segmented: self.segmented,
            stateful: self.state_bytes != 0,
            state: None,
        };
        if !models.segmented {
            let mut wait = LoadWait::new(&|| Ok(()));
            for slot in &mut models.functions[0] {
                slot.prepare(&models.path, true, &mut wait)?;
            }
        }
        Ok(models)
    }
}

fn check_factory_feature(features: &FeatureLayouts, name: &str) -> Result<()> {
    if features.len() == 1
        && features
            .get(name)
            .is_some_and(|tensor| tensor.dtype == DType::Int32 && tensor.shape == [1])
    {
        return Ok(());
    }
    Err(Error::Invalid(format!(
        "Core ML function {STATE_FACTORY} needs a single Int32 [1] feature named {name}"
    )))
}

fn valid_full_cache(states: &FeatureLayouts, blocks: usize, width: usize) -> bool {
    states.get("cache_0").is_some_and(|first| {
        first.dtype == DType::Float16
            && matches!(first.shape.as_slice(), [planes, _, slots, _]
                if planes.is_multiple_of(2) && *slots == width)
            && states.len() == blocks
            && (0..blocks).all(|i| states.get(&format!("cache_{i}")) == Some(first))
    })
}

fn has_cache_prefix(full: &FeatureLayouts, states: &FeatureLayouts, blocks: usize) -> bool {
    states.len() == blocks
        && (0..blocks).all(|i| {
            let name = format!("cache_{i}");
            full.get(&name)
                .is_some_and(|expected| states.get(&name) == Some(expected))
        })
}

pub(crate) struct PartModels {
    path: PathBuf,
    functions: Vec<[FunctionSlot; 2]>,
    factory: Option<ModelSlot>,
    segmented: bool,
    stateful: bool,
    state: Option<Retained<MLState>>,
}

impl PartModels {
    pub(crate) fn plans(&self) -> Option<(&ComputePlan, &ComputePlan)> {
        let [prefill, decode] = self.functions.last()?;
        Some((prefill.model.plan()?, decode.model.plan()?))
    }

    pub(crate) fn loaded_plans(&self) -> impl Iterator<Item = (&'static str, &ComputePlan)> {
        self.functions
            .iter()
            .flat_map(|[prefill, decode]| {
                [("prefill", prefill), ("decode", decode)]
                    .into_iter()
                    .filter_map(|(phase, slot)| Some((phase, slot.model.plan()?)))
            })
            .chain(
                self.factory
                    .iter()
                    .filter_map(|slot| Some(("state", slot.plan()?))),
            )
    }

    pub(crate) fn prefetch(&mut self, phase: Phase, cache_index: usize) {
        if self.segmented {
            let _ = self.functions[cache_index][usize::from(phase == Phase::Decode)]
                .model
                .start(&self.path);
        }
    }

    /// Queue a function of one cache window that no reply has needed yet.
    pub(crate) fn enqueue(&mut self, phase: Phase, cache_index: usize, queue: &LoadQueue) {
        if self.segmented {
            self.functions[cache_index][usize::from(phase == Phase::Decode)]
                .model
                .enqueue(&self.path, queue);
        }
    }

    pub(crate) fn prefetch_state(&mut self) {
        if self.segmented {
            let (slot, path) = self.state_model();
            let _ = slot.start(path);
        }
    }

    fn state_model(&mut self) -> (&mut ModelSlot, &Path) {
        let slot = match &mut self.factory {
            Some(factory) => factory,
            None => &mut self.functions.last_mut().expect("part has functions")[1].model,
        };
        (slot, &self.path)
    }

    pub(crate) fn clear_state(&mut self) {
        drop(self.state.take());
    }

    pub(crate) fn new_state(&mut self, wait: &mut LoadWait<'_>) -> LoadResult<()> {
        if self.stateful {
            let (slot, path) = self.state_model();
            let loaded = slot.get_or_load(path, wait)?;
            // SAFETY: The state layout has been validated against every function.
            self.state = Some(unsafe { loaded.model.newState() });
        }
        Ok(())
    }

    pub(crate) fn unload_models(&mut self) {
        for slot in self.functions.iter_mut().flatten() {
            slot.model.unload();
        }
        if let Some(factory) = &mut self.factory {
            factory.unload();
        }
    }
}

struct FunctionSlot {
    layout: FunctionLayout,
    model: ModelSlot,
    function: Option<Function>,
}

impl FunctionSlot {
    fn new(layout: FunctionLayout, report: Option<(usize, &'static str)>) -> Self {
        let model = ModelSlot::new(&layout.name, report);
        Self {
            layout,
            model,
            function: None,
        }
    }

    fn prepare(
        &mut self,
        path: &Path,
        retain_state: bool,
        wait: &mut LoadWait<'_>,
    ) -> LoadResult<(&LoadedModel, &mut Function)> {
        let loaded = self.model.get_or_load(path, wait)?;
        if self.function.is_none() {
            self.function = Some(self.layout.allocate(retain_state)?);
        }
        Ok((
            loaded,
            self.function
                .as_mut()
                .expect("prediction buffers are allocated"),
        ))
    }
}

struct LoadedModel {
    model: Retained<MLModel>,
    function: String,
    plan: Option<ComputePlan>,
}

// SAFETY: Apple permits using an MLModel on different threads with serialized
// method calls. A load worker hands off a newly loaded instance and never
// uses it after the handoff. Prediction and state creation stay on the owner.
unsafe impl Send for LoadedModel {}

pub(crate) struct LoadWait<'a> {
    check: &'a dyn Fn() -> Result<()>,
    reported: bool,
}

impl<'a> LoadWait<'a> {
    pub(crate) fn new(check: &'a dyn Fn() -> Result<()>) -> Self {
        Self {
            check,
            reported: false,
        }
    }

    // One line per pause, even if more than one part needs a function.
    pub(crate) fn reset(&mut self) {
        self.reported = false;
    }
}

struct Load {
    path: PathBuf,
    name: String,
    report: Option<(usize, &'static str)>,
    send: mpsc::Sender<LoadResult<LoadedModel>>,
}

impl Load {
    fn run(self) {
        if let Err(unsent) = self
            .send
            .send(load_model(&self.path, &self.name, self.report))
        {
            autoreleasepool(|_| drop(unsent));
        }
    }
}

/// Loads that one background thread runs in order. A slot takes its own load
/// back when a reply needs it before its turn.
#[derive(Clone, Default)]
pub(crate) struct LoadQueue(Arc<Mutex<VecDeque<Load>>>);

impl LoadQueue {
    fn push(&self, load: Load) {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push_back(load);
    }

    fn take(&self, name: &str, report: Option<(usize, &'static str)>) -> Option<Load> {
        let mut loads = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        // Multiple parts can share a compiled path and a function name.
        let index = loads
            .iter()
            .position(|load| load.name == name && load.report == report)?;
        loads.remove(index)
    }

    pub(crate) fn clear(&self) {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
    }

    pub(crate) fn run(&self) -> bool {
        let queue = self.clone();
        thread::Builder::new()
            .spawn(move || {
                loop {
                    let next = queue
                        .0
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .pop_front();
                    let Some(load) = next else { break };
                    load.run();
                }
            })
            .is_ok()
    }
}

struct ModelSlot {
    name: String,
    report: Option<(usize, &'static str)>,
    queue: Option<LoadQueue>,
    pending: Option<mpsc::Receiver<LoadResult<LoadedModel>>>,
    loaded: Option<LoadedModel>,
}

impl ModelSlot {
    fn new(name: &str, report: Option<(usize, &'static str)>) -> Self {
        Self {
            name: name.to_owned(),
            report,
            queue: None,
            pending: None,
            loaded: None,
        }
    }

    fn enqueue(&mut self, path: &Path, queue: &LoadQueue) {
        if self.loaded.is_none() && self.pending.is_none() {
            queue.push(self.make_load(path));
            self.queue = Some(queue.clone());
        }
    }

    fn make_load(&mut self, path: &Path) -> Load {
        let (send, receive) = mpsc::channel();
        self.pending = Some(receive);
        Load {
            path: path.to_owned(),
            name: self.name.clone(),
            report: self.report,
            send,
        }
    }

    fn plan(&self) -> Option<&ComputePlan> {
        self.loaded.as_ref()?.plan.as_ref()
    }

    /// Start loading if needed. Return whether an attempt already started.
    fn start(&mut self, path: &Path) -> Result<bool> {
        let queued = self
            .queue
            .take()
            .and_then(|queue| queue.take(&self.name, self.report));
        let load = match queued {
            Some(load) => load,
            None if self.loaded.is_some() || self.pending.is_some() => return Ok(true),
            None => self.make_load(path),
        };
        if let Err(error) = thread::Builder::new().spawn(move || load.run()) {
            self.pending = None;
            return Err(Error::Backend(format!(
                "could not start loading Core ML function {}: {error}",
                self.name
            )));
        }
        Ok(false)
    }

    fn get_or_load(&mut self, path: &Path, wait: &mut LoadWait<'_>) -> LoadResult<&LoadedModel> {
        if self.loaded.is_none() {
            self.loaded = Some(if self.report.is_none() {
                load_model(path, &self.name, None)?
            } else {
                let deadline = Instant::now() + MODEL_LOAD_TIMEOUT;
                let prefetched = self.start(path)?;
                match self.wait_for_load(deadline, wait)? {
                    Err(_) if prefetched && Instant::now() < deadline => {
                        self.start(path)?;
                        self.wait_for_load(deadline, wait)??
                    }
                    result => result?,
                }
            });
        }
        Ok(self.loaded.as_ref().expect("model is loaded"))
    }

    fn wait_for_load(
        &mut self,
        deadline: Instant,
        wait: &mut LoadWait<'_>,
    ) -> Result<LoadResult<LoadedModel>> {
        let pending = self.pending.as_ref().expect("a load has started");
        let result = loop {
            (wait.check)()?;
            let remaining = deadline.saturating_duration_since(Instant::now());
            let result = pending.recv_timeout(remaining.min(QUIET_WAIT));
            if !matches!(result, Err(mpsc::RecvTimeoutError::Timeout)) || remaining <= QUIET_WAIT {
                break result;
            }
            if !wait.reported {
                wait.reported = true;
                let _ = writeln!(
                    io::stderr().lock(),
                    "ane waiting for Core ML to load {}. The first use on this Mac can take minutes.",
                    self.name
                );
            }
        };
        match result {
            Err(mpsc::RecvTimeoutError::Timeout) => {
                // Keep this attempt attached to the slot so a later reply can use it.
                Err(Error::Backend(format!(
                    "timed out after {} seconds waiting for Core ML function {}",
                    MODEL_LOAD_TIMEOUT.as_secs(),
                    self.name
                )))
            }
            result => {
                self.pending = None;
                Ok(result.unwrap_or_else(|_| {
                    Err(Error::Backend(format!("Core ML loader stopped for {}", self.name)).into())
                }))
            }
        }
    }

    fn unload(&mut self) {
        // A loader holds no prediction resources. If it finishes after this
        // receiver is gone, the loader releases its own result.
        drop(self.pending.take());
        drop(self.loaded.take());
    }
}

fn load_model(
    path: &Path,
    name: &str,
    report: Option<(usize, &'static str)>,
) -> LoadResult<LoadedModel> {
    autoreleasepool(|_| {
        let url = file_url(path)?;
        // SAFETY: Each load owns its configuration and opens an immutable compiled asset.
        let (config, model) = unsafe {
            let config = MLModelConfiguration::new();
            config.setComputeUnits(MLComputeUnits::CPUAndNeuralEngine);
            config.setFunctionName(Some(&NSString::from_str(name)));
            let model = MLModel::modelWithContentsOfURL_configuration_error(&url, &config)
                .map_err(|error| LoadError::Compiled {
                    path: path.to_owned(),
                    message: framework_message(
                        &format!("load {name} in {}", path.display()),
                        &error,
                    ),
                })?;
            (config, model)
        };
        // Core ML compiles a function a second time for its plan, with a copy of
        // the weights, so the plan is loaded only on request.
        let plan =
            plan_requested().then(|| ComputePlan::load(&url, &config, name, report.is_some()));
        if let (Some(plan), Some((part, phase))) = (&plan, report) {
            plan.report(part, phase);
        }
        Ok(LoadedModel {
            model,
            function: name.to_owned(),
            plan,
        })
    })
}

struct Feature {
    name: Retained<NSString>,
    buffer: Option<Buffer>,
}

struct Output {
    name: Retained<NSString>,
    role: Role,
    shape: Vec<usize>,
    vocab: Option<usize>,
}

struct CheckedOutput {
    name: Retained<NSString>,
    shape: Vec<usize>,
    valid_prefill_rows_only: bool,
}

struct PredictionInputs {
    provider: Retained<MLDictionaryFeatureProvider>,
    _state: Option<Retained<MLState>>,
}

struct Function {
    inputs: Vec<Feature>,
    options: Retained<MLPredictionOptions>,
    retain_state: bool,
    last_prediction: Option<(PredictionInputs, Retained<Provider>)>,
    last_failed_inputs: Option<PredictionInputs>,
}

fn array_layouts(descriptions: &Descriptions) -> Result<FeatureLayouts> {
    if descriptions.len() > MAX_FEATURES {
        return Err(Error::Invalid("too many Core ML tensor features".into()));
    }
    let (keys, values) = descriptions.to_vecs();
    keys.into_iter()
        .zip(values)
        .map(|(name, feature)| {
            let name = name.to_string();
            // SAFETY: The constraint is nullable and belongs to the live description.
            let desc = unsafe { feature.multiArrayConstraint() }.ok_or_else(|| {
                Error::Invalid(format!("Core ML feature {name} needs a multiarray"))
            })?;
            // SAFETY: The constraint metadata is immutable.
            let layout = unsafe {
                // Core ML describes a fixed shape as an enumeration of exactly one shape.
                let shapes = desc.shapeConstraint();
                if shapes.r#type() != MLMultiArrayShapeConstraintType::Enumerated
                    || shapes.enumeratedShapes().len() != 1
                {
                    return Err(Error::Invalid(format!(
                        "Core ML feature {name} needs a fixed shape"
                    )));
                }
                ArrayLayout::new(&name, desc.dataType(), dimensions(&desc.shape()))?
            };
            Ok((name, layout))
        })
        .collect()
}

fn state_layout(desc: &MLModelDescription) -> Result<FeatureLayouts> {
    // SAFETY: The descriptions and constraints are immutable model metadata on macOS 15+.
    unsafe {
        let descriptions = desc.stateDescriptionsByName();
        if descriptions.len() > MAX_FEATURES {
            return Err(Error::Invalid("too many Core ML state features".into()));
        }
        let (keys, features) = descriptions.to_vecs();
        keys.into_iter()
            .zip(features)
            .map(|(name, feature)| {
                let name = name.to_string();
                let constraint = feature
                    .stateConstraint()
                    .ok_or_else(|| Error::Invalid(format!("invalid Core ML state {name}")))?;
                let layout = ArrayLayout::new(
                    &name,
                    constraint.dataType(),
                    dimensions(&constraint.bufferShape()),
                )?;
                Ok((name, layout))
            })
            .collect()
    }
}

fn function_names(asset: &MLModelAsset) -> std::result::Result<Vec<String>, String> {
    let (send, receive) = mpsc::channel();
    let callback = RcBlock::new(
        move |names: *mut objc2_foundation::NSArray<NSString>, error: *mut NSError| {
            let names = autoreleasepool(|_| {
                // SAFETY: Core ML owns these nullable objects during this callback.
                if let Some(error) = unsafe { error.as_ref() } {
                    return Err(error.localizedDescription().to_string());
                }
                unsafe { names.as_ref() }
                    .map(|names| names.iter().map(|name| name.to_string()).collect())
                    .ok_or_else(|| "Core ML returned no function names".into())
            });
            let _ = send.send(names);
        },
    );
    // SAFETY: The block owns its captures and only sends Rust values across threads.
    unsafe { asset.functionNamesWithCompletionHandler(&callback) };
    drop(callback);
    receive
        .recv_timeout(MODEL_LOAD_TIMEOUT)
        .map_err(|error| match error {
            mpsc::RecvTimeoutError::Timeout => {
                format!(
                    "no function list within {} seconds",
                    MODEL_LOAD_TIMEOUT.as_secs()
                )
            }
            mpsc::RecvTimeoutError::Disconnected => "Core ML returned no function list".into(),
        })?
}

fn describe(
    asset: &MLModelAsset,
    names: Option<&[String]>,
    part: &Part,
    function: &str,
    block_cache: bool,
) -> LoadResult<(FeatureLayouts, FeatureLayouts, FeatureLayouts)> {
    let name = NSString::from_str(function);
    let path = part.compiled.clone();
    let action = format!("describe {function} in {}", path.display());
    // Core ML throws an exception when the function is missing, so check first.
    if let Some(names) = names
        && !names.iter().any(|name| name == function)
    {
        let message = if names.is_empty() {
            format!("Core ML could not {action}. The model lists no functions.")
        } else {
            format!(
                "Core ML could not {action}. The model has {}.",
                names.join(", ")
            )
        };
        return Err(LoadError::Compiled { message, path });
    }
    let (send, receive) = mpsc::channel();
    let callback = RcBlock::new(
        move |description: *mut MLModelDescription, error: *mut NSError| {
            let result = autoreleasepool(|_| {
                // SAFETY: Core ML owns both nullable objects during this callback.
                let description =
                    unsafe { description.as_ref() }.ok_or_else(|| LoadError::Compiled {
                        path: path.clone(),
                        message: unsafe { error.as_ref() }.map_or_else(
                            || format!("Core ML could not {action}"),
                            |error| framework_message(&action, error),
                        ),
                    })?;
                // SAFETY: The feature descriptions are retained immutable metadata.
                let (inputs, outputs) = unsafe {
                    (
                        array_layouts(&description.inputDescriptionsByName())?,
                        array_layouts(&description.outputDescriptionsByName())?,
                    )
                };
                Ok((inputs, outputs, state_layout(description)?))
            });
            let _ = send.send(result);
        },
    );
    // SAFETY: The block owns its captures and only sends Rust values across threads.
    unsafe { asset.modelDescriptionOfFunctionNamed_completionHandler(&name, &callback) };
    drop(callback);
    if block_cache {
        receive
            .recv_timeout(MODEL_LOAD_TIMEOUT)
            .map_err(|error| match error {
                mpsc::RecvTimeoutError::Timeout => Error::Backend(format!(
                    "Core ML did not describe {function} within {} seconds",
                    MODEL_LOAD_TIMEOUT.as_secs()
                )),
                mpsc::RecvTimeoutError::Disconnected => {
                    Error::Backend(format!("Core ML returned no description for {function}"))
                }
            })?
    } else {
        receive
            .recv()
            .map_err(|error| Error::Backend(error.to_string()))?
    }
}

fn check_tensor(layouts: &FeatureLayouts, spec: &TensorSpec) -> Result<()> {
    if layouts
        .get(&spec.name)
        .is_none_or(|layout| layout.dtype != spec.role.dtype() || layout.shape != spec.shape)
    {
        return Err(Error::Invalid(format!(
            "Core ML function has the wrong type or shape for {}",
            spec.name
        )));
    }
    Ok(())
}

fn input_specs(
    descriptions: &FeatureLayouts,
    part: &Part,
    function: &FunctionSpec,
    layout: &CallLayout<'_>,
) -> Result<Vec<TensorSpec>> {
    let main = if layout.first {
        Role::Ids
    } else {
        Role::Hidden
    };
    let specs = if let Some(specs) = &function.inputs {
        specs.clone()
    } else {
        [
            (&*part.input, main),
            ("pos", Role::Pos),
            ("mask", Role::Mask),
        ]
        .into_iter()
        .filter_map(|(name, role)| {
            descriptions.get(name).map(|desc| TensorSpec {
                name: name.into(),
                role,
                shape: desc.shape.clone(),
            })
        })
        .collect()
    };
    if descriptions.len() != specs.len()
        || specs
            .iter()
            .filter(|t| matches!(t.role, Role::Hidden | Role::Ids))
            .count()
            != 1
        || !specs.iter().any(|t| t.role == main && t.name == part.input)
        || specs.iter().filter(|t| t.role == Role::Last).count() != usize::from(layout.select_last)
        || (!part.state
            && (main != Role::Hidden || specs.len() != 1 + usize::from(layout.select_last)))
    {
        return Err(Error::Invalid(format!(
            "Core ML function {} has unsupported inputs",
            function.name
        )));
    }
    let mut seen = std::collections::BTreeSet::new();
    for spec in &specs {
        if !seen.insert(&spec.name) {
            return Err(Error::Invalid(format!(
                "duplicate Core ML input {}",
                spec.name
            )));
        }
        check_tensor(descriptions, spec)?;
        if spec.role == Role::Hidden {
            if layout.policy.partial_prefill()
                && !matches!(spec.shape.as_slice(), [1, _, 1, w] if *w == layout.width)
            {
                return Err(Error::Invalid(format!(
                    "Core ML function {} has the wrong hidden input shape",
                    function.name
                )));
            }
        } else {
            Buffer::check(spec, layout.width, layout.context, layout.policy)?;
        }
    }
    if layout.segmented
        && (function.inputs.is_none()
            || specs.len() != 3
            || ![Role::Pos, Role::Mask]
                .iter()
                .all(|role| specs.iter().any(|item| item.role == *role)))
    {
        return Err(Error::Invalid(format!(
            "{} needs explicit position and mask inputs",
            function.name
        )));
    }
    Ok(specs)
}

fn logits_vocab(layouts: &FeatureLayouts, name: &str) -> Result<usize> {
    layouts
        .get(name)
        .filter(|layout| layout.dtype == DType::Float16)
        .and_then(|layout| layout.shape.split_last())
        .filter(|(_, rows)| rows.iter().all(|&n| n == 1))
        .map(|(&vocab, _)| vocab)
        .ok_or_else(|| {
            Error::Invalid(format!(
                "Core ML output {name} needs one row of FP16 logits"
            ))
        })
}

fn selected_output(
    descriptions: &FeatureLayouts,
    part: &Part,
    function: &FunctionSpec,
    layout: &CallLayout<'_>,
    phase: Phase,
) -> Result<Option<Output>> {
    if layout.segmented
        && (descriptions.len() != 1
            || function
                .outputs
                .as_ref()
                .is_none_or(|specs| specs.len() != 1))
    {
        return Err(Error::Invalid(format!(
            "{} needs one declared hidden output",
            function.name
        )));
    }
    if let Some(specs) = &function.outputs {
        for spec in specs {
            check_tensor(descriptions, spec)?;
        }
    }
    let last = layout.last;
    if last && phase == Phase::Prefill && !layout.policy.partial_prefill() {
        // The prediction still runs and the finite-value scan includes its FP16 outputs.
        return Ok(None);
    }
    let role = match &function.outputs {
        Some(specs) => specs.iter().find(|t| t.name == part.output).map(|t| t.role),
        None if last => Some(Role::Token),
        None => Some(Role::Hidden),
    };
    let invalid = || {
        Error::Invalid(format!(
            "Core ML output {} has an unsupported type, shape or role",
            part.output
        ))
    };
    let role = role.ok_or_else(invalid)?;
    let desc = descriptions.get(&part.output).ok_or_else(invalid)?;
    if desc.dtype != role.dtype() {
        return Err(invalid());
    }
    let vocab = match role {
        Role::Hidden
            if !last
                && (!layout.policy.partial_prefill()
                    || matches!(desc.shape.as_slice(), [1, _, 1, w] if *w == layout.width)) =>
        {
            None
        }
        Role::Token if last && desc.shape == [1] => {
            let logits = function
                .outputs
                .as_ref()
                .and_then(|specs| specs.iter().find(|t| t.role == Role::Logits));
            Some(logits_vocab(
                descriptions,
                logits.map_or("logits", |spec| &spec.name),
            )?)
        }
        Role::Logits if last => Some(logits_vocab(descriptions, &part.output)?),
        _ => return Err(invalid()),
    };
    Ok(Some(Output {
        name: NSString::from_str(&part.output),
        role,
        shape: desc.shape.clone(),
        vocab,
    }))
}

/// Compiled asset metadata. Model loading and runtime allocations wait until the
/// summed state and tensor sizes for all parts fit the budget.
struct FunctionLayout {
    name: String,
    inputs: Vec<TensorSpec>,
    output: Option<Output>,
    finite: Vec<CheckedOutput>,
    workspace: u64,
}

impl FunctionLayout {
    fn read(
        asset: &MLModelAsset,
        names: Option<&[String]>,
        part: &Part,
        spec: &FunctionSpec,
        layout: &CallLayout<'_>,
        phase: Phase,
    ) -> LoadResult<(Self, FeatureLayouts)> {
        let (input_desc, output_desc, states) =
            describe(asset, names, part, &spec.name, layout.block_cache)?;
        let inputs = input_specs(&input_desc, part, spec, layout)?;
        let output = selected_output(&output_desc, part, spec, layout, phase)?;
        let backing = output
            .as_ref()
            .map_or(0, |_| output_desc[&part.output].bytes);
        let input_bytes = inputs
            .iter()
            .map(|spec| {
                // Both retained providers can hold a separate upstream activation.
                let copies = if spec.role == Role::Hidden { 2 } else { 1 };
                copies * input_desc[&spec.name].bytes
            })
            .sum::<u64>();
        // Allow a new provider while the preceding output is still retained.
        let output_bytes = output_desc.values().map(|tensor| tensor.bytes).sum::<u64>();
        let workspace = backing + input_bytes + 2 * output_bytes;
        let check_valid_rows = phase == Phase::Prefill && layout.policy.partial_prefill();
        let finite = output_desc
            .into_iter()
            .filter(|(_, desc)| desc.dtype == DType::Float16)
            .map(|(name, desc)| CheckedOutput {
                valid_prefill_rows_only: check_valid_rows && !layout.last && name == part.output,
                name: NSString::from_str(&name),
                shape: desc.shape,
            })
            .collect();
        Ok((
            Self {
                name: spec.name.clone(),
                inputs,
                output,
                finite,
                workspace,
            },
            states,
        ))
    }

    fn vocab(&self) -> Option<usize> {
        self.output.as_ref().and_then(|output| output.vocab)
    }

    fn allocate(&self, retain_state: bool) -> Result<Function> {
        let inputs = self
            .inputs
            .iter()
            .map(|spec| {
                let name = NSString::from_str(&spec.name);
                let buffer = (spec.role != Role::Hidden)
                    .then(|| Buffer::new(spec))
                    .transpose()?;
                Ok(Feature { name, buffer })
            })
            .collect::<Result<_>>()?;
        // SAFETY: Options are created and used within this synchronous session.
        let options = unsafe { MLPredictionOptions::new() };
        if let Some(output) = &self.output {
            let backing = array(&output.shape, output.role.dtype())?;
            let buffers =
                NSDictionary::<NSString, AnyObject>::from_slices(&[&*output.name], &[&backing]);
            // SAFETY: The options retain the dictionary of client-allocated arrays.
            unsafe { options.setOutputBackings(&buffers) };
        }
        Ok(Function {
            inputs,
            options,
            retain_state,
            last_prediction: None,
            last_failed_inputs: None,
        })
    }
}

impl Function {
    fn predict(
        &mut self,
        loaded: &LoadedModel,
        hidden: Option<&MLFeatureValue>,
        state: Option<&Retained<MLState>>,
        tokens: &[Token],
        pos: usize,
        policy: &InputPolicy,
    ) -> Result<Retained<Provider>> {
        let mut names = Vec::with_capacity(self.inputs.len());
        let mut values: Vec<&AnyObject> = Vec::with_capacity(self.inputs.len());
        for feature in &self.inputs {
            names.push(&*feature.name);
            if let Some(buffer) = &feature.buffer {
                buffer.fill(tokens, pos, policy)?;
                values.push(&buffer.value);
            } else {
                values.push(hidden.ok_or_else(|| {
                    Error::Backend("Core ML part received no hidden input".into())
                })?);
            }
        }
        let dictionary = NSDictionary::from_slices(&names, &values);
        // SAFETY: All dictionary values are MLFeatureValues keyed by NSStrings.
        let provider = unsafe {
            MLDictionaryFeatureProvider::initWithDictionary_error(
                MLDictionaryFeatureProvider::alloc(),
                &dictionary,
            )
        }
        .map_err(|error| framework_error("create prediction inputs", &error))?;
        let inputs = PredictionInputs {
            provider,
            _state: if self.retain_state {
                state.cloned()
            } else {
                None
            },
        };
        let features = ProtocolObject::from_ref(&*inputs.provider);
        // SAFETY: Calls sharing state are synchronous. The current and previous
        // prediction resources stay live across the call.
        let prediction = unsafe {
            match state {
                Some(state) => loaded
                    .model
                    .predictionFromFeatures_usingState_options_error(
                        features,
                        state,
                        &self.options,
                    ),
                None => loaded
                    .model
                    .predictionFromFeatures_options_error(features, &self.options),
            }
        };
        // Core ML can release its cached resources on a background thread after
        // prediction returns. Keep the successful call and any newer attempt.
        match prediction {
            Ok(output) => {
                self.last_prediction = Some((inputs, output.clone()));
                self.last_failed_inputs = None;
                Ok(output)
            }
            Err(error) => {
                self.last_failed_inputs = Some(inputs);
                Err(framework_error(
                    &format!("predict with {}", loaded.function),
                    &error,
                ))
            }
        }
    }
}

pub(crate) fn predict(
    parts: &mut [PartModels],
    phase: Phase,
    tokens: &[Token],
    pos: usize,
    policy: &InputPolicy,
    cache_index: usize,
    wait: &mut LoadWait<'_>,
) -> Result<Option<Token>> {
    autoreleasepool(|_| {
        for part in &mut *parts {
            part.prefetch(phase, cache_index);
        }
        let mut hidden = None;
        for (index, part) in parts.iter_mut().enumerate() {
            let window = if part.segmented { cache_index } else { 0 };
            let slot = &mut part.functions[window][usize::from(phase == Phase::Decode)];
            let (loaded, function) = slot
                .prepare(&part.path, !part.segmented, wait)
                .map_err(LoadError::into_backend)?;
            let prediction = function.predict(
                loaded,
                hidden.as_deref(),
                part.state.as_ref(),
                tokens,
                pos,
                policy,
            )?;
            for CheckedOutput {
                name,
                shape,
                valid_prefill_rows_only,
            } in &slot.layout.finite
            {
                // SAFETY: The provider and feature stay retained through this read.
                let checked = unsafe { prediction.featureValueForName(name) }
                    .and_then(|value| unsafe { value.multiArrayValue() })
                    .ok_or_else(|| Error::Backend(format!("Core ML returned no {name}")))?;
                if !all_finite(
                    &checked,
                    shape,
                    valid_prefill_rows_only.then_some(tokens.len()),
                )? {
                    return Err(Error::Backend(format!(
                        "Core ML part {index} returned a value that is not finite in {name} \
                         ({}, positions {pos} to {}).",
                        slot.layout.name,
                        pos + tokens.len() - 1
                    )));
                }
            }
            if let Some(Output {
                name,
                role,
                shape,
                vocab,
            }) = &slot.layout.output
            {
                // SAFETY: The provider and its feature stay retained through subsequent calls.
                let value = unsafe { prediction.featureValueForName(name) }
                    .ok_or_else(|| Error::Backend(format!("Core ML returned no {name}")))?;
                match role {
                    Role::Hidden => hidden = Some(value),
                    Role::Token => {
                        // SAFETY: Read the single Int32 output after the synchronous call completes.
                        let token = unsafe {
                            value
                                .multiArrayValue()
                                .filter(|a| a.count() == 1 && a.dataType() == DType::Int32)
                                .map(|a| a.objectAtIndexedSubscript(0).as_i32())
                        }
                        .ok_or_else(|| {
                            Error::Backend(
                                "Core ML returned an invalid token (expected Int32 [1])".into(),
                            )
                        })?;
                        let vocab = vocab.expect("a token output has a logits vocabulary");
                        if token < 0 || token as usize >= vocab {
                            return Err(Error::Backend(format!(
                                "Core ML returned an invalid token {token} for vocabulary of {vocab}"
                            )));
                        }
                        return Ok(Some(token as Token));
                    }
                    Role::Logits => {
                        // SAFETY: The output is retained and this phase has completed.
                        let logits = unsafe { value.multiArrayValue() }.ok_or_else(|| {
                            Error::Backend("Core ML returned no logits array".into())
                        })?;
                        return cpu_argmax(&logits, shape).map(Some);
                    }
                    _ => unreachable!("validated output role"),
                }
            }
        }
        Ok(None)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cache(blocks: usize) -> FeatureLayouts {
        (0..blocks)
            .map(|i| {
                let name = format!("cache_{i}");
                let layout =
                    ArrayLayout::new(&name, DType::Float16, Some(vec![2, 1, 512, 8])).unwrap();
                (name, layout)
            })
            .collect()
    }

    #[test]
    fn validates_every_block_and_counts_the_factory_states_once() {
        let mut full = cache(4);
        assert!(valid_full_cache(&full, 4, 512));
        for blocks in 1..=4 {
            assert!(has_cache_prefix(&full, &cache(blocks), blocks));
        }
        assert_eq!(full.values().map(|state| state.bytes).sum::<u64>(), 65_536);
        let wrong = ArrayLayout::new("cache_2", DType::Float16, Some(vec![2, 1, 511, 8])).unwrap();
        full.insert("cache_2".into(), wrong);
        assert!(!valid_full_cache(&full, 4, 512));
    }

    #[test]
    fn rejects_gaps_extra_states_and_changed_prefix_layouts() {
        let full = cache(4);
        assert!(!has_cache_prefix(&full, &cache(2), 1));
        let mut short = cache(2);
        let second = short.remove("cache_1").unwrap();
        short.insert("cache_2".into(), second);
        assert!(!has_cache_prefix(&full, &short, 2));
        let mut short = cache(2);
        let changed = ArrayLayout::new("cache_1", DType::Int32, Some(vec![2, 1, 512, 8])).unwrap();
        short.insert("cache_1".into(), changed);
        assert!(!has_cache_prefix(&full, &short, 2));
    }

    #[test]
    fn background_errors_are_discarded_and_a_required_load_retries() {
        use std::{ffi::OsStr, os::unix::ffi::OsStrExt};

        let mut slot = ModelSlot::new("decode_16", Some((0, "decode")));
        let (send, receive) = mpsc::channel();
        assert!(
            send.send(Err(Error::Backend("prefetch failed".into()).into()))
                .is_ok()
        );
        slot.pending = Some(receive);

        let invalid_path = Path::new(OsStr::from_bytes(b"\xff"));
        let Err(LoadError::Other(Error::Invalid(message))) =
            slot.get_or_load(invalid_path, &mut LoadWait::new(&|| Ok(())))
        else {
            panic!("the required load should have tried to open the supplied path");
        };
        assert!(message.starts_with("Core ML needs a UTF-8 path"));
        assert!(slot.pending.is_none());
    }

    #[test]
    fn waiting_expires_without_starting_a_second_load_and_unload_does_not_wait() {
        let mut slot = ModelSlot::new("decode_16", Some((0, "decode")));
        let (send, receive) = mpsc::channel();
        slot.pending = Some(receive);
        let Err(Error::Backend(message)) =
            slot.wait_for_load(Instant::now(), &mut LoadWait::new(&|| Ok(())))
        else {
            panic!("an unfinished load must time out");
        };
        assert!(message.contains("decode_16"));
        assert!(slot.pending.is_some());
        slot.unload();
        assert!(
            send.send(Err(Error::Backend("late result".into()).into()))
                .is_err()
        );
    }

    #[test]
    fn a_needed_function_leaves_the_queue_and_a_cleared_queue_is_harmless() {
        use std::{ffi::OsStr, os::unix::ffi::OsStrExt};

        let path = Path::new(OsStr::from_bytes(b"\xff"));
        let queue = LoadQueue::default();
        let mut wait = LoadWait::new(&|| Ok(()));
        let mut slots = [(0, 16), (0, 24), (1, 24), (0, 32)].map(|(part, width)| {
            ModelSlot::new(&format!("decode_{width}"), Some((part, "decode")))
        });
        for slot in &mut slots {
            slot.enqueue(path, &queue);
        }
        let jobs = || -> Vec<(usize, String)> {
            let loads = queue.0.lock().unwrap();
            loads
                .iter()
                .map(|load| (load.report.unwrap().0, load.name.clone()))
                .collect()
        };
        let expected = [
            (0, "decode_16"),
            (0, "decode_24"),
            (1, "decode_24"),
            (0, "decode_32"),
        ]
        .map(|(part, name)| (part, name.to_owned()));
        assert_eq!(jobs(), expected);

        // The slot loads its own function at once and the others keep their order.
        assert!(matches!(
            slots[2].get_or_load(path, &mut wait),
            Err(LoadError::Other(Error::Invalid(_)))
        ));
        assert_eq!(jobs(), [&expected[..2], &expected[3..]].concat());

        queue.clear();
        assert!(matches!(
            slots[3].get_or_load(path, &mut wait),
            Err(LoadError::Other(Error::Invalid(_)))
        ));
        slots[0].unload();
        assert!(slots[0].pending.is_none());
    }

    #[test]
    fn only_contiguous_cache_workspace_charges_retained_prediction_states() {
        let mut layout = PartLayout {
            functions: Vec::new(),
            segmented: false,
            state_factory: false,
            state_bytes: 512,
        };
        assert_eq!(layout.workspace(), 2_048);
        layout.segmented = true;
        assert_eq!(layout.workspace(), 0);
    }
}
