// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use std::{collections::BTreeMap, path::Path, sync::mpsc};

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
use objc2_foundation::{NSDictionary, NSError, NSString, NSURL};
use xylo_npu_core::{Error, Result, Token};

use crate::{
    ComputePlan, FunctionSpec, InputPolicy, LoadError, LoadResult, Part, TensorSpec, file_url,
    framework_error, framework_message,
    limits::{MAX_FEATURES, tensor_bytes},
    prompt::Phase,
    tensors::{Buffer, DType, Role, all_finite, array, cpu_argmax, dimensions},
};

type Descriptions = NSDictionary<NSString, MLFeatureDescription>;
type FeatureLayouts = BTreeMap<String, ArrayLayout>;
type Provider = ProtocolObject<dyn MLFeatureProvider>;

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
    policy: &'a InputPolicy,
}

pub(crate) struct PartLayout {
    url: Retained<NSURL>,
    prefill: FunctionLayout,
    decode: FunctionLayout,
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
        let prefill_layout = CallLayout {
            width: block,
            context,
            first,
            last,
            select_last: policy.partial_prefill() && last,
            policy,
        };
        let decode_layout = CallLayout {
            width: 1,
            select_last: false,
            ..prefill_layout
        };
        let (prefill, prefill_states) =
            FunctionLayout::read(&asset, spec, &spec.prefill, &prefill_layout, Phase::Prefill)?;
        let (decode, decode_states) =
            FunctionLayout::read(&asset, spec, &spec.decode, &decode_layout, Phase::Decode)?;
        if prefill_states != decode_states {
            return Err(Error::Invalid(format!(
                "{} needs matching Core ML state in {} and {}",
                spec.compiled.display(),
                spec.prefill.name,
                spec.decode.name
            ))
            .into());
        }
        if spec.state == prefill_states.is_empty() {
            return Err(Error::Invalid(format!(
                "{} declares state: {}, but the Core ML state layout disagrees",
                spec.compiled.display(),
                spec.state
            ))
            .into());
        }
        if policy.partial_prefill() {
            let valid = if last {
                prefill_states.is_empty()
            } else {
                prefill_states.len() == 1
                    && prefill_states.get("cache").is_some_and(|cache| {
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
            if prefill.vocab() != decode.vocab() {
                return Err(Error::Invalid(
                    "Core ML prefill and decode vocabularies differ".into(),
                )
                .into());
            }
        }
        Ok(Self {
            url,
            prefill,
            decode,
            state_bytes: prefill_states.values().map(|state| state.bytes).sum(),
        })
    }

    pub(crate) fn vocab(&self) -> Option<usize> {
        self.decode.vocab()
    }

    pub(crate) fn state_bytes(&self) -> u64 {
        self.state_bytes
    }

    pub(crate) fn workspace(&self) -> u64 {
        // Each function can hold the states of its last success and last failed attempt.
        // The KV budget covers the shared state of the active reply.
        self.prefill.workspace + self.decode.workspace + 4 * self.state_bytes
    }

    pub(crate) fn allocate(self, path: &Path) -> LoadResult<PartModels> {
        Ok(PartModels {
            prefill: self.prefill.allocate(&self.url, path)?,
            decode: self.decode.allocate(&self.url, path)?,
            stateful: self.state_bytes != 0,
        })
    }
}

pub(crate) struct PartModels {
    prefill: Function,
    decode: Function,
    stateful: bool,
}

impl PartModels {
    pub(crate) fn plans(&self) -> (&ComputePlan, &ComputePlan) {
        (&self.prefill.plan, &self.decode.plan)
    }

    /// `None` for a part without a KV cache, such as an output head in its own package.
    pub(crate) fn new_state(&self) -> Option<Retained<MLState>> {
        // SAFETY: Both loaded functions have identical state layouts.
        self.stateful
            .then(|| unsafe { self.decode.model().newState() })
    }

    pub(crate) fn unload_models(&mut self) {
        drop(self.prefill.model.take());
        drop(self.decode.model.take());
    }

    fn function(&mut self, phase: Phase) -> &mut Function {
        match phase {
            Phase::Prefill => &mut self.prefill,
            Phase::Decode => &mut self.decode,
        }
    }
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
    state: Option<Retained<MLState>>,
}

struct Function {
    model: Option<Retained<MLModel>>,
    inputs: Vec<Feature>,
    output: Option<Output>,
    finite: Vec<CheckedOutput>,
    options: Retained<MLPredictionOptions>,
    plan: ComputePlan,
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

fn describe(
    asset: &MLModelAsset,
    part: &Part,
    function: &str,
) -> LoadResult<(FeatureLayouts, FeatureLayouts, FeatureLayouts)> {
    let name = NSString::from_str(function);
    let path = part.compiled.clone();
    let action = format!("describe {function} in {}", path.display());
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
    receive
        .recv()
        .map_err(|error| Error::Backend(error.to_string()))?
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
        part: &Part,
        spec: &FunctionSpec,
        layout: &CallLayout<'_>,
        phase: Phase,
    ) -> LoadResult<(Self, FeatureLayouts)> {
        let (input_desc, output_desc, states) = describe(asset, part, &spec.name)?;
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

    fn allocate(self, url: &NSURL, path: &Path) -> LoadResult<Function> {
        let name = NSString::from_str(&self.name);
        // SAFETY: The URL and configuration stay live during model loading on macOS 15 or later.
        let (config, model) = unsafe {
            let config = MLModelConfiguration::new();
            config.setComputeUnits(MLComputeUnits::CPUAndNeuralEngine);
            config.setFunctionName(Some(&name));
            let model = MLModel::modelWithContentsOfURL_configuration_error(url, &config).map_err(
                |error| LoadError::Compiled {
                    path: path.to_owned(),
                    message: framework_message(
                        &format!("load {} in {}", self.name, path.display()),
                        &error,
                    ),
                },
            )?;
            (config, model)
        };
        let inputs = self
            .inputs
            .into_iter()
            .map(|spec| {
                let name = NSString::from_str(&spec.name);
                let buffer = (spec.role != Role::Hidden)
                    .then(|| Buffer::new(&spec))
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
        let plan = ComputePlan::load(url, &config, &self.name);
        Ok(Function {
            model: Some(model),
            inputs,
            output: self.output,
            finite: self.finite,
            options,
            plan,
            last_prediction: None,
            last_failed_inputs: None,
        })
    }
}

impl Function {
    fn model(&self) -> &MLModel {
        self.model.as_deref().expect("function model is loaded")
    }

    fn predict(
        &mut self,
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
            state: state.cloned(),
        };
        let features = ProtocolObject::from_ref(&*inputs.provider);
        // SAFETY: Calls sharing state are synchronous. The current and previous
        // prediction resources stay live across the call.
        let prediction = unsafe {
            match inputs.state.as_deref() {
                Some(state) => self
                    .model()
                    .predictionFromFeatures_usingState_options_error(
                        features,
                        state,
                        &self.options,
                    ),
                None => self
                    .model()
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
                    &format!("predict with {}", self.plan.function),
                    &error,
                ))
            }
        }
    }
}

pub(crate) fn predict(
    parts: &mut [PartModels],
    states: &[Option<Retained<MLState>>],
    phase: Phase,
    tokens: &[Token],
    pos: usize,
    policy: &InputPolicy,
) -> Result<Option<Token>> {
    autoreleasepool(|_| {
        let mut hidden = None;
        for (index, (part, state)) in parts.iter_mut().zip(states).enumerate() {
            let function = part.function(phase);
            let prediction =
                function.predict(hidden.as_deref(), state.as_ref(), tokens, pos, policy)?;
            for CheckedOutput {
                name,
                shape,
                valid_prefill_rows_only,
            } in &function.finite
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
                        function.plan.function,
                        pos + tokens.len() - 1
                    )));
                }
            }
            if let Some(Output {
                name,
                role,
                shape,
                vocab,
            }) = &function.output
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
