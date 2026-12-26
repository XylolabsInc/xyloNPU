// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use std::path::PathBuf;

use pyo3::{prelude::*, types::PyDict, wrap_pyfunction};
use xylo_npu_ane::{self as ane, FunctionSpec, InputPolicy, Part, TensorSpec};
use xylo_npu_core::{Backend, Budget, Prompt, Token};

use crate::{stream, to_python};

pyo3::create_exception!(
    _core,
    AneCompiledLoadError,
    pyo3::exceptions::PyRuntimeError
);

type Tensor = (String, String, String, Vec<usize>);
type Function = (String, Option<Vec<Tensor>>, Option<Vec<Tensor>>);
type PartSpec = (PathBuf, String, String, (Function, Function), bool);

fn function_spec((name, inputs, outputs): Function) -> PyResult<FunctionSpec> {
    fn tensors(items: Option<Vec<Tensor>>) -> PyResult<Option<Vec<TensorSpec>>> {
        items
            .map(|items| {
                items
                    .into_iter()
                    .map(|(name, role, dtype, shape)| {
                        TensorSpec::new(name, &role, &dtype, shape).map_err(to_python)
                    })
                    .collect()
            })
            .transpose()
    }
    Ok(FunctionSpec {
        name,
        inputs: tensors(inputs)?,
        outputs: tensors(outputs)?,
    })
}

#[pyclass(unsendable)]
struct Ane(ane::Ane);

#[pymethods]
impl Ane {
    #[new]
    #[pyo3(signature = (parts, context, block, budget, mask, rope=None, partial_prefill=false))]
    fn new(
        parts: Vec<PartSpec>,
        context: usize,
        block: usize,
        budget: (u64, u64, u64, u64),
        mask: &str,
        rope: Option<(f64, usize)>,
        partial_prefill: bool,
    ) -> PyResult<Self> {
        let parts = parts
            .into_iter()
            .map(|(compiled, input, output, (prefill, decode), state)| {
                Ok(Part {
                    compiled,
                    input,
                    output,
                    prefill: function_spec(prefill)?,
                    decode: function_spec(decode)?,
                    state,
                })
            })
            .collect::<PyResult<_>>()?;
        let (available, packed_weights, kv_cache, workspace) = budget;
        let budget = Budget {
            available,
            packed_weights,
            kv_cache,
            workspace,
        };
        let policy = InputPolicy::new(mask, rope)
            .and_then(|policy| policy.with_partial_prefill(partial_prefill))
            .map_err(to_python)?;
        ane::Ane::new(parts, context, block, budget, policy)
            .map(Self)
            .map_err(to_python)
    }

    fn load_artifact<'py>(
        &mut self,
        py: Python<'py>,
        repo: &str,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        if let Err(error) = self.0.load(repo) {
            return match error {
                ane::LoadError::Compiled { path, message } => {
                    let error = AneCompiledLoadError::new_err(message);
                    error.value(py).setattr("compiled_path", path)?;
                    Err(error)
                }
                ane::LoadError::Other(error) => Err(to_python(error)),
            };
        }
        let mut reports = Vec::new();
        for (index, (prefill, decode)) in self.0.plans().enumerate() {
            for (phase, plan) in [("prefill", prefill), ("decode", decode)] {
                let dict = PyDict::new(py);
                dict.set_item("part", index)?;
                dict.set_item("phase", phase)?;
                dict.set_item("function", &plan.function)?;
                match &plan.operations {
                    Ok(counts) => {
                        dict.set_item("cpu", counts.cpu)?;
                        dict.set_item("neural_engine", counts.neural_engine)?;
                        dict.set_item("unknown", counts.unknown)?;
                    }
                    Err(reason) => dict.set_item("unavailable", reason)?,
                }
                reports.push(dict);
            }
        }
        Ok(reports)
    }

    fn generate(
        &mut self,
        tokens: Vec<Token>,
        stops: Vec<Token>,
        max_new: u32,
        emit: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<Token>> {
        let prompt = Prompt {
            tokens,
            stops,
            context: self.0.context(),
        };
        stream(&mut self.0, &prompt, max_new, emit)
    }

    fn memory_budget(&self, repo: &str) -> PyResult<(u64, u64, u64, u64)> {
        let budget = self.0.memory_budget(repo).map_err(to_python)?;
        Ok((
            budget.available,
            budget.packed_weights,
            budget.kv_cache,
            budget.workspace,
        ))
    }

    fn close(&mut self) {
        self.0.close();
    }
}

#[pyfunction]
fn ane_available() -> bool {
    ane::available()
}

#[pyfunction]
fn ane_unavailable_reason() -> Option<&'static str> {
    ane::unavailable_reason()
}

#[pyfunction]
fn ane_physical_memory() -> u64 {
    ane::physical_memory()
}

#[pyfunction]
fn ane_compile_package(py: Python<'_>, path: PathBuf) -> PyResult<PathBuf> {
    py.detach(|| ane::compile_package(&path)).map_err(to_python)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Ane>()?;
    module.add(
        "AneCompiledLoadError",
        module.py().get_type::<AneCompiledLoadError>(),
    )?;
    module.add_function(wrap_pyfunction!(ane_available, module)?)?;
    module.add_function(wrap_pyfunction!(ane_unavailable_reason, module)?)?;
    module.add_function(wrap_pyfunction!(ane_physical_memory, module)?)?;
    module.add_function(wrap_pyfunction!(ane_compile_package, module)?)?;
    Ok(())
}
