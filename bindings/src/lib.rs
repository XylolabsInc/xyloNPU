// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};
use xylo_npu_core::{
    self as core, Backend, Budget, Device, Error, Mode, Placement, Prompt, Result, Token,
};

pyo3::create_exception!(_core, BudgetError, PyRuntimeError);

fn to_python(error: Error) -> PyErr {
    match error {
        Error::Memory(b) => BudgetError::new_err(format!(
            "invalid memory budget in bytes (available={}, packed_weights={}, kv_cache={}, workspace={})",
            b.available, b.packed_weights, b.kv_cache, b.workspace
        )),
        Error::Invalid(s) => PyValueError::new_err(s),
        Error::Unavailable(s) | Error::Backend(s) => PyRuntimeError::new_err(s),
    }
}

/// Run a native session's own token loop with a Python callback.
#[cfg(any(feature = "aries", feature = "dxm1"))]
fn stream(
    backend: &mut impl Backend,
    prompt: &Prompt,
    max_new: u32,
    emit: &Bound<'_, PyAny>,
) -> PyResult<Vec<Token>> {
    let mut raised = None;
    let result = backend.generate(prompt, max_new, &mut |id| {
        emit.call1((id,)).map(|_| ()).map_err(|error| {
            let message = error.to_string();
            raised = Some(error);
            Error::Backend(message)
        })
    });
    match raised {
        Some(error) => Err(error),
        None => result.map_err(to_python),
    }
}

fn from_python(error: PyErr) -> Error {
    Error::Backend(error.to_string())
}

struct Adapter<'py>(Bound<'py, PyAny>);

impl Backend for Adapter<'_> {
    fn device(&self) -> Result<Device> {
        let (backend, id) = self
            .0
            .call_method0("device")
            .and_then(|v| v.extract())
            .map_err(from_python)?;
        Ok(Device { backend, id })
    }

    fn health(&self) -> Result<bool> {
        self.0
            .call_method0("health")
            .and_then(|v| v.extract())
            .map_err(from_python)
    }

    fn placement(&self) -> Result<Placement> {
        let placement: String = self
            .0
            .call_method0("placement")
            .and_then(|v| v.extract())
            .map_err(from_python)?;
        Placement::parse(&placement)
    }

    fn memory_budget(&self, repo: &str) -> Result<Budget> {
        let (available, packed_weights, kv_cache, workspace) = self
            .0
            .call_method1("memory_budget", (repo,))
            .and_then(|v| v.extract())
            .map_err(from_python)?;
        Ok(Budget {
            available,
            packed_weights,
            kv_cache,
            workspace,
        })
    }

    fn load_artifact(&mut self, repo: &str) -> Result<()> {
        self.0
            .call_method1("load_artifact", (repo,))
            .map_err(from_python)?;
        Ok(())
    }

    fn prefill(&mut self, tokens: &[Token], stops: &[Token], max_new: u32) -> Result<Token> {
        self.0
            .call_method1("prefill", (tokens, stops, max_new))
            .and_then(|v| v.extract())
            .map_err(from_python)
    }

    fn decode_step(&mut self) -> Result<Token> {
        self.0
            .call_method0("decode_step")
            .and_then(|v| v.extract())
            .map_err(from_python)
    }

    fn finish(&mut self) -> Result<()> {
        self.0.call_method0("finish").map_err(from_python)?;
        Ok(())
    }
}

#[pyclass(frozen)]
struct Route(core::Route);

#[pymethods]
impl Route {
    #[getter]
    fn backend(&self) -> &str {
        &self.0.device.backend
    }

    #[getter]
    fn device(&self) -> &str {
        &self.0.device.id
    }

    fn preflight(&self, backend: Bound<'_, PyAny>, mode: &str) -> PyResult<(u64, u64, u64, u64)> {
        let mode = Mode::parse(mode).map_err(to_python)?;
        let b = core::preflight(&Adapter(backend), &self.0, mode).map_err(to_python)?;
        Ok((b.available, b.packed_weights, b.kv_cache, b.workspace))
    }

    /// `mode` is `mock`, `sim` or `device`; the session must declare a placement it accepts.
    /// Returns the finish reason, the prompt length and every selected ID.
    fn generate(
        &self,
        backend: Bound<'_, PyAny>,
        mode: &str,
        max_new: u32,
        prepare: &Bound<'_, PyAny>,
        emit: &Bound<'_, PyAny>,
    ) -> PyResult<(&'static str, usize, Vec<Token>)> {
        let mode = Mode::parse(mode).map_err(to_python)?;
        let mut session = Adapter(backend);
        let prompt = core::admit(&mut session, &self.0, mode, max_new, |_| {
            let (tokens, stops, context) = prepare
                .call0()
                .and_then(|v| v.extract())
                .map_err(from_python)?;
            Ok(Prompt {
                tokens,
                stops,
                context,
            })
        })
        .map_err(to_python)?;
        // A session with its own token loop takes the callback; the others are stepped.
        let ids = if session.0.hasattr("generate")? {
            session
                .0
                .call_method1("generate", (&prompt.tokens, &prompt.stops, max_new, emit))?
                .extract()?
        } else {
            session
                .generate(&prompt, max_new, &mut |id| {
                    emit.call1((id,)).map(|_| ()).map_err(from_python)
                })
                .map_err(to_python)?
        };
        let done = core::complete(&prompt, max_new, &ids).map_err(to_python)?;
        let reason = match done.reason {
            core::Finish::Stop => "stop",
            core::Finish::Length => "length",
        };
        Ok((reason, done.prompt_tokens, ids))
    }
}

#[pyclass]
struct Catalog(core::Catalog);

#[pymethods]
impl Catalog {
    #[new]
    fn new() -> Self {
        Self(core::Catalog::default())
    }

    fn register(&mut self, suffix: &str, backend: &str) -> PyResult<()> {
        self.0.register(suffix, backend).map_err(to_python)
    }

    fn suffixes(&self) -> std::collections::BTreeMap<String, String> {
        self.0.suffixes().clone()
    }

    fn backend(&self, repo: &str) -> PyResult<&str> {
        self.0.backend(repo).map_err(to_python)
    }

    fn resolve(&self, repo: &str, inventory: Vec<(String, String)>) -> PyResult<Route> {
        let devices: Vec<_> = inventory
            .into_iter()
            .map(|(backend, id)| Device { backend, id })
            .collect();
        self.0.resolve(repo, &devices).map(Route).map_err(to_python)
    }
}

#[cfg(feature = "aries")]
mod aries;
#[cfg(feature = "dxm1")]
mod dxm1;

/// Native backends compiled into this build.
const FEATURES: &[&str] = &[
    #[cfg(feature = "aries")]
    "aries",
    #[cfg(feature = "dxm1")]
    "dx-m1",
];

#[pymodule]
fn _core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("BudgetError", module.py().get_type::<BudgetError>())?;
    module.add_class::<Catalog>()?;
    module.add_class::<Route>()?;
    module.add("FEATURES", FEATURES.to_vec())?;
    #[cfg(feature = "aries")]
    module.add_class::<aries::AriesPack>()?;
    #[cfg(feature = "dxm1")]
    module.add_class::<dxm1::DxM1Export>()?;
    Ok(())
}
