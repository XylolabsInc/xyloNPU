// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use std::cell::RefCell;

use pyo3::{
    exceptions::{
        PyException, PyImportError, PyOSError, PyOverflowError, PyRuntimeError, PyTypeError,
        PyValueError,
    },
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
    stream_with(emit, |sink, _| backend.generate(prompt, max_new, sink))
}

#[cfg(any(
    feature = "aries",
    feature = "dxm1",
    all(feature = "ane", target_os = "macos")
))]
fn stream_with(
    emit: &Bound<'_, PyAny>,
    generate: impl FnOnce(core::Sink<'_>, &dyn Fn() -> Result<()>) -> Result<Vec<Token>>,
) -> PyResult<Vec<Token>> {
    let raised = RefCell::new(None);
    let preserve = |error: PyErr| {
        let message = error.to_string();
        raised.replace(Some(error));
        Error::Backend(message)
    };
    let result = generate(
        &mut |id| emit.call1((id,)).map(|_| ()).map_err(preserve),
        &|| emit.py().check_signals().map_err(preserve),
    );
    match raised.into_inner() {
        Some(error) => Err(error),
        None => result.map_err(to_python),
    }
}

/// A Python session. The core sees an exception's message; `raised` keeps the exception itself,
/// so Ctrl-C and `sys.exit` pass through whichever call they interrupt.
struct Adapter<'py> {
    session: Bound<'py, PyAny>,
    raised: RefCell<Option<PyErr>>,
}

impl<'py> Adapter<'py> {
    fn new(session: Bound<'py, PyAny>) -> Self {
        Self {
            session,
            raised: RefCell::new(None),
        }
    }

    fn check<T>(&self, result: PyResult<T>) -> Result<T> {
        result.map_err(|error| {
            let message = error.to_string();
            self.raised.replace(Some(error));
            Error::Backend(message)
        })
    }

    /// Callers handle the documented error types; anything else becomes a RuntimeError.
    fn to_python(&self, error: Error) -> PyErr {
        let Some(raised) = self.raised.take() else {
            return to_python(error);
        };
        let py = self.session.py();
        // Ctrl-C and `sys.exit` are no `Exception`.
        let known = !raised.is_instance_of::<PyException>(py)
            || raised.is_instance_of::<PyValueError>(py)
            || raised.is_instance_of::<PyTypeError>(py)
            || raised.is_instance_of::<PyRuntimeError>(py)
            || raised.is_instance_of::<PyOSError>(py)
            || raised.is_instance_of::<PyOverflowError>(py)
            || raised.is_instance_of::<PyImportError>(py);
        if known {
            return raised;
        }
        let wrapped = PyRuntimeError::new_err(raised.to_string());
        wrapped.set_cause(py, Some(raised));
        wrapped
    }

    fn call0<T>(&self, name: &str) -> Result<T>
    where
        T: for<'a> FromPyObject<'a, 'py, Error: Into<PyErr>>,
    {
        self.check(
            self.session
                .call_method0(name)
                .and_then(|v| v.extract().map_err(Into::into)),
        )
    }
}

impl Backend for Adapter<'_> {
    fn device(&self) -> Result<Device> {
        let (backend, id) = self.call0("device")?;
        Ok(Device { backend, id })
    }

    fn health(&self) -> Result<bool> {
        self.call0("health")
    }

    fn placement(&self) -> Result<Placement> {
        Placement::parse(&self.call0::<String>("placement")?)
    }

    fn memory_budget(&self, repo: &str) -> Result<Budget> {
        let (available, packed_weights, kv_cache, workspace) = self.check(
            self.session
                .call_method1("memory_budget", (repo,))
                .and_then(|v| v.extract()),
        )?;
        Ok(Budget {
            available,
            packed_weights,
            kv_cache,
            workspace,
        })
    }

    fn load_artifact(&mut self, repo: &str) -> Result<()> {
        self.check(self.session.call_method1("load_artifact", (repo,)))?;
        Ok(())
    }

    fn prefill(&mut self, tokens: &[Token], stops: &[Token], max_new: u32) -> Result<Token> {
        self.check(
            self.session
                .call_method1("prefill", (tokens, stops, max_new))
                .and_then(|v| v.extract()),
        )
    }

    fn decode_step(&mut self) -> Result<Token> {
        self.call0("decode_step")
    }

    fn finish(&mut self) -> Result<()> {
        self.check(self.session.call_method0("finish"))?;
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
        let session = Adapter::new(backend);
        let b =
            core::preflight(&session, &self.0, mode).map_err(|error| session.to_python(error))?;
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
        let mut session = Adapter::new(backend);
        let allow_short = session.session.hasattr("allow_short_generation")?
            && session
                .session
                .getattr("allow_short_generation")?
                .is_truthy()?;
        let admission_limit = if allow_short { max_new.min(1) } else { max_new };
        let prompt = core::admit(&mut session, &self.0, mode, admission_limit, |session| {
            let (tokens, stops, context) =
                session.check(prepare.call0().and_then(|v| v.extract()))?;
            Ok(Prompt {
                tokens,
                stops,
                context,
            })
        })
        .map_err(|error| session.to_python(error))?;
        // A session with its own token loop takes the callback; the others are stepped.
        let mut finished_without_id = false;
        let ids: Vec<Token> = if session.session.hasattr("generate")? {
            let ids = session
                .session
                .call_method1("generate", (&prompt.tokens, &prompt.stops, max_new, emit))?
                .extract()?;
            finished_without_id = allow_short
                && session.session.hasattr("finished_without_stop_id")?
                && session
                    .session
                    .getattr("finished_without_stop_id")?
                    .is_truthy()?;
            ids
        } else {
            let mut raised = None;
            let ids = session.generate(&prompt, max_new, &mut |id| {
                emit.call1((id,)).map(|_| ()).map_err(|error| {
                    let message = error.to_string();
                    raised = Some(error);
                    Error::Backend(message)
                })
            });
            match (ids, raised) {
                (Ok(ids), _) => ids,
                (Err(_), Some(error)) => return Err(error),
                (Err(error), None) => return Err(session.to_python(error)),
            }
        };
        let limit = if allow_short && (!ids.is_empty() || finished_without_id) {
            max_new.min(ids.len() as u32)
        } else {
            max_new
        };
        let done = core::complete(&prompt, limit, &ids).map_err(to_python)?;
        let reason = match done.reason {
            core::Finish::Stop => "stop",
            core::Finish::Length if finished_without_id => "stop",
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

#[cfg(all(feature = "ane", target_os = "macos"))]
mod ane;
#[cfg(feature = "aries")]
mod aries;
#[cfg(feature = "dxm1")]
mod dxm1;

/// Native backends compiled into this build.
const FEATURES: &[&str] = &[
    #[cfg(all(feature = "ane", target_os = "macos"))]
    "ane",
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
    #[cfg(all(feature = "ane", target_os = "macos"))]
    ane::register(module)?;
    #[cfg(feature = "aries")]
    module.add_class::<aries::AriesPack>()?;
    #[cfg(feature = "dxm1")]
    module.add_class::<dxm1::DxM1Export>()?;
    Ok(())
}
