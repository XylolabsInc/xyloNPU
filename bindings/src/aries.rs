// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use crate::{stream, to_python};
use pyo3::{prelude::*, types::PyDict};
use std::path::PathBuf;
use xylo_npu_aries::{AriesPack as Pack, Mode, Text};
use xylo_npu_core::{Backend, Prompt, Token};

#[pyclass(frozen)]
pub struct AriesText(Text);

#[pymethods]
impl AriesText {
    fn decode(&self, ids: Vec<Token>) -> PyResult<String> {
        self.0.decode(&ids).map_err(to_python)
    }
}

/// An ARIES `.mxqpack` on a card, the runtime's CpuSim or its mock device. Methods follow the Python
/// session protocol, except that the host adapter supplies `prepare` and `decode_text`.
#[pyclass(unsendable)]
pub struct AriesPack(Pack);

#[pymethods]
impl AriesPack {
    #[new]
    fn new(path: PathBuf, device: &str, context: usize) -> PyResult<Self> {
        let mode = Mode::parse(device).map_err(to_python)?;
        Pack::open(&path, mode, context)
            .map(Self)
            .map_err(to_python)
    }

    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let info = self.0.info();
        let dict = PyDict::new(py);
        dict.set_item("bundle", &info.bundle)?;
        dict.set_item("family", &info.family)?;
        dict.set_item("format_version", info.format_version)?;
        dict.set_item("npu_bytes", info.npu_bytes)?;
        dict.set_item("host_bytes", info.host_bytes)?;
        dict.set_item("subgraphs", info.subgraphs)?;
        Ok(dict)
    }

    fn device(&self) -> PyResult<(String, String)> {
        let device = self.0.device().map_err(to_python)?;
        Ok((device.backend, device.id))
    }

    fn health(&self) -> PyResult<bool> {
        self.0.health().map_err(to_python)
    }

    fn placement(&self) -> PyResult<&'static str> {
        self.0.placement().map(|p| p.name()).map_err(to_python)
    }

    fn memory_budget(&self, repo: &str) -> PyResult<(u64, u64, u64, u64)> {
        let b = self.0.memory_budget(repo).map_err(to_python)?;
        Ok((b.available, b.packed_weights, b.kv_cache, b.workspace))
    }

    fn load_artifact(&mut self, repo: &str) -> PyResult<()> {
        self.0.load_artifact(repo).map_err(to_python)
    }

    fn encode_chat(&self, user: &str) -> PyResult<Vec<Token>> {
        self.0.encode_chat(user).map_err(to_python)
    }

    fn eos(&self) -> PyResult<Vec<Token>> {
        self.0.eos().map_err(to_python)
    }

    fn context(&self) -> usize {
        self.0.context()
    }

    /// The tokenizer as its own object: `emit` decodes while `generate` borrows the session.
    fn text(&self) -> PyResult<AriesText> {
        self.0.text().map(AriesText).map_err(to_python)
    }

    /// Generate greedily and call `emit(id)` for each ID that becomes text, as it is selected.
    /// Returns every selected ID, a final stop ID included. An exception from `emit` ends the
    /// generation, leaves the model loaded and propagates unchanged.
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

    fn close(&mut self) -> PyResult<()> {
        self.0.close().map_err(to_python)
    }
}
