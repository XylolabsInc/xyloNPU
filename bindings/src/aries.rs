// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use crate::{placement_name, to_python};
use pyo3::{prelude::*, types::PyDict};
use std::path::PathBuf;
use xylo_npu_aries::{AriesPack as Pack, Mode};
use xylo_npu_core::{Backend, Token};

/// An ARIES `.mxqpack` on the runtime's CpuSim or mock device. Methods follow the Python
/// session protocol, except that the host adapter supplies `prepare` and `decode_text`.
#[pyclass(unsendable)]
pub struct AriesPack(Pack);

#[pymethods]
impl AriesPack {
    #[new]
    fn new(path: PathBuf, mode: &str, context: usize) -> PyResult<Self> {
        let mode = Mode::parse(mode).map_err(to_python)?;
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
        self.0.placement().map(placement_name).map_err(to_python)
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

    fn decode(&self, ids: Vec<Token>) -> PyResult<String> {
        self.0.decode(&ids).map_err(to_python)
    }

    fn prefill(&mut self, tokens: Vec<Token>, stops: Vec<Token>, max_new: u32) -> PyResult<Token> {
        self.0.prefill(&tokens, &stops, max_new).map_err(to_python)
    }

    fn decode_step(&mut self) -> PyResult<Token> {
        self.0.decode_step().map_err(to_python)
    }

    fn finish(&mut self) -> PyResult<()> {
        self.0.finish().map_err(to_python)
    }

    fn close(&mut self) -> PyResult<()> {
        self.0.close().map_err(to_python)
    }
}
