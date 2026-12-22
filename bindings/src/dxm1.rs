// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use crate::{stream, to_python};
use pyo3::{prelude::*, types::PyDict};
use std::path::PathBuf;
use xylo_npu_core::{Backend, Prompt, Token};
use xylo_npu_dxm1::{DxM1Export as Export, Mode};

/// A DX-M1 export's metadata, graph list and memory plan, on a card or with scripted IDs.
/// The host adapter supplies `prepare`, `decode_text` and the scripted reply IDs.
#[pyclass(unsendable)]
pub struct DxM1Export(Export);

#[pymethods]
impl DxM1Export {
    #[new]
    fn new(root: PathBuf, device: &str, context: usize) -> PyResult<Self> {
        let mode = Mode::parse(device).map_err(to_python)?;
        Export::open(&root, mode, context)
            .map(Self)
            .map_err(to_python)
    }

    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = self.0.dimensions();
        let m = self.0.memory();
        let dict = PyDict::new(py);
        dict.set_item("layers", d.layers)?;
        dict.set_item("width", d.width)?;
        dict.set_item("vocab", d.vocab)?;
        dict.set_item("context", d.context)?;
        dict.set_item("head_shards", d.head_shards())?;
        dict.set_item("zoo", d.zoo)?;
        dict.set_item("graph_bytes", m.graph_bytes)?;
        dict.set_item("io_bytes", m.io_bytes)?;
        dict.set_item("shared_weight_bytes", m.shared_weight_bytes)?;
        dict.set_item("device_bytes", m.device_bytes())?;
        dict.set_item("prefill", self.0.prefill())?;
        dict.set_item("host_kv_bytes", self.0.host_kv_bytes())?;
        Ok(dict)
    }

    fn graphs(&self) -> Vec<PathBuf> {
        self.0.graphs().to_vec()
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

    fn eos(&self) -> Vec<Token> {
        self.0.eos().to_vec()
    }

    fn context(&self) -> usize {
        self.0.context()
    }

    fn set_script(&mut self, ids: Vec<Token>) -> PyResult<()> {
        self.0.set_script(ids).map_err(to_python)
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

    fn close(&mut self) {
        self.0.close();
    }
}
