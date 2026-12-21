// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

//! DEEPX DX-M1 exports on `dx-open-runtime`.
//!
//! [`DxM1Export::open`] reads a published export's `pack/dims.txt` and decode graph list
//! with `dx-llm`, then plans device memory over those graphs with `dx-rt`'s `SessionPlan`.
//! None of this opens `/dev/dxrt0`. The runtime has no host simulator for DXNN graphs, so
//! the mock session runs `dx-llm`'s prompt driver over a [`Scripted`] engine. No device mode
//! is offered: the upstream decoders still run embeddings, norms, RoPE, attention and
//! sampling on the host.

#![forbid(unsafe_code)]

use dx_llm::dense::{Dimensions, graph_paths};
use dx_llm::sample::Mt19937_64;
use dx_llm::{Engine, Residency, Timing, driver};
use dx_rt::{SessionMemory, SessionPlan};
use std::collections::VecDeque;
use std::fmt::Display;
use std::path::{Path, PathBuf};
use xylo_npu_core::{Backend, Budget, Device, Error, Placement, Result, Token};

/// LPDDR5 bytes the DX-M1 firmware leaves for graphs and activations.
pub const DEVICE_BYTES: u64 = dx_pack::DEFAULT_DXM1_LPDDR5_BYTES;

fn backend(error: impl Display) -> Error {
    Error::Backend(error.to_string())
}

pub struct DxM1Export {
    dims: Dimensions,
    graphs: Vec<PathBuf>,
    memory: SessionMemory,
    loaded: bool,
    script: Vec<Token>,
    pending: Option<VecDeque<Token>>,
}

impl DxM1Export {
    /// Parse the export's dimensions, list its decode and head graphs in session order, and
    /// plan their device memory. Every graph file must be present.
    pub fn open(root: &Path, context: usize) -> Result<Self> {
        let dims = Dimensions::load(&root.join("pack"), context).map_err(backend)?;
        let graphs = graph_paths(&root.join("graphs"), &dims);
        if let Some(missing) = graphs.iter().find(|p| !p.is_file()) {
            return Err(Error::Unavailable(format!(
                "missing graph {}",
                missing.display()
            )));
        }
        let memory = SessionPlan::open(&graphs).map_err(backend)?.memory();
        Ok(Self {
            dims,
            graphs,
            memory,
            loaded: false,
            script: Vec::new(),
            pending: None,
        })
    }

    pub fn dimensions(&self) -> &Dimensions {
        &self.dims
    }

    pub fn graphs(&self) -> &[PathBuf] {
        &self.graphs
    }

    pub fn memory(&self) -> SessionMemory {
        self.memory
    }

    /// FP32 KV bytes the upstream decoder keeps on the host for the planned context.
    pub fn host_kv_bytes(&self) -> u64 {
        let d = &self.dims;
        let layers = d.layers - d.convolution.iter().filter(|&&c| c).count();
        (layers * d.context * d.kv_heads * d.head_dim * 2 * 4) as u64
    }

    pub fn eos(&self) -> &[Token] {
        &self.dims.eos
    }

    pub fn context(&self) -> usize {
        self.dims.context
    }

    /// IDs the scripted engine selects, ending with an EOS ID.
    pub fn set_script(&mut self, ids: Vec<Token>) -> Result<()> {
        let vocab = self.dims.vocab as Token;
        if ids.iter().any(|&id| id >= vocab)
            || !ids.last().is_some_and(|id| self.dims.eos.contains(id))
        {
            return Err(Error::Invalid(
                "script IDs must be in the vocabulary and end with EOS".into(),
            ));
        }
        self.script = ids;
        Ok(())
    }

    pub fn close(&mut self) {
        self.loaded = false;
        self.pending = None;
    }
}

impl Backend for DxM1Export {
    fn device(&self) -> Result<Device> {
        Ok(Device {
            backend: "dx-m1".into(),
            id: "mock:0".into(),
        })
    }

    fn health(&self) -> Result<bool> {
        Ok(self.graphs.iter().all(|p| p.is_file()))
    }

    fn placement(&self) -> Result<Placement> {
        Ok(Placement::Mock)
    }

    /// `dx-rt`'s plan for the decode and head graphs: commands and weights, then the
    /// activation arena and the reserved first page. Upstream KV stays on the host.
    fn memory_budget(&self, _repo: &str) -> Result<Budget> {
        let device = self.memory.device_bytes();
        Ok(Budget {
            available: DEVICE_BYTES,
            packed_weights: self.memory.graph_bytes,
            kv_cache: 0,
            workspace: device - self.memory.graph_bytes,
        })
    }

    fn load_artifact(&mut self, _repo: &str) -> Result<()> {
        if self.loaded {
            return Err(Error::Invalid("export is already loaded".into()));
        }
        self.loaded = true;
        Ok(())
    }

    fn prefill(&mut self, prompt: &[Token], stops: &[Token], max_new: u32) -> Result<Token> {
        if !self.loaded || self.pending.is_some() || self.script.is_empty() {
            return Err(Error::Invalid(
                "load the export and set a script before prefill".into(),
            ));
        }
        if stops != self.dims.eos.as_slice() {
            return Err(Error::Invalid(
                "stop IDs must equal the export's EOS set".into(),
            ));
        }
        let mut engine = Scripted::new(&self.dims, &self.script);
        let prompt: Vec<i64> = prompt.iter().map(|&t| i64::from(t)).collect();
        let ids = driver::generate(
            &mut engine,
            &prompt,
            max_new as usize,
            0.0,
            true,
            &mut Mt19937_64::new(0),
        )
        .map_err(backend)?;
        let mut ids = VecDeque::from(ids);
        let first = ids
            .pop_front()
            .ok_or_else(|| Error::Backend("driver returned no IDs".into()))?;
        self.pending = Some(ids);
        Ok(first)
    }

    fn decode_step(&mut self) -> Result<Token> {
        self.pending
            .as_mut()
            .ok_or_else(|| Error::Invalid("prefill required".into()))?
            .pop_front()
            .ok_or_else(|| Error::Backend("driver returned fewer IDs than requested".into()))
    }

    fn finish(&mut self) -> Result<()> {
        match self.pending.take() {
            Some(ids) if ids.is_empty() => Ok(()),
            Some(_) => Err(Error::Backend("unexpected trailing IDs".into())),
            None => Err(Error::Invalid("prefill required".into())),
        }
    }
}

/// A `dx-llm` engine that returns fixed IDs. Each predicting forward leaves one-hot logits
/// for the next scripted ID, so greedy selection in the driver picks it. Forwards must
/// arrive in position order, as the device decoders require.
#[derive(Debug)]
pub struct Scripted {
    context: usize,
    eos: Vec<Token>,
    ids: Vec<Token>,
    logits: Vec<f32>,
    selected: Option<usize>,
    next: usize,
    position: i64,
}

impl Scripted {
    pub fn new(dims: &Dimensions, ids: &[Token]) -> Self {
        Self {
            context: dims.context,
            eos: dims.eos.clone(),
            ids: ids.to_vec(),
            logits: vec![0.0; dims.vocab],
            selected: None,
            next: 0,
            position: 0,
        }
    }

    /// Predicting forwards so far.
    pub fn predictions(&self) -> usize {
        self.next
    }
}

impl Engine for Scripted {
    fn context(&self) -> usize {
        self.context
    }

    fn vocab(&self) -> usize {
        self.logits.len()
    }

    fn stop(&self, token: u32) -> bool {
        self.eos.contains(&token)
    }

    fn output(&self) -> &[f32] {
        &self.logits
    }

    fn residency(&self) -> Residency {
        Residency::default()
    }

    fn kv_bytes(&self) -> u64 {
        0
    }

    fn head_shards(&self) -> usize {
        0
    }

    fn head_batched(&self) -> bool {
        false
    }

    fn forward(
        &mut self,
        token: i64,
        position: i64,
        predict: bool,
        _timing: &mut Timing,
    ) -> dx_llm::Result<()> {
        if position != self.position || token < 0 || token as usize >= self.logits.len() {
            return Err(dx_llm::Error::invalid(
                "scripted engine: out-of-order position or token",
            ));
        }
        self.position += 1;
        if predict {
            let id = *self
                .ids
                .get(self.next)
                .ok_or_else(|| dx_llm::Error::runtime("scripted engine: script exhausted"))?;
            if let Some(old) = self.selected.take() {
                self.logits[old] = 0.0;
            }
            let logit = self.logits.get_mut(id as usize).ok_or_else(|| {
                dx_llm::Error::invalid("scripted engine: output token outside vocabulary")
            })?;
            *logit = 1.0;
            self.selected = Some(id as usize);
            self.next += 1;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dims(dir: &Path) -> Dimensions {
        // Qwen3-0.6B shape with a short RoPE table and two EOS IDs.
        let pack = dir.join("pack");
        std::fs::create_dir_all(&pack).unwrap();
        std::fs::write(
            pack.join("dims.txt"),
            "28 1024 3072 16 8 128 151936 8192 256 1 1e-06 2 151645 151643\n",
        )
        .unwrap();
        Dimensions::load(&pack, 64).unwrap()
    }

    #[test]
    fn driver_stops_on_scripted_eos_and_checks_positions() {
        let dir = std::env::temp_dir().join(format!("xylo-npu-dxm1-{}", std::process::id()));
        let d = dims(&dir);
        let mut engine = Scripted::new(&d, &[11, 12, 151643]);
        let ids = driver::generate(
            &mut engine,
            &[1, 2, 3],
            8,
            0.0,
            true,
            &mut Mt19937_64::new(0),
        )
        .unwrap();
        assert_eq!(ids, [11, 12, 151643]);
        assert_eq!(engine.predictions(), 3);
        let mut engine = Scripted::new(&d, &[11, 12, 151643]);
        let ids =
            driver::generate(&mut engine, &[1], 2, 0.0, true, &mut Mt19937_64::new(0)).unwrap();
        assert_eq!(ids, [11, 12]);
        let mut engine = Scripted::new(&d, &[11]);
        let mut timing = Timing::default();
        assert!(engine.forward(1, 3, true, &mut timing).is_err());
        let mut invalid = Scripted::new(&d, &[u32::MAX]);
        assert!(invalid.forward(1, 0, true, &mut timing).is_err());
        assert!(
            driver::generate(&mut engine, &[1; 64], 2, 0.0, true, &mut Mt19937_64::new(0)).is_err()
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn missing_graphs_are_unavailable() {
        let dir = std::env::temp_dir().join(format!("xylo-npu-dxm1-graphs-{}", std::process::id()));
        dims(&dir);
        std::fs::create_dir_all(dir.join("graphs")).unwrap();
        assert!(matches!(
            DxM1Export::open(&dir, 64),
            Err(Error::Unavailable(_))
        ));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
