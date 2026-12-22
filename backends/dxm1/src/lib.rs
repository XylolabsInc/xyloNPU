// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

//! DEEPX DX-M1 exports on `dx-open-runtime`.
//!
//! [`DxM1Export::open`] reads a published export's `pack/dims.txt` and decode graph list
//! with `dx-llm`, then plans device memory over those graphs with `dx-rt`'s `SessionPlan`.
//! None of this opens the card.
//!
//! [`Mode::Device`] loads `dx-llm`'s dense decoder on `/dev/dxrt0`. Its placement is hybrid:
//! the projections and the LM head run on the NPU, and the decoder computes the rest of each
//! step on the host. The runtime has no host simulator for DXNN graphs, so [`Mode::Mock`] runs
//! the same token loop over a [`Scripted`] engine.

#![forbid(unsafe_code)]

use dx_llm::dense::{Decoder, Dimensions, graph_paths, has_prefill};
use dx_llm::driver::{GenerateOptions, generate_with};
use dx_llm::sample::Mt19937_64;
use dx_llm::{DeviceOptions, Engine, Numerics, Residency, Submission, Timing};
use dx_rt::{SessionMemory, SessionPlan};
use std::fmt::Display;
use std::ops::ControlFlow;
use std::os::unix::fs::FileTypeExt;
use std::path::{Path, PathBuf};
use xylo_npu_core::{Backend, Budget, Device, Error, Placement, Prompt, Result, Sink, Token};

/// LPDDR5 bytes the DX-M1 firmware leaves for graphs and activations.
pub const DEVICE_BYTES: u64 = dx_pack::DEFAULT_DXM1_LPDDR5_BYTES;

/// Host threads for attention, as on the published model cards. Results do not depend on it.
const THREADS: usize = 6;

/// The only node `dx-llm` opens.
pub const NODE: &str = "/dev/dxrt0";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Mock,
    Device,
}

impl Mode {
    /// Parse a device ID from the plugin's inventory.
    pub fn parse(id: &str) -> Result<Self> {
        match id {
            "mock:0" => Ok(Self::Mock),
            NODE => Ok(Self::Device),
            _ => Err(Error::Invalid(format!("unknown DX-M1 device {id}"))),
        }
    }
}

/// The batched-prefill graphs of an export: a `prefill*/` folder, or `graphs/` itself.
fn prefill_dir(root: &Path) -> Option<PathBuf> {
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(root)
        .into_iter()
        .flatten()
        .filter_map(|entry| Some(entry.ok()?.path()))
        .filter(|p| {
            p.file_name()
                .is_some_and(|n| n.to_string_lossy().starts_with("prefill"))
        })
        .collect();
    dirs.sort();
    dirs.push(root.join("graphs"));
    dirs.into_iter().find(|p| has_prefill(p))
}

fn backend(error: impl Display) -> Error {
    Error::Backend(error.to_string())
}

pub struct DxM1Export {
    root: PathBuf,
    mode: Mode,
    dims: Dimensions,
    graphs: Vec<PathBuf>,
    memory: SessionMemory,
    prefill: Option<PathBuf>,
    decoder: Option<Decoder>,
    script: Vec<Token>,
}

impl DxM1Export {
    /// Parse the export's dimensions, list its decode and head graphs in session order, and
    /// plan their device memory. Every graph file must be present.
    pub fn open(root: &Path, mode: Mode, context: usize) -> Result<Self> {
        if mode == Mode::Device && dx_llm::build_info::compiled_simd() != (true, true) {
            return Err(Error::Unavailable(
                "a card run needs a build with AVX2 and FMA; build from the repository root \
                 without RUSTFLAGS so .cargo/config.toml applies"
                    .into(),
            ));
        }
        let dims = Dimensions::load(&root.join("pack"), context).map_err(backend)?;
        let graphs = graph_paths(&root.join("graphs"), &dims);
        if let Some(missing) = graphs.iter().find(|p| !p.is_file()) {
            return Err(Error::Unavailable(format!(
                "missing graph {}",
                missing.display()
            )));
        }
        // `dx_open_llm` runs such an export through its resident decoder, which is not linked here.
        if mode == Mode::Device && root.join("graphs/resident/resident.txt").is_file() {
            return Err(Error::Unavailable(
                "exports with resident graphs are not supported on a card".into(),
            ));
        }
        let memory = SessionPlan::open(&graphs).map_err(backend)?.memory();
        Ok(Self {
            dims,
            graphs,
            memory,
            prefill: prefill_dir(root),
            root: root.to_owned(),
            mode,
            decoder: None,
            script: Vec::new(),
        })
    }

    pub fn dimensions(&self) -> &Dimensions {
        &self.dims
    }

    pub fn graphs(&self) -> &[PathBuf] {
        &self.graphs
    }

    /// Folder of the batched-prefill graphs a card run uses.
    pub fn prefill(&self) -> Option<&Path> {
        self.prefill.as_deref()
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
        self.decoder = None;
    }
}

impl Backend for DxM1Export {
    fn device(&self) -> Result<Device> {
        Ok(Device {
            backend: "dx-m1".into(),
            id: match self.mode {
                Mode::Mock => "mock:0",
                Mode::Device => NODE,
            }
            .into(),
        })
    }

    /// The graphs are there and so is the device node. Nothing is opened.
    fn health(&self) -> Result<bool> {
        let node = self.mode == Mode::Mock
            || std::fs::metadata(NODE).is_ok_and(|m| m.file_type().is_char_device());
        Ok(node && self.graphs.iter().all(|p| p.is_file()))
    }

    fn placement(&self) -> Result<Placement> {
        Ok(match self.mode {
            Mode::Mock => Placement::Mock,
            Mode::Device => Placement::Hybrid,
        })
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

    /// A loaded decoder stays loaded, so one session can serve several generations. The options
    /// are those of the published model cards: `--prefill --fast-math --threads 6`.
    fn load_artifact(&mut self, _repo: &str) -> Result<()> {
        if self.mode == Mode::Mock || self.decoder.is_some() {
            return Ok(());
        }
        let device = DeviceOptions {
            submission: Submission::Automatic,
            spin_us: dx_rt::DEFAULT_SPIN_US,
            verify_shared_weights: false,
        };
        let mut decoder = Decoder::with_prefill_options(
            &self.root.join("pack"),
            &self.root.join("graphs"),
            self.prefill.as_deref(),
            self.dims.context,
            true,
            device,
        )
        .map_err(backend)?;
        decoder.set_async_reap(dx_rt::DEFAULT_ASYNC_REAP);
        decoder.set_numerics(Numerics::Fast);
        let cores = std::thread::available_parallelism().map_or(1, usize::from);
        decoder.set_threads(cores.min(THREADS)).map_err(backend)?;
        self.decoder = Some(decoder);
        Ok(())
    }

    /// `dx-llm` owns the token loop and starts each prompt at position 0. A failed sink ends the
    /// loop between two steps and leaves the decoder loaded.
    fn generate(&mut self, prompt: &Prompt, max_new: u32, emit: Sink<'_>) -> Result<Vec<Token>> {
        if prompt.stops != self.dims.eos {
            return Err(Error::Invalid(
                "stop IDs must equal the export's EOS set".into(),
            ));
        }
        let mut scripted;
        let engine: &mut dyn Engine = match (self.mode, &mut self.decoder) {
            (Mode::Device, Some(decoder)) => decoder,
            (Mode::Mock, _) if !self.script.is_empty() => {
                scripted = Scripted::new(&self.dims, &self.script);
                &mut scripted
            }
            _ => {
                return Err(Error::Invalid(
                    "load the export, or set a script for the mock, first".into(),
                ));
            }
        };
        let tokens: Vec<i64> = prompt.tokens.iter().map(|&t| i64::from(t)).collect();
        let options = GenerateOptions {
            max_new: max_new as usize,
            temperature: 0.0,
            stop_at_eos: true,
            prefill: self.prefill.is_some(),
        };
        let mut failure = None;
        let ids = generate_with(
            engine,
            &tokens,
            options,
            &mut Mt19937_64::new(0),
            &mut |id| {
                if prompt.stops.contains(&id) {
                    return ControlFlow::Continue(());
                }
                match emit(id) {
                    Ok(()) => ControlFlow::Continue(()),
                    Err(error) => {
                        failure = Some(error);
                        ControlFlow::Break(())
                    }
                }
            },
        )
        .map_err(backend)?;
        failure.map_or(Ok(ids), Err)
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
        let run = |engine: &mut Scripted, prompt: &[i64], max_new: usize| {
            let options = GenerateOptions {
                max_new,
                temperature: 0.0,
                stop_at_eos: true,
                prefill: true,
            };
            generate_with(
                engine,
                prompt,
                options,
                &mut Mt19937_64::new(0),
                &mut |_| ControlFlow::Continue(()),
            )
        };
        let mut engine = Scripted::new(&d, &[11, 12, 151643]);
        assert_eq!(run(&mut engine, &[1, 2, 3], 8).unwrap(), [11, 12, 151643]);
        assert_eq!(engine.predictions(), 3);
        let mut engine = Scripted::new(&d, &[11, 12, 151643]);
        assert_eq!(run(&mut engine, &[1], 2).unwrap(), [11, 12]);
        let mut engine = Scripted::new(&d, &[11]);
        let mut timing = Timing::default();
        assert!(engine.forward(1, 3, true, &mut timing).is_err());
        let mut invalid = Scripted::new(&d, &[u32::MAX]);
        assert!(invalid.forward(1, 0, true, &mut timing).is_err());
        assert!(run(&mut engine, &[1; 64], 2).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn prefill_graphs_come_from_the_export() {
        let dir = std::env::temp_dir().join(format!("xylo-npu-dxm1-pf-{}", std::process::id()));
        for sub in ["graphs", "prefill_s16", "prefill_empty"] {
            std::fs::create_dir_all(dir.join(sub)).unwrap();
        }
        assert_eq!(prefill_dir(&dir), None);
        std::fs::write(dir.join("graphs/p00_qkv.dxnn"), "").unwrap();
        assert_eq!(prefill_dir(&dir), Some(dir.join("graphs")));
        std::fs::write(dir.join("prefill_s16/p00_qkv.dxnn"), "").unwrap();
        assert_eq!(prefill_dir(&dir), Some(dir.join("prefill_s16")));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn missing_graphs_are_unavailable() {
        let dir = std::env::temp_dir().join(format!("xylo-npu-dxm1-graphs-{}", std::process::id()));
        dims(&dir);
        std::fs::create_dir_all(dir.join("graphs")).unwrap();
        assert!(matches!(
            DxM1Export::open(&dir, Mode::Mock, 64),
            Err(Error::Unavailable(_))
        ));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
