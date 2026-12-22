// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

//! Mobilint ARIES `.mxqpack` sessions on `aries-open-runtime`'s `PackLlmRunner`.
//!
//! [`Mode::Device`] opens an MLA100. [`Mode::CpuSim`] runs the runtime's host reference
//! simulator of the card's arithmetic. [`Mode::Mock`] drives the same loader and dispatch code
//! against the runtime's in-memory `MockDevice`.
//!
//! On a card the placement is hybrid: the projections and the LM head run on the NPU, and the
//! runner computes the rest of each step on the host.

#![forbid(unsafe_code)]

use aries_ext::{EntryKind, MxqPackArchive, PackBackend, PackLlmOptions, PackLlmRunner};
use aries_rt::SimpleTokenizer;
use std::fmt::Display;
use std::ops::ControlFlow;
use std::os::unix::fs::FileTypeExt;
use std::path::{Path, PathBuf};
use xylo_npu_core::{Backend, Budget, Device, Error, Placement, Prompt, Result, Sink, Token};

/// LPDDR4X banks on an MLA100 card, each with its own address window.
pub const BANKS: usize = 4;
pub const BANK_BYTES: u64 = aries_mxq::ARIES_DRAM_BANK_BYTES;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Mode {
    CpuSim,
    Mock,
    /// The card's device node.
    Device(PathBuf),
}

impl Mode {
    /// Parse a device ID from the plugin's inventory: `cpu-sim:0`, `mock:0` or a device node.
    pub fn parse(id: &str) -> Result<Self> {
        match id {
            "cpu-sim:0" => Ok(Self::CpuSim),
            "mock:0" => Ok(Self::Mock),
            _ if id.starts_with("/dev/aries") => Ok(Self::Device(id.into())),
            _ => Err(Error::Invalid(format!("unknown ARIES device {id}"))),
        }
    }

    /// Run `f` as `aries-rt` does: its CpuSim follows the card's output order.
    fn run<T>(&self, f: impl FnOnce() -> T) -> T {
        match self {
            Self::CpuSim => aries_ext::with_cpu_sim_device_order(f),
            _ => f(),
        }
    }

    fn id(&self) -> String {
        match self {
            Self::CpuSim => "cpu-sim:0".into(),
            Self::Mock => "mock:0".into(),
            Self::Device(node) => node.display().to_string(),
        }
    }
}

/// Table-of-contents facts read before any weight is loaded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackInfo {
    pub bundle: String,
    pub family: String,
    pub format_version: u16,
    /// NPU subgraphs and experts, the bytes a card keeps in its DDR.
    pub npu_bytes: u64,
    /// Tensors the pack runner keeps in host memory, such as the embedding table.
    pub host_bytes: u64,
    pub subgraphs: usize,
    /// False when the runtime uses the general prompt of the model's family.
    pub own_chat_template: bool,
}

pub struct AriesPack {
    path: PathBuf,
    mode: Mode,
    context: usize,
    info: PackInfo,
    runner: Option<PackLlmRunner>,
}

/// Turns generated IDs into text.
pub struct Text(SimpleTokenizer);

impl Text {
    pub fn decode(&self, ids: &[Token]) -> Result<String> {
        self.0.decode(ids).map_err(backend)
    }
}

fn backend(error: impl Display) -> Error {
    Error::Backend(error.to_string())
}

fn add(total: &mut u64, bytes: u64) -> Result<()> {
    *total = total
        .checked_add(bytes)
        .ok_or_else(|| Error::Invalid("pack sizes overflow".into()))?;
    Ok(())
}

impl AriesPack {
    /// Read the pack's table of contents and architecture without loading weights.
    pub fn open(path: &Path, mode: Mode, context: usize) -> Result<Self> {
        if context == 0 {
            return Err(Error::Invalid("context must be positive".into()));
        }
        let archive = MxqPackArchive::open(path).map_err(backend)?;
        // Every request is a chat, so refuse a pack without a chat template before loading it.
        let note = PackLlmRunner::validate_chat_template(path).map_err(|_| {
            Error::Unavailable(format!(
                "{} has no usable chat prompt, and xyloNPU only runs chats. This is normal for a \
                 base model; otherwise its tokenizer files may be damaged",
                path.display()
            ))
        })?;
        let manifest = archive.manifest();
        let family = archive
            .xylo_ext()
            .xylo_arch
            .as_ref()
            .map(|arch| format!("{:?}", arch.family))
            .ok_or_else(|| Error::Invalid("pack has no architecture record".into()))?;
        let mut info = PackInfo {
            bundle: manifest.bundle_name.clone(),
            family,
            format_version: manifest.format_version,
            npu_bytes: 0,
            host_bytes: 0,
            subgraphs: 0,
            own_chat_template: note.is_none(),
        };
        for entry in &manifest.entries {
            match entry.kind {
                EntryKind::MxqSubgraph | EntryKind::MoEExpert => {
                    add(&mut info.npu_bytes, entry.raw_len)?;
                    info.subgraphs += 1;
                }
                EntryKind::HostTensor => add(&mut info.host_bytes, entry.raw_len)?,
                _ => {}
            }
        }
        if info.subgraphs == 0 {
            return Err(Error::Invalid("pack has no NPU subgraphs".into()));
        }
        Ok(Self {
            path: path.to_owned(),
            mode,
            context,
            info,
            runner: None,
        })
    }

    pub fn info(&self) -> &PackInfo {
        &self.info
    }

    pub fn context(&self) -> usize {
        self.context
    }

    fn runner(&self) -> Result<&PackLlmRunner> {
        self.runner
            .as_ref()
            .ok_or_else(|| Error::Invalid("load the ARIES pack first".into()))
    }

    /// Format one user turn with the pack's chat template and encode it with its tokenizer.
    pub fn encode_chat(&self, user: &str) -> Result<Vec<Token>> {
        self.runner()?
            .encode_chat_prompt_with_date(user, None, None)
            .map_err(backend)
    }

    pub fn eos(&self) -> Result<Vec<Token>> {
        Ok(self.runner()?.eos_token_ids().to_vec())
    }

    /// The pack's tokenizer, usable while `generate` holds the session.
    pub fn text(&self) -> Result<Text> {
        self.runner()?
            .tokenizer()
            .map(|t| Text(t.clone()))
            .ok_or_else(|| Error::Invalid("pack has no tokenizer".into()))
    }

    /// Release the runner and any registrations it holds.
    pub fn close(&mut self) -> Result<()> {
        match self.runner.take() {
            Some(mut runner) => runner.shutdown().map_err(backend),
            None => Ok(()),
        }
    }
}

impl Backend for AriesPack {
    fn device(&self) -> Result<Device> {
        Ok(Device {
            backend: "aries".into(),
            id: self.mode.id(),
        })
    }

    /// The pack is there and so is the device node. Nothing is opened.
    fn health(&self) -> Result<bool> {
        let node = match &self.mode {
            Mode::Device(node) => {
                std::fs::metadata(node).is_ok_and(|m| m.file_type().is_char_device())
            }
            _ => true,
        };
        Ok(node && self.path.is_file())
    }

    fn placement(&self) -> Result<Placement> {
        Ok(match self.mode {
            Mode::CpuSim => Placement::Simulator,
            Mode::Mock => Placement::Mock,
            Mode::Device(_) => Placement::Hybrid,
        })
    }

    /// The pre-load plan counts NPU subgraphs against the card's banks. The pack path keeps
    /// its KV cache on the host, and the loader's DDR total is checked again after loading.
    fn memory_budget(&self, _repo: &str) -> Result<Budget> {
        Ok(Budget {
            available: BANKS as u64 * BANK_BYTES,
            packed_weights: self.info.npu_bytes,
            kv_cache: 0,
            workspace: 0,
        })
    }

    /// A loaded pack stays loaded, so one session can serve several generations.
    fn load_artifact(&mut self, _repo: &str) -> Result<()> {
        if self.runner.is_some() {
            return Ok(());
        }
        let options = PackLlmOptions {
            backend: match &self.mode {
                Mode::CpuSim => PackBackend::CpuSim,
                Mode::Mock => PackBackend::Mock,
                Mode::Device(node) => PackBackend::Device(node.clone()),
            },
            num_banks: BANKS,
            max_seq_len: self.context,
            ..PackLlmOptions::default()
        };
        let mut runner = self
            .mode
            .run(|| PackLlmRunner::load(&self.path, options))
            .map_err(backend)?;
        let fits = runner.ddr_allocated_bytes() <= BANKS as u64 * BANK_BYTES;
        if !fits || runner.tokenizer().is_none() || runner.eos_token_ids().is_empty() {
            let _ = runner.shutdown();
            return Err(Error::Unavailable(
                "pack exceeds card DDR or lacks a tokenizer or EOS set".into(),
            ));
        }
        if !self.info.own_chat_template {
            eprintln!(
                "note: this model's own chat template is unknown; \
                 using the general prompt of its family"
            );
        }
        self.runner = Some(runner);
        Ok(())
    }

    /// The runner owns its decode loop and resets its KV cache first. A failed sink ends the
    /// loop between two steps and leaves the pack loaded. The stop set must equal the pack's
    /// EOS set.
    fn generate(&mut self, prompt: &Prompt, max_new: u32, emit: Sink<'_>) -> Result<Vec<Token>> {
        let expected = match &self.mode {
            Mode::CpuSim => "cpu-sim".into(),
            Mode::Mock => "mock".into(),
            Mode::Device(node) => format!("device:{}", node.display()),
        };
        let runner = self
            .runner
            .as_mut()
            .ok_or_else(|| Error::Invalid("load the ARIES pack first".into()))?;
        let sorted = |ids: &[Token]| {
            let mut ids = ids.to_vec();
            ids.sort_unstable();
            ids.dedup();
            ids
        };
        if sorted(&prompt.stops) != sorted(runner.eos_token_ids()) {
            return Err(Error::Invalid(
                "stop IDs must equal the pack's EOS set".into(),
            ));
        }
        let mut failure = None;
        let mut on_token = |id| {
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
        };
        let report = self
            .mode
            .run(|| runner.generate_ids_with(&prompt.tokens, max_new as usize, true, &mut on_token))
            .map_err(backend)?;
        if let Some(error) = failure {
            return Err(error);
        }
        // The Raon runner reports the `Debug` form of its backend.
        if report.backend != expected && !report.arch_family.starts_with("Raon") {
            return Err(Error::Backend(format!(
                "expected the {expected} backend, got {}",
                report.backend
            )));
        }
        Ok(report.generated_ids)
    }
}

impl Drop for AriesPack {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_missing_or_foreign_files_before_loading() {
        let dir = std::env::temp_dir().join(format!("xylo-npu-aries-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let junk = dir.join("junk.mxqpack");
        std::fs::write(&junk, b"not a pack").unwrap();
        for path in [dir.join("absent.mxqpack"), junk] {
            assert!(AriesPack::open(&path, Mode::CpuSim, 64).is_err());
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn device_ids_round_trip() {
        for id in ["cpu-sim:0", "mock:0", "/dev/aries0", "/dev/aries1"] {
            assert_eq!(Mode::parse(id).unwrap().id(), id);
        }
        for id in ["device", "sim", "/dev/dxrt0", ""] {
            assert!(matches!(Mode::parse(id), Err(Error::Invalid(_))));
        }
    }
}
