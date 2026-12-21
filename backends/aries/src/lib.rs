// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

//! Mobilint ARIES `.mxqpack` sessions on `aries-open-runtime`'s `PackLlmRunner`.
//!
//! [`Mode::CpuSim`] runs the runtime's host reference simulator of the MLA100 arithmetic.
//! [`Mode::Mock`] drives the same loader and dispatch code against the runtime's in-memory
//! `MockDevice`. Neither opens `/dev/aries*`. No device mode is offered: the pack path still
//! computes attention, norms and token selection on the host.

#![forbid(unsafe_code)]

use aries_ext::{EntryKind, MxqPackArchive, PackBackend, PackLlmOptions, PackLlmRunner};
use std::collections::VecDeque;
use std::fmt::Display;
use std::path::{Path, PathBuf};
use xylo_npu_core::{Backend, Budget, Device, Error, Placement, Result, Token};

/// LPDDR4X banks on an MLA100 card, each with its own address window.
pub const BANKS: usize = 4;
pub const BANK_BYTES: u64 = aries_mxq::ARIES_DRAM_BANK_BYTES;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    CpuSim,
    Mock,
}

impl Mode {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "sim" => Ok(Self::CpuSim),
            "mock" => Ok(Self::Mock),
            _ => Err(Error::Invalid("ARIES mode must be sim or mock".into())),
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
}

pub struct AriesPack {
    path: PathBuf,
    mode: Mode,
    context: usize,
    info: PackInfo,
    runner: Option<PackLlmRunner>,
    pending: Option<VecDeque<Token>>,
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
            pending: None,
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

    pub fn decode(&self, ids: &[Token]) -> Result<String> {
        let tokenizer = self
            .runner()?
            .tokenizer()
            .ok_or_else(|| Error::Invalid("pack has no tokenizer".into()))?;
        tokenizer.decode(ids).map_err(backend)
    }

    /// Release the runner and any registrations it holds.
    pub fn close(&mut self) -> Result<()> {
        self.pending = None;
        match self.runner.take() {
            Some(mut runner) => runner.shutdown().map_err(backend),
            None => Ok(()),
        }
    }
}

impl Backend for AriesPack {
    fn device(&self) -> Result<Device> {
        let id = match self.mode {
            Mode::CpuSim => "cpu-sim:0",
            Mode::Mock => "mock:0",
        };
        Ok(Device {
            backend: "aries".into(),
            id: id.into(),
        })
    }

    fn health(&self) -> Result<bool> {
        Ok(self.path.is_file())
    }

    fn placement(&self) -> Result<Placement> {
        Ok(match self.mode {
            Mode::CpuSim => Placement::Simulator,
            Mode::Mock => Placement::Mock,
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

    fn load_artifact(&mut self, _repo: &str) -> Result<()> {
        if self.runner.is_some() {
            return Err(Error::Invalid("pack is already loaded".into()));
        }
        let backend_kind = match self.mode {
            Mode::CpuSim => PackBackend::CpuSim,
            Mode::Mock => PackBackend::Mock,
        };
        let options = PackLlmOptions {
            backend: backend_kind,
            num_banks: BANKS,
            max_seq_len: self.context,
            ..PackLlmOptions::default()
        };
        let mut runner = PackLlmRunner::load(&self.path, options).map_err(backend)?;
        let fits = runner.ddr_allocated_bytes() <= BANKS as u64 * BANK_BYTES;
        if !fits || runner.tokenizer().is_none() || runner.eos_token_ids().is_empty() {
            let _ = runner.shutdown();
            return Err(Error::Unavailable(
                "pack exceeds card DDR or lacks a tokenizer or EOS set".into(),
            ));
        }
        self.runner = Some(runner);
        Ok(())
    }

    /// The runner owns its decode loop, so prefill runs the whole greedy generation and
    /// buffers the selected IDs. The stop set must equal the pack's EOS set.
    fn prefill(&mut self, prompt: &[Token], stops: &[Token], max_new: u32) -> Result<Token> {
        if self.pending.is_some() {
            return Err(Error::Invalid("a generation is already active".into()));
        }
        let runner = self
            .runner
            .as_mut()
            .ok_or_else(|| Error::Invalid("load the ARIES pack first".into()))?;
        let mut want = stops.to_vec();
        let mut eos = runner.eos_token_ids().to_vec();
        want.sort_unstable();
        want.dedup();
        eos.sort_unstable();
        eos.dedup();
        if want != eos {
            return Err(Error::Invalid(
                "stop IDs must equal the pack's EOS set".into(),
            ));
        }
        let report = runner
            .generate_ids(prompt, max_new as usize, true)
            .map_err(backend)?;
        if self.mode == Mode::CpuSim && report.backend != "cpu-sim" {
            return Err(Error::Backend(format!(
                "expected the CpuSim backend, got {}",
                report.backend
            )));
        }
        let mut ids = VecDeque::from(report.generated_ids);
        if ids.is_empty() || ids.len() > max_new as usize {
            return Err(Error::Backend("runner returned an invalid ID count".into()));
        }
        let first = ids.pop_front().expect("nonempty");
        self.pending = Some(ids);
        Ok(first)
    }

    fn decode_step(&mut self) -> Result<Token> {
        self.pending
            .as_mut()
            .ok_or_else(|| Error::Invalid("prefill required".into()))?
            .pop_front()
            .ok_or_else(|| Error::Backend("runner returned fewer IDs than requested".into()))
    }

    fn finish(&mut self) -> Result<()> {
        match self.pending.take() {
            Some(ids) if ids.is_empty() => Ok(()),
            Some(_) => Err(Error::Backend("unexpected trailing IDs".into())),
            None => Err(Error::Invalid("prefill required".into())),
        }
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
        assert!(matches!(Mode::parse("device"), Err(Error::Invalid(_))));
    }
}
