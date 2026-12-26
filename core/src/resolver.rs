// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use crate::{Error, Result};
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Device {
    pub backend: String,
    pub id: String,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Route {
    pub repo: String,
    pub device: Device,
}

pub struct Catalog(BTreeMap<String, String>);

impl Default for Catalog {
    fn default() -> Self {
        Self(BTreeMap::from([
            ("-Tenstorrent-Tensix".into(), "tensix".into()),
            // Strata bundles share the terminal -tt-model suffix.
            ("-tt-model".into(), "tensix".into()),
            ("-DEEPX".into(), "dx-m1".into()),
            ("-Mobilint-ARIES".into(), "aries".into()),
            ("-CoreML".into(), "ane".into()),
            ("-QC".into(), "qcs6490".into()),
        ]))
    }
}

fn component(s: &str) -> bool {
    !s.is_empty()
        && !s.starts_with(['-', '.'])
        && !s.ends_with(['-', '.'])
        && !s.contains("..")
        && !s.contains("--")
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}

impl Catalog {
    /// Only installed plugins supply extensions. Never derive a module or path from a repo ID.
    pub fn register(&mut self, suffix: &str, backend: &str) -> Result<()> {
        if !suffix.strip_prefix('-').is_some_and(component) || !component(backend) {
            return Err(Error::Invalid("invalid backend or suffix".into()));
        }
        if self
            .0
            .keys()
            .any(|key| key.ends_with(suffix) || suffix.ends_with(key))
        {
            return Err(Error::Invalid(format!("overlapping suffix: {suffix}")));
        }
        self.0.insert(suffix.into(), backend.into());
        Ok(())
    }

    pub fn suffixes(&self) -> &BTreeMap<String, String> {
        &self.0
    }

    pub fn backend(&self, repo: &str) -> Result<&str> {
        let (org, name) = repo.split_once('/').unwrap_or(("", ""));
        if !component(org) || !component(name) || name.len() > 96 || name.ends_with(".git") {
            return Err(Error::Invalid("expected a namespace/model HF ID".into()));
        }
        let (base, backend) = self
            .0
            .iter()
            .find_map(|(suffix, backend)| {
                name.strip_suffix(suffix)
                    .filter(|base| component(base))
                    .map(|base| (base, backend))
            })
            .ok_or_else(|| Error::Invalid(format!("unrecognized export suffix for {repo}")))?;
        let base = name.strip_suffix("-Strata-tt-model").unwrap_or(base);
        // CoreML used to be part of an ordinary model name for other backends.
        if self
            .0
            .keys()
            .any(|suffix| (backend == "ane" || suffix != "-CoreML") && base.ends_with(suffix))
        {
            return Err(Error::Invalid(format!(
                "ambiguous export suffixes for {repo}"
            )));
        }
        Ok(backend)
    }

    /// Inventory is supplied by the caller, in preference order. No implicit probes.
    pub fn resolve(&self, repo: &str, devices: &[Device]) -> Result<Route> {
        let backend = self.backend(repo)?;
        let device = devices
            .iter()
            .find(|d| d.backend == backend && !d.id.trim().is_empty())
            .ok_or_else(|| {
                Error::Unavailable(format!("no available {backend} device for {repo}"))
            })?;
        Ok(Route {
            repo: repo.into(),
            device: device.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_suffix_and_matching_inventory_are_both_required() {
        let catalog = Catalog::default();
        let mut available = Vec::new();
        for (repo, backend) in [
            ("org/m-Tenstorrent-Tensix", "tensix"),
            ("org/m-DEEPX", "dx-m1"),
            ("org/m-Mobilint-ARIES", "aries"),
            ("org/m-CoreML", "ane"),
            ("org/m-QC", "qcs6490"),
        ] {
            assert!(matches!(
                catalog.resolve(repo, &available),
                Err(Error::Unavailable(_))
            ));
            available.push(Device {
                backend: backend.into(),
                id: "mock".into(),
            });
            assert_eq!(
                catalog.resolve(repo, &available).unwrap().device.backend,
                backend
            );
        }
        for bad in [
            "org/a-DEEPX-more",
            "org/a-qc",
            "org/../a-QC",
            "-QC",
            "org/-QC",
            "org/a",
            "org/a-DX-M1",
        ] {
            assert!(matches!(
                catalog.resolve(bad, &available),
                Err(Error::Invalid(_))
            ));
        }
    }

    #[test]
    fn external_suffixes_cannot_shadow_existing_routes() {
        let mut catalog = Catalog::default();
        catalog.register("-Custom", "extra").unwrap();
        assert_eq!(catalog.backend("org/m-Custom").unwrap(), "extra");
        for invalid in ["-QC", "-New-QC", "-ARIES", "-Custom", "", "prefix"] {
            assert!(catalog.register(invalid, "extra").is_err());
        }
    }
}
