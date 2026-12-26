// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use xylo_npu_core::{Catalog, Device, Error};

#[test]
fn published_names_select_one_backend_and_the_first_eligible_device() {
    let mut catalog = Catalog::default();
    for (id, name) in [
        ("Qwen3.5-0.8B-Mobilint-ARIES", "aries"),
        ("Qwen3-0.6B-DEEPX", "dx-m1"),
        ("example-CoreML-DEEPX", "dx-m1"),
        ("Llama-3.2-1B-Instruct-QC", "qcs6490"),
        ("example-CoreML", "ane"),
        ("Qwen3-8B-Tenstorrent-Tensix", "tensix"),
        ("gpt-oss-20b-tt-model", "tensix"),
        ("hydra-1-flash-Strata-tt-model", "tensix"),
    ] {
        let repo = format!("Xylolabs/{id}");
        let devices =
            [("other", "0"), (name, " "), (name, "2"), (name, "1")].map(|(backend, id)| Device {
                backend: backend.into(),
                id: id.into(),
            });
        let route = catalog.resolve(&repo, &devices).unwrap();
        assert_eq!(route.repo, repo);
        assert_eq!(route.device, devices[2]);
    }
    for suffix in ["-tt-model", "-Strata-tt-model", "-model", "-Other-tt-model"] {
        assert!(catalog.register(suffix, "foreign").is_err());
    }
    assert_eq!(catalog.backend("n/m-Strata-tt-model"), Ok("tensix"));
}

#[test]
fn reject_stacked_or_partial_suffixes_and_invalid_components() {
    let mut catalog = Catalog::default();
    catalog.register("-Other", "plugin").unwrap();
    for repo in [
        "o/m-QC-DEEPX",
        "o/m-QC-CoreML",
        "o/m-coreml",
        "o/m-DEEPX-QC",
        "o/m-QC-Strata-tt-model",
        "o/m-DEEPX-DEEPX",
        "o/m-Other-tt-model",
        "o/m-QC-Other",
        "o/m-tt-model-QC",
        "o/m-tt-Model",
        "o/m-tt-model-extra",
        "o/m..a-QC",
        "m-QC",
        "org/a/b-QC",
        "o/.-QC",
        "o/m--QC",
        "o/m.git",
        "o/m-QC@main",
    ] {
        assert!(
            matches!(catalog.backend(repo), Err(Error::Invalid(_))),
            "{repo}"
        );
    }
    assert!(
        catalog
            .backend(&format!("o/{}-QC", "a".repeat(94)))
            .is_err()
    );
    assert_eq!(catalog.backend("org-QC/m-QC-style-DEEPX"), Ok("dx-m1"));
}
