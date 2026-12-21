// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

//! Runs a published pack through the core scheduler on CpuSim. Set `XYLO_NPU_ARIES_PACK`
//! to the `.mxqpack` file; the test is skipped otherwise.

use xylo_npu_aries::{AriesPack, Mode};
use xylo_npu_core::{Backend, Catalog, Device, Finish, Placement, Prompt, generate};

#[test]
fn published_pack_generates_on_cpu_sim() {
    let Some(path) = std::env::var_os("XYLO_NPU_ARIES_PACK") else {
        eprintln!("skipped: XYLO_NPU_ARIES_PACK is unset");
        return;
    };
    let repo = "Xylolabs/pack-Mobilint-ARIES";
    let mut pack = AriesPack::open(path.as_ref(), Mode::CpuSim, 256).unwrap();
    assert!(pack.memory_budget(repo).unwrap().fits());
    let device = Device {
        backend: "aries".into(),
        id: "cpu-sim:0".into(),
    };
    let route = Catalog::default().resolve(repo, &[device]).unwrap();
    let mut ids = Vec::new();
    let done = generate(
        &mut pack,
        &route,
        Placement::Simulator,
        8,
        |p| {
            Ok(Prompt {
                tokens: p.encode_chat("What is 2+2?")?,
                stops: p.eos()?,
                context: p.context(),
            })
        },
        |id| {
            ids.push(id);
            Ok(())
        },
    )
    .unwrap();
    assert!(done.prompt_tokens > 0);
    assert!(!ids.is_empty());
    assert!(done.reason == Finish::Length || done.generated_tokens as usize == ids.len() + 1);
    let text = pack.decode(&ids).unwrap();
    eprintln!("{} ids: {ids:?} text: {text:?}", ids.len());
    assert!(!text.trim().is_empty());
    pack.close().unwrap();
}
