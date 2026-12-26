// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use std::{
    io::{self, Write},
    sync::mpsc,
    time::Duration,
};

use block2::RcBlock;
use objc2::{ClassType, rc::autoreleasepool, runtime::NSObjectProtocol};
use objc2_core_ml::{
    MLCPUComputeDevice, MLComputePlan, MLModelConfiguration, MLModelStructureProgramBlock,
    MLNeuralEngineComputeDevice,
};
use objc2_foundation::{NSError, NSString, NSURL};
use serde_json::json;

const BACKGROUND_PLAN_TIMEOUT: Duration = Duration::from_secs(15);

/// Set `XYLO_NPU_ANE_PLAN=1` to count operations by their preferred device.
pub(crate) fn plan_requested() -> bool {
    std::env::var_os("XYLO_NPU_ANE_PLAN").is_some_and(|value| value == "1")
}

#[derive(Default)]
pub struct OperationCounts {
    pub cpu: usize,
    pub neural_engine: usize,
    pub unknown: usize,
}

pub struct ComputePlan {
    pub function: String,
    pub operations: std::result::Result<OperationCounts, String>,
}

impl ComputePlan {
    pub(crate) fn report(&self, part: usize, phase: &str) {
        let mut entry = json!({"part": part, "phase": phase, "function": self.function});
        match &self.operations {
            Ok(counts) => {
                entry["cpu"] = json!(counts.cpu);
                entry["neural_engine"] = json!(counts.neural_engine);
                entry["unknown"] = json!(counts.unknown);
            }
            Err(reason) => entry["unavailable"] = json!(reason),
        }
        let _ = writeln!(
            io::stderr().lock(),
            "ane Core ML plan (CPU and Neural Engine) [{entry}]"
        );
    }

    pub(crate) fn load(
        url: &NSURL,
        config: &MLModelConfiguration,
        name: &str,
        background: bool,
    ) -> Self {
        let (send, receive) = mpsc::channel();
        let function = name.to_owned();
        let callback = RcBlock::new(move |plan: *mut MLComputePlan, error: *mut NSError| {
            let counts = autoreleasepool(|_| {
                // SAFETY: Core ML owns these nullable objects for the duration of the callback.
                unsafe { plan.as_ref() }.map_or_else(
                    || {
                        Err(unsafe { error.as_ref() }.map_or_else(
                            || "Core ML returned no compute plan".into(),
                            |error| error.localizedDescription().to_string(),
                        ))
                    },
                    |plan| count_function(plan, &function),
                )
            });
            let _ = send.send(counts);
        });
        // SAFETY: The Foundation objects are retained and the escaping block owns its captures.
        // The completion handler sends only Rust values across threads.
        unsafe {
            MLComputePlan::loadContentsOfURL_configuration_completionHandler(url, config, &callback)
        };
        drop(callback);
        let operations = if background {
            receive
                .recv_timeout(BACKGROUND_PLAN_TIMEOUT)
                .unwrap_or_else(|error| match error {
                    mpsc::RecvTimeoutError::Timeout => Err(format!(
                        "Core ML did not return a compute plan within {} seconds",
                        BACKGROUND_PLAN_TIMEOUT.as_secs()
                    )),
                    mpsc::RecvTimeoutError::Disconnected => {
                        Err("Core ML returned no compute plan".into())
                    }
                })
        } else {
            receive
                .recv()
                .unwrap_or_else(|error| Err(error.to_string()))
        };
        Self {
            function: name.to_owned(),
            operations,
        }
    }
}

fn count_function(plan: &MLComputePlan, name: &str) -> Result<OperationCounts, String> {
    // SAFETY: The plan lives through the callback. Its model structure is immutable.
    unsafe {
        let program = plan
            .modelStructure()
            .program()
            .ok_or("compute plan has no ML Program")?;
        let function = program
            .functions()
            .objectForKey(&NSString::from_str(name))
            .ok_or("function is missing from the compute plan")?;
        let mut counts = OperationCounts::default();
        count_block(plan, &function.block(), &mut counts);
        if counts.cpu == 0 && counts.neural_engine == 0 && counts.unknown != 0 {
            return Err("Core ML reported no preferred device for this function".into());
        }
        Ok(counts)
    }
}

fn count_block(
    plan: &MLComputePlan,
    block: &MLModelStructureProgramBlock,
    counts: &mut OperationCounts,
) {
    // SAFETY: All operations and nested blocks here come from this same immutable plan.
    unsafe {
        for operation in block.operations().iter() {
            let preferred = plan
                .computeDeviceUsageForMLProgramOperation(&operation)
                .map(|usage| usage.preferredComputeDevice());
            match preferred {
                Some(device) if device.isKindOfClass(MLCPUComputeDevice::class()) => {
                    counts.cpu += 1
                }
                Some(device) if device.isKindOfClass(MLNeuralEngineComputeDevice::class()) => {
                    counts.neural_engine += 1
                }
                // Core ML plans no device for stored weights and other constants.
                None if is_constant(&operation.operatorName().to_string()) => {}
                _ => counts.unknown += 1,
            }
            for child in operation.blocks().iter() {
                count_block(plan, &child, counts);
            }
        }
    }
}

/// `const`, or compressed weights such as `ios18.constexpr_blockwise_shift_scale`.
fn is_constant(operator: &str) -> bool {
    let name = operator.rsplit('.').next().unwrap_or(operator);
    name == "const" || name.starts_with("constexpr_")
}

#[cfg(test)]
mod tests {
    use super::is_constant;

    #[test]
    fn only_constants_are_left_out_of_the_plan() {
        for name in [
            "const",
            "ios18.constexpr_blockwise_shift_scale",
            "constexpr_affine_dequantize",
        ] {
            assert!(is_constant(name), "{name}");
        }
        for name in [
            "ios18.linear",
            "read_state",
            "ios18.slice_update",
            "const_like",
            "",
        ] {
            assert!(!is_constant(name), "{name}");
        }
    }
}
