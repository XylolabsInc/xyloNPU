// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Link against an existing dx-rt build. The plan path never opens a device.
#![forbid(unsafe_code)]

use dx_rt::{DEFAULT_SPIN_US, DType, SessionPlan, Submission};
use std::{env, error::Error, fs, path::PathBuf};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<PathBuf> = env::args_os().skip(1).map(PathBuf::from).collect();
    let (paths, io) = match args.as_slice() {
        [mode, paths @ ..] if mode.to_str() == Some("--plan") => (paths, None),
        [mode, x, y, paths @ ..] if mode.to_str() == Some("--run") => (paths, Some((x, y))),
        _ => return Err("expected --plan GRAPH... or --run INPUT OUTPUT GRAPH...".into()),
    };
    if paths.len() < 2 {
        return Err("a chain needs at least two graphs".into());
    }
    let plan = SessionPlan::open(paths)?;
    let models = plan.models();
    let mut prefix = 0_u64;
    let mut arena = 0_u64;
    for (i, model) in models.iter().enumerate() {
        if model.inputs.len() != 1
            || model.outputs.len() != 1
            || model.inputs[0].dtype != DType::F32
            || model.outputs[0].dtype != DType::F32
        {
            return Err("expected one FP32 input and output".into());
        }
        if i > 0 && models[i - 1].outputs[0].shape != model.inputs[0].shape {
            return Err("chain shape mismatch".into());
        }
        prefix += u64::from(model.input_bytes);
        arena = arena.max(prefix + u64::from(model.output_arena));
    }
    let mut memory = plan.memory_for(Submission::Automatic, &[], None)?;
    memory.io_bytes = memory.io_bytes.max(arena);
    if memory.device_bytes() > 7_u64 << 29 {
        return Err("chain exceeds 3.50 GiB".into());
    }
    let Some((x, y)) = io else {
        println!("{}", memory.device_bytes());
        return Ok(());
    };
    let input = fs::read(x)?;
    if input.len() != models[0].inputs[0].logical_bytes() {
        return Err("wrong input size".into());
    }
    let mut output = vec![0; models[models.len() - 1].outputs[0].logical_bytes()];
    let order: Vec<_> = (0..models.len()).collect();
    let mut session = plan.load(Submission::Automatic, DEFAULT_SPIN_US)?;
    // Only the runtime can check ABI, coherent mappings, encodings and free plan slots.
    let result = session.run_chain(&order, &input, &mut output)?;
    fs::write(y, output)?;
    println!("device_resident={}", result.device_resident);
    Ok(())
}
