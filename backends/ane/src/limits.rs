// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

// Keep the manifest and compiled-model checks on the same limits.
pub(crate) const MAX_RANK: usize = 8;
pub(crate) const MAX_DIMENSION: usize = 1 << 20;
pub(crate) const MAX_PARTS: usize = 64;
pub(crate) const MAX_FEATURES: usize = 16;
pub(crate) const MAX_TENSOR_BYTES: u64 = 2 << 30;
pub(crate) const MAX_ACCOUNTED_BYTES: u64 = 64 << 30;

pub(crate) fn tensor_bytes(shape: &[usize], scalar: u64) -> Option<u64> {
    if !(1..=MAX_RANK).contains(&shape.len()) {
        return None;
    }
    shape.iter().try_fold(scalar, |bytes, &dim| {
        if !(1..=MAX_DIMENSION).contains(&dim) {
            return None;
        }
        bytes
            .checked_mul(dim as u64)
            .filter(|&n| n <= MAX_TENSOR_BYTES)
    })
}

pub(crate) fn frequency(theta: f64, head: usize, lane: usize) -> f64 {
    theta.powf(-2.0 * lane as f64 / head as f64)
}
