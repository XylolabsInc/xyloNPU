// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use std::{cell::Cell, ffi::c_void, ptr::NonNull};

use block2::StackBlock;
use half::f16;
use objc2::{AnyThread, rc::Retained};
use objc2_core_ml::{MLFeatureValue, MLMultiArray, MLMultiArrayDataType};
use objc2_foundation::{NSArray, NSNumber};
use xylo_npu_core::{Error, Result, Token};

use crate::{
    framework_error,
    limits::{MAX_DIMENSION, MAX_RANK, frequency, tensor_bytes},
};

pub(crate) type DType = MLMultiArrayDataType;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Role {
    Ids,
    Pos,
    Last,
    Mask,
    Write,
    Cos,
    Sin,
    Hidden,
    Token,
    Logits,
}

#[derive(Clone)]
pub struct TensorSpec {
    pub name: String,
    pub(crate) role: Role,
    pub(crate) shape: Vec<usize>,
}

impl TensorSpec {
    pub fn new(name: String, role: &str, dtype: &str, shape: Vec<usize>) -> Result<Self> {
        let role = match role {
            "ids" => Role::Ids,
            "pos" => Role::Pos,
            "last" => Role::Last,
            "mask" => Role::Mask,
            "write" => Role::Write,
            "cos" => Role::Cos,
            "sin" => Role::Sin,
            "hidden" => Role::Hidden,
            "token" => Role::Token,
            "logits" => Role::Logits,
            _ => {
                return Err(Error::Invalid(format!(
                    "unknown Core ML tensor role {role}"
                )));
            }
        };
        let expected = if role.dtype() == DType::Int32 {
            "int32"
        } else {
            "fp16"
        };
        if dtype != expected || tensor_bytes(&shape, role.bytes()).is_none() {
            return Err(Error::Invalid(format!(
                "invalid Core ML tensor spec for {name}"
            )));
        }
        Ok(Self { name, role, shape })
    }
}

impl Role {
    pub(crate) fn dtype(self) -> DType {
        match self {
            Self::Ids | Self::Pos | Self::Token => DType::Int32,
            _ => DType::Float16,
        }
    }

    fn bytes(self) -> u64 {
        if self.dtype() == DType::Int32 { 4 } else { 2 }
    }
}

pub struct InputPolicy {
    old_only: bool,
    rope: Option<(f64, usize)>,
    inv_freq: Vec<f64>,
    partial_prefill: bool,
}

impl InputPolicy {
    pub fn new(mask: &str, rope: Option<(f64, usize)>) -> Result<Self> {
        let old_only = match mask {
            "before" | "slice" => true,
            "through" | "write" => false,
            _ => {
                return Err(Error::Invalid(
                    "ane mask mode must be before or through".into(),
                ));
            }
        };
        if let Some((theta, head)) = rope
            && (!theta.is_finite()
                || theta <= 0.0
                || !(2..=MAX_DIMENSION).contains(&head)
                || !head.is_multiple_of(2))
        {
            return Err(Error::Invalid(
                "ane RoPE needs positive theta and a bounded even head_dim".into(),
            ));
        }
        Ok(Self {
            old_only,
            rope,
            inv_freq: Vec::new(),
            partial_prefill: false,
        })
    }

    pub(crate) fn check_positions(&self, context: usize) -> Result<()> {
        if let Some((theta, head)) = self.rope
            && theta < 1.0
            && !(frequency(theta, head, head / 2 - 1) * context as f64).is_finite()
        {
            return Err(Error::Invalid(
                "ane RoPE frequencies or angles are not finite".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn frequency_bytes(&self) -> u64 {
        self.rope
            .map_or(0, |(_, head)| (head / 2 * size_of::<f64>()) as u64)
    }

    pub(crate) fn allocate_frequencies(&mut self) -> Result<()> {
        if let Some((theta, head)) = self.rope
            && self.inv_freq.is_empty()
        {
            self.inv_freq.try_reserve_exact(head / 2).map_err(|error| {
                Error::Backend(format!("allocate ane RoPE frequencies: {error}"))
            })?;
            self.inv_freq
                .extend((0..head / 2).map(|i| frequency(theta, head, i)));
        }
        Ok(())
    }

    pub fn with_partial_prefill(mut self, enabled: bool) -> Result<Self> {
        if enabled && (!self.old_only || self.rope.is_some()) {
            return Err(Error::Invalid(
                "partial prefill needs a before mask and in-graph rotary positions".into(),
            ));
        }
        self.partial_prefill = enabled;
        Ok(self)
    }

    pub(crate) fn partial_prefill(&self) -> bool {
        self.partial_prefill
    }

    fn visible(&self, pos: usize, row: usize) -> usize {
        if self.old_only { pos } else { pos + row + 1 }
    }

    fn rope_bits(&self, pos: usize, col: usize, role: Role) -> u16 {
        let angle = pos as f64 * self.inv_freq[col % self.inv_freq.len()];
        f16::from_f64(if role == Role::Cos {
            angle.cos()
        } else {
            angle.sin()
        })
        .to_bits()
    }
}

pub(crate) fn dimensions(shape: &NSArray<NSNumber>) -> Option<Vec<usize>> {
    if !(1..=MAX_RANK).contains(&shape.len()) {
        return None;
    }
    shape
        .iter()
        .map(|n| usize::try_from(n.as_isize()).ok())
        .collect()
}

pub(crate) fn array(shape: &[usize], dtype: DType) -> Result<Retained<MLMultiArray>> {
    let dims: Vec<_> = shape.iter().copied().map(NSNumber::new_usize).collect();
    let shape = NSArray::from_retained_slice(&dims);
    // SAFETY: Core ML owns the allocated storage. `shape` is an array of NSNumbers.
    unsafe { MLMultiArray::initWithShape_dataType_error(MLMultiArray::alloc(), &shape, dtype) }
        .map_err(|error| framework_error("allocate array", &error))
}

pub(crate) struct Buffer {
    role: Role,
    shape: Vec<usize>,
    array: Retained<MLMultiArray>,
    pub(crate) value: Retained<MLFeatureValue>,
}

impl Buffer {
    pub(crate) fn check(
        spec: &TensorSpec,
        width: usize,
        context: usize,
        policy: &InputPolicy,
    ) -> Result<()> {
        let shape = spec.shape.as_slice();
        let valid = match spec.role {
            Role::Ids => shape == [1, width],
            Role::Pos => shape == [1],
            Role::Last => shape == [1, 1, 1, width],
            Role::Mask => shape == [1, 1, width, context],
            Role::Write => shape == [1, 1, context, width],
            Role::Cos | Role::Sin => match shape {
                [leading @ .., rows, cols] => policy.rope.is_some_and(|(_, head)| {
                    *rows == width
                        && (*cols == head / 2 || *cols == head)
                        && leading.iter().all(|&n| n == 1)
                }),
                _ => false,
            },
            _ => false,
        };
        if !valid {
            return Err(Error::Invalid(format!(
                "Core ML input {} has an unsupported shape or role",
                spec.name
            )));
        }
        Ok(())
    }

    pub(crate) fn new(spec: &TensorSpec) -> Result<Self> {
        let array = array(&spec.shape, spec.role.dtype())?;
        // SAFETY: The feature value retains the array, which is used on this thread only.
        let value = unsafe { MLFeatureValue::featureValueWithMultiArray(&array) };
        Ok(Self {
            role: spec.role,
            shape: spec.shape.clone(),
            array,
            value,
        })
    }

    pub(crate) fn fill(&self, tokens: &[Token], pos: usize, policy: &InputPolicy) -> Result<()> {
        // SAFETY: All earlier synchronous predictions on this function have completed.
        // The driver bounds width, position and token IDs before writing.
        if self.role == Role::Ids {
            // Each invocation rewrites the reusable buffer, including its padded suffix.
            let ids = tokens.iter().copied().chain(std::iter::repeat(0));
            for (i, id) in ids.take(self.shape[1]).enumerate() {
                unsafe {
                    self.array
                        .setObject_atIndexedSubscript(&NSNumber::new_i32(id as i32), i as isize)
                };
            }
            return Ok(());
        }
        if self.role == Role::Pos {
            unsafe {
                self.array
                    .setObject_atIndexedSubscript(&NSNumber::new_i32(pos as i32), 0)
            };
            return Ok(());
        }

        let [.., rows, cols] = self.shape.as_slice() else {
            unreachable!("validated array shape")
        };
        let filled = Cell::new(false);
        let fill = StackBlock::new(
            |ptr: NonNull<c_void>, bytes: isize, strides: NonNull<NSArray<NSNumber>>| {
                // SAFETY: These pointers are valid only for the exclusive callback's duration.
                let Some(strides) = dimensions(unsafe { strides.as_ref() }) else {
                    return;
                };
                let [.., row_stride, col_stride] = strides.as_slice() else {
                    return;
                };
                if *cols > 1 && *col_stride != 1 || *rows > 1 && *row_stride < *cols {
                    return;
                }
                let Some(buffer) = fp16_buffer(ptr, bytes, &self.shape, &strides) else {
                    return;
                };
                for i in 0..*rows {
                    let write = |j, bits| {
                        // SAFETY: The callback buffer covers each offset. The raw store initializes it.
                        unsafe {
                            buffer
                                .as_ptr()
                                .add(i * row_stride + j * col_stride)
                                .write(bits)
                        };
                    };
                    match self.role {
                        Role::Last => {
                            for j in 0..*cols {
                                write(
                                    j,
                                    if j + 1 == tokens.len() {
                                        f16::ONE.to_bits()
                                    } else {
                                        0
                                    },
                                );
                            }
                        }
                        Role::Mask => {
                            let visible = policy.visible(pos, i);
                            for j in 0..*cols {
                                write(j, if j < visible { 0 } else { 0xf0e2 }); // FP16 -10000.
                            }
                        }
                        Role::Write => {
                            let token = i.checked_sub(pos).filter(|&t| t < tokens.len());
                            for j in 0..*cols {
                                write(
                                    j,
                                    if token == Some(j) {
                                        f16::ONE.to_bits()
                                    } else {
                                        0
                                    },
                                );
                            }
                        }
                        Role::Cos | Role::Sin => {
                            for j in 0..*cols {
                                write(j, policy.rope_bits(pos + i, j, self.role));
                            }
                        }
                        _ => unreachable!("validated FP16 input role"),
                    }
                }
                filled.set(true);
            },
        );
        // SAFETY: The array stays in the function for its lifetime and the block never escapes.
        unsafe { self.array.getMutableBytesWithHandler(&fill) };
        if filled.get() {
            Ok(())
        } else {
            Err(Error::Backend(
                "Core ML allocated an unsupported FP16 input layout".into(),
            ))
        }
    }
}

fn fp16_buffer(
    ptr: NonNull<c_void>,
    bytes: isize,
    shape: &[usize],
    strides: &[usize],
) -> Option<NonNull<u16>> {
    if shape.len() != strides.len() {
        return None;
    }
    let lanes = shape
        .iter()
        .zip(strides)
        .try_fold(1_usize, |span, (&n, &stride)| {
            span.checked_add(stride.checked_mul(n.checked_sub(1)?)?)
        })?;
    let buffer = ptr.cast::<u16>();
    (buffer.is_aligned() && lanes <= usize::try_from(bytes).ok()? / size_of::<u16>())
        .then_some(buffer)
}

fn read_fp16<T: Copy>(
    array: &MLMultiArray,
    shape: &[usize],
    read: impl Fn(*const u16, &[usize]) -> T,
) -> Result<T> {
    let unreadable = || Error::Backend("Core ML returned an unreadable FP16 array".into());
    // SAFETY: These properties belong to a retained prediction array.
    if unsafe {
        array.dataType() != DType::Float16 || dimensions(&array.shape()).as_deref() != Some(shape)
    } {
        return Err(unreadable());
    }
    let result = Cell::new(None);
    let handler = StackBlock::new(|ptr: NonNull<c_void>, bytes: isize| {
        // SAFETY: Core ML may change the backing store on entry to the handler.
        let buffer_strides = unsafe { array.strides() };
        let Some(strides) = dimensions(&buffer_strides) else {
            return;
        };
        if let Some(buffer) = fp16_buffer(ptr, bytes, shape, &strides) {
            result.set(Some(read(buffer.as_ptr(), &strides)));
        }
    });
    // SAFETY: The synchronous prediction completed and the block does not escape.
    unsafe { array.getBytesWithHandler(&handler) };
    result.get().ok_or_else(unreadable)
}

/// Check all elements of logits or the valid prefix of a prefill hidden block.
pub(crate) fn all_finite(
    array: &MLMultiArray,
    shape: &[usize],
    valid_rows: Option<usize>,
) -> Result<bool> {
    let valid_shape;
    let scan = if let Some(rows) = valid_rows {
        let &[1, channels, 1, width] = shape else {
            return Err(Error::Backend(
                "Core ML returned an invalid hidden shape".into(),
            ));
        };
        if !(1..=width).contains(&rows) {
            return Err(Error::Backend(
                "Core ML hidden row count is out of range".into(),
            ));
        }
        valid_shape = [1, channels, 1, rows];
        &valid_shape[..]
    } else {
        shape
    };
    read_fp16(array, shape, |buffer, strides| {
        // SAFETY: The callback buffer covers the full span. The scan reads
        // initialized elements in the requested prefix.
        unsafe { lanes_are_finite(buffer, scan, strides) }
    })
}

/// The caller must prove that each addressed lane is initialized and in bounds.
unsafe fn lanes_are_finite(data: *const u16, shape: &[usize], strides: &[usize]) -> bool {
    match (shape, strides) {
        // SAFETY: Each address points to an initialized element inside the buffer.
        ([n], [stride]) => {
            (0..*n).all(|i| unsafe { data.add(i * stride).read() & 0x7c00 != 0x7c00 })
        }
        ([n, tail @ ..], [stride, rest @ ..]) => {
            // SAFETY: Each subarray lies within the span supplied by the caller.
            (0..*n).all(|i| unsafe { lanes_are_finite(data.add(i * stride), tail, rest) })
        }
        _ => unreachable!("validated array rank"),
    }
}

pub(crate) fn cpu_argmax(array: &MLMultiArray, shape: &[usize]) -> Result<Token> {
    let [leading @ .., vocab] = shape else {
        return Err(Error::Backend(
            "Core ML returned no logits dimensions".into(),
        ));
    };
    if *vocab == 0 || leading.iter().any(|&n| n != 1) {
        return Err(Error::Backend(
            "Core ML logits must have one FP16 row".into(),
        ));
    }
    read_fp16(array, shape, |buffer, strides| {
        let stride = strides[strides.len() - 1];
        let mut best = (0, f32::NEG_INFINITY);
        for i in 0..*vocab {
            // SAFETY: The callback buffer covers the row's initialized elements.
            let bits = unsafe { buffer.add(i * stride).read() };
            let value = f16::from_bits(bits).to_f32();
            if !value.is_finite() {
                return None;
            }
            if value > best.1 {
                best = (i as Token, value);
            }
        }
        Some(best.0)
    })?
    .ok_or_else(|| Error::Backend("Core ML logits are not finite".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotary_preflight_rejects_nonfinite_angles_without_an_allocation() {
        let theta = f64::from_bits(1);
        let policy = InputPolicy::new("through", Some((theta, 128))).unwrap();
        assert!(policy.check_positions(32).is_err());
        assert!(policy.inv_freq.is_empty());
        assert_eq!(policy.frequency_bytes(), 512);
        assert!(InputPolicy::new("through", Some((10_000.0, MAX_DIMENSION + 2))).is_err());
    }

    #[test]
    fn masks_and_rotary_lanes_follow_the_export_modes() {
        let mut write = InputPolicy::new("through", Some((10_000.0, 4))).unwrap();
        write.check_positions(10).unwrap();
        write.allocate_frequencies().unwrap();
        let slice = InputPolicy::new("before", None).unwrap();
        assert_eq!((write.visible(5, 0), write.visible(5, 3)), (6, 9));
        assert_eq!((slice.visible(5, 0), slice.visible(5, 3)), (5, 5));
        assert_eq!(write.rope_bits(0, 1, Role::Cos), f16::ONE.to_bits());
        assert_eq!(write.rope_bits(0, 1, Role::Sin), f16::ZERO.to_bits());
        assert_eq!(
            write.rope_bits(10, 1, Role::Sin),
            f16::from_f64(0.1_f64.sin()).to_bits()
        );
        assert_eq!(
            write.rope_bits(10, 3, Role::Sin),
            write.rope_bits(10, 1, Role::Sin)
        );
    }

    #[test]
    fn partial_prefill_refills_ids_last_and_mask_at_context_end() {
        assert!(
            InputPolicy::new("through", None)
                .unwrap()
                .with_partial_prefill(true)
                .is_err()
        );
        if !crate::available() {
            return;
        }
        objc2::rc::autoreleasepool(|_| {
            let policy = InputPolicy::new("before", None)
                .unwrap()
                .with_partial_prefill(true)
                .unwrap();
            let buffer = |role: &str, dtype, shape| {
                let spec = TensorSpec::new(role.into(), role, dtype, shape).unwrap();
                Buffer::check(&spec, 4, 5, &policy).unwrap();
                Buffer::new(&spec).unwrap()
            };
            let ids = buffer("ids", "int32", vec![1, 4]);
            assert!(TensorSpec::new("last".into(), "last", "int32", vec![1]).is_err());
            let last = buffer("last", "fp16", vec![1, 1, 1, 4]);
            let mask = buffer("mask", "fp16", vec![1, 1, 4, 5]);
            for valid in [4, 2, 3, 1] {
                last.fill(&[9, 8, 7, 6][..valid], 5 - valid, &policy)
                    .unwrap();
                for i in 0..4 {
                    // SAFETY: These indices are within the four-element array.
                    let weight = unsafe { last.array.objectAtIndexedSubscript(i).as_f32() };
                    assert_eq!(weight, if i as usize + 1 == valid { 1.0 } else { 0.0 });
                }
            }
            ids.fill(&[9, 8, 7, 6], 0, &policy).unwrap();
            ids.fill(&[3], 4, &policy).unwrap();
            mask.fill(&[3], 4, &policy).unwrap();
            assert_eq!(
                (0..4)
                    .map(|i| unsafe { ids.array.objectAtIndexedSubscript(i).as_i32() })
                    .collect::<Vec<_>>(),
                [3, 0, 0, 0]
            );
            for i in 0..20 {
                let value = unsafe { mask.array.objectAtIndexedSubscript(i).as_f32() };
                assert_eq!(value, if i % 5 == 4 { -10000.0 } else { 0.0 });
            }
        });
    }

    #[test]
    fn finite_check_reads_rows_and_skips_padding() {
        use std::mem::MaybeUninit;

        let one = MaybeUninit::new(f16::ONE.to_bits());
        let pad = MaybeUninit::uninit();
        let mut padded = [one, pad, one, pad, pad, one, pad, one];
        // Only the four lanes in the declared layout are initialized.
        let finite = |data: &[MaybeUninit<u16>; 8]| unsafe {
            lanes_are_finite(data.as_ptr().cast(), &[2, 2], &[5, 2])
        };
        assert!(finite(&padded));
        padded[7].write(f16::NAN.to_bits());
        assert!(!finite(&padded));
        if !crate::available() {
            return;
        }
        objc2::rc::autoreleasepool(|_| {
            for (value, expected) in [
                (65504.0, true),
                (f32::NAN, false),
                (f32::INFINITY, false),
                (f32::NEG_INFINITY, false),
            ] {
                let row = array(&[1, 3, 1, 2], DType::Float16).unwrap();
                for i in 0..6 {
                    let value = NSNumber::new_f32(if i == 5 { value } else { 1.0 });
                    // SAFETY: This thread owns the six-element array and the index is in range.
                    unsafe { row.setObject_atIndexedSubscript(&value, i) };
                }
                let shape = [1, 3, 1, 2];
                assert!(all_finite(&row, &shape, Some(1)).unwrap());
                assert_eq!(all_finite(&row, &shape, Some(2)).unwrap(), expected);
                assert_eq!(all_finite(&row, &shape, None).unwrap(), expected);
                // SAFETY: Index 2 is a valid first-row element in another channel.
                unsafe { row.setObject_atIndexedSubscript(&NSNumber::new_f32(value), 2) };
                assert_eq!(all_finite(&row, &shape, Some(1)).unwrap(), expected);
            }
        });
    }

    #[test]
    fn core_ml_arrays_store_mask_write_and_logit_values() {
        if !crate::available() {
            return;
        }
        objc2::rc::autoreleasepool(|_| {
            let policy = InputPolicy::new("write", None).unwrap();
            let mask = TensorSpec::new("mask".into(), "mask", "fp16", vec![1, 1, 2, 5]).unwrap();
            let write = TensorSpec::new("write".into(), "write", "fp16", vec![1, 1, 5, 2]).unwrap();
            Buffer::check(&mask, 2, 5, &policy).unwrap();
            Buffer::check(&write, 2, 5, &policy).unwrap();
            let mask = Buffer::new(&mask).unwrap();
            let write = Buffer::new(&write).unwrap();
            mask.fill(&[3, 4], 2, &policy).unwrap();
            write.fill(&[3, 4], 2, &policy).unwrap();
            let read = |buf: &Buffer, n| {
                // SAFETY: These indices are in the arrays of ten elements allocated above.
                (0..n)
                    .map(|i| unsafe { buf.array.objectAtIndexedSubscript(i).as_f32() })
                    .collect::<Vec<_>>()
            };
            assert_eq!(
                read(&mask, 10),
                [
                    0.0, 0.0, 0.0, -10000.0, -10000.0, 0.0, 0.0, 0.0, 0.0, -10000.0
                ]
            );
            assert_eq!(
                read(&write, 10),
                [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
            );

            let logits = array(&[1, 4], DType::Float16).unwrap();
            for (i, value) in [0.0, 2.0, 2.0, -1.0].into_iter().enumerate() {
                // SAFETY: This thread owns the four-element array and the index is in range.
                unsafe {
                    logits.setObject_atIndexedSubscript(&NSNumber::new_f32(value), i as isize)
                };
            }
            assert_eq!(cpu_argmax(&logits, &[1, 4]).unwrap(), 1);
        });
    }
}
