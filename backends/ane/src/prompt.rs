// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Phase {
    Prefill,
    Decode,
}

pub(crate) fn cache_index(
    context: usize,
    cache_block: usize,
    prefill: usize,
    phase: Phase,
    pos: usize,
    valid: usize,
) -> Option<usize> {
    let width = if phase == Phase::Prefill { prefill } else { 1 };
    if valid == 0 || valid > width || pos.checked_add(valid)? > context {
        return None;
    }
    if phase == Phase::Prefill
        && (!pos.is_multiple_of(prefill) || pos % cache_block + width > cache_block)
    {
        return None;
    }
    Some(pos / cache_block)
}

pub(crate) fn next_decode_window(cache_block: usize, pos: usize, end: usize) -> Option<usize> {
    let next = pos / cache_block + 1;
    (pos % cache_block > 3 * cache_block / 4 && next * cache_block < end).then_some(next)
}

pub(crate) fn fits_context(context: usize, prompt: usize, max_new: u32) -> bool {
    prompt > 0 && prompt <= context && max_new > 0 && max_new as usize - 1 <= context - prompt
}

pub(crate) fn calls<T>(
    tokens: &[T],
    block: usize,
    partial_prefill: bool,
) -> impl Iterator<Item = (Phase, &[T], usize)> {
    let prefill_len = if partial_prefill {
        tokens.len()
    } else {
        // A legacy prefill doesn't select a token. Preserve its final decode tail.
        tokens.len().saturating_sub(1) / block * block
    };
    let (prefix, tail) = tokens.split_at(prefill_len);
    prefix
        .chunks(block)
        .enumerate()
        .map(move |(i, ids)| (Phase::Prefill, ids, i * block))
        .chain(
            tail.chunks(1)
                .enumerate()
                .map(move |(i, ids)| (Phase::Decode, ids, prefill_len + i)),
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_prefill_schedules_every_prompt_row_once() {
        use Phase::Prefill as P;
        for (n, expected) in [
            (1, vec![(P, 0, 1)]),
            (2, vec![(P, 0, 2)]),
            (60, vec![(P, 0, 60)]),
            (63, vec![(P, 0, 63)]),
            (64, vec![(P, 0, 64)]),
            (65, vec![(P, 0, 64), (P, 64, 1)]),
            (127, vec![(P, 0, 64), (P, 64, 63)]),
            (129, vec![(P, 0, 64), (P, 64, 64), (P, 128, 1)]),
        ] {
            let tokens: Vec<_> = (0..n).collect();
            let found: Vec<_> = calls(&tokens, 64, true)
                .map(|(phase, ids, pos)| {
                    assert_eq!(ids, &tokens[pos..pos + ids.len()]);
                    (phase, pos, ids.len())
                })
                .collect();
            assert_eq!(found, expected);
            assert_eq!(found.last().unwrap().1 + found.last().unwrap().2, n);
        }
    }

    #[test]
    fn legacy_prefill_leaves_a_decode_tail() {
        for n in [1, 2, 60, 63, 64, 65, 127, 129] {
            let ids = vec![1; n];
            let found: Vec<_> = calls(&ids, 64, false).collect();
            let prefill = (n - 1) / 64;
            assert_eq!(found.len(), prefill + n - 64 * prefill);
            assert!(found[..prefill].iter().enumerate().all(|(i, call)| {
                call.0 == Phase::Prefill && call.1.len() == 64 && call.2 == 64 * i
            }));
            assert!(found[prefill..].iter().enumerate().all(|(i, call)| {
                call.0 == Phase::Decode && call.1.len() == 1 && call.2 == 64 * prefill + i
            }));
        }
    }

    #[test]
    fn context_budget_counts_only_valid_prompt_rows() {
        // Non-multiple context forces a padded physical write past its logical end.
        let context = 2047;
        let tokens = vec![1; context - 1];
        let (phase, last, pos) = calls(&tokens, 64, true).last().unwrap();
        assert_eq!((phase, pos, last.len()), (Phase::Prefill, 1984, 62));
        assert!(pos + 64 > context);
        assert_eq!(pos + last.len(), context - 1);
        assert!(fits_context(context, tokens.len(), 2));
        assert!(!fits_context(context, tokens.len(), 3));
        assert!(fits_context(context, context, 1));
        assert!(!fits_context(context, context, 2));
        assert!(!fits_context(context, context + 1, 1));
        assert!(!fits_context(context, context, 0));
        assert!(!fits_context(context, 0, 1));
    }

    #[test]
    fn segmented_dispatch_covers_every_border_and_the_padded_end() {
        for (context, block, prefill) in [(4096, 512, 64), (32, 8, 4)] {
            let index = |phase, pos, valid| cache_index(context, block, prefill, phase, pos, valid);
            for position in 0..context {
                assert_eq!(index(Phase::Decode, position, 1), Some(position / block));
                for valid in 1..=prefill {
                    assert_eq!(
                        index(Phase::Prefill, position, valid),
                        position.is_multiple_of(prefill).then_some(position / block)
                    );
                }
            }
            assert_eq!(index(Phase::Decode, context, 1), None);
            assert_eq!(index(Phase::Decode, block - 1, 2), None);
            assert_eq!(index(Phase::Prefill, block - prefill, 0), None);
            assert_eq!(index(Phase::Prefill, block - prefill, prefill + 1), None);
            assert_eq!(index(Phase::Prefill, context, 1), None);
            assert_eq!(index(Phase::Decode, usize::MAX, 1), None);
        }
    }

    #[test]
    fn lookahead_starts_after_three_quarters_and_respects_the_decode_limit() {
        for cache_block in [8, 512] {
            for index in 0..4 {
                let threshold = index * cache_block + 3 * cache_block / 4;
                let boundary = (index + 1) * cache_block;
                assert_eq!(
                    next_decode_window(cache_block, threshold, boundary + 1),
                    None
                );
                assert_eq!(
                    next_decode_window(cache_block, threshold + 1, boundary),
                    None
                );
                assert_eq!(
                    next_decode_window(cache_block, threshold + 1, boundary + 1),
                    Some(index + 1)
                );
            }
        }
    }
}
