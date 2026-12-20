//! A transformer larger than the card: some of its blocks' weights kept in the machine's memory and copied onto the
//! card as their calls come, each beside the blocks before it (`Gpu::load_streamed`). The blocks so kept are spread
//! through the model, so that each copy has the time of the blocks between two of them to arrive; the others stay
//! on the card. Each pass reads the kept blocks across the bus once: on a card that holds most of the model, a few
//! blocks' copies hidden behind the rest's work.

use anyhow::{Result, ensure};
use diffuse_spirv::plan::{Kind, Plan};

/// Each block's weights (the plan's buffers of weights and packed weights whose name holds `{marker}{n}.`), by block
/// number, in the plan's order.
pub fn blocks(plan: &Plan, marker: &str) -> Vec<Vec<usize>> {
    let mut by: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
    for (i, space) in plan.buffers.iter().enumerate() {
        if !matches!(space.kind, Kind::Weight | Kind::Input) {
            continue;
        }
        let Some(at) = space.name.find(marker) else { continue };
        let rest = &space.name[at + marker.len()..];
        let digits = rest.chars().take_while(char::is_ascii_digit).count();
        if digits > 0 && rest[digits..].starts_with('.') {
            by.entry(rest[..digits].parse().expect("digits")).or_default().push(i);
        }
    }
    by.into_values().collect()
}

/// The blocks to keep in the machine's memory so that the rest of the plan, with the two slots they are copied
/// into, fits `budget` bytes: none where the plan fits; else the fewest that do, spread evenly through the model.
pub fn choose(plan: &Plan, marker: &str, budget: u64) -> Result<Vec<Vec<usize>>> {
    let total = crate::parts::bytes(plan);
    if total <= budget {
        return Ok(Vec::new());
    }
    let all = blocks(plan, marker);
    ensure!(!all.is_empty(), "the plan holds {} MB, more than the card's {} MB, and no blocks to stream", total >> 20, budget >> 20);
    ensure!(all.iter().all(|b| b.len() == all[0].len()), "the blocks hold different numbers of weights");
    let bytes = |block: &[usize]| block.iter().map(|&b| plan.buffers[b].bytes).sum::<u64>();
    let slot: u64 = (0..all[0].len()).map(|j| all.iter().map(|b| plan.buffers[b[j]].bytes).max().unwrap_or(0)).sum();
    let n = all.len();
    for k in 1..=n {
        let chosen: Vec<usize> = (0..k).map(|i| (2 * i + 1) * n / (2 * k)).collect();
        let kept: u64 = chosen.iter().map(|&c| bytes(&all[c])).sum();
        if total - kept + 2 * slot <= budget {
            return Ok(chosen.into_iter().map(|c| all[c].clone()).collect());
        }
    }
    let rest = total - all.iter().map(|b| bytes(b)).sum::<u64>() + 2 * slot;
    anyhow::bail!(
        "the plan holds {} MB; with every block in the machine's memory, {} MB, more than the card's {} MB",
        total >> 20,
        rest >> 20,
        budget >> 20
    )
}
