//! Joint-space curriculum. Feasibility is a sampled kinematic screen with
//! free objects held at reset, not a certificate of dynamic reachability.
use super::{Layout, R};
use emb_agent::curriculum::Reset;
use emb_world::scene::Scene;
const SAMPLES: usize = 32;
const ATTEMPTS: usize = 128;

#[derive(Default, Debug, Clone, Copy)]
pub struct Screen {
    pub tested: usize,
    pub blocked: usize,
    pub endpoint_overlap: usize,
    pub replacements: usize,
    pub attempts: usize,
}
fn draw(mut key: u64) -> f64 {
    key = key.wrapping_add(0x9e3779b97f4a7c15);
    key = (key ^ (key >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    key = (key ^ (key >> 27)).wrapping_mul(0x94d049bb133111eb);
    ((key ^ (key >> 31)) >> 11) as f64 / 9007199254740992.
}
/// Keep clear proposals from the original curriculum. On obstruction,
/// resample a whole joint vector around home. Never drop or duplicate lanes.
pub(super) fn screen(
    scenes: &[Scene],
    layout: &Layout,
    reset: &mut Reset,
    seed: u64,
    round: u32,
    levels: &[u8],
    replace: bool,
) -> R<Screen> {
    let mut stats = Screen::default();
    let mut probes: Vec<_> = scenes
        .iter()
        .map(|s| (s.world.clone(), s.world.initial_penetration() + 1e-8))
        .collect();
    for (lane, goal) in reset.goals.iter_mut().enumerate() {
        let group = lane % scenes.len();
        let home = &scenes[group].world.state.q;
        let (probe, tolerance) = &mut probes[group];
        let mut clear = |candidate: &[f32]| {
            // End point first. Testing only the final pose misses links that
            // finish on the opposite side of one another.
            for k in (1..=SAMPLES).rev() {
                for (i, &[lo, hi]) in layout.limits.iter().enumerate() {
                    let target = (lo + hi) * 0.5 + f64::from(candidate[i]) * (hi - lo) * 0.5;
                    probe.state.q[i] = home[i] + (target - home[i]) * (k as f64 / SAMPLES as f64);
                }
                if probe.initial_penetration() > *tolerance {
                    return Some(k);
                }
            }
            None
        };
        stats.tested += 1;
        let Some(k) = clear(goal) else {
            continue;
        };
        stats.blocked += 1;
        stats.endpoint_overlap += (k == SAMPLES) as usize;
        if !replace {
            continue;
        }
        let level = f64::from(levels[group]) / 8.;
        let radius = 0.3 + 1.1 * level;
        let base = seed.wrapping_add(((round as u64) << 32) | ((lane as u64) << 16));
        let mut accepted = false;
        for attempt in 0..ATTEMPTS {
            stats.attempts += 1;
            for (j, &[lo, hi]) in layout.limits.iter().enumerate() {
                let center = (2. * home[j] - lo - hi) / (hi - lo);
                let lower = (center - radius).max(-1.);
                let upper = (center + radius).min(1.);
                let u = draw(base.wrapping_add(((attempt as u64) << 8) | j as u64));
                goal[j] = (lower + u * (upper - lower)) as f32;
            }
            if clear(goal).is_none() {
                accepted = true;
                break;
            }
        }
        if !accepted {
            return Err(format!(
                "no clear joint path for lane {lane} after {ATTEMPTS} proposals"
            ));
        }
        stats.replacements += 1;
    }
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use emb_agent::curriculum::Curriculum;

    #[test]
    fn resampling_is_deterministic_and_keeps_clear_lanes() {
        let scene =
            emb_world::scene::compile(include_bytes!("../../../../../examples/transfer.json"))
                .unwrap();
        let layout = Layout::read(&scene).unwrap();
        let initial = scene.world.state.q.clone();
        let scenes = std::slice::from_ref(&scene);
        let draw = || Curriculum::new(32, 3, 1, 10007).unwrap().stress();
        let mut a = draw();
        let mut b = draw();
        let original = draw();
        let stats = screen(scenes, &layout, &mut a, 7, u32::MAX, &[8], false).unwrap();
        assert_eq!(a, original);
        assert!(stats.blocked > stats.endpoint_overlap && stats.blocked < 32);
        let changed = screen(scenes, &layout, &mut a, 7, u32::MAX, &[8], true).unwrap();
        assert_eq!(changed.replacements, stats.blocked);
        assert_eq!(
            a.goals
                .iter()
                .zip(&original.goals)
                .filter(|(x, y)| x != y)
                .count(),
            stats.blocked
        );
        assert_eq!(a.biases, original.biases);
        assert_eq!(a.gains, original.gains);
        screen(scenes, &layout, &mut b, 7, u32::MAX, &[8], true).unwrap();
        assert_eq!(a, b);
        assert_eq!(
            screen(scenes, &layout, &mut b, 7, u32::MAX, &[8], false)
                .unwrap()
                .blocked,
            0
        );
        assert_eq!(initial, scene.world.state.q);
    }
}
