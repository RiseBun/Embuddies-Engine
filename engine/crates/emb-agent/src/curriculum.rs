//! Deterministic fixed-horizon reach curriculum. Worlds are assigned to
//! mechanism groups round-robin, in the same order as the rollout batch.
#[derive(Debug, PartialEq)]
pub struct Reset {
    pub goals: Vec<Vec<f32>>,
    pub gains: Vec<Vec<f32>>,
    pub biases: Vec<Vec<f32>>,
}
pub struct Curriculum {
    worlds: usize,
    dof: usize,
    seed: u64,
    levels: Vec<u8>,
    episode: u32,
    pending: bool,
}
/// Stateless SplitMix64 draws. Separate streams for goals and drive errors.
fn signed(seed: u64, key: u64) -> f32 {
    let mut x = seed.wrapping_add(key.wrapping_mul(0x9e3779b97f4a7c15));
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    (((x ^ (x >> 31)) >> 40) as f32) * (1. / 8388608.) - 1.
}
impl Curriculum {
    pub fn new(worlds: usize, dof: usize, groups: usize, seed: u64) -> Result<Self, &'static str> {
        if !(1..=4096).contains(&worlds)
            || !(1..=64).contains(&dof)
            || !(1..=worlds).contains(&groups)
        {
            return Err("invalid task dimensions");
        }
        Ok(Self {
            worlds,
            dof,
            levels: vec![0; groups],
            seed,
            episode: 0,
            pending: false,
        })
    }
    pub fn levels(&self) -> Vec<u8> {
        self.levels.clone()
    }
    fn draw(&self, stress: bool) -> Reset {
        let mut batch = Reset {
            goals: vec![],
            gains: vec![],
            biases: vec![],
        };
        let round = if stress { u32::MAX } else { self.episode };
        for w in 0..self.worlds {
            let level = if stress {
                1.
            } else {
                self.levels[w % self.levels.len()] as f32 / 8.
            };
            let mut goal = vec![];
            let mut gain = vec![];
            let mut bias = vec![];
            for j in 0..self.dof {
                let key = (u64::from(round) << 32) | ((w as u64) << 10) | ((j as u64) << 3);
                let range = 0.3 + 0.4 * level;
                goal.push(range * signed(self.seed, key + 1));
                gain.push(1. + 0.1 * level * signed(self.seed, key + 2));
                bias.push(0.025 * level * signed(self.seed, key + 3));
            }
            batch.goals.push(goal);
            batch.gains.push(gain);
            batch.biases.push(bias);
        }
        batch
    }
    pub fn stress(&self) -> Reset {
        self.draw(true)
    }
    pub fn begin(&mut self) -> Result<Reset, &'static str> {
        if self.pending || self.episode == u32::MAX {
            return Err("round unavailable");
        }
        self.pending = true;
        Ok(self.draw(false))
    }
    /// Time-major final five success masks. Results are committed together.
    pub fn finish(&mut self, tail: &[u8]) -> Result<Vec<usize>, &'static str> {
        if !self.pending || tail.len() != 5 * self.worlds || tail.iter().any(|&b| b > 1) {
            return Err("expected five boolean rows for an active round");
        }
        let groups = self.levels.len();
        let mut wins = vec![0; groups];
        for w in 0..self.worlds {
            if tail.chunks_exact(self.worlds).all(|row| row[w] == 1) {
                wins[w % groups] += 1
            }
        }
        for (g, level) in self.levels.iter_mut().enumerate() {
            let n = (self.worlds - g).div_ceil(groups);
            if wins[g] * 5 >= 4 * n {
                *level = (*level + 1).min(8)
            } else if wins[g] * 5 < 2 * n {
                *level = level.saturating_sub(1)
            }
        }
        self.episode += 1;
        self.pending = false;
        Ok(wins)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn groups_and_hysteresis() {
        let mut c = Curriculum::new(9, 2, 2, 7).unwrap();
        let stress = c.stress();
        assert!(c.finish(&[1; 45]).is_err());
        let first = c.begin().unwrap();
        assert_eq!(first, Curriculum::new(9, 2, 2, 7).unwrap().begin().unwrap());
        assert!(c.begin().is_err());
        assert!(c.finish(&[2; 45]).is_err());
        assert!(c.finish(&[1; 44]).is_err());
        let mut mask = [1; 45];
        mask[0] = 0;
        mask[1] = 0;
        assert_eq!(c.finish(&mask).unwrap(), [4, 3]);
        assert_eq!(c.levels(), [1, 0]);
        assert_ne!(first, c.begin().unwrap());
        c.finish(&[0; 45]).unwrap();
        assert_eq!(c.levels(), [0, 0]);
        for _ in 0..12 {
            c.begin().unwrap();
            c.finish(&[1; 45]).unwrap();
        }
        assert_eq!(c.levels(), [8, 8]);
        assert_eq!(stress, c.stress());
    }
    #[test]
    fn reset_domains() {
        let mut c = Curriculum::new(16, 4, 1, 123).unwrap();
        let b = c.begin().unwrap();
        assert!(b.gains.iter().flatten().all(|x| *x == 1.));
        assert!(b.goals.iter().flatten().all(|x| x.abs() <= 0.3));
        let b = c.stress();
        assert!(b.gains.iter().flatten().all(|x| (0.9..=1.1).contains(x)));
        assert!(b.biases.iter().flatten().all(|x| x.abs() <= 0.025));
        assert_ne!(b.goals[0], b.goals[1]);
    }
}
