// Copyright 2021 DeepMind Technologies Limited
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Modified Rust adaptation of MuJoCo 3.3.1 mj_factorI and mj_solveLD.
// Rows have implicit column indices via bitsets. A rank query addresses
// a value in the packed lower triangle on both CPU and NVPTX.
#[derive(Clone)]
struct MassPattern {
    columns: [u64; TREE_CAP],
    start: [u16; TREE_CAP],
    words: usize,
}
impl MassPattern {
    fn new(links: &[Link]) -> Self {
        let mut p = Self {
            columns: [0; TREE_CAP],
            start: [0; TREE_CAP],
            words: 0,
        };
        for (i, l) in links.iter().enumerate() {
            p.columns[i] = (1u64 << i) | l.parent.map_or(0, |j| p.columns[j]);
        }
        // Symbolically merge followers before elimination. Their master
        // may be on an unrelated branch. Preserve pre-merge entries for
        // virtual-axis validation and the physical mass query.
        for (i, l) in links.iter().enumerate() {
            if let Some(master) = l.coupled {
                for k in 0..links.len() {
                    if p.has(i, k) && i != k {
                        p.columns[master.max(k)] |= 1u64 << master.min(k);
                    }
                }
            }
        }
        // Each eliminated pivot makes its lower-index neighbours a clique.
        for i in (0..links.len()).rev() {
            let mut cols = p.columns[i] ^ (1u64 << i);
            while cols != 0 {
                let j = 63 - cols.leading_zeros() as usize;
                p.columns[j] |= cols;
                cols ^= 1u64 << j;
            }
        }
        for i in 0..links.len() {
            p.start[i] = p.words as u16;
            p.words += p.columns[i].count_ones() as usize;
        }
        p
    }
    fn has(&self, i: usize, j: usize) -> bool {
        self.columns[i.max(j)] & (1u64 << i.min(j)) != 0
    }
    fn index(&self, i: usize, j: usize) -> usize {
        let row = i.max(j);
        let bit = 1u64 << i.min(j);
        debug_assert!(self.columns[row] & bit != 0);
        self.start[row] as usize + (self.columns[row] & (bit - 1)).count_ones() as usize
    }
    fn diagonal(&self, i: usize) -> usize {
        self.index(i, i)
    }
    fn factor(&self, m: &mut [f64], n: usize) -> Result<(), &'static str> {
        for k in (0..n).rev() {
            let mut slot = self.diagonal(k);
            let d = m[slot];
            if d <= 0. || !d.is_finite() {
                return Err("singular mass matrix");
            }
            let mut cols = self.columns[k] ^ (1u64 << k);
            while cols != 0 {
                let i = 63 - cols.leading_zeros() as usize;
                slot -= 1;
                if m[slot] != 0. {
                    let l = m[slot] / d;
                    let mut prefix = cols;
                    let mut src = self.start[k] as usize;
                    while prefix != 0 {
                        let j = prefix.trailing_zeros() as usize;
                        m[self.index(i, j)] -= l * m[src];
                        src += 1;
                        prefix &= prefix - 1;
                    }
                    m[slot] = l;
                }
                cols ^= 1u64 << i;
            }
        }
        Ok(())
    }
    fn transpose_solve(&self, m: &[f64], x: &mut [f64]) {
        for i in (1..x.len()).rev() {
            if x[i] == 0. {
                continue;
            }
            let mut cursor = self.start[i] as usize;
            let mut mask = self.columns[i] ^ (1u64 << i);
            while mask != 0 {
                x[mask.trailing_zeros() as usize] -= m[cursor] * x[i];
                cursor += 1;
                mask &= mask - 1;
            }
        }
    }
    fn apply(&self, m: &[f64], x: &mut [f64]) {
        self.transpose_solve(m, x);
        for i in 0..x.len() {
            let mut cursor = self.start[i] as usize;
            let mut mask = self.columns[i] ^ (1u64 << i);
            let mut xi = x[i] / m[self.diagonal(i)];
            while mask != 0 {
                xi -= m[cursor] * x[mask.trailing_zeros() as usize];
                cursor += 1;
                mask &= mask - 1;
            }
            x[i] = xi;
        }
    }
}
