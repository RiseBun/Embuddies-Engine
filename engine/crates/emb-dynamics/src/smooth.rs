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
// Modified Rust adaptation of mj_crb and mj_rne (engine_core_smooth.c).
// Each node uses world axes at its own pivot. This avoids cancellation
// between large world-origin inertia terms on translated robots.
#[cfg(target_arch = "nvptx64")]
const TREE_CAP: usize = GPU_LIMIT;
#[cfg(not(target_arch = "nvptx64"))]
const TREE_CAP: usize = 64;

#[derive(Clone, Copy, Default)]
struct TreeForce {
    linear: V,
    moment: V,
}
impl TreeForce {
    fn shift(&mut self, d: V) {
        self.moment = add(self.moment, cross(d, self.linear));
    }
    fn merge(&mut self, x: Self) {
        self.linear = add(self.linear, x.linear);
        self.moment = add(self.moment, x.moment);
    }
    fn project(self, l: &Link, t: Frame) -> f64 {
        dot(t.axis, if l.slide { self.linear } else { self.moment })
    }
    fn body(l: &Link, t: Frame, gravity: V) -> Self {
        let c = rotate(t.r, l.com);
        let linear = mul(add(t.at(c), mul(gravity, l.gravcomp)), l.mass);
        let inertia = |v| rotate(t.r, rotate(l.inertia, t.r.map(|e| dot(e, v))));
        let moment = add(
            cross(c, linear),
            add(inertia(t.alpha), cross(t.w, inertia(t.w))),
        );
        Self { linear, moment }
    }
}

#[derive(Clone, Copy, Default)]
struct Composite {
    mass: f64,
    first: V,
    tensor: R,
}
impl Composite {
    // Translate a spatial inertia. first is the child's mass-weighted COM
    // measured from the child pivot before translation.
    fn accumulate(&mut self, child: Self, d: V) {
        let first = add(child.first, mul(d, child.mass));
        self.mass += child.mass;
        self.first = add(self.first, first);
        for (k, e) in ID.into_iter().enumerate() {
            let shift = add(cross(d, cross(e, first)), cross(child.first, cross(e, d)));
            self.tensor[k] = add(self.tensor[k], add(child.tensor[k], shift));
        }
    }
    fn column(self, l: &Link, t: Frame) -> TreeForce {
        if l.slide {
            TreeForce {
                linear: mul(t.axis, self.mass),
                moment: cross(self.first, t.axis),
            }
        } else {
            TreeForce {
                linear: cross(t.axis, self.first),
                moment: rotate(self.tensor, t.axis),
            }
        }
    }
}

impl Equations<'_> {
    fn assemble(&self, q: &[f64], v: &[f64], f: &mut [Frame], m: &mut [f64], b: &mut [f64]) {
        let n = self.links.len();
        self.frames(q, v, f);
        m.fill(0.);
        let mut tree = [Composite::default(); TREE_CAP];
        let mut force = [TreeForce::default(); TREE_CAP];
        for i in (0..n).rev() {
            let l = &self.links[i];
            let t = f[i];
            let c = rotate(t.r, l.com);
            let tensor = ID.map(|a| rotate(t.r, rotate(l.inertia, t.r.map(|e| dot(e, a)))));
            tree[i].accumulate(
                Composite {
                    mass: l.mass,
                    first: [0.; 3],
                    tensor,
                },
                c,
            );
            force[i].merge(TreeForce::body(l, t, self.gravity));
            b[i] = -force[i].project(l, t);
            let mut column = tree[i].column(l, t);
            let mut j = i;
            loop {
                m[self.pattern.index(i, j)] = column.project(&self.links[j], f[j]);
                let Some(parent) = self.links[j].parent else {
                    break;
                };
                column.shift(sub(f[j].p, f[parent].p));
                j = parent;
            }
            m[self.pattern.diagonal(i)] += l.armature;
            if let Some(p) = l.parent {
                let d = sub(t.p, f[p].p);
                let child = tree[i];
                tree[p].accumulate(child, d);
                let mut w = force[i];
                w.shift(d);
                force[p].merge(w);
            }
        }
        for row in Cables(self.tendons) {
            if row[5] != 0. {
                let x = CableEval::measure(row, q, v, self.links, f);
                self.outer(m, &x.j, row[5]);
                let bias = row[5] * CableEval::curvature(row, v, self.links, f, self.gravity);
                for i in 0..n {
                    b[i] -= x.j[i] * bias;
                }
            }
        }
    }

    // Direct inverse dynamics. No dense mass matrix needed for torque queries.
    #[cfg(not(target_arch = "nvptx64"))]
    fn inverse_tree(&self, q: &[f64], v: &[f64], acc: &[f64], f: &mut [Frame]) -> Vec<f64> {
        self.frames(q, v, f);
        let n = self.links.len();
        let mut force = vec![TreeForce::default(); n];
        let mut tau = vec![0.; n];
        // frames() already propagated the velocity-dependent terms. Add
        // only the incremental spatial acceleration from prescribed qdd.
        let mut delta = vec![([0.; 3], [0.; 3]); n];
        for (i, l) in self.links.iter().enumerate() {
            let mut a = [0.; 3];
            let mut alpha = [0.; 3];
            if let Some(p) = l.parent {
                alpha = delta[p].1;
                a = add(delta[p].0, cross(alpha, sub(f[i].p, f[p].p)));
            }
            let contribution = mul(f[i].axis, acc[i]);
            if l.slide {
                a = add(a, contribution)
            } else {
                alpha = add(alpha, contribution)
            }
            delta[i] = (a, alpha);
            f[i].a = add(f[i].a, a);
            f[i].alpha = add(f[i].alpha, alpha);
            force[i] = TreeForce::body(l, f[i], self.gravity);
        }
        for i in (0..n).rev() {
            let l = &self.links[i];
            tau[i] = force[i].project(l, f[i]) + l.armature * acc[i];
            if let Some(p) = l.parent {
                let mut child = force[i];
                child.shift(sub(f[i].p, f[p].p));
                force[p].merge(child);
            }
        }
        for row in Cables(self.tendons) {
            if row[5] == 0. {
                continue;
            }
            let j = CableEval::measure(row, q, v, self.links, f).j;
            let bias = row[5] * CableEval::curvature(row, v, self.links, f, self.gravity);
            for i in 0..n {
                tau[i] += j[i] * bias;
                for k in 0..n {
                    if self.pattern.has(i, k) {
                        tau[i] += row[5] * j[i] * j[k] * acc[k];
                    }
                }
            }
        }
        tau
    }
}

// Port of mj_factorI / mj_solveLD. Dense companion for small inertias,
// task-space solves and the Schur complement. Eliminating
// leaves first preserves zeros between independent subtrees.
// A = L^T D L, where L has implicit unit diagonal.
fn factor_ld(m: &mut [f64], n: usize) -> Result<(), &'static str> {
    for k in (0..n).rev() {
        let d = m[k * n + k];
        if d <= 0. || !d.is_finite() {
            return Err("singular mass matrix");
        }
        for i in (0..k).rev() {
            let a = m[k * n + i];
            if a == 0. {
                continue;
            }
            let l = a / d;
            for j in 0..=i {
                m[i * n + j] -= l * m[k * n + j];
            }
            m[k * n + i] = l;
        }
    }
    Ok(())
}
fn ld_solve(m: &[f64], x: &mut [f64], n: usize) {
    for i in (1..n).rev() {
        if x[i] != 0. {
            for j in 0..i {
                x[j] -= m[i * n + j] * x[i];
            }
        }
    }
    for i in 0..n {
        x[i] /= m[i * n + i];
        for j in 0..i {
            x[i] -= m[i * n + j] * x[j];
        }
    }
}
fn solve(m: &mut [f64], b: &mut [f64], n: usize) -> Result<(), &'static str> {
    factor_ld(m, n)?;
    ld_solve(m, b, n);
    Ok(())
}
