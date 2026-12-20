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
// Modified for Embuddies: Rust/no_std port from MuJoCo 3.3.1,
// engine_util_spatial.c and engine_core_constraint.c. Fixed-size arrays,
// world angular velocity, shared CPU / PTX code. See THIRD_PARTY.md.
type Q = [f64; 4];
fn conjugate([w, x, y, z]: Q) -> Q {
    [w, -x, -y, -z]
}
fn product([a, b, c, d]: Q, [e, f, g, h]: Q) -> Q {
    [
        a * e - b * f - c * g - d * h,
        a * f + b * e + c * h - d * g,
        a * g - b * h + c * e + d * f,
        a * h + b * g - c * f + d * e,
    ]
}
// mj_instantiateEquality: error vector and its exact differential
// with respect to the relative world angular velocity.
fn weld_axes(a: Q, b: Q, rel: Q) -> (V, R) {
    let left = conjugate(b);
    let right = product(a, rel);
    let vector = |q: Q| [q[1], q[2], q[3]];
    let residual = vector(product(left, right));
    let columns =
        ID.map(|[x, y, z]| mul(vector(product(product(left, [0., x, y, z]), right)), 0.5));
    (residual, ID.map(|axis| columns.map(|col| dot(col, axis))))
}
fn polynomial(x: f64, c: [f64; 5]) -> (f64, f64) {
    let y = c[0] + c[1] * x + c[2] * x * x + c[3] * x * x * x + c[4] * x * x * x * x;
    (
        y,
        c[1] + 2. * c[2] * x + 3. * c[3] * x * x + 4. * c[4] * x * x * x,
    )
}
// getimpedance, specialized to the default quadratic midpoint spline.
// The edge regularizer uses the pyramidal KBIP adjustment for condim=3.
fn impedance(depth: f64) -> f64 {
    let x = (depth.abs() / 0.001).min(1.);
    let y = if x <= 0.5 {
        2. * x * x
    } else {
        1. - 2. * (1. - x) * (1. - x)
    };
    0.9 + 0.05 * y
}
fn pyramid_r(mu: f64, inv: f64, imp: f64, impratio: f64) -> f64 {
    let r = ((1. - imp) * ((1. + mu * mu) * inv) / imp).max(1e-15);
    2. * mu * mu * r / impratio
}
