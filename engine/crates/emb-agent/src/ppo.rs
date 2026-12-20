//! Fixed-horizon Gaussian PPO for normalized joint tracking.
//! Time-major storage, one complete episode per lane. No autodiff runtime.
const H: usize = 64;
type Result<T> = std::result::Result<T, &'static str>;
fn valid(x: &[f64]) -> bool {
    x.iter().all(|v| v.is_finite())
}

#[derive(Clone)]
struct Rng(u64);
impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        (((x ^ (x >> 31)) >> 12) as f64 + 0.5) / 4503599627370496.
    }
    fn normal(&mut self) -> f64 {
        (-2. * self.uniform().ln()).sqrt() * (std::f64::consts::TAU * self.uniform()).cos()
    }
}

#[derive(Clone)]
struct Net {
    sizes: [usize; 4],
    w: Vec<f64>,
}
struct Pass {
    a: [f64; H],
    b: [f64; H],
    y: [f64; H],
}
fn dense(x: &[f64], w: &[f64], y: &mut [f64], activate: bool) {
    for (row, dst) in w.chunks_exact(x.len() + 1).zip(y) {
        let v = x.iter().zip(row).fold(row[x.len()], |s, (a, b)| s + a * b);
        *dst = if activate { v.tanh() } else { v };
    }
}
fn backward(x: &[f64], w: &[f64], dy: &[f64], dw: &mut [f64], mut dx: Option<&mut [f64]>) {
    let n = x.len() + 1;
    for ((row, g), &delta) in w.chunks_exact(n).zip(dw.chunks_exact_mut(n)).zip(dy) {
        for (s, &v) in g.iter_mut().zip(x) {
            *s += delta * v;
        }
        g[x.len()] += delta;
        if let Some(d) = dx.as_deref_mut() {
            for (s, &v) in d.iter_mut().zip(row) {
                *s += delta * v;
            }
        }
    }
    if let Some(d) = dx {
        for (s, &v) in d.iter_mut().zip(x) {
            *s *= 1. - v * v;
        }
    }
}
impl Net {
    fn new(input: usize, out: usize, rng: &mut Rng) -> Self {
        let sizes = [input, H, H, out];
        let mut w = vec![];
        for pair in sizes.windows(2) {
            let scale = 1. / (pair[0] as f64).sqrt();
            w.extend((0..(pair[0] + 1) * pair[1]).map(|_| (rng.uniform() * 2. - 1.) * scale));
        }
        Self { sizes, w }
    }
    fn run(&self, x: &[f64]) -> Pass {
        let mut p = Pass {
            a: [0.; H],
            b: [0.; H],
            y: [0.; H],
        };
        let offset = (self.sizes[0] + 1) * H;
        dense(x, &self.w[..offset], &mut p.a, true);
        let t = &self.w[offset..];
        dense(&p.a, &t[..(H + 1) * H], &mut p.b, true);
        dense(&p.b, &t[(H + 1) * H..], &mut p.y[..self.sizes[3]], false);
        p
    }
    fn back(&self, x: &[f64], p: &Pass, dy: &[f64], grad: &mut [f64]) {
        let i = (self.sizes[0] + 1) * H;
        let j = i + (H + 1) * H;
        let mut da = [0.; H];
        let mut db = [0.; H];
        backward(&p.b, &self.w[j..], dy, &mut grad[j..], Some(&mut db));
        backward(&p.a, &self.w[i..j], &db, &mut grad[i..j], Some(&mut da));
        backward(x, &self.w[..i], &da, &mut grad[..i], None);
    }
}

#[derive(Clone)]
pub struct Policy(Net, bool);
impl Policy {
    pub fn residual(&self) -> bool {
        self.1
    }
    pub fn with_residual(mut self, residual: bool) -> Self {
        self.1 = residual;
        self
    }
    pub fn dof(&self) -> usize {
        self.0.sizes[3]
    }
    pub fn predict(&self, x: &[f64]) -> Result<Vec<f64>> {
        let n = self.dof();
        if x.is_empty() || x.len() % (3 * n) != 0 || !valid(x) {
            return Err("invalid policy input");
        }
        let mut out = Vec::with_capacity(x.len() / 3);
        for row in x.chunks_exact(3 * n) {
            out.extend(
                self.0.run(row).y[..n]
                    .iter()
                    .enumerate()
                    .map(|(i, v)| emb_dynamics::tracking_command(row[2 * n + i], v.tanh(), self.1)),
            );
        }
        if !valid(&out) {
            return Err("non-finite policy");
        }
        Ok(out)
    }
    pub fn encode(&self) -> Vec<u8> {
        let mut out = if self.1 { b"EMBRSD01" } else { b"EMBPPO01" }.to_vec();
        out.push(self.dof() as u8);
        for w in &self.0.w {
            out.extend(w.to_le_bytes());
        }
        out
    }
    pub fn decode(data: &[u8]) -> Result<Self> {
        let residual = data.starts_with(b"EMBRSD01");
        if (!residual && !data.starts_with(b"EMBPPO01")) || data.len() < 9 {
            return Err("expected EMBPPO01 or EMBRSD01");
        }
        let n = data[8] as usize;
        if !(1..=H).contains(&n) {
            return Err("invalid policy dimensions");
        }
        let mut net = Net::new(n * 3, n, &mut Rng(0));
        if data.len() != 9 + 8 * net.w.len() {
            return Err("invalid policy length");
        }
        for (dst, b) in net.w.iter_mut().zip(data[9..].chunks_exact(8)) {
            *dst = f64::from_le_bytes(b.try_into().unwrap());
        }
        if !valid(&net.w) {
            return Err("invalid policy weights");
        }
        Ok(Self(net, residual))
    }
}

#[derive(Clone)]
struct Optim {
    m: Vec<f64>,
    v: Vec<f64>,
    step: i32,
}
impl Optim {
    fn new(len: usize) -> Self {
        Self {
            m: vec![0.; len],
            v: vec![0.; len],
            step: 0,
        }
    }
    fn apply(&mut self, net: &mut Net, g: &[f64], lr: f64, scale: f64) {
        self.step += 1;
        let a = 1. - 0.9_f64.powi(self.step);
        let b = 1. - 0.999_f64.powi(self.step);
        for i in 0..g.len() {
            let x = g[i] * scale;
            self.m[i] = 0.9 * self.m[i] + 0.1 * x;
            self.v[i] = 0.999 * self.v[i] + 0.001 * x * x;
            net.w[i] -= lr * (self.m[i] / a) / ((self.v[i] / b).sqrt() + 1e-8);
        }
    }
}

fn advantages(rewards: &[f64], values: &[f64], lanes: usize) -> (Vec<f64>, Vec<f64>) {
    let n = rewards.len();
    let mut adv = vec![0.; n];
    let mut returns = vec![0.; n];
    for i in (0..n).rev() {
        let j = i + lanes;
        let tail = if j < n {
            0.97 * values[j] + 0.97 * 0.95 * adv[j]
        } else {
            0.
        };
        adv[i] = rewards[i] - values[i] + tail;
        returns[i] = adv[i] + values[i];
    }
    let mean = adv.iter().sum::<f64>() / n as f64;
    let std = (adv.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1) as f64).sqrt();
    for x in &mut adv {
        *x = (*x - mean) / (std + 1e-8);
    }
    (adv, returns)
}
fn logp(z: &[f64], mu: &[f64], std: f64) -> f64 {
    // Same variance and tanh transform for both policies: constants cancel.
    -0.5 * z
        .iter()
        .zip(mu)
        .map(|(x, m)| ((x - m) / std).powi(2))
        .sum::<f64>()
}
#[derive(Clone)]
struct Learner {
    actor: Policy,
    critic: Net,
    pi_opt: Optim,
    v_opt: Optim,
    rng: Rng,
}
#[derive(Default)]
struct Buffer {
    obs: Vec<f64>,
    z: Vec<f64>,
    old: Vec<f64>,
    values: Vec<f64>,
    rewards: Vec<f64>,
    std: f64,
}
pub struct Ppo {
    learner: Learner,
    buf: Buffer,
    worlds: usize,
    len: usize,
}
impl Ppo {
    pub fn new(dof: usize, worlds: usize, horizon: usize, seed: u64) -> Result<Self> {
        if !(1..=H).contains(&dof)
            || !(1..=4096).contains(&worlds)
            || !(2..=1024).contains(&horizon)
            || worlds * horizon * dof > 4_194_304
        {
            return Err("invalid PPO dimensions or rollout budget");
        }
        let mut rng = Rng(seed);
        let actor = Policy(Net::new(3 * dof, dof, &mut rng), false);
        let critic = Net::new(3 * dof, 1, &mut rng);
        let pi_opt = Optim::new(actor.0.w.len());
        let v_opt = Optim::new(critic.w.len());
        Ok(Self {
            learner: Learner {
                actor,
                critic,
                pi_opt,
                v_opt,
                rng,
            },
            buf: Buffer::default(),
            worlds,
            len: worlds * horizon,
        })
    }
    pub(crate) fn ready(&self, n: usize, d: usize, h: usize) -> bool {
        self.worlds == n && self.policy().dof() == d && self.len == n * h && self.buf.old.is_empty()
    }
    /// On failure the caller resets the simulator. Preserve the trainer RNG for a retry.
    pub fn rollout(
        &mut self,
        task: &crate::tracking::Task,
        b: &mut dyn crate::tracking::Batch,
        std: f64,
    ) -> std::result::Result<crate::tracking::Summary, String> {
        if !self.buf.old.is_empty() {
            return Err("partial rollout".into());
        }
        let rng = self.learner.rng.clone();
        let result = task.execute(b, crate::tracking::Controller::Train(self, std));
        if result.is_err() {
            self.buf = Buffer::default();
            self.learner.rng = rng;
        }
        result
    }
    /// A residual trainer begins with exact direct servo commands.
    pub fn new_tracking(
        dof: usize,
        worlds: usize,
        horizon: usize,
        seed: u64,
        residual: bool,
    ) -> Result<Self> {
        let mut trainer = Self::new(dof, worlds, horizon, seed)?;
        if residual {
            let actor = &mut trainer.learner.actor;
            let offset = actor.0.w.len() - (H + 1) * dof;
            actor.0.w[offset..].fill(0.);
            actor.1 = true;
        }
        Ok(trainer)
    }
    pub fn policy(&self) -> &Policy {
        &self.learner.actor
    }
    pub fn critic_weights(&self) -> &[f64] {
        &self.learner.critic.w
    }
    pub fn act(&mut self, x: &[f64], std: f64) -> Result<Vec<f64>> {
        let d = self.policy().dof();
        let b = &mut self.buf;
        if x.len() != self.worlds * 3 * d
            || !valid(x)
            || !(1e-4..=10.).contains(&std)
            || b.old.len() != b.rewards.len()
            || b.old.len() >= self.len
            || (!b.old.is_empty() && std != b.std)
        {
            return Err("invalid or out-of-order PPO step");
        }
        b.std = std;
        b.obs.extend(x);
        let mut out = Vec::with_capacity(self.worlds * d);
        for row in x.chunks_exact(3 * d) {
            let p = self.learner.actor.0.run(row);
            let z = &mut [0.; H][..d];
            for (v, m) in z.iter_mut().zip(p.y) {
                *v = m + std * self.learner.rng.normal();
            }
            b.z.extend_from_slice(z);
            b.old.push(logp(z, &p.y, std));
            b.values.push(self.learner.critic.run(row).y[0]);
            out.extend(z.iter().enumerate().map(|(i, v)| {
                emb_dynamics::tracking_command(row[2 * d + i], v.tanh(), self.learner.actor.1)
            }));
        }
        Ok(out)
    }
    pub fn reward(&mut self, r: &[f64]) -> Result<()> {
        if self.buf.old.len() != self.buf.rewards.len() + self.worlds
            || r.len() != self.worlds
            || !valid(r)
        {
            return Err("invalid or unexpected PPO reward");
        }
        self.buf.rewards.extend(r);
        Ok(())
    }
    pub fn update(&mut self, lr: f64) -> Result<[f64; 4]> {
        if self.buf.rewards.len() != self.len || !(1e-8..=0.1).contains(&lr) {
            return Err("incomplete rollout or invalid learning rate");
        }
        // Keep weights and optimizer state intact if any minibatch diverges.
        let mut next = self.learner.clone();
        let stats = next.optimize(&self.buf, self.worlds, lr)?;
        self.learner = next;
        self.buf = Buffer::default();
        Ok(stats)
    }
}
impl Learner {
    fn optimize(&mut self, b: &Buffer, lanes: usize, lr: f64) -> Result<[f64; 4]> {
        let n = b.old.len();
        let d = self.actor.dof();
        let (adv, returns) = advantages(&b.rewards, &b.values, lanes);
        let mut order: Vec<_> = (0..n).collect();
        let mut g = vec![0.; self.actor.0.w.len()];
        let mut h = vec![0.; self.critic.w.len()];
        let mut stats = [0.; 4];
        for _ in 0..4 {
            for i in (1..n).rev() {
                let j = (self.rng.uniform() * (i + 1) as f64) as usize;
                order.swap(i, j);
            }
            for batch in order.chunks(256.max(2 * lanes)) {
                g.fill(0.);
                h.fill(0.);
                for &i in batch {
                    let x = &b.obs[i * 3 * d..(i + 1) * 3 * d];
                    let z = &b.z[i * d..(i + 1) * d];
                    let p = self.actor.0.run(x);
                    let v = self.critic.run(x);
                    let delta = logp(z, &p.y, b.std) - b.old[i];
                    let ratio = delta.exp();
                    let clipped = ratio.clamp(0.8, 1.2);
                    let obj = ratio * adv[i];
                    let bound = clipped * adv[i];
                    let err = v.y[0] - returns[i];
                    stats[0] -= obj.min(bound);
                    stats[1] += 0.5 * err * err;
                    stats[2] += ratio - 1. - delta;
                    stats[3] += f64::from(ratio != clipped);
                    if obj <= bound {
                        let mut grad = [0.; H];
                        for j in 0..d {
                            grad[j] = obj * (p.y[j] - z[j]) / (b.std * b.std);
                        }
                        self.actor.0.back(x, &p, &grad[..d], &mut g);
                    }
                    self.critic.back(x, &v, &[err], &mut h);
                }
                let m = batch.len() as f64;
                let norm = g.iter().chain(&h).map(|v| v * v).sum::<f64>().sqrt() / m;
                if !norm.is_finite() || !valid(&stats) {
                    return Err("non-finite PPO gradients");
                }
                let scale = (0.5 / (norm + 1e-6)).min(1.) / m;
                self.pi_opt.apply(&mut self.actor.0, &g, lr, scale);
                self.v_opt.apply(&mut self.critic, &h, lr, scale);
            }
        }
        Ok(stats.map(|x| x / (4 * n) as f64))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn independent_returns() {
        let (a, r) = advantages(&[1., -1., 2., -2.], &[0., 0., 1., -1.], 2);
        assert_eq!(r[2..], [2., -2.]);
        assert!((r[0] - 2.8915).abs() < 1e-12);
        assert_eq!(a[0], -a[1]);
    }
    #[test]
    fn gradients() {
        let mut net = Net::new(6, 2, &mut Rng(2));
        let x = [0.4; 6];
        let p = net.run(&x);
        let mut grad = vec![0.; net.w.len()];
        net.back(&x, &p, &[1., -0.4], &mut grad);
        for i in (0..grad.len()).step_by(17) {
            let f = |p: Pass| p.y[0] - 0.4 * p.y[1];
            let saved = net.w[i];
            net.w[i] = saved + 1e-6;
            let hi = f(net.run(&x));
            net.w[i] = saved - 1e-6;
            let lo = f(net.run(&x));
            net.w[i] = saved;
            assert!(((hi - lo) / 2e-6 - grad[i]).abs() < 1e-7);
        }
    }
    #[test]
    fn reject_partial_and_divergent() {
        let mut p = Ppo::new(2, 2, 2, 42).unwrap();
        let initial = p.policy().encode();
        assert!(p.update(0.001).is_err());
        for _ in 0..2 {
            p.act(&[0.; 12], 0.2).unwrap();
            assert!(p.act(&[0.; 12], 0.2).is_err());
            assert!(p.reward(&[f64::NAN, 0.]).is_err());
            p.reward(&[f64::MAX, 0.]).unwrap();
        }
        assert!(p.update(0.001).is_err());
        assert_eq!(p.policy().encode(), initial);
        assert!(Policy::decode(&initial[..initial.len() - 1]).is_err());
    }
}

// Dense layers are transposed once per rollout so adjacent CUDA lanes read
// adjacent weights. Each input column is followed eventually by the bias column.
fn pack_net(out: &mut Vec<f64>, net: &Net) {
    let mut offset = 0;
    for pair in net.sizes.windows(2) {
        let (m, n) = (1 + pair[0], pair[1]);
        for k in 0..m {
            for j in 0..n {
                out.push(net.w[offset + j * m + k]);
            }
        }
        offset += m * n;
    }
}

/// Temporary sampling state. Discarding this value leaves the trainer untouched.
pub struct DeviceRollout<'a> {
    pub residual: bool,
    trainer: Option<&'a mut Ppo>,
    rng: Rng,
    std: f64,
    d: usize,
    n: usize,
    h: usize,
    params: Vec<f64>,
}
impl<'a> DeviceRollout<'a> {
    pub fn prepare(
        c: crate::tracking::Controller<'a>,
        task: &crate::tracking::Task,
        n: usize,
        d: usize,
    ) -> Result<Self> {
        task.validate(n, d)?;
        if d > 12 {
            return Err("CUDA tracking supports up to 12 joints");
        }
        let h = task.horizon;
        let mut params = Vec::new();
        let residual = match &c {
            crate::tracking::Controller::Train(p, _) => p.policy().residual(),
            crate::tracking::Controller::Eval(p) => p.residual(),
        };
        let (trainer, mut rng, std) = match c {
            crate::tracking::Controller::Train(p, std) => {
                if !p.ready(n, d, h) || !(1e-4..=10.).contains(&std) {
                    return Err("invalid CUDA trainer or noise");
                }
                pack_net(&mut params, &p.learner.actor.0);
                pack_net(&mut params, &p.learner.critic);
                let rng = p.learner.rng.clone();
                (Some(p), rng, std)
            }
            crate::tracking::Controller::Eval(p) => {
                if p.dof() != d {
                    return Err("policy shape");
                }
                pack_net(&mut params, &p.0);
                (None, Rng(0), 0.)
            }
        };
        params.extend_from_slice(&task.center);
        params.extend_from_slice(&task.scale);
        params.extend(task.goals.iter().map(|&x| x as f64));
        if let Some((gain, bias)) = &task.drive {
            params.extend_from_slice(gain);
            params.extend_from_slice(bias);
        } else {
            params.resize(params.len() + n * d, 1.);
            params.resize(params.len() + n * d, 0.);
        }
        if trainer.is_some() {
            params.extend((0..n * d * h).map(|_| rng.normal()));
        }
        Ok(Self {
            trainer,
            residual,
            rng,
            std,
            d,
            n,
            h,
            params,
        })
    }
    pub fn params(&self) -> &[f64] {
        &self.params
    }
    pub fn std(&self) -> f64 {
        self.std
    }
    pub fn history_len(&self) -> usize {
        (self.h + 1) * self.n * (5 * self.d + 3)
    }
    pub fn finish(self, history: &[f64]) -> Result<crate::tracking::Summary> {
        if history.len() != self.history_len() || !valid(history) {
            return Err(
                "invalid CUDA rollout: nonfinite policy, unstable state or contact overflow",
            );
        }
        let (n, d, h) = (self.n, self.d, self.h);
        let mut b = Buffer {
            std: self.std,
            ..Default::default()
        };
        let mut summary = crate::tracking::Summary {
            mean_reward: 0.,
            tail: Vec::with_capacity(n * 5),
            positions: Vec::with_capacity(n * d),
        };
        for (i, row) in history.chunks_exact(5 * d + 3).enumerate() {
            let t = i / n;
            if t < h && self.trainer.is_some() {
                let mu = &row[3 * d..4 * d];
                let z = &row[4 * d..5 * d];
                b.obs.extend_from_slice(&row[..3 * d]);
                b.z.extend_from_slice(z);
                let lp = logp(z, mu, self.std);
                if !lp.is_finite() {
                    return Err("nonfinite likelihood");
                }
                b.old.push(lp);
                b.values.push(row[5 * d]);
            }
            if t > 0 {
                let reward = row[5 * d + 1];
                summary.mean_reward += reward / (n * h) as f64;
                if self.trainer.is_some() {
                    b.rewards.push(reward);
                }
            }
            if t > h - 5 {
                summary.tail.push(row[5 * d + 2] as u8);
            }
            if t == h {
                summary.positions.extend_from_slice(&row[..d]);
            }
        }
        if let Some(p) = self.trainer {
            p.buf = b;
            p.learner.rng = self.rng;
        }
        Ok(summary)
    }
}

#[cfg(test)]
mod device_tests {
    use super::*;
    use crate::tracking::{Controller, Task};
    fn task() -> Task {
        Task {
            center: vec![0.],
            scale: vec![1.],
            goals: vec![0.3],
            drive: None,
            steps: 2,
            horizon: 5,
        }
    }
    #[test]
    fn failed_import_does_not_consume_noise() {
        let mut p = Ppo::new(1, 1, 5, 42).unwrap();
        let a = DeviceRollout::prepare(Controller::Train(&mut p, 0.3), &task(), 1, 1).unwrap();
        let input = a.params().to_vec();
        let mut invalid = vec![0.; a.history_len()];
        invalid[3] = f64::NAN;
        assert!(a.finish(&invalid).is_err());
        assert!(p.update(0.003).is_err());
        let retry = DeviceRollout::prepare(Controller::Train(&mut p, 0.3), &task(), 1, 1).unwrap();
        assert_eq!(retry.params(), input);
        assert!(retry.finish(&[0.]).is_err());
    }
    #[test]
    fn reward_alignment_and_tail() {
        let mut p = Ppo::new(1, 1, 5, 42).unwrap();
        let plan = DeviceRollout::prepare(Controller::Train(&mut p, 0.3), &task(), 1, 1).unwrap();
        let mut data = vec![0.; plan.history_len()];
        for (i, row) in data.chunks_exact_mut(8).enumerate() {
            row[0] = i as f64;
            row[6] = -(i as f64);
            row[7] = (i % 2) as f64;
        }
        let r = plan.finish(&data).unwrap();
        assert_eq!(p.buf.rewards, [-1., -2., -3., -4., -5.]);
        assert_eq!(r.tail, [1, 0, 1, 0, 1]);
        assert_eq!(r.positions, [5.]);
        assert_eq!(r.mean_reward, -3.);
        assert_eq!(p.buf.obs.len(), 15);
        assert_eq!(p.buf.obs[12], 4.);
    }
}

// Pack optimizer state and sample order once. The callback writes only into
// staging memory. Do not consume a rollout, shuffle seed or Adam step on errors.
impl Ppo {
    pub fn update_device<F>(&mut self, lr: f64, run: F) -> std::result::Result<[f64; 4], String>
    where
        F: FnOnce(
            &mut [f64],
            usize,
            usize,
            usize,
            usize,
            f64,
            i32,
        ) -> std::result::Result<(), String>,
    {
        let n = self.len;
        let d = self.policy().dof();
        let b = &self.buf;
        if b.rewards.len() != n || b.old.len() != n || !(1e-8..=0.1).contains(&lr) || d > 12 {
            return Err(
                "CUDA update needs a complete rollout, 1-12 joints and valid learning rate".into(),
            );
        }
        let t = &mut self.learner;
        let count = t.actor.0.w.len() + t.critic.w.len();
        let output = 4 + 3 * count;
        let mut data = Vec::with_capacity(output + n * (4 * d + 7));
        data.resize(4, 0.);
        for v in [
            &t.actor.0.w,
            &t.critic.w,
            &t.pi_opt.m,
            &t.v_opt.m,
            &t.pi_opt.v,
            &t.v_opt.v,
            &b.obs,
            &b.z,
            &b.old,
            &b.values,
            &b.rewards,
        ] {
            data.extend_from_slice(v);
        }
        let mut rng = t.rng.clone();
        let mut order: Vec<_> = (0..n).collect();
        for _ in 0..4 {
            for i in (1..n).rev() {
                let j = (rng.uniform() * (i + 1) as f64) as usize;
                order.swap(i, j);
            }
            data.extend(order.iter().map(|&i| i as f64));
        }
        if data.len() != output + n * (4 * d + 7) || !valid(&data) {
            return Err("invalid update payload".into());
        }
        let step = t
            .pi_opt
            .step
            .checked_add((4 * n.div_ceil(256.max(2 * self.worlds))) as i32)
            .ok_or("Adam step overflow")?;
        run(&mut data, output, n, self.worlds, d, b.std, t.pi_opt.step)?;
        if !valid(&data[..output]) || data[4 + 2 * count..output].iter().any(|x| *x < 0.) {
            return Err("CUDA optimizer diverged".into());
        }
        let mut off = 4;
        for v in [
            &mut t.actor.0.w,
            &mut t.critic.w,
            &mut t.pi_opt.m,
            &mut t.v_opt.m,
            &mut t.pi_opt.v,
            &mut t.v_opt.v,
        ] {
            let end = off + v.len();
            v.copy_from_slice(&data[off..end]);
            off = end;
        }
        t.pi_opt.step = step;
        t.v_opt.step = step;
        t.rng = rng;
        self.buf = Buffer::default();
        Ok(std::array::from_fn(|i| data[i] / (4 * n) as f64))
    }
}
#[cfg(test)]
#[test]
fn device_retry_is_transactional() {
    let mut trainer = Ppo::new(2, 3, 2, 14).unwrap();
    for _ in 0..2 {
        trainer.act(&[0.; 18], 0.3).unwrap();
        trainer.reward(&[1.; 3]).unwrap();
    }
    let mut saved = vec![];
    let before = trainer.policy().encode();
    assert!(trainer
        .update_device(0.001, |data, _, _, _, _, _, _| {
            saved = data.to_vec();
            data[5] = 0.;
            Err("launch failed".into())
        })
        .is_err());
    assert!(trainer
        .update_device(0.001, |data, m, _, _, _, _, _| {
            assert_eq!(data, saved);
            data[m - 1] = f64::NAN;
            Ok(())
        })
        .is_err());
    assert_eq!(before, trainer.policy().encode());
    trainer.update(0.001).unwrap();
}

/// Host metadata for a device-resident learner. The caller stages the next
/// plan on a clone and commits only after all kernels and copies succeed.
#[derive(Clone)]
pub struct Schedule {
    pub residual: bool,
    pub worlds: usize,
    pub dof: usize,
    pub horizon: usize,
    pub step: i32,
    rng: Rng,
}
impl Schedule {
    pub fn new(dof: usize, worlds: usize, horizon: usize, seed: u64) -> Result<(Self, Vec<f64>)> {
        Self::tracking(dof, worlds, horizon, seed, false)
    }
    pub fn tracking(
        dof: usize,
        worlds: usize,
        horizon: usize,
        seed: u64,
        residual: bool,
    ) -> Result<(Self, Vec<f64>)> {
        if !(1..=12).contains(&dof) || horizon < 5 {
            return Err("invalid resident PPO shape");
        }
        let t = Ppo::new_tracking(dof, worlds, horizon, seed, residual)?.learner;
        let mut bank = vec![0.; 4];
        bank.extend_from_slice(&t.actor.0.w);
        bank.extend_from_slice(&t.critic.w);
        bank.resize(4 + 3 * (bank.len() - 4), 0.);
        Ok((
            Self {
                worlds,
                dof,
                horizon,
                step: 0,
                rng: t.rng,
                residual,
            },
            bank,
        ))
    }
    pub fn advance(&mut self) -> Result<(u64, Vec<u32>)> {
        let n = self.worlds * self.horizon;
        self.step = self
            .step
            .checked_add((4 * n.div_ceil(256.max(2 * self.worlds))) as i32)
            .ok_or("Adam step overflow")?;
        let seed = self.rng.0;
        self.rng.0 =
            seed.wrapping_add(0x9e3779b97f4a7c15u64.wrapping_mul((2 * n * self.dof) as u64));
        let mut order: Vec<_> = (0..n as u32).collect();
        let mut indices = Vec::with_capacity(4 * n);
        for _ in 0..4 {
            for i in (1..n).rev() {
                let j = (self.rng.uniform() * (i + 1) as f64) as usize;
                order.swap(i, j);
            }
            indices.extend_from_slice(&order);
        }
        Ok((seed, indices))
    }
}
#[cfg(test)]
#[test]
fn resident_schedule_matches_sequential_rng() {
    let (mut schedule, bank) = Schedule::new(3, 17, 19, 7).unwrap();
    let mut learner = Ppo::new(3, 17, 19, 7).unwrap();
    let n = 17 * 19;
    for _ in 0..2 {
        let (seed, indices) = schedule.advance().unwrap();
        assert_eq!(seed, learner.learner.rng.0);
        for _ in 0..19 {
            learner.act(&[0.; 153], 0.2).unwrap();
            learner.reward(&[0.; 17]).unwrap();
        }
        learner
            .update_device(0.003, |data, m, _, _, _, _, _| {
                assert_eq!(&data[..m], &bank);
                assert!(data[data.len() - 4 * n..]
                    .iter()
                    .zip(indices)
                    .all(|(&x, i)| x == i as f64));
                Ok(())
            })
            .unwrap();
        assert_eq!(schedule.step, learner.learner.pi_opt.step);
    }
}

#[cfg(test)]
mod residual_tests {
    use super::*;
    #[test]
    fn zero_correction_and_codec_are_explicit() {
        let trainer = Ppo::new_tracking(2, 1, 32, 7, true).unwrap();
        let original = trainer.policy();
        let encoded = original.encode();
        assert_eq!(&encoded[..8], b"EMBRSD01");
        let restored = Policy::decode(&encoded).unwrap();
        assert!(restored.residual());
        assert_eq!(
            restored.predict(&[0., 0., 0., 0., 0.34, -0.5]).unwrap(),
            vec![0.34, -0.5]
        );
        assert_eq!(restored.encode(), encoded);
        let raw = Ppo::new(2, 1, 32, 7).unwrap().policy().encode();
        assert_eq!(&raw[..8], b"EMBPPO01");
        assert_eq!(Policy::decode(&raw).unwrap().encode(), raw);
        assert!(Policy::decode(&encoded[..encoded.len() - 1]).is_err());
        assert_eq!(emb_dynamics::tracking_command(0.95, 1., true), 1.);
        assert_eq!(emb_dynamics::tracking_command(-0.95, -1., true), -1.);
    }
}
