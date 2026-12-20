//! Joint tracking rollouts. The simulator supplies joint slices without exporting
//! body poses, contacts or per-step observations to the application.
use super::ppo::{Policy, Ppo};

pub trait Batch: Send {
    fn shape(&self) -> (usize, usize);
    fn joints(&self, lane: usize) -> (&[f64], &[f64]);
    fn advance(&mut self, actions: &[Vec<f64>], steps: usize) -> Result<(), String>;
}
pub struct Task {
    pub center: Vec<f64>,
    pub scale: Vec<f64>,
    pub goals: Vec<f32>,
    pub drive: Option<(Vec<f64>, Vec<f64>)>,
    pub steps: usize,
    pub horizon: usize,
}
pub struct Summary {
    pub mean_reward: f64,
    pub tail: Vec<u8>,
    pub positions: Vec<f64>,
}
pub enum Controller<'a> {
    Train(&'a mut Ppo, f64),
    Eval(&'a Policy),
}
impl Task {
    pub fn validate(&self, n: usize, d: usize) -> Result<(), &'static str> {
        let valid = |x: &[f64], count| x.len() == count && x.iter().all(|v| v.is_finite());
        if !(1..=4096).contains(&n)
            || !(1..=64).contains(&d)
            || !(1..=512).contains(&self.steps)
            || !(5..=1024).contains(&self.horizon)
            || n * d * self.horizon > 4194304
            || !valid(&self.center, d)
            || !valid(&self.scale, d)
            || self.scale.iter().any(|&s| s <= 0.)
            || self.goals.len() != n * d
            || self.goals.iter().any(|x| !(x.abs() <= 1.))
            || self
                .drive
                .as_ref()
                .is_some_and(|(g, b)| !valid(g, n * d) || !valid(b, n * d))
        {
            return Err("invalid tracking task");
        }
        Ok(())
    }
    /// Reference controller with the same drives, perturbations and scoring.
    pub fn servo(&self, b: &mut dyn Batch) -> Result<Summary, String> {
        self.run_controller(b, None)
    }
    pub fn evaluate(&self, b: &mut dyn Batch, p: &Policy) -> Result<Summary, String> {
        self.execute(b, Controller::Eval(p))
    }
    pub(crate) fn execute(
        &self,
        b: &mut dyn Batch,
        controller: Controller<'_>,
    ) -> Result<Summary, String> {
        self.run_controller(b, Some(controller))
    }
    fn run_controller(
        &self,
        b: &mut dyn Batch,
        mut controller: Option<Controller<'_>>,
    ) -> Result<Summary, String> {
        let (n, d) = b.shape();
        self.validate(n, d)?;
        match &controller {
            Some(Controller::Eval(p)) if p.dof() != d => return Err("policy shape".into()),
            Some(Controller::Train(p, _)) if !p.ready(n, d, self.horizon) => {
                return Err("expected empty matching trainer".into())
            }
            _ => {}
        }
        let mut x = vec![0.; 3 * n * d];
        let mut actions = vec![vec![0.; d]; n];
        let mut rewards = vec![0.; n];
        let mut summary = Summary {
            mean_reward: 0.,
            tail: vec![1; 5 * n],
            positions: Vec::with_capacity(n * d),
        };
        for t in 0..=self.horizon {
            for (lane, row) in x.chunks_exact_mut(3 * d).enumerate() {
                let (q, v) = b.joints(lane);
                if q.len() != d || v.len() != d {
                    return Err("joint shape".into());
                }
                let mut cost = 0f32;
                let mut held = true;
                for j in 0..d {
                    let pos = ((q[j] - self.center[j]) / self.scale[j]) as f32;
                    let vel = (v[j] / self.scale[j] * 0.1) as f32;
                    let goal = self.goals[lane * d + j];
                    row[j] = pos as f64;
                    row[d + j] = vel as f64;
                    row[2 * d + j] = goal as f64;
                    let (penalty, hit) = emb_dynamics::score_joint(pos, vel, goal);
                    cost += penalty;
                    held &= hit;
                    if t == self.horizon {
                        summary.positions.push(pos as f64);
                    }
                }
                if !cost.is_finite() {
                    return Err("nonfinite joint state".into());
                }
                rewards[lane] = (-cost / d as f32) as f64;
                if t > self.horizon - 5 {
                    summary.tail[(t + 4 - self.horizon) * n + lane] = held as u8;
                }
            }
            if t > 0 {
                if let Some(Controller::Train(p, _)) = &mut controller {
                    p.reward(&rewards)?;
                }
                summary.mean_reward += rewards.iter().sum::<f64>() / (n * self.horizon) as f64;
            }
            if t == self.horizon {
                break;
            }
            let u = match &mut controller {
                Some(Controller::Train(p, std)) => p.act(&x, *std)?,
                Some(Controller::Eval(p)) => p.predict(&x)?,
                None => self.goals.iter().copied().map(f64::from).collect(),
            };
            for (i, a) in actions.iter_mut().flatten().enumerate() {
                let val = match &self.drive {
                    Some((gain, bias)) => u[i] * gain[i] + bias[i],
                    None => u[i],
                };
                *a = self.center[i % d] + val.clamp(-1., 1.) * self.scale[i % d];
                if !a.is_finite() {
                    return Err("nonfinite command".into());
                }
            }
            b.advance(&actions, self.steps)?;
        }
        Ok(summary)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Mock {
        tick: usize,
        fail: bool,
    }
    impl Batch for Mock {
        fn shape(&self) -> (usize, usize) {
            (1, 1)
        }
        fn joints(&self, _: usize) -> (&[f64], &[f64]) {
            (&[0.], &[0.])
        }
        fn advance(&mut self, _: &[Vec<f64>], _: usize) -> Result<(), String> {
            self.tick += 1;
            if self.fail && self.tick == 3 {
                return Err("step failed".into());
            }
            Ok(())
        }
    }
    #[test]
    fn retry_is_reproducible() {
        let task = Task {
            center: vec![0.],
            scale: vec![1.],
            goals: vec![0.3],
            drive: None,
            horizon: 8,
            steps: 3,
        };
        let mut p = Ppo::new(1, 1, 8, 7).unwrap();
        let mut q = Ppo::new(1, 1, 8, 7).unwrap();
        assert!(p
            .rollout(
                &task,
                &mut Mock {
                    tick: 0,
                    fail: true
                },
                0.3
            )
            .is_err());
        for trainer in [&mut p, &mut q] {
            let result = trainer
                .rollout(
                    &task,
                    &mut Mock {
                        tick: 0,
                        fail: false,
                    },
                    0.3,
                )
                .unwrap();
            assert_eq!(result.tail, vec![0; 5]);
            trainer.update(0.003).unwrap();
        }
        assert_eq!(p.policy().encode(), q.policy().encode());
    }
    #[test]
    fn reject_before_stepping() {
        let mut task = Task {
            center: vec![0.],
            scale: vec![1.],
            goals: vec![0.3],
            drive: Some((vec![], vec![])),
            horizon: 8,
            steps: 3,
        };
        let mut b = Mock {
            tick: 0,
            fail: false,
        };
        let mut p = Ppo::new(1, 1, 8, 7).unwrap();
        assert!(p.rollout(&task, &mut b, 0.3).is_err());
        task.drive = None;
        task.horizon = 7;
        assert!(p.rollout(&task, &mut b, 0.3).is_err());
        task.horizon = 8;
        p.act(&[0.; 3], 0.3).unwrap();
        assert!(p.rollout(&task, &mut b, 0.3).is_err());
        assert_eq!(b.tick, 0);
        p.reward(&[0.]).unwrap();
    }
}
