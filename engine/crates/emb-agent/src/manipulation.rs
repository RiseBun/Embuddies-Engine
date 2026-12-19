//! Stateful control-rate task evidence. Distances in m, contact forces in N.
#[derive(Clone, Copy, Debug)]
pub enum Task {
    Reach,
    Push,
    Grasp,
    Lift,
    Place,
    Open,
}
impl std::str::FromStr for Task {
    type Err = &'static str;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(match s {
            "reach" => Self::Reach,
            "push" => Self::Push,
            "grasp" => Self::Grasp,
            "lift" => Self::Lift,
            "place" => Self::Place,
            "open" => Self::Open,
            _ => return Err("unknown manipulation task"),
        })
    }
}
pub type Point = [f64; 3];
pub struct Monitor {
    task: Task,
    initial: Point,
    destination: Point,
    dt: f64,
    tolerance: f64,
    required: f64,
    last: Point,
    grip: f64,
    lift: f64,
    contact: f64,
    hold: f64,
    carried: bool,
    lost: bool,
}
fn norm(a: Point, b: Point) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1]).hypot(a[2] - b[2])
}
pub struct Evidence {
    pub reward: f64,
    pub success: bool,
    pub grasped: bool,
    pub lifted: bool,
    pub carried: bool,
    pub lost: bool,
    pub error: f64,
}
impl Monitor {
    pub fn new(
        task: Task,
        initial: Point,
        destination: Point,
        dt: f64,
        tolerance: f64,
        required: f64,
    ) -> Result<Self, &'static str> {
        if !initial.into_iter().chain(destination).all(f64::is_finite)
            || !(0.00001..=0.05).contains(&dt)
            || !(0.001..=0.1).contains(&tolerance)
            || !(0.005..=1.).contains(&required)
        {
            return Err("invalid manipulation parameters");
        }
        if matches!(task, Task::Place | Task::Push) && norm(initial, destination) <= tolerance * 2.
        {
            return Err("degenerate goal");
        }
        Ok(Self {
            task,
            initial,
            destination,
            dt,
            tolerance,
            required,
            last: initial,
            grip: 0.,
            lift: 0.,
            contact: 0.,
            hold: 0.,
            carried: false,
            lost: false,
        })
    }
    pub fn step(
        &mut self,
        tcp: Point,
        x: Point,
        forces: Point,
        travel: f64,
    ) -> Result<Evidence, &'static str> {
        if !tcp
            .into_iter()
            .chain(x)
            .chain(forces)
            .chain([travel])
            .all(f64::is_finite)
            || forces.iter().any(|v| *v < 0.)
        {
            return Err("invalid contact sample");
        }
        let [l, r, support] = forces;
        let speed = norm(x, self.last) / self.dt;
        self.last = x;
        let hand = norm(tcp, x);
        let goal = norm(x, self.destination);
        let dz = x[2] - self.initial[2];
        let bilateral = l.min(r) > 0.05 && hand < self.tolerance;
        if l.max(r) > 0.05 {
            self.contact += self.dt;
        }
        self.grip = if bilateral { self.grip + self.dt } else { 0. };
        let grasped = self.grip >= 0.1 - 1e-9;
        self.lift = if grasped && dz >= self.required && support < 0.01 {
            self.lift + self.dt
        } else {
            0.
        };
        let lifted = self.lift >= 0.1 - 1e-9;
        self.carried |= lifted;
        if self.carried && !bilateral && (goal > self.tolerance || dz > 0.02) {
            self.lost = true;
        }
        let resting = support > 0.01 && l.max(r) < 0.01 && speed < 0.015 && goal <= self.tolerance;
        let (predicate, error) = match self.task {
            Task::Reach => (hand <= self.tolerance, hand),
            Task::Grasp => (grasped, hand),
            Task::Lift => (lifted, (self.required - dz).max(0.)),
            Task::Place => (self.carried && !self.lost && resting && hand > 0.055, goal),
            Task::Push => (
                self.contact >= 0.04 && !self.carried && resting && hand > 0.055,
                goal,
            ),
            Task::Open => (
                grasped && travel >= self.required && speed < 0.02,
                (self.required - travel).max(0.),
            ),
        };
        self.hold = if predicate { self.hold + self.dt } else { 0. };
        let success = self.hold >= 0.1 - 1e-9;
        let progress = match self.task {
            Task::Reach => 0.,
            Task::Push => 0.2 * (self.contact > 0.) as u8 as f64,
            Task::Grasp => 0.5 * (grasped) as u8 as f64,
            Task::Lift | Task::Place => {
                0.25 * (grasped) as u8 as f64 + 0.5 * (self.carried) as u8 as f64
                    - (self.lost) as u8 as f64
            }
            Task::Open => 0.25 * (grasped) as u8 as f64,
        };
        let reward = progress + (success) as u8 as f64 - error - 0.25 * hand;
        Ok(Evidence {
            reward,
            success,
            grasped,
            lifted,
            carried: self.carried,
            lost: self.lost,
            error,
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    const X: Point = [0., 0., 0.];
    const Y: Point = [0.1, 0., 0.];
    const Z: Point = [0., 0., 0.1];
    const HOLD: Point = [1., 1., 0.];
    const BASE: Point = [0., 0., 1.];
    fn init(t: Task) -> Monitor {
        Monitor::new(t, X, Y, 0.02, 0.02, 0.07).unwrap()
    }
    #[test]
    fn terminal_pose_alone_is_not_success() {
        for kind in [Task::Place, Task::Push, Task::Lift, Task::Grasp, Task::Open] {
            let mut m = init(kind);
            for _ in 0..25 {
                assert!(!m.step(X, Y, BASE, 0.11).unwrap().success);
            }
        }
    }
    #[test]
    fn loss_before_delivery_is_visible() {
        for drop in [true, false] {
            let mut m = init(Task::Place);
            for _ in 0..15 {
                m.step(X, X, HOLD, 0.).unwrap();
            }
            for _ in 0..15 {
                m.step(Z, Z, HOLD, 0.).unwrap();
            }
            if drop {
                m.step(Z, Z, X, 0.).unwrap();
            }
            m.step(Y, Y, HOLD, 0.).unwrap();
            for _ in 0..15 {
                m.step(X, Y, BASE, 0.).unwrap();
            }
            let out = m.step(X, Y, BASE, 0.).unwrap();
            assert_eq!(out.success, !drop);
            assert_eq!(out.lost, drop);
        }
    }
    #[test]
    fn force_and_time_gates() {
        let mut m = init(Task::Grasp);
        for _ in 0..16 {
            assert!(!m.step(X, X, [1., 0., 1.], 0.).unwrap().success);
        }
        for _ in 0..8 {
            assert!(!m.step(X, X, HOLD, 0.).unwrap().success);
        }
        assert!(m.step(X, X, HOLD, 0.).unwrap().success);
        assert!(!m.step(X, X, BASE, 0.).unwrap().success);
        assert!(m.step(X, X, [f64::NAN, 1., 1.], 0.).is_err());
    }
}
