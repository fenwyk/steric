//! BAOAB Langevin / Velocity-Verlet solver, First-Law energy auditor, and trace ring buffer.

use std::collections::VecDeque;

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::clock::ClockSchedule;
use crate::model::{CircuitSpec, DriveKind, Regime};
use crate::steric::{StericContact, eval_steric_box};
use crate::units::UnitScale;

/// Validation or runtime errors returned by [`SimWorld`].
#[derive(Debug, Error)]
pub enum SimError {
    /// A rod had zero axial segments.
    #[error("rod '{name}' has 0 segments (must be >= 1)")]
    ZeroSegments {
        /// Rod name.
        name: String,
    },
    /// A rod had non-positive mass.
    #[error("rod '{name}' has non-positive mass {mass_kg} kg")]
    InvalidMass {
        /// Rod name.
        name: String,
        /// Invalid mass value.
        mass_kg: f64,
    },
    /// A clock drive or interlock referenced an out-of-range rod or segment index.
    #[error("{kind} references invalid rod/segment ({rod}, {segment})")]
    InvalidReference {
        /// Reference source description.
        kind: &'static str,
        /// Rod index.
        rod: usize,
        /// Segment index.
        segment: usize,
    },
    /// The timestep or scale parameters were invalid.
    #[error("invalid simulation parameter: {0}")]
    InvalidParameter(&'static str),
}

/// Snapshot of a single rod's state for UI inspection, telemetry, and GPU rendering.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RodSnapshot {
    /// Mean displacement across the rod's segments in stroke units.
    pub q: f64,
    /// Mean velocity across the rod's segments in reduced `L0 / T0`.
    pub v: f64,
    /// Peak axial stretch across segments (0.0 for single-segment rods).
    pub axial_strain: f64,
    /// Peak steric contact force magnitude on this rod in reduced units.
    pub steric_force: f64,
    /// Instantaneous dissipation rate on this rod in reduced `E0 / T0`.
    pub dissipation_rate: f64,
    /// Decoded logic level: `Some(false)` for `q < 0.25`, `Some(true)` for `q > 0.75`, `None` for indeterminate.
    pub logic_level: Option<bool>,
}

/// Active steric contact point for 3D diagnostic rendering.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ActiveContact {
    /// Index into [`CircuitSpec::interlocks`].
    pub interlock_idx: usize,
    /// World-space intersection anchor.
    pub world_anchor: [f32; 3],
    /// Contact penetration in stroke units.
    pub penetration: f64,
    /// Total contact force magnitude in reduced units.
    pub force_magnitude: f64,
}

/// Complete energy and First-Law audit telemetry in reduced units (convert via [`UnitScale`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct EnergyTelemetry {
    /// Total kinetic energy `K`.
    pub kinetic: f64,
    /// Axial elastic potential energy.
    pub u_axial: f64,
    /// Bistable detent potential energy.
    pub u_detent: f64,
    /// Hard-stop wall potential energy.
    pub u_stop: f64,
    /// Compliant clock/input drive spring potential energy.
    pub u_clock: f64,
    /// 2-body steric repulsion potential energy.
    pub u_steric: f64,
    /// Cumulative work injected by clocks since `t = 0` (or last reset).
    pub cumulative_clock_work: f64,
    /// Cumulative heat dissipated to the bath/friction since `t = 0` (or last reset).
    pub cumulative_dissipation: f64,
    /// Initial mechanical energy at `t = 0` (or last reset).
    pub initial_mechanical: f64,
}

impl EnergyTelemetry {
    /// Total potential energy `U`.
    #[must_use]
    pub fn potential(self) -> f64 {
        self.u_axial + self.u_detent + self.u_stop + self.u_clock + self.u_steric
    }

    /// Total mechanical energy `E = K + U`.
    #[must_use]
    pub fn mechanical(self) -> f64 {
        self.kinetic + self.potential()
    }

    /// First-Law residual `(E_mech - E_init) - (W_clock - Q_diss)`.
    /// Should stay near `0.0` (bounded by `O(dt^2)` Velocity-Verlet shadow oscillation).
    #[must_use]
    pub fn first_law_residual(self) -> f64 {
        (self.mechanical() - self.initial_mechanical)
            - (self.cumulative_clock_work - self.cumulative_dissipation)
    }
}

/// Compact trace frame stored in the replay ring buffer for scrubbing and oscilloscope plots.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TraceFrame {
    /// Reduced simulation time `t`.
    pub time_reduced: f64,
    /// Clock phase angle in degrees `[0, 360)`.
    pub phase_deg: f64,
    /// Per-rod mean displacement `q` in stroke units.
    pub rod_q: Vec<f32>,
    /// Per-rod mean velocity `v` in reduced `L0 / T0`.
    pub rod_v: Vec<f32>,
    /// Per-rod peak steric contact force in reduced units.
    pub rod_steric_force: Vec<f32>,
    /// Per-rod peak axial strain in stroke units.
    pub rod_axial_strain: Vec<f32>,
    /// Per-rod instantaneous dissipation rate in reduced `E0 / T0`.
    pub rod_diss_rate: Vec<f32>,
    /// Active steric contacts at this instant (replayed in 3D when scrubbing).
    pub contacts: Vec<ActiveContact>,
    /// Energy snapshot at this frame.
    pub energy: EnergyTelemetry,
}

/// Internal compiled rod metadata.
#[derive(Debug, Clone)]
struct CompiledRod {
    seg_start: usize,
    seg_count: usize,
    axial_k_seg: f64,
    detent_barrier_seg: f64,
    travel_min: f64,
    travel_max: f64,
    stop_k: f64,
}

/// Internal compiled clock drive.
#[derive(Debug, Clone, Copy)]
struct CompiledDrive {
    seg_idx: usize,
    phase: usize,
    channel: crate::clock::ClockChannel,
    kind: DriveKind,
    constant_target: f64,
    stiffness: f64,
}

/// Internal compiled steric interlock.
#[derive(Debug, Clone, Copy)]
struct CompiledInterlock {
    interlock_idx: usize,
    seg_a: usize,
    seg_b: usize,
    a_range: [f64; 2],
    b_range: [f64; 2],
    bevel_radius: f64,
    stiffness: f64,
    tan_pressure: f64,
    world_anchor: [f32; 3],
}

/// Live reduced-order physical simulation world.
#[derive(Debug, Clone)]
pub struct SimWorld {
    spec: CircuitSpec,
    scale: UnitScale,
    regime: Regime,
    clock: ClockSchedule,
    dt: f64,
    time: f64,
    step_count: u64,
    rng: ChaCha8Rng,
    normal_spare: Option<f64>,

    rods: Vec<CompiledRod>,
    drives: Vec<CompiledDrive>,
    interlocks: Vec<CompiledInterlock>,

    // Flat SoA segment arrays (reduced units).
    q: Vec<f64>,
    v: Vec<f64>,
    f_cons: Vec<f64>,
    seg_mass: Vec<f64>,
    seg_rod: Vec<usize>,
    seg_steric_force: Vec<f64>,
    seg_side_load: Vec<f64>,
    seg_diss_step: Vec<f64>,

    active_contacts: Vec<ActiveContact>,
    energy: EnergyTelemetry,

    trace: VecDeque<TraceFrame>,
    trace_capacity: usize,
    trace_stride: u64,
}

impl SimWorld {
    /// Compiles a [`CircuitSpec`] into a ready-to-step [`SimWorld`].
    ///
    /// # Errors
    /// Returns [`SimError`] if any rod has zero segments, non-positive mass, invalid references,
    /// or non-positive unit scales / timestep.
    pub fn new(spec: CircuitSpec, seed: u64) -> Result<Self, SimError> {
        if spec.scale.length_m <= 0.0 || spec.scale.mass_kg <= 0.0 || spec.scale.time_s <= 0.0 {
            return Err(SimError::InvalidParameter("unit scales must be positive"));
        }
        if spec.dt_reduced <= 0.0 || !spec.dt_reduced.is_finite() {
            return Err(SimError::InvalidParameter(
                "dt_reduced must be positive and finite",
            ));
        }

        let scale = spec.scale;
        let mut rods = Vec::with_capacity(spec.rods.len());
        let mut q = Vec::new();
        let mut v = Vec::new();
        let mut seg_mass = Vec::new();
        let mut seg_rod = Vec::new();

        for (rod_idx, rod) in spec.rods.iter().enumerate() {
            if rod.segments == 0 {
                return Err(SimError::ZeroSegments {
                    name: rod.name.clone(),
                });
            }
            if rod.mass_kg <= 0.0 || !rod.mass_kg.is_finite() {
                return Err(SimError::InvalidMass {
                    name: rod.name.clone(),
                    mass_kg: rod.mass_kg,
                });
            }

            let seg_start = q.len();
            let n = rod.segments;
            let total_mass_red = scale.mass_to_reduced(rod.mass_kg);
            let m_seg = total_mass_red / (n as f64);

            // For N segments in series, each spring between segments has stiffness k_total * (N - 1).
            let k_axial_red = scale.stiffness_to_reduced(rod.axial_stiffness_npm);
            let axial_k_seg = if n > 1 {
                k_axial_red * ((n - 1) as f64)
            } else {
                0.0
            };

            let detent_barrier_seg = scale.energy_to_reduced(rod.detent_barrier_j) / (n as f64);
            let stop_k = scale.stiffness_to_reduced(rod.stop_stiffness_npm);

            for _ in 0..n {
                q.push(rod.initial_q);
                v.push(0.0);
                seg_mass.push(m_seg);
                seg_rod.push(rod_idx);
            }

            rods.push(CompiledRod {
                seg_start,
                seg_count: n,
                axial_k_seg,
                detent_barrier_seg,
                travel_min: rod.travel_limits[0],
                travel_max: rod.travel_limits[1],
                stop_k,
            });
        }

        let mut drives = Vec::with_capacity(spec.drives.len());
        for d in &spec.drives {
            let rod = rods.get(d.rod).ok_or(SimError::InvalidReference {
                kind: "clock drive",
                rod: d.rod,
                segment: d.segment,
            })?;
            if d.segment >= rod.seg_count {
                return Err(SimError::InvalidReference {
                    kind: "clock drive",
                    rod: d.rod,
                    segment: d.segment,
                });
            }
            drives.push(CompiledDrive {
                seg_idx: rod.seg_start + d.segment,
                phase: d.phase,
                channel: d.channel,
                kind: d.kind,
                constant_target: d.constant_target,
                stiffness: scale.stiffness_to_reduced(d.stiffness_npm),
            });
        }

        let mut interlocks = Vec::with_capacity(spec.interlocks.len());
        for (idx, il) in spec.interlocks.iter().enumerate() {
            let ra = rods.get(il.rod_a).ok_or(SimError::InvalidReference {
                kind: "interlock rod_a",
                rod: il.rod_a,
                segment: il.seg_a,
            })?;
            let rb = rods.get(il.rod_b).ok_or(SimError::InvalidReference {
                kind: "interlock rod_b",
                rod: il.rod_b,
                segment: il.seg_b,
            })?;
            if il.seg_a >= ra.seg_count {
                return Err(SimError::InvalidReference {
                    kind: "interlock seg_a",
                    rod: il.rod_a,
                    segment: il.seg_a,
                });
            }
            if il.seg_b >= rb.seg_count {
                return Err(SimError::InvalidReference {
                    kind: "interlock seg_b",
                    rod: il.rod_b,
                    segment: il.seg_b,
                });
            }
            interlocks.push(CompiledInterlock {
                interlock_idx: idx,
                seg_a: ra.seg_start + il.seg_a,
                seg_b: rb.seg_start + il.seg_b,
                a_range: il.a_range,
                b_range: il.b_range,
                bevel_radius: il.bevel_radius,
                stiffness: scale.stiffness_to_reduced(il.stiffness_npm),
                tan_pressure: il.pressure_angle_rad.tan().abs(),
                world_anchor: il.world_anchor,
            });
        }

        let total_segs = q.len();
        let regime = spec.regime;
        let clock = spec.clock;
        let dt = spec.dt_reduced;

        let mut world = Self {
            spec,
            scale,
            regime,
            clock,
            dt,
            time: 0.0,
            step_count: 0,
            rng: ChaCha8Rng::seed_from_u64(seed),
            normal_spare: None,
            rods,
            drives,
            interlocks,
            q,
            v,
            f_cons: vec![0.0; total_segs],
            seg_mass,
            seg_rod,
            seg_steric_force: vec![0.0; total_segs],
            seg_side_load: vec![0.0; total_segs],
            seg_diss_step: vec![0.0; total_segs],
            active_contacts: Vec::new(),
            energy: EnergyTelemetry::default(),
            trace: VecDeque::with_capacity(512),
            trace_capacity: 512,
            trace_stride: 10,
        };

        world.evaluate_forces_and_potentials(0.0);
        world.energy.kinetic = world.compute_kinetic();
        world.energy.initial_mechanical = world.energy.mechanical();
        world.record_trace_frame();
        Ok(world)
    }

    /// Configures trace recording ring-buffer capacity and step stride.
    pub fn set_trace_recording(&mut self, capacity: usize, stride: u64) {
        self.trace_capacity = capacity;
        self.trace_stride = stride.max(1);
        while self.trace.len() > self.trace_capacity {
            self.trace.pop_front();
        }
    }

    /// Returns the underlying circuit specification.
    #[must_use]
    pub fn spec(&self) -> &CircuitSpec {
        &self.spec
    }

    /// Returns the active [`UnitScale`].
    #[must_use]
    pub const fn scale(&self) -> UnitScale {
        self.scale
    }

    /// Returns the active dissipation [`Regime`].
    #[must_use]
    pub const fn regime(&self) -> Regime {
        self.regime
    }

    /// Updates the dissipation regime live (e.g. toggling temperature or friction).
    pub fn set_regime(&mut self, regime: Regime) {
        self.regime = regime;
    }

    /// Returns the active [`ClockSchedule`].
    #[must_use]
    pub const fn clock(&self) -> ClockSchedule {
        self.clock
    }

    /// Updates the clock period in reduced time units live.
    pub fn set_clock_period_reduced(&mut self, period_reduced: f64) {
        self.clock.period_reduced = period_reduced.max(1.0e-6);
    }

    /// Updates the target displacement of any [`DriveKind::ConstantTarget`] drive on `rod`,
    /// crediting the exact step-change spring work to `cumulative_clock_work` so First-Law
    /// energy accounting remains exact across live interactive input toggles.
    pub fn set_constant_input(&mut self, rod: usize, target: f64) {
        let Some(compiled) = self.rods.get(rod) else {
            return;
        };
        let lo = compiled.seg_start;
        let hi = lo + compiled.seg_count;
        let u_before = self.evaluate_clock_energy_only(self.time);
        for d in &mut self.drives {
            if d.kind == DriveKind::ConstantTarget && d.seg_idx >= lo && d.seg_idx < hi {
                d.constant_target = target;
            }
        }
        let u_after = self.evaluate_clock_energy_only(self.time);
        self.energy.cumulative_clock_work += u_after - u_before;
        self.evaluate_forces_and_potentials(self.time);
    }

    /// Resets cumulative clock work and dissipation counters to start a fresh measurement window.
    pub fn reset_energy_counters(&mut self) {
        self.energy.kinetic = self.compute_kinetic();
        self.energy.initial_mechanical = self.energy.mechanical();
        self.energy.cumulative_clock_work = 0.0;
        self.energy.cumulative_dissipation = 0.0;
    }

    /// Sets initial velocity for a rod (primarily for deterministic physics benchmarks).
    pub fn set_rod_velocity(&mut self, rod: usize, velocity_reduced: f64) {
        if let Some(r) = self.rods.get(rod) {
            for s in r.seg_start..(r.seg_start + r.seg_count) {
                if let Some(vs) = self.v.get_mut(s) {
                    *vs = velocity_reduced;
                }
            }
            self.energy.kinetic = self.compute_kinetic();
            self.energy.initial_mechanical = self.energy.mechanical();
        }
    }

    /// Current reduced simulation time `t`.
    #[must_use]
    pub const fn time_reduced(&self) -> f64 {
        self.time
    }

    /// Current SI simulation time in seconds.
    #[must_use]
    pub fn time_si(&self) -> f64 {
        self.scale.time_to_si(self.time)
    }

    /// Total integration steps executed.
    #[must_use]
    pub const fn step_count(&self) -> u64 {
        self.step_count
    }

    /// Current integrator timestep in reduced units.
    #[must_use]
    pub const fn dt_reduced(&self) -> f64 {
        self.dt
    }

    /// Current energy telemetry snapshot in reduced units.
    #[must_use]
    pub const fn energy(&self) -> EnergyTelemetry {
        self.energy
    }

    /// Currently active steric contacts (for 3D diagnostic glyphs & jam detection).
    #[must_use]
    pub fn active_contacts(&self) -> &[ActiveContact] {
        &self.active_contacts
    }

    /// Recorded trace frames (oldest to newest).
    #[must_use]
    pub fn trace(&self) -> &VecDeque<TraceFrame> {
        &self.trace
    }

    /// Raw segment displacements in stroke units (for GPU upload).
    #[must_use]
    pub fn segment_displacements(&self) -> &[f64] {
        &self.q
    }

    /// Returns a snapshot of `rod`'s state.
    #[must_use]
    pub fn rod_snapshot(&self, rod: usize) -> Option<RodSnapshot> {
        let r = self.rods.get(rod)?;
        let n = r.seg_count as f64;
        let mut q_sum = 0.0;
        let mut v_sum = 0.0;
        let mut max_steric = 0.0_f64;
        let mut diss_sum = 0.0;
        let mut max_strain = 0.0_f64;

        for idx in 0..r.seg_count {
            let s = r.seg_start + idx;
            let qs = self.q.get(s).copied().unwrap_or(0.0);
            let vs = self.v.get(s).copied().unwrap_or(0.0);
            q_sum += qs;
            v_sum += vs;
            max_steric = max_steric.max(self.seg_steric_force.get(s).copied().unwrap_or(0.0));
            diss_sum += self.seg_diss_step.get(s).copied().unwrap_or(0.0);
            if idx + 1 < r.seg_count {
                let q_next = self.q.get(s + 1).copied().unwrap_or(qs);
                max_strain = max_strain.max((q_next - qs).abs());
            }
        }

        let q_mean = q_sum / n;
        let logic_level = if q_mean < 0.25 {
            Some(false)
        } else if q_mean > 0.75 {
            Some(true)
        } else {
            None
        };

        Some(RodSnapshot {
            q: q_mean,
            v: v_sum / n,
            axial_strain: max_strain,
            steric_force: max_steric,
            dissipation_rate: diss_sum / self.dt,
            logic_level,
        })
    }

    /// Advances the simulation by `steps` BAOAB integration steps.
    pub fn step_n(&mut self, steps: u64) {
        for _ in 0..steps {
            self.step_one();
        }
    }

    /// Advances the simulation by one BAOAB step of length `self.dt`.
    pub fn step_one(&mut self) {
        let dt = self.dt;
        let half_dt = 0.5 * dt;
        let n = self.q.len();

        // 1. B (half kick with conservative forces at t) + A1 (half drift).
        for i in 0..n {
            let inv_m = 1.0 / self.seg_mass[i];
            self.v[i] += half_dt * self.f_cons[i] * inv_m;
            self.q[i] += half_dt * self.v[i];
        }

        // 2. O (exact Ornstein-Uhlenbeck thermostat or regularized macro Coulomb friction).
        let dq_step = self.apply_o_step(dt);
        self.energy.cumulative_dissipation += dq_step;

        // 3. Exact clock advance t -> t + dt at frozen midpoint q_1:
        //    dW_clk = U_clk(q_1, t + dt) - U_clk(q_1, t).
        let t_next = self.time + dt;
        let u_clk_before = self.evaluate_clock_energy_only(self.time);
        let u_clk_after = self.evaluate_clock_energy_only(t_next);
        self.energy.cumulative_clock_work += u_clk_after - u_clk_before;
        self.time = t_next;

        // 4. A2 (second half drift).
        for i in 0..n {
            self.q[i] += half_dt * self.v[i];
        }

        // 5. Recompute conservative forces at (q_{n+1}, t_{n+1}) and apply second half kick B.
        self.evaluate_forces_and_potentials(self.time);
        for i in 0..n {
            let inv_m = 1.0 / self.seg_mass[i];
            self.v[i] += half_dt * self.f_cons[i] * inv_m;
        }

        self.energy.kinetic = self.compute_kinetic();
        self.step_count += 1;

        if self.trace_capacity > 0 && self.step_count.is_multiple_of(self.trace_stride) {
            self.record_trace_frame();
        }
    }

    /// Applies the midpoint O-step (nanoscale Langevin OU or macro Coulomb+viscous friction)
    /// and returns total heat dissipated to the environment during this step.
    fn apply_o_step(&mut self, dt: f64) -> f64 {
        let n = self.v.len();
        let mut total_dq = 0.0;

        match self.regime {
            Regime::Nanoscale { temp_k, drag_kgps } => {
                let drag_red = self.scale.damping_to_reduced(drag_kgps).max(0.0);
                let kt_red = if temp_k > 0.0 {
                    self.scale.kt_reduced(temp_k)
                } else {
                    0.0
                };

                if drag_red == 0.0 {
                    self.seg_diss_step.fill(0.0);
                    return 0.0;
                }

                for i in 0..n {
                    let m = self.seg_mass[i];
                    let rod_idx = self.seg_rod[i];
                    let seg_count = self.rods[rod_idx].seg_count as f64;
                    let gamma_seg = drag_red / seg_count;
                    let c = (-gamma_seg * dt / m).exp();
                    let v_old = self.v[i];
                    let v_new = if kt_red > 0.0 {
                        let sigma = ((1.0 - c * c).max(0.0) * kt_red / m).sqrt();
                        let xi = self.sample_standard_normal();
                        c * v_old + sigma * xi
                    } else {
                        c * v_old
                    };
                    let dq = 0.5 * m * (v_old * v_old - v_new * v_new);
                    self.v[i] = v_new;
                    self.seg_diss_step[i] = dq;
                    total_dq += dq;
                }
            }
            Regime::Macro {
                static_mu,
                kinetic_mu,
                sleeve_preload_n,
                viscous_drag_kgps,
                v_reg_mps,
            } => {
                let preload_red = (sleeve_preload_n / self.scale.force_n()).max(0.0);
                let drag_red = self.scale.damping_to_reduced(viscous_drag_kgps).max(0.0);
                let v_reg_red = (v_reg_mps / self.scale.velocity_mps()).max(1.0e-6);

                for i in 0..n {
                    let m = self.seg_mass[i];
                    let rod_idx = self.seg_rod[i];
                    let seg_count = self.rods[rod_idx].seg_count as f64;
                    let gamma_seg = drag_red / seg_count;
                    let v_old = self.v[i];

                    // Viscous component first.
                    let v_visc = if gamma_seg > 0.0 {
                        v_old * (-gamma_seg * dt / m).exp()
                    } else {
                        v_old
                    };

                    // Stribeck-interpolated Coulomb normal friction from sleeve preload + side load.
                    let normal_force = preload_red / seg_count + self.seg_side_load[i];
                    let speed = v_visc.abs();
                    let mu_eff = kinetic_mu + (static_mu - kinetic_mu) * (-speed / v_reg_red).exp();
                    let f_fric_max = (mu_eff * normal_force).max(0.0);
                    let dv_max = f_fric_max * dt / m;

                    let v_new = if speed <= dv_max && self.f_cons[i].abs() <= f_fric_max {
                        // Stick condition: dry static friction holds the rod stationary.
                        0.0
                    } else if speed > 0.0 {
                        let dv = dv_max * (speed / v_reg_red).tanh();
                        v_visc.signum() * (speed - dv).max(0.0)
                    } else {
                        0.0
                    };

                    let dq = 0.5 * m * (v_old * v_old - v_new * v_new);
                    self.v[i] = v_new;
                    self.seg_diss_step[i] = dq;
                    total_dq += dq;
                }
            }
        }

        total_dq
    }

    /// Evaluates only the clock/input spring potential energy at time `t` (for exact work delta).
    fn evaluate_clock_energy_only(&self, t: f64) -> f64 {
        let mut u_clk = 0.0;
        for d in &self.drives {
            let qi = self.q[d.seg_idx];
            match d.kind {
                DriveKind::Bidirectional => {
                    let c = self.clock.value(d.phase, d.channel, t);
                    let diff = qi - c;
                    u_clk += 0.5 * d.stiffness * diff * diff;
                }
                DriveKind::PushForward => {
                    let c = self.clock.value(d.phase, d.channel, t);
                    let s = (c - qi).max(0.0);
                    u_clk += 0.5 * d.stiffness * s * s;
                }
                DriveKind::ResetBackward => {
                    let c = self.clock.value(d.phase, d.channel, t);
                    let target = 1.0 - c;
                    let s = (qi - target).max(0.0);
                    u_clk += 0.5 * d.stiffness * s * s;
                }
                DriveKind::ConstantTarget => {
                    let diff = qi - d.constant_target;
                    u_clk += 0.5 * d.stiffness * diff * diff;
                }
            }
        }
        u_clk
    }

    /// Evaluates all conservative forces and updates potential energy & active contact telemetry.
    fn evaluate_forces_and_potentials(&mut self, t: f64) {
        self.f_cons.fill(0.0);
        self.seg_steric_force.fill(0.0);
        self.seg_side_load.fill(0.0);
        self.active_contacts.clear();

        let mut u_axial = 0.0;
        let mut u_detent = 0.0;
        let mut u_stop = 0.0;
        let mut u_clock = 0.0;
        let mut u_steric = 0.0;

        // 1. Per-rod axial springs, bistable detents, and travel stops.
        for r in &self.rods {
            let start = r.seg_start;
            let count = r.seg_count;

            for i in 0..count {
                let idx = start + i;
                let qi = self.q[idx];

                // Detent potential U = 16 * E_b * q^2 * (1 - q)^2, clamped smoothly outside [-0.15, 1.15].
                if r.detent_barrier_seg > 0.0 {
                    let q_clamped = qi.clamp(-0.15, 1.15);
                    let one_minus = 1.0 - q_clamped;
                    let u =
                        16.0 * r.detent_barrier_seg * q_clamped * q_clamped * one_minus * one_minus;
                    u_detent += u;
                    if (-0.15..=1.15).contains(&qi) {
                        // -dU/dq = -32 * E_b * q * (1 - q) * (1 - 2q)
                        let f_det =
                            -32.0 * r.detent_barrier_seg * qi * one_minus * (1.0 - 2.0 * qi);
                        self.f_cons[idx] += f_det;
                    }
                }

                // Travel hard stops.
                if qi < r.travel_min {
                    let pen = r.travel_min - qi;
                    u_stop += 0.5 * r.stop_k * pen * pen;
                    self.f_cons[idx] += r.stop_k * pen;
                } else if qi > r.travel_max {
                    let pen = qi - r.travel_max;
                    u_stop += 0.5 * r.stop_k * pen * pen;
                    self.f_cons[idx] -= r.stop_k * pen;
                }

                // Axial spring to next segment.
                if i + 1 < count {
                    let next = idx + 1;
                    let dq = self.q[next] - qi;
                    u_axial += 0.5 * r.axial_k_seg * dq * dq;
                    let f = r.axial_k_seg * dq;
                    self.f_cons[idx] += f;
                    self.f_cons[next] -= f;
                }
            }
        }

        // 2. Clock and input spring drives.
        for d in &self.drives {
            let qi = self.q[d.seg_idx];
            match d.kind {
                DriveKind::Bidirectional => {
                    let c = self.clock.value(d.phase, d.channel, t);
                    let diff = qi - c;
                    u_clock += 0.5 * d.stiffness * diff * diff;
                    self.f_cons[d.seg_idx] -= d.stiffness * diff;
                }
                DriveKind::PushForward => {
                    let c = self.clock.value(d.phase, d.channel, t);
                    let s = (c - qi).max(0.0);
                    if s > 0.0 {
                        u_clock += 0.5 * d.stiffness * s * s;
                        self.f_cons[d.seg_idx] += d.stiffness * s;
                    }
                }
                DriveKind::ResetBackward => {
                    let c = self.clock.value(d.phase, d.channel, t);
                    let target = 1.0 - c;
                    let s = (qi - target).max(0.0);
                    if s > 0.0 {
                        u_clock += 0.5 * d.stiffness * s * s;
                        self.f_cons[d.seg_idx] -= d.stiffness * s;
                    }
                }
                DriveKind::ConstantTarget => {
                    let diff = qi - d.constant_target;
                    u_clock += 0.5 * d.stiffness * diff * diff;
                    self.f_cons[d.seg_idx] -= d.stiffness * diff;
                }
            }
        }

        // 3. 2-body steric interlocks.
        for il in &self.interlocks {
            let qa = self.q[il.seg_a];
            let qb = self.q[il.seg_b];
            let contact: StericContact = eval_steric_box(
                qa,
                qb,
                il.a_range,
                il.b_range,
                il.bevel_radius,
                il.stiffness,
            );
            if contact.penetration > 0.0 {
                u_steric += contact.energy;
                self.f_cons[il.seg_a] += contact.force_a;
                self.f_cons[il.seg_b] += contact.force_b;

                let fa_abs = contact.force_a.abs();
                let fb_abs = contact.force_b.abs();
                let f_mag = fa_abs.hypot(fb_abs);

                self.seg_steric_force[il.seg_a] = self.seg_steric_force[il.seg_a].max(f_mag);
                self.seg_steric_force[il.seg_b] = self.seg_steric_force[il.seg_b].max(f_mag);

                // Side load on orthogonal guide sleeves + wedge pressure-angle normal amplification.
                self.seg_side_load[il.seg_a] += fb_abs + fa_abs * il.tan_pressure;
                self.seg_side_load[il.seg_b] += fa_abs + fb_abs * il.tan_pressure;

                self.active_contacts.push(ActiveContact {
                    interlock_idx: il.interlock_idx,
                    world_anchor: il.world_anchor,
                    penetration: contact.penetration,
                    force_magnitude: f_mag,
                });
            }
        }

        self.energy.u_axial = u_axial;
        self.energy.u_detent = u_detent;
        self.energy.u_stop = u_stop;
        self.energy.u_clock = u_clock;
        self.energy.u_steric = u_steric;
    }

    fn compute_kinetic(&self) -> f64 {
        let mut k = 0.0;
        for i in 0..self.v.len() {
            k += 0.5 * self.seg_mass[i] * self.v[i] * self.v[i];
        }
        k
    }

    /// Deterministic Box-Muller standard normal sample `N(0, 1)`.
    fn sample_standard_normal(&mut self) -> f64 {
        if let Some(z) = self.normal_spare.take() {
            return z;
        }
        let u1: f64 = self.rng.random::<f64>().max(1.0e-15);
        let u2: f64 = self.rng.random::<f64>();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        self.normal_spare = Some(r * theta.sin());
        r * theta.cos()
    }

    fn record_trace_frame(&mut self) {
        if self.trace_capacity == 0 {
            return;
        }
        let rod_count = self.rods.len();
        let mut rod_q = Vec::with_capacity(rod_count);
        let mut rod_v = Vec::with_capacity(rod_count);
        let mut rod_steric_force = Vec::with_capacity(rod_count);
        let mut rod_axial_strain = Vec::with_capacity(rod_count);
        let mut rod_diss_rate = Vec::with_capacity(rod_count);

        for r in 0..rod_count {
            if let Some(snap) = self.rod_snapshot(r) {
                rod_q.push(snap.q as f32);
                rod_v.push(snap.v as f32);
                rod_steric_force.push(snap.steric_force as f32);
                rod_axial_strain.push(snap.axial_strain as f32);
                rod_diss_rate.push(snap.dissipation_rate as f32);
            }
        }

        if self.trace.len() >= self.trace_capacity {
            self.trace.pop_front();
        }
        self.trace.push_back(TraceFrame {
            time_reduced: self.time,
            phase_deg: self.clock.phase_degrees(self.time),
            rod_q,
            rod_v,
            rod_steric_force,
            rod_axial_strain,
            rod_diss_rate,
            contacts: self.active_contacts.clone(),
            energy: self.energy,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::{ClockChannel, ClockTopology};
    use crate::model::{Axis, ClockDriveSpec, InterlockSpec, RodRole, RodSpec};

    /// Benchmark 1: Conservative First-Law invariance over 100,000 steps for a multi-segment
    /// axial chain bouncing against a steric lock under a sinusoidal clock drive.
    #[test]
    fn conservative_first_law_energy_invariance() {
        let scale = UnitScale::diamond_nm();
        let k0 = scale.stiffness_npm();

        let mut blocker = RodSpec::default_for_scale(
            "blocker",
            RodRole::Input,
            Axis::X,
            0,
            [0.0, 0.0, 0.0],
            4.0,
            scale,
        );
        blocker.initial_q = 1.0;

        let mut driven = RodSpec::default_for_scale(
            "driven",
            RodRole::Logic,
            Axis::Y,
            0,
            [1.0, 0.0, 0.5],
            6.0,
            scale,
        );
        driven.segments = 4; // Multi-segment elastic rod!
        driven.initial_q = 0.0;

        let spec = CircuitSpec {
            name: "conservative_test".to_owned(),
            description: "First-law conservation test".to_owned(),
            scale,
            regime: Regime::conservative(),
            clock: ClockSchedule::new(ClockTopology::Retractile { num_phases: 1 }, 40.0),
            dt_reduced: 0.002,
            rods: vec![blocker, driven],
            knobs: Vec::new(),
            drives: vec![
                ClockDriveSpec {
                    rod: 0,
                    segment: 0,
                    phase: 0,
                    channel: ClockChannel::Main,
                    kind: DriveKind::ConstantTarget,
                    constant_target: 1.0,
                    stiffness_npm: 80.0 * k0,
                },
                ClockDriveSpec {
                    rod: 1,
                    segment: 0,
                    phase: 0,
                    channel: ClockChannel::Main,
                    kind: DriveKind::Bidirectional,
                    constant_target: 0.0,
                    stiffness_npm: 12.0 * k0,
                },
            ],
            interlocks: vec![InterlockSpec {
                rod_a: 0,
                seg_a: 0,
                rod_b: 1,
                seg_b: 2,
                a_range: [0.45, 1.3],
                b_range: [0.22, 1.3],
                bevel_radius: 0.05,
                stiffness_npm: 100.0 * k0,
                world_anchor: [1.0, 1.0, 0.25],
                pressure_angle_rad: 0.0,
            }],
            guides: Vec::new(),
        };

        let mut world = SimWorld::new(spec, 42).unwrap();
        world.set_trace_recording(0, 1);

        let mut peak_e = 1.0e-9_f64;
        let mut max_residual = 0.0_f64;

        for _ in 0..100_000 {
            world.step_one();
            let e = world.energy();
            peak_e = peak_e
                .max(e.mechanical().abs())
                .max(e.cumulative_clock_work.abs());
            max_residual = max_residual.max(e.first_law_residual().abs());
        }

        let rel_err = max_residual / peak_e;
        assert!(
            rel_err < 1.0e-4,
            "First-Law energy drift too large: rel_err={rel_err:.3e} (max_res={max_residual:.3e}, peak_e={peak_e:.3e})"
        );
    }

    /// Benchmark 2: Langevin BAOAB thermostat equilibrates a damped nanoscale rod at 300 K
    /// to `<0.5 m v^2> = 0.5 k_B T` within statistical tolerance.
    #[test]
    fn boltzmann_equilibration_at_300k() {
        let scale = UnitScale::diamond_nm();
        let k0 = scale.stiffness_npm();
        let temp_k = 300.0;

        let rod = RodSpec::default_for_scale(
            "thermostat_probe",
            RodRole::Logic,
            Axis::X,
            0,
            [0.0, 0.0, 0.0],
            3.0,
            scale,
        );

        let spec = CircuitSpec {
            name: "boltzmann_probe".to_owned(),
            description: "Equipartition verification".to_owned(),
            scale,
            regime: Regime::Nanoscale {
                temp_k,
                // Fast equilibration: gamma = 0.5 * M0 / T0 -> tau = 2 ps.
                drag_kgps: 0.5 * scale.damping_kgps(),
            },
            clock: ClockSchedule::new(ClockTopology::Retractile { num_phases: 1 }, 100.0),
            dt_reduced: 0.01,
            rods: vec![rod],
            knobs: Vec::new(),
            drives: vec![ClockDriveSpec {
                rod: 0,
                segment: 0,
                phase: 0,
                channel: ClockChannel::Main,
                kind: DriveKind::ConstantTarget,
                constant_target: 0.5,
                stiffness_npm: 10.0 * k0,
            }],
            interlocks: Vec::new(),
            guides: Vec::new(),
        };

        let mut world = SimWorld::new(spec, 1337).unwrap();
        world.set_trace_recording(0, 1);

        // Burn-in 5,000 steps (50 ps = 25 damping times).
        world.step_n(5_000);

        // Average kinetic energy over 200,000 steps (2 ns = 1000 damping times).
        let samples = 200_000_u64;
        let mut ke_sum = 0.0;
        for _ in 0..samples {
            world.step_one();
            ke_sum += world.energy().kinetic;
        }
        let mean_ke = ke_sum / (samples as f64);
        let target_ke = 0.5 * scale.kt_reduced(temp_k);
        let rel_err = (mean_ke - target_ke).abs() / target_ke;

        assert!(
            rel_err < 0.05,
            "Equipartition failed: mean_ke={mean_ke:.6e}, target={target_ke:.6e}, rel_err={rel_err:.4}"
        );
    }
}
