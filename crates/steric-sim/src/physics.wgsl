// WGSL BAOAB Langevin + zero-scatter CSR steric SDF + coupled ResonantFlywheel + parallel
// workgroup tree reductions for `steric-sim` (Phase 3 P3-A, 100k-1M+ rods).
//
// Zero CPU->GPU upload per frame: `update_rod_render_states` writes directly into the shared
// `RodRenderState` storage buffer read by `steric-app`'s wgpu CAD vertex shader, while
// `world_state` maintains live coupled flywheel dynamics and exact First-Law energy telemetry.

const PI: f32 = 3.141592653589793;
const TAU: f32 = 6.283185307179586;
const INV_TAU: f32 = 0.15915494309189535;
const INV_TWO_POW_32: f32 = 2.3283064365386963e-10;
const RAD_TO_U32_TICKS: f32 = 683565275.5764316; // 2^32 / TAU
const WG_SIZE: u32 = 256u;
const MAX_WG_X: u32 = 65535u;

// Static simulation & flywheel constants (uploaded once per circuit load).
struct SimParams {
    seg_count: u32,
    rod_count: u32,
    num_workgroups: u32,
    // 0 = Retractile, 1 = FourPhasePipelined, 2 = ReversiblePipelined
    clock_topology: u32,
    num_phases: u32,
    // 0 = Kinematic, 1 = ResonantFlywheel
    is_flywheel: u32,
    temp_enabled: u32,
    base_seed: u32,
    dt: f32,
    half_dt: f32,
    inv_period: f32,
    // Exact f64-precomputed kinematic phase advance in 2^-32 cycle ticks per step.
    du_ticks: f32,
    fw_inertia_red: f32,
    fw_inv_inertia: f32,
    fw_c_damp: f32,
    fw_kp: f32,
    fw_target_omega: f32,
    fw_torque_limit: f32,
    flexure_k_red: f32,
    flexure_rest_q: f32,
    // Level-2 physical cam-follower clock train parameters (zero overhead when cam_enabled == 0).
    cam_enabled: u32,
    bar_count: u32,
    cam_desmodromic: u32,
    cam_is_conservative: u32,
    cam_base_radius: f32,
    cam_half_backlash: f32,
    cam_mu_static: f32,
    cam_mu_kinetic: f32,
    cam_visc_c: f32,
    // Exact f64-precomputed `1.0 - fw_c_damp = -expm1(-gamma_fw * dt / I)` (zero f32 cancellation).
    fw_one_minus_c_damp: f32,
    _cam_pad1: u32,
    _cam_pad2: u32,
}

// GPU-resident dynamic world, flywheel, Level-2 clock-train telemetry & 8-phase bar positions (208 bytes).
struct GpuWorldState {
    time_red: f32,
    cycle_u: f32,
    fw_theta: f32,
    fw_omega: f32,
    fw_tau_cons: f32,
    fw_omega_min: f32,
    fw_omega_max: f32,
    fw_kinetic: f32,
    kinetic: f32,
    u_axial: f32,
    u_detent: f32,
    u_stop: f32,
    u_clock: f32,
    u_steric: f32,
    cum_clock_work: f32,
    cum_dissipation: f32,
    fw_bearing_loss: f32,
    ext_drive_work: f32,
    fw_energy_injected: f32,
    fw_energy_returned: f32,
    initial_mechanical: f32,
    active_contacts: u32,
    step_count: u32,
    // 32-bit fixed-point phase in [0, 1) + sub-tick fractional error = 56-bit fast-math-proof phase!
    phase_u32: u32,
    sub_tick_err: f32,
    // Level-2 physical cam-follower clock-train energy & wedging diagnostics.
    clock_bar_kinetic: f32,
    u_cam: f32,
    clock_train_dissipation: f32,
    max_clock_skew_strokes: f32,
    peak_clock_skew_strokes: f32,
    peak_pressure_angle_deg: f32,
    peak_mu_tan_alpha: f32,
    peak_contact_force: f32,
    wedge_steps: u32,
    wedged_phase_mask: u32,
    worst_wedge_phase_ch: u32,
    worst_wedge_angle_deg: f32,
    worst_wedge_alpha_deg: f32,
    worst_wedge_mu_tan_a: f32,
    worst_wedge_force: f32,
    worst_wedge_torque: f32,
    phase_bar_q: array<f32, 8>,
    // High-precision deviation `fw_omega - fw_target_omega` (1000x finer f32 ULP on I >= 1e6 flywheels).
    fw_omega_dev: f32,
    _pad1: u32,
    _pad2: u32,
}

// 64 bytes per segment (static after circuit load).
struct SegParams {
    inv_mass: f32,
    mass: f32,
    ou_c: f32,
    ou_sigma: f32,
    detent_barrier: f32,
    travel_min: f32,
    travel_max: f32,
    stop_k: f32,
    axial_k_prev: f32,
    axial_k_next: f32,
    rod_idx: u32,
    detent_gate_phase: u32, // 0xffffffffu = unmodulated static detent
    drive_offset: u32,
    drive_count: u32,
    csr_offset: u32,
    csr_count: u32,
}

// 32 bytes per segment (dynamic state updated in-place on GPU).
struct SegState {
    q: f32,
    v: f32,
    f_cons: f32,
    steric_force: f32,
    diss_step: f32,
    rng_state: u32,
    batch_diss: f32,
    batch_clk_work: f32,
}

// 32 bytes per CSR interlock entry (zero-scatter per-segment adjacency + cubic anharmonic wall).
struct CsrInterlock {
    // Bits 0..31 = other_seg index; bit 31 = is_rod_a flag.
    other_seg_flag: u32,
    cubic_stiffness: f32,
    bevel_radius: f32,
    stiffness: f32,
    a_lo: f32,
    a_hi: f32,
    b_lo: f32,
    b_hi: f32,
}

// 16 bytes per CSR-sorted clock/input drive entry.
struct SegDrive {
    // bits 0..15: phase, bits 16..19: channel (0=Main,1=Push,2=Reset,3=DetentGate),
    // bits 20..23: kind (0=Bidirectional,1=PushForward,2=ResetBackward,3=ConstantTarget)
    flags: u32,
    const_goal: f32,
    stiffness: f32,
    // Active clock-bar index in `0..16`, or `0xffffffffu` for ConstantTarget / DetentGate.
    bar_idx: u32,
}

// 64 bytes per physical lumped rigid clock bar (`MAX_GPU_CLOCK_BARS = 16`).
struct GpuClockBar {
    phase: u32,
    channel: u32,
    stuck: u32,
    wedged: u32,
    q: f32,
    v: f32,
    f_cons: f32,
    mass: f32,
    inv_mass: f32,
    k_cam: f32,
    k_ret: f32,
    f_cam_normal: f32,
    tan_alpha: f32,
    cam_r_eff: f32,
    ds_dtheta: f32,
    _pad: f32,
}

// 32 bytes per rod (static metadata for render-state reduction).
struct RodMeta {
    seg_start: u32,
    seg_count: u32,
    angle_start: f32,
    angle_sweep: f32,
    pivot_x: f32,
    pivot_y: f32,
    pivot_z: f32,
    _pad: f32,
}

// 32 bytes per rod: exact binary ABI shared with `steric-app/src/shaders.wgsl` (`RodGpuState`).
struct RodRenderState {
    q: f32,
    steric_force: f32,
    diss_rate: f32,
    angle_start: f32,
    pivot_x: f32,
    pivot_y: f32,
    pivot_z: f32,
    angle_sweep: f32,
}

// 96 bytes per workgroup for deterministic 2-level tree reductions (energies + up to 16 clock bars).
struct WorkgroupPartial {
    // Part 1 uses: a.x = sum_dq_step, a.y = sum_dw_clk
    // Part 2 uses: a = (tau_load, kinetic, u_axial, u_detent)
    //              b = (u_stop, u_clock, u_steric, active_contacts_f32)
    //              bar_f0..bar_f3 = Newton's-3rd-law rod reaction forces on clock bars `0..16`
    a: vec4<f32>,
    b: vec4<f32>,
    bar_f0: vec4<f32>,
    bar_f1: vec4<f32>,
    bar_f2: vec4<f32>,
    bar_f3: vec4<f32>,
}

@group(0) @binding(0)
var<uniform> sim_p: SimParams;

@group(0) @binding(1)
var<storage, read> seg_params: array<SegParams>;

@group(0) @binding(2)
var<storage, read_write> seg_states: array<SegState>;

@group(0) @binding(3)
var<storage, read> csr_interlocks: array<CsrInterlock>;

@group(0) @binding(4)
var<storage, read> seg_drives: array<SegDrive>;

@group(0) @binding(5)
var<storage, read_write> world_state: GpuWorldState;

@group(0) @binding(6)
var<storage, read> rod_meta: array<RodMeta>;

@group(0) @binding(7)
var<storage, read_write> rod_render: array<RodRenderState>;

@group(0) @binding(8)
var<storage, read_write> wg_partials: array<WorkgroupPartial>;

@group(0) @binding(9)
var<storage, read_write> clock_bars: array<GpuClockBar>;

var<workgroup> sh_a: array<vec4<f32>, 256>;
var<workgroup> sh_b: array<vec4<f32>, 256>;

fn pcg_next(state_val: u32) -> u32 {
    let next_s = state_val * 747796405u + 2891336453u;
    let word = ((next_s >> ((next_s >> 28u) + 4u)) ^ next_s) * 277803737u;
    return (word >> 22u) ^ word;
}

fn sample_normal(seed_in: u32) -> f32 {
    let r1 = pcg_next(seed_in);
    let r2 = pcg_next(r1);
    let u1 = max((f32(r1) + 0.5) * 2.3283064365e-10, 1.0e-7);
    let u2 = (f32(r2) + 0.5) * 2.3283064365e-10;
    return sqrt(-2.0 * log(u1)) * cos(TAU * u2);
}

fn wrap_unit(x: f32) -> f32 {
    let f = x - floor(x);
    return select(f, 0.0, f >= 1.0);
}

fn wrap_tau(x: f32) -> f32 {
    let f = x - TAU * floor(x * INV_TAU);
    return select(f, 0.0, f >= TAU);
}

// Smooth C^1 raised-cosine trapezoid returning `vec2(val, dval/dx)`.
fn raised_cosine_trapezoid(
    x: f32,
    rise_start: f32,
    rise_end: f32,
    fall_start: f32,
    fall_end: f32,
) -> vec2<f32> {
    if x <= rise_start || x >= fall_end || rise_end > fall_start {
        return vec2<f32>(0.0, 0.0);
    }
    if x < rise_end {
        let w = rise_end - rise_start;
        let s = (x - rise_start) / w;
        return vec2<f32>(0.5 * (1.0 - cos(PI * s)), 0.5 * PI * sin(PI * s) / w);
    }
    if x <= fall_start {
        return vec2<f32>(1.0, 0.0);
    }
    let w = fall_end - fall_start;
    let s = (x - fall_start) / w;
    return vec2<f32>(0.5 * (1.0 + cos(PI * s)), -0.5 * PI * sin(PI * s) / w);
}

// Smooth C^1 raised-cosine pulse returning `vec2(val, dval/ds)` on `s in [0, 1]`.
fn raised_cosine_pulse(s: f32) -> vec2<f32> {
    if s < 0.0 || s > 1.0 {
        return vec2<f32>(0.0, 0.0);
    }
    return vec2<f32>(0.5 * (1.0 - cos(TAU * s)), PI * sin(TAU * s));
}

// Exact mirror of `clock.rs::ClockSchedule::value_and_deriv_at_cycle_fraction`, returning
// `vec2(c(u), dc/dtheta)` where `dc/dtheta = (dc/du) / TAU`.
fn eval_clock_val_dtheta(phase: u32, channel: u32, u_in: f32) -> vec2<f32> {
    let u = wrap_unit(u_in);
    if sim_p.clock_topology == 0u {
        // Retractile { num_phases }
        let n = max(sim_p.num_phases, 1u);
        let p = min(phase, n - 1u);
        let total_slots = f32(2u * n + 2u);
        let s = u * total_slots;
        let rise_start = f32(p);
        let rise_end = rise_start + 1.0;
        let fall_start = f32(2u * n - p);
        let fall_end = fall_start + 1.0;
        var res = vec2<f32>(0.0, 0.0);
        if channel <= 1u {
            res = raised_cosine_trapezoid(s, rise_start, rise_end, fall_start, fall_end);
        } else if channel == 2u {
            if s >= fall_start && s <= fall_end {
                let inv_w = 1.0 / (fall_end - fall_start);
                let pr = raised_cosine_pulse((s - fall_start) * inv_w);
                res = vec2<f32>(pr.x, pr.y * inv_w);
            }
        } else {
            res = raised_cosine_trapezoid(
                s,
                rise_end + 0.08,
                rise_end + 0.28,
                fall_start - 0.28,
                fall_start - 0.08,
            );
        }
        return vec2<f32>(res.x, res.y * total_slots * INV_TAU);
    } else if sim_p.clock_topology == 1u {
        // FourPhasePipelined
        let p = phase % 4u;
        let u_local = wrap_unit(u - 0.25 * f32(p));
        var res = vec2<f32>(0.0, 0.0);
        if channel == 1u {
            if u_local >= 0.0 && u_local < 0.24 {
                let inv_w = 1.0 / 0.24;
                let pr = raised_cosine_pulse(u_local * inv_w);
                res = vec2<f32>(pr.x, pr.y * inv_w);
            }
        } else if channel == 2u {
            if u_local >= 0.52 && u_local < 0.76 {
                let inv_w = 1.0 / 0.24;
                let pr = raised_cosine_pulse((u_local - 0.52) * inv_w);
                res = vec2<f32>(pr.x, pr.y * inv_w);
            }
        } else if channel == 0u {
            res = raised_cosine_trapezoid(u_local, 0.0, 0.18, 0.50, 0.68);
        } else {
            res = raised_cosine_trapezoid(u_local, 0.24, 0.28, 0.46, 0.50);
        }
        return vec2<f32>(res.x, res.y * INV_TAU);
    } else {
        // ReversiblePipelined (8-phase SCRL)
        let p = phase % 8u;
        let u_local = wrap_unit(u - 0.125 * f32(p));
        var res = vec2<f32>(0.0, 0.0);
        if channel <= 1u {
            res = raised_cosine_trapezoid(u_local, 0.0, 0.125, 0.375, 0.500);
        } else if channel == 2u {
            if u_local >= 0.375 && u_local <= 0.500 {
                let inv_w = 1.0 / 0.125;
                let pr = raised_cosine_pulse((u_local - 0.375) * inv_w);
                res = vec2<f32>(pr.x, pr.y * inv_w);
            }
        } else {
            res = raised_cosine_trapezoid(u_local, 0.140, 0.180, 0.320, 0.360);
        }
        return vec2<f32>(res.x, res.y * INV_TAU);
    }
}

// Exact C^1-smooth 2D rounded-rectangle steric SDF matching `steric.rs::eval_steric_box`.
// Computes flat-face distances directly against `a_lo`/`a_hi` and `b_lo`/`b_hi` to avoid `f32`
// cancellation (`c_a - h_a - r`) at stiff contact boundaries.
// Returns `vec3(force_on_this_seg, force_magnitude, energy_full_pair)`.
fn eval_steric_force(q_a: f32, q_b: f32, il: CsrInterlock) -> vec3<f32> {
    let a_lo = min(il.a_lo, il.a_hi);
    let a_hi = max(il.a_lo, il.a_hi);
    let b_lo = min(il.b_lo, il.b_hi);
    let b_hi = max(il.b_lo, il.b_hi);
    let h_a = 0.5 * (a_hi - a_lo);
    let h_b = 0.5 * (b_hi - b_lo);
    if h_a <= 0.0 || h_b <= 0.0 || (il.stiffness <= 0.0 && il.cubic_stiffness <= 0.0) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }

    let r = clamp(il.bevel_radius, 0.0, min(h_a, h_b) * 0.99);
    let hi_side_a = q_a >= 0.5 * (a_lo + a_hi);
    let hi_side_b = q_b >= 0.5 * (b_lo + b_hi);
    let sx = select(-1.0, 1.0, hi_side_a);
    let sy = select(-1.0, 1.0, hi_side_b);

    // Direct signed distance to flat box faces (`px_edge == px - r` with zero `c_a - h_a` loss).
    let px_edge = select(a_lo - q_a, q_a - a_hi, hi_side_a);
    let py_edge = select(b_lo - q_b, q_b - b_hi, hi_side_b);
    let px = px_edge + r;
    let py = py_edge + r;

    var sdf = 0.0;
    var nx = 0.0;
    var ny = 0.0;
    if px > 0.0 && py > 0.0 {
        let dist = sqrt(px * px + py * py);
        sdf = dist - r;
        if dist > 1.0e-7 {
            nx = sx * (px / dist);
            ny = sy * (py / dist);
        } else {
            nx = sx * 0.70710678;
            ny = sy * 0.70710678;
        }
    } else if px_edge > py_edge {
        sdf = px_edge;
        nx = sx;
        ny = 0.0;
    } else {
        sdf = py_edge;
        nx = 0.0;
        ny = sy;
    }

    if sdf >= 0.0 {
        return vec3<f32>(0.0, 0.0, 0.0);
    }

    let pen = -sdf;
    let pen2 = pen * pen;
    let k1 = max(il.stiffness, 0.0);
    let k3 = max(il.cubic_stiffness, 0.0);
    let f_mag = k1 * pen + k3 * pen2 * pen;
    let energy = 0.5 * k1 * pen2 + 0.25 * k3 * pen2 * pen2;
    let is_rod_a = (il.other_seg_flag & 0x80000000u) != 0u;
    let f_self = select(f_mag * ny, f_mag * nx, is_rod_a);
    return vec3<f32>(f_self, f_mag, energy);
}

fn workgroup_linear_id(wg_id: vec3<u32>) -> u32 {
    return wg_id.x + wg_id.y * MAX_WG_X;
}

// Evaluates exact backlash-gapped cam-to-follower contact `vec2(u_contact, f_cam_to_bar)`.
fn eval_cam_contact(k_cam: f32, s: f32, b: f32) -> vec2<f32> {
    let k_eff = max(k_cam, 0.1);
    let half_gap = max(sim_p.cam_half_backlash, 0.0);
    let delta = s - b;
    if delta > half_gap {
        let pen = delta - half_gap;
        return vec2<f32>(0.5 * k_eff * pen * pen, k_eff * pen);
    }
    if delta < -half_gap && sim_p.cam_desmodromic != 0u {
        let pen = delta + half_gap;
        return vec2<f32>(0.5 * k_eff * pen * pen, k_eff * pen);
    }
    return vec2<f32>(0.0, 0.0);
}

// Pass 1: B (half-kick) -> A1 (half-drift) -> O (exact OU thermostat) -> Kinematic clock work -> A2
// plus workgroup tree reduction of `(dq_step, dw_clk)`.
@compute @workgroup_size(256, 1, 1)
fn step_baoab_part1(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let idx = gid.x + gid.y * (MAX_WG_X * WG_SIZE);
    var dq_step = 0.0;
    var dw_clk = 0.0;

    if idx < sim_p.seg_count {
        let p = seg_params[idx];
        var st = seg_states[idx];

        // 1. Half kick B + first half drift A1 -> midpoint `q_mid`.
        var v = st.v + sim_p.half_dt * st.f_cons * p.inv_mass;
        let q_mid = st.q + sim_p.half_dt * v;

        // 2. Exact Ornstein-Uhlenbeck midpoint O-step.
        let v_old = v;
        if p.ou_c < 0.9999999 {
            if sim_p.temp_enabled != 0u && p.ou_sigma > 0.0 {
                let step_mix = world_state.step_count * 22695477u + sim_p.base_seed * 1664525u;
                let next_seed = pcg_next(st.rng_state ^ step_mix ^ (idx * 1664525u + 1013904223u));
                v = p.ou_c * v_old + p.ou_sigma * sample_normal(next_seed);
                st.rng_state = next_seed;
            } else {
                v = p.ou_c * v_old;
            }
        }
        dq_step = 0.5 * p.mass * (v_old * v_old - v * v);
        st.diss_step = dq_step;

        // 3. In Kinematic mode, accumulate exact midpoint symplectic clock & detent-gate work.
        //    In PhysicalCamLumped mode, rod drives couple to frozen `clock_bars[bi].q` while
        //    cam-contact work `U_cam(b, s(t_next)) - U_cam(b, s(t_prev))` is computed in `finalize_part1`.
        if sim_p.is_flywheel == 0u {
            let u_prev = world_state.cycle_u;
            let u_next = wrap_unit(u_prev + sim_p.dt * sim_p.inv_period);
            if sim_p.cam_enabled == 0u {
                let d_end = p.drive_offset + p.drive_count;
                for (var d_i = p.drive_offset; d_i < d_end; d_i = d_i + 1u) {
                    let drv = seg_drives[d_i];
                    let kind = (drv.flags >> 20u) & 15u;
                    if kind == 3u {
                        continue;
                    }
                    let phase = drv.flags & 0xffffu;
                    let channel = (drv.flags >> 16u) & 15u;
                    let c0 = eval_clock_val_dtheta(phase, channel, u_prev).x;
                    let c1 = eval_clock_val_dtheta(phase, channel, u_next).x;
                    if c0 == c1 {
                        continue;
                    }
                    if kind == 0u {
                        let d0 = q_mid - c0;
                        let d1 = q_mid - c1;
                        dw_clk += 0.5 * drv.stiffness * (d1 * d1 - d0 * d0);
                    } else if kind == 1u {
                        let s0 = max(c0 - q_mid, 0.0);
                        let s1 = max(c1 - q_mid, 0.0);
                        dw_clk += 0.5 * drv.stiffness * (s1 * s1 - s0 * s0);
                    } else if kind == 2u {
                        let s0 = max(q_mid - (1.0 - c0), 0.0);
                        let s1 = max(q_mid - (1.0 - c1), 0.0);
                        dw_clk += 0.5 * drv.stiffness * (s1 * s1 - s0 * s0);
                    }
                }
            }
            if p.detent_barrier > 0.0 && p.detent_gate_phase != 0xffffffffu {
                let g0 = eval_clock_val_dtheta(p.detent_gate_phase, 3u, u_prev).x;
                let g1 = eval_clock_val_dtheta(p.detent_gate_phase, 3u, u_next).x;
                let dg = g1 - g0;
                if dg != 0.0 {
                    let qc = clamp(q_mid, -0.15, 1.15);
                    let om = 1.0 - qc;
                    dw_clk += dg * 16.0 * p.detent_barrier * qc * qc * om * om;
                }
            }
        }

        // 4. Second half drift A2 + fold any deferred batch dissipation/clock work into reduction.
        dq_step += st.batch_diss;
        dw_clk += st.batch_clk_work;
        st.batch_diss = 0.0;
        st.batch_clk_work = 0.0;
        st.q = q_mid + sim_p.half_dt * v;
        st.v = v;
        seg_states[idx] = st;
    }

    sh_a[lid.x] = vec4<f32>(dq_step, dw_clk, 0.0, 0.0);
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
        if lid.x < stride {
            sh_a[lid.x] += sh_a[lid.x + stride];
        }
        workgroupBarrier();
    }
    if lid.x == 0u {
        let wid = workgroup_linear_id(wg_id);
        if wid < sim_p.num_workgroups {
            wg_partials[wid].a = sh_a[0];
        }
    }
}

// Pass 1b (single workgroup): reduce `(dq_step, dw_clk)` across workgroups and advance
// kinematic clock OR coupled ResonantFlywheel `(theta, omega)` through B1 -> A1 -> O -> A2.
@compute @workgroup_size(256, 1, 1)
fn finalize_part1(@builtin(local_invocation_id) lid: vec3<u32>) {
    var acc = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    for (var i = lid.x; i < sim_p.num_workgroups; i = i + WG_SIZE) {
        acc += wg_partials[i].a;
    }
    sh_a[lid.x] = acc;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
        if lid.x < stride {
            sh_a[lid.x] += sh_a[lid.x + stride];
        }
        workgroupBarrier();
    }
    if lid.x == 0u {
        let sum_dq = sh_a[0].x;
        let sum_dw = sh_a[0].y;
        world_state.cum_dissipation += sum_dq;
        world_state.time_red += sim_p.dt;
        let u_prev = world_state.cycle_u;

        // Level-2 physical clock bars: B1 + A1 + Moreau stick-slip O-step & wedging diagnostics.
        var dq_cam_bar = 0.0;
        if sim_p.cam_enabled != 0u && sim_p.bar_count > 0u {
            let mu_s = max(sim_p.cam_mu_static, 0.0);
            let mu_k = max(sim_p.cam_mu_kinetic, 0.0);
            let has_friction = mu_s > 0.0 || mu_k > 0.0;
            let v_reg = 0.02;
            let angle_deg = wrap_unit(u_prev) * 360.0;
            var any_wedged = false;

            for (var bi = 0u; bi < sim_p.bar_count; bi = bi + 1u) {
                var bar = clock_bars[bi];
                // 1. B1 + A1 with pre-kick static stick guard (eliminates O(dt^2) wedge creep).
                let f_n = abs(bar.f_cam_normal);
                let f_static = mu_s * f_n * bar.tan_alpha;
                if (bar.stuck != 0u || bar.v == 0.0) && f_static > 0.0 && abs(bar.f_cons) <= f_static {
                    bar.stuck = 1u;
                    bar.v = 0.0;
                } else {
                    bar.stuck = 0u;
                    bar.v += sim_p.half_dt * bar.f_cons * bar.inv_mass;
                    bar.q += sim_p.half_dt * bar.v;
                }

                // 2. Wedging diagnostic & O-step guideway friction.
                let alpha_deg = atan(bar.tan_alpha) * (180.0 / PI);
                let mu_tan_a = mu_s * bar.tan_alpha;
                world_state.peak_pressure_angle_deg = max(world_state.peak_pressure_angle_deg, alpha_deg);
                world_state.peak_mu_tan_alpha = max(world_state.peak_mu_tan_alpha, mu_tan_a);
                world_state.peak_contact_force = max(world_state.peak_contact_force, f_n);

                let is_pushing_ramp = (bar.f_cam_normal * bar.ds_dtheta > 0.0) && (f_n > 1.0e-6);
                let wedged = is_pushing_ramp && (mu_tan_a >= 1.0);
                bar.wedged = select(0u, 1u, wedged);
                if wedged {
                    any_wedged = true;
                    if bar.phase < 32u {
                        world_state.wedged_phase_mask = world_state.wedged_phase_mask | (1u << bar.phase);
                    }
                    let torque = abs(bar.f_cam_normal * bar.ds_dtheta);
                    let no_prev = world_state.worst_wedge_phase_ch == 0xffffffffu;
                    let replace = no_prev
                        || (mu_tan_a > world_state.worst_wedge_mu_tan_a + 1.0e-6)
                        || (f_n > world_state.worst_wedge_force);
                    if replace {
                        world_state.worst_wedge_phase_ch = (bar.phase & 0xffffu) | ((bar.channel & 0xffffu) << 16u);
                        world_state.worst_wedge_angle_deg = angle_deg;
                        world_state.worst_wedge_alpha_deg = alpha_deg;
                        world_state.worst_wedge_mu_tan_a = mu_tan_a;
                        world_state.worst_wedge_force = f_n;
                        world_state.worst_wedge_torque = torque;
                    }
                }

                let v_old = bar.v;
                if !has_friction {
                    bar.stuck = 0u;
                } else {
                    let v_visc = select(v_old * sim_p.cam_visc_c, v_old, sim_p.cam_is_conservative != 0u);
                    let f_perp = f_n * bar.tan_alpha;
                    let speed = abs(v_visc);
                    // Clamp `speed / v_reg` to 20.0 before `exp`/`tanh`: `exp(-20) < f32::EPSILON`
                    // and `tanh(20) == 1.0_f32`, while preventing Apple Metal fast-math `tanh(x)`
                    // from overflowing `exp(2x)` to `NaN` for `x > 44.36` (`speed > 0.887`).
                    let x_reg = min(speed / v_reg, 20.0);
                    let mu_eff = mu_k + (mu_s - mu_k) * exp(-x_reg);
                    let f_fric_max = max(mu_eff * f_perp, 0.0);
                    let dv_max = f_fric_max * sim_p.dt * bar.inv_mass;

                    var v_new = 0.0;
                    if wedged || (speed <= dv_max && abs(bar.f_cons) <= f_static) {
                        bar.stuck = select(0u, 1u, abs(bar.f_cons) <= f_static || wedged);
                        v_new = 0.0;
                    } else if speed > 0.0 {
                        bar.stuck = 0u;
                        let dv = dv_max * tanh(x_reg);
                        v_new = sign(v_visc) * max(speed - dv, 0.0);
                    } else {
                        bar.stuck = 0u;
                        v_new = 0.0;
                    }
                    dq_cam_bar += 0.5 * bar.mass * (v_old * v_old - v_new * v_new);
                    bar.v = v_new;
                }
                clock_bars[bi] = bar;
            }
            if any_wedged {
                world_state.wedge_steps += 1u;
            }
        }

        if sim_p.is_flywheel == 0u {
            // Exact 32-bit fixed-point + sub-tick residual phase advance (fast-math-proof 56-bit accuracy).
            let total_ticks = sim_p.du_ticks + world_state.sub_tick_err;
            let i_ticks = i32(round(total_ticks));
            world_state.sub_tick_err = total_ticks - f32(i_ticks);
            world_state.phase_u32 = world_state.phase_u32 + bitcast<u32>(i_ticks);
            let u_next = f32(world_state.phase_u32) * INV_TWO_POW_32;
            world_state.cycle_u = u_next;
            world_state.fw_theta = u_next * TAU;

            var dw_cam = 0.0;
            if sim_p.cam_enabled != 0u && sim_p.bar_count > 0u {
                for (var bi = 0u; bi < sim_p.bar_count; bi = bi + 1u) {
                    let bar = clock_bars[bi];
                    let s0 = eval_clock_val_dtheta(bar.phase, bar.channel, u_prev).x;
                    let s1 = eval_clock_val_dtheta(bar.phase, bar.channel, u_next).x;
                    if s0 != s1 {
                        let u0 = eval_cam_contact(bar.k_cam, s0, bar.q).x;
                        let u1 = eval_cam_contact(bar.k_cam, s1, bar.q).x;
                        dw_cam += u1 - u0;
                    }
                }
                world_state.clock_train_dissipation += dq_cam_bar;
            }
            world_state.cum_clock_work += sum_dw + dw_cam;
        } else {
            // Coupled flywheel B1 + A1 + bearing Q-damping + cam sliding drag + replenishment drive + A2.
            // Integrating `w_dev = omega - target_omega` keeps ~1e-12 ULP precision on I >= 1e6 flywheels
            // even under GPU fast-math, while `fw_one_minus_c_damp` avoids `1.0 - c_damp` cancellation.
            let w0 = sim_p.fw_target_omega;
            var w_dev = world_state.fw_omega_dev;

            w_dev += sim_p.half_dt * world_state.fw_tau_cons * sim_p.fw_inv_inertia;
            let w_half = w0 + w_dev;

            let dw_damp = -w_half * sim_p.fw_one_minus_c_damp;
            w_dev += dw_damp;
            let w_damped = w0 + w_dev;
            let dq_bearing = 0.5 * sim_p.fw_inertia_red * (w_half + w_damped) * (-dw_damp);

            var dq_cam_slide = 0.0;
            if sim_p.cam_enabled != 0u && sim_p.cam_mu_kinetic > 0.0 && sim_p.bar_count > 0u {
                var tau_slide = 0.0;
                for (var bi = 0u; bi < sim_p.bar_count; bi = bi + 1u) {
                    let bar = clock_bars[bi];
                    tau_slide += sim_p.cam_mu_kinetic * abs(bar.f_cam_normal) * bar.cam_r_eff;
                }
                let dw_slide = min(tau_slide * sim_p.dt * sim_p.fw_inv_inertia, abs(w_damped));
                let sgn = sign(w_damped);
                w_dev -= sgn * dw_slide;
                let w_after = w0 + w_dev;
                dq_cam_slide = 0.5 * sim_p.fw_inertia_red * (w_damped + w_after) * (sgn * dw_slide);
            }
            let w_after_slide = w0 + w_dev;

            let tau_drv = clamp(
                -sim_p.fw_kp * w_dev,
                -sim_p.fw_torque_limit,
                sim_p.fw_torque_limit,
            );
            let dw_drv = sim_p.dt * tau_drv * sim_p.fw_inv_inertia;
            w_dev += dw_drv;
            let w_new = w0 + w_dev;
            let dw_ext = 0.5 * sim_p.fw_inertia_red * (w_after_slide + w_new) * dw_drv;

            // Fast-math-proof fixed-point phase advance (`dtheta = half_dt * (w_half + w_new)`).
            let dtheta = sim_p.half_dt * (w_half + w_new);
            let total_ticks = dtheta * RAD_TO_U32_TICKS + world_state.sub_tick_err;
            let i_ticks = i32(round(total_ticks));
            world_state.sub_tick_err = total_ticks - f32(i_ticks);
            world_state.phase_u32 = world_state.phase_u32 + bitcast<u32>(i_ticks);
            world_state.cycle_u = f32(world_state.phase_u32) * INV_TWO_POW_32;
            world_state.fw_theta = world_state.cycle_u * TAU;
            world_state.fw_omega = w_new;
            world_state.fw_omega_dev = w_dev;
            world_state.fw_bearing_loss += dq_bearing;
            world_state.clock_train_dissipation += dq_cam_bar + dq_cam_slide;
            world_state.ext_drive_work += dw_ext;
        }

        // Level-2 physical clock bars: second half drift A2.
        if sim_p.cam_enabled != 0u && sim_p.bar_count > 0u {
            for (var bi = 0u; bi < sim_p.bar_count; bi = bi + 1u) {
                var bar = clock_bars[bi];
                if bar.stuck == 0u {
                    bar.q += sim_p.half_dt * bar.v;
                    clock_bars[bi] = bar;
                }
            }
        }
    }
}

// Pass 2: Zero-scatter conservative force gather (axial + detent + travel stops + CSR drives +
// CSR steric SDF), second half kick B, and workgroup tree reduction of `(tau_load, K, U_*, contacts)`.
@compute @workgroup_size(256, 1, 1)
fn step_baoab_part2(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let idx = gid.x + gid.y * (MAX_WG_X * WG_SIZE);
    var tau_load = 0.0;
    var kinetic = 0.0;
    var u_axial = 0.0;
    var u_detent = 0.0;
    var u_stop = 0.0;
    var u_clock = 0.0;
    var u_steric = 0.0;
    var contacts_f = 0.0;
    var bar_f: array<f32, 16>;
    if sim_p.cam_enabled != 0u {
        for (var bi = 0u; bi < 16u; bi = bi + 1u) {
            bar_f[bi] = 0.0;
        }
    }

    if idx < sim_p.seg_count {
        let p = seg_params[idx];
        var st = seg_states[idx];
        let qi = st.q;
        let u_now = world_state.cycle_u;
        let want_torque = sim_p.is_flywheel != 0u;

        var f_total = 0.0;
        var max_steric = 0.0;

        // 1. Bistable / adiabatically modulated detent potential.
        if p.detent_barrier > 0.0 {
            var g_scale = 1.0;
            var dg_dtheta = 0.0;
            if p.detent_gate_phase != 0xffffffffu {
                let gd = eval_clock_val_dtheta(p.detent_gate_phase, 3u, u_now);
                g_scale = gd.x;
                dg_dtheta = gd.y;
            }
            let eff_detent = p.detent_barrier * g_scale;
            let det_dtheta = p.detent_barrier * dg_dtheta;
            if eff_detent > 0.0 || det_dtheta != 0.0 {
                let qc = clamp(qi, -0.15, 1.15);
                let om = 1.0 - qc;
                let base = 16.0 * qc * qc * om * om;
                u_detent += eff_detent * base;
                if want_torque && det_dtheta != 0.0 {
                    tau_load -= det_dtheta * base;
                }
                if eff_detent > 0.0 && qi >= -0.15 && qi <= 1.15 {
                    f_total += -32.0 * eff_detent * qi * (1.0 - qi) * (1.0 - 2.0 * qi);
                }
            }
        }

        // 1b. Monolithic silicon MEMS folded-beam compliant flexure suspension spring.
        if sim_p.flexure_k_red > 0.0 {
            let n_seg = f32(max(rod_meta[p.rod_idx].seg_count, 1u));
            let k_flex_seg = sim_p.flexure_k_red / n_seg;
            let df = qi - sim_p.flexure_rest_q;
            u_axial += 0.5 * k_flex_seg * df * df;
            f_total -= k_flex_seg * df;
        }

        // 2. Travel hard stops.
        if qi < p.travel_min {
            let pen = p.travel_min - qi;
            u_stop += 0.5 * p.stop_k * pen * pen;
            f_total += p.stop_k * pen;
        } else if qi > p.travel_max {
            let pen = qi - p.travel_max;
            u_stop += 0.5 * p.stop_k * pen * pen;
            f_total -= p.stop_k * pen;
        }

        // 3. Axial elastic springs (only `next` accumulates `u_axial` -> zero double-counting).
        if p.axial_k_prev > 0.0 && idx > 0u {
            let q_prev = seg_states[idx - 1u].q;
            f_total -= p.axial_k_prev * (qi - q_prev);
        }
        if p.axial_k_next > 0.0 && (idx + 1u) < sim_p.seg_count {
            let dq = seg_states[idx + 1u].q - qi;
            u_axial += 0.5 * p.axial_k_next * dq * dq;
            f_total += p.axial_k_next * dq;
        }

        // 4. Compliant clock & input drives + analytic flywheel reaction torque `-dU_clk/dtheta`
        //    (or exact Newton's-3rd-law rod <-> physical ClockBar coupling when `cam_enabled != 0`).
        let d_end = p.drive_offset + p.drive_count;
        for (var d_i = p.drive_offset; d_i < d_end; d_i = d_i + 1u) {
            let drv = seg_drives[d_i];
            let phase = drv.flags & 0xffffu;
            let channel = (drv.flags >> 16u) & 15u;
            let kind = (drv.flags >> 20u) & 15u;
            if kind == 3u {
                let diff = qi - drv.const_goal;
                u_clock += 0.5 * drv.stiffness * diff * diff;
                f_total -= drv.stiffness * diff;
            } else if sim_p.cam_enabled != 0u && drv.bar_idx < 16u {
                let bi = drv.bar_idx;
                let b_q = clock_bars[bi].q;
                if kind == 0u {
                    let diff = qi - b_q;
                    let f = drv.stiffness * diff;
                    u_clock += 0.5 * f * diff;
                    f_total -= f;
                    bar_f[bi] += f;
                } else if kind == 1u {
                    let s = max(b_q - qi, 0.0);
                    if s > 0.0 {
                        let f = drv.stiffness * s;
                        u_clock += 0.5 * f * s;
                        f_total += f;
                        bar_f[bi] -= f;
                    }
                } else if kind == 2u {
                    let s = max(qi - (1.0 - b_q), 0.0);
                    if s > 0.0 {
                        let f = drv.stiffness * s;
                        u_clock += 0.5 * f * s;
                        f_total -= f;
                        bar_f[bi] -= f;
                    }
                }
            } else if kind == 0u {
                let cd = eval_clock_val_dtheta(phase, channel, u_now);
                let diff = qi - cd.x;
                u_clock += 0.5 * drv.stiffness * diff * diff;
                f_total -= drv.stiffness * diff;
                if want_torque {
                    tau_load += drv.stiffness * diff * cd.y;
                }
            } else if kind == 1u {
                let cd = eval_clock_val_dtheta(phase, channel, u_now);
                let s = max(cd.x - qi, 0.0);
                if s > 0.0 {
                    u_clock += 0.5 * drv.stiffness * s * s;
                    f_total += drv.stiffness * s;
                    if want_torque {
                        tau_load -= drv.stiffness * s * cd.y;
                    }
                }
            } else if kind == 2u {
                let cd = eval_clock_val_dtheta(phase, channel, u_now);
                let s = max(qi - (1.0 - cd.x), 0.0);
                if s > 0.0 {
                    u_clock += 0.5 * drv.stiffness * s * s;
                    f_total -= drv.stiffness * s;
                    if want_torque {
                        tau_load -= drv.stiffness * s * cd.y;
                    }
                }
            }
        }

        // 5. Zero-scatter CSR 2-body steric interlock force & energy gather.
        let c_end = p.csr_offset + p.csr_count;
        for (var c_i = p.csr_offset; c_i < c_end; c_i = c_i + 1u) {
            let il = csr_interlocks[c_i];
            let other_seg = il.other_seg_flag & 0x7fffffffu;
            let is_rod_a = (il.other_seg_flag & 0x80000000u) != 0u;
            let q_other = seg_states[other_seg].q;
            let q_a = select(q_other, qi, is_rod_a);
            let q_b = select(qi, q_other, is_rod_a);
            let res = eval_steric_force(q_a, q_b, il);
            f_total += res.x;
            max_steric = max(max_steric, res.y);
            // Each interlock appears twice in CSR (rod_a and rod_b): count 0.5 energy per side
            // and 1 active contact only on the `is_rod_a` side.
            u_steric += 0.5 * res.z;
            if is_rod_a && res.y > 0.0 {
                contacts_f += 1.0;
            }
        }

        // 6. Second half kick B + kinetic energy.
        st.f_cons = f_total;
        st.steric_force = max_steric;
        let v_next = st.v + sim_p.half_dt * f_total * p.inv_mass;
        st.v = v_next;
        seg_states[idx] = st;
        kinetic = 0.5 * p.mass * v_next * v_next;
    }

    sh_a[lid.x] = vec4<f32>(tau_load, kinetic, u_axial, u_detent);
    sh_b[lid.x] = vec4<f32>(u_stop, u_clock, u_steric, contacts_f);
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
        if lid.x < stride {
            sh_a[lid.x] += sh_a[lid.x + stride];
            sh_b[lid.x] += sh_b[lid.x + stride];
        }
        workgroupBarrier();
    }
    if lid.x == 0u {
        let wid = workgroup_linear_id(wg_id);
        if wid < sim_p.num_workgroups {
            wg_partials[wid].a = sh_a[0];
            wg_partials[wid].b = sh_b[0];
        }
    }

    // Zero-extra-shared-memory 8/16-bar parallel tree reduction when Level-2 cam mode is active.
    if sim_p.cam_enabled != 0u {
        workgroupBarrier();
        sh_a[lid.x] = vec4<f32>(bar_f[0], bar_f[1], bar_f[2], bar_f[3]);
        sh_b[lid.x] = vec4<f32>(bar_f[4], bar_f[5], bar_f[6], bar_f[7]);
        workgroupBarrier();
        for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
            if lid.x < stride {
                sh_a[lid.x] += sh_a[lid.x + stride];
                sh_b[lid.x] += sh_b[lid.x + stride];
            }
            workgroupBarrier();
        }
        if lid.x == 0u {
            let wid = workgroup_linear_id(wg_id);
            if wid < sim_p.num_workgroups {
                wg_partials[wid].bar_f0 = sh_a[0];
                wg_partials[wid].bar_f1 = sh_b[0];
            }
        }
        if sim_p.bar_count > 8u {
            workgroupBarrier();
            sh_a[lid.x] = vec4<f32>(bar_f[8], bar_f[9], bar_f[10], bar_f[11]);
            sh_b[lid.x] = vec4<f32>(bar_f[12], bar_f[13], bar_f[14], bar_f[15]);
            workgroupBarrier();
            for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
                if lid.x < stride {
                    sh_a[lid.x] += sh_a[lid.x + stride];
                    sh_b[lid.x] += sh_b[lid.x + stride];
                }
                workgroupBarrier();
            }
            if lid.x == 0u {
                let wid = workgroup_linear_id(wg_id);
                if wid < sim_p.num_workgroups {
                    wg_partials[wid].bar_f2 = sh_a[0];
                    wg_partials[wid].bar_f3 = sh_b[0];
                }
            }
        }
    }
}

// Pass 2b (single workgroup): reduce `(tau_load, K, U_*, contacts)` and (when Level-2 cam mode is
// active) per-bar rod reaction forces across workgroups, evaluate cam-to-follower contact & B2
// on every clock bar, complete coupled ResonantFlywheel B2, and update live telemetry.
@compute @workgroup_size(256, 1, 1)
fn finalize_part2(@builtin(local_invocation_id) lid: vec3<u32>) {
    var acc_a = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var acc_b = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    for (var i = lid.x; i < sim_p.num_workgroups; i = i + WG_SIZE) {
        acc_a += wg_partials[i].a;
        acc_b += wg_partials[i].b;
    }
    sh_a[lid.x] = acc_a;
    sh_b[lid.x] = acc_b;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
        if lid.x < stride {
            sh_a[lid.x] += sh_a[lid.x + stride];
            sh_b[lid.x] += sh_b[lid.x + stride];
        }
        workgroupBarrier();
    }
    let sum_a = sh_a[0];
    let sum_b = sh_b[0];

    var total_bar_f: array<f32, 16>;
    if sim_p.cam_enabled != 0u {
        workgroupBarrier();
        var acc_f0 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        var acc_f1 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        for (var i = lid.x; i < sim_p.num_workgroups; i = i + WG_SIZE) {
            acc_f0 += wg_partials[i].bar_f0;
            acc_f1 += wg_partials[i].bar_f1;
        }
        sh_a[lid.x] = acc_f0;
        sh_b[lid.x] = acc_f1;
        workgroupBarrier();
        for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
            if lid.x < stride {
                sh_a[lid.x] += sh_a[lid.x + stride];
                sh_b[lid.x] += sh_b[lid.x + stride];
            }
            workgroupBarrier();
        }
        if lid.x == 0u {
            let f0 = sh_a[0];
            let f1 = sh_b[0];
            total_bar_f[0] = f0.x;
            total_bar_f[1] = f0.y;
            total_bar_f[2] = f0.z;
            total_bar_f[3] = f0.w;
            total_bar_f[4] = f1.x;
            total_bar_f[5] = f1.y;
            total_bar_f[6] = f1.z;
            total_bar_f[7] = f1.w;
        }
        if sim_p.bar_count > 8u {
            workgroupBarrier();
            var acc_f2 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
            var acc_f3 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
            for (var i = lid.x; i < sim_p.num_workgroups; i = i + WG_SIZE) {
                acc_f2 += wg_partials[i].bar_f2;
                acc_f3 += wg_partials[i].bar_f3;
            }
            sh_a[lid.x] = acc_f2;
            sh_b[lid.x] = acc_f3;
            workgroupBarrier();
            for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
                if lid.x < stride {
                    sh_a[lid.x] += sh_a[lid.x + stride];
                    sh_b[lid.x] += sh_b[lid.x + stride];
                }
                workgroupBarrier();
            }
            if lid.x == 0u {
                let f2 = sh_a[0];
                let f3 = sh_b[0];
                total_bar_f[8] = f2.x;
                total_bar_f[9] = f2.y;
                total_bar_f[10] = f2.z;
                total_bar_f[11] = f2.w;
                total_bar_f[12] = f3.x;
                total_bar_f[13] = f3.y;
                total_bar_f[14] = f3.z;
                total_bar_f[15] = f3.w;
            }
        }
    }

    if lid.x == 0u {
        var sum_tau = sum_a.x;
        let u_now = world_state.cycle_u;

        if sim_p.cam_enabled != 0u && sim_p.bar_count > 0u {
            let r0 = max(sim_p.cam_base_radius, 0.05);
            let mu_s = max(sim_p.cam_mu_static, 0.0);
            var u_cam = 0.0;
            var max_skew = 0.0;
            var bar_kinetic = 0.0;

            for (var bi = 0u; bi < sim_p.bar_count; bi = bi + 1u) {
                var bar = clock_bars[bi];
                let cd = eval_clock_val_dtheta(bar.phase, bar.channel, u_now);
                let s = cd.x;
                let ds = cd.y;
                let cf = eval_cam_contact(bar.k_cam, s, bar.q);
                let u_c = cf.x;
                let f_cam = cf.y;
                u_cam += u_c;

                var f_bar = f_cam + total_bar_f[bi];
                if bar.k_ret > 0.0 {
                    u_cam += 0.5 * bar.k_ret * bar.q * bar.q;
                    f_bar -= bar.k_ret * bar.q;
                }
                if sim_p.is_flywheel != 0u && f_cam != 0.0 {
                    sum_tau -= f_cam * ds;
                }

                let r_eff = max(r0 + s, 0.05);
                let tan_a = abs(ds) / r_eff;
                max_skew = max(max_skew, abs(bar.q - s));

                bar.f_cons = f_bar;
                bar.f_cam_normal = f_cam;
                bar.tan_alpha = tan_a;
                bar.cam_r_eff = r_eff;
                bar.ds_dtheta = ds;

                // Clock-bar second half kick B2 with Moreau static-stick guard.
                if bar.stuck != 0u {
                    let f_static = mu_s * abs(f_cam) * tan_a;
                    if abs(bar.f_cons) <= f_static {
                        bar.v = 0.0;
                    } else {
                        bar.stuck = 0u;
                        bar.v += sim_p.half_dt * bar.f_cons * bar.inv_mass;
                    }
                } else {
                    bar.v += sim_p.half_dt * bar.f_cons * bar.inv_mass;
                }
                bar_kinetic += 0.5 * bar.mass * bar.v * bar.v;
                clock_bars[bi] = bar;
            }

            world_state.clock_bar_kinetic = bar_kinetic;
            world_state.u_cam = u_cam;
            world_state.max_clock_skew_strokes = max_skew;
            world_state.peak_clock_skew_strokes = max(world_state.peak_clock_skew_strokes, max_skew);

            // Populate 8-phase live bar displacements for zero-stall 3D clock-bus rail rendering.
            let n_ph = min(max(sim_p.num_phases, 1u), 8u);
            for (var p = 0u; p < 8u; p = p + 1u) {
                if p >= n_ph {
                    world_state.phase_bar_q[p] = 0.0;
                    continue;
                }
                var found_main = false;
                var main_q = 0.0;
                var has_push = false;
                var push_q = 0.0;
                var has_reset = false;
                var reset_q = 0.0;
                for (var bi = 0u; bi < sim_p.bar_count; bi = bi + 1u) {
                    let bar = clock_bars[bi];
                    if bar.phase == p {
                        if bar.channel == 0u {
                            found_main = true;
                            main_q = bar.q;
                        } else if bar.channel == 1u {
                            has_push = true;
                            push_q = bar.q;
                        } else if bar.channel == 2u {
                            has_reset = true;
                            reset_q = bar.q;
                        }
                    }
                }
                if found_main {
                    world_state.phase_bar_q[p] = main_q;
                } else {
                    var eff = eval_clock_val_dtheta(p, 0u, u_now).x;
                    if has_push {
                        let s_push = eval_clock_val_dtheta(p, 1u, u_now).x;
                        eff -= max(s_push - push_q, 0.0);
                    }
                    if has_reset {
                        let s_reset = eval_clock_val_dtheta(p, 2u, u_now).x;
                        eff += max(s_reset - reset_q, 0.0);
                    }
                    world_state.phase_bar_q[p] = clamp(eff, -0.25, 1.25);
                }
            }
        } else {
            world_state.clock_bar_kinetic = 0.0;
            world_state.u_cam = 0.0;
            world_state.max_clock_skew_strokes = 0.0;
        }

        world_state.kinetic = sum_a.y;
        world_state.u_axial = sum_a.z;
        world_state.u_detent = sum_a.w;
        world_state.u_stop = sum_b.x;
        world_state.u_clock = sum_b.y;
        world_state.u_steric = sum_b.z;
        world_state.active_contacts = u32(round(sum_b.w));
        world_state.step_count += 1u;

        if sim_p.is_flywheel != 0u {
            let tau_prev = world_state.fw_tau_cons;
            let de_exchange = -0.5 * (tau_prev + sum_tau) * world_state.fw_omega * sim_p.dt;
            if de_exchange > 0.0 {
                world_state.fw_energy_injected += de_exchange;
            } else {
                world_state.fw_energy_returned += -de_exchange;
            }
            let w_dev_final =
                world_state.fw_omega_dev + sim_p.half_dt * sum_tau * sim_p.fw_inv_inertia;
            let w_final = sim_p.fw_target_omega + w_dev_final;
            world_state.fw_omega_dev = w_dev_final;
            world_state.fw_omega = w_final;
            world_state.fw_tau_cons = sum_tau;
            world_state.fw_omega_min = min(world_state.fw_omega_min, w_final);
            world_state.fw_omega_max = max(world_state.fw_omega_max, w_final);
            world_state.fw_kinetic = 0.5 * sim_p.fw_inertia_red * w_final * w_final;
        }
    }
}

// Fast kinematic-only intermediate Pass 1: B1 + A1 + O + midpoint work + A2, accumulating
// `(dq, dw_clk)` per-segment in `batch_diss`/`batch_clk_work` with zero workgroup barriers.
@compute @workgroup_size(256, 1, 1)
fn step_baoab_part1_fast(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * (MAX_WG_X * WG_SIZE);
    if idx >= sim_p.seg_count {
        return;
    }
    let p = seg_params[idx];
    var st = seg_states[idx];

    var v = st.v + sim_p.half_dt * st.f_cons * p.inv_mass;
    let q_mid = st.q + sim_p.half_dt * v;

    let v_old = v;
    if p.ou_c < 0.9999999 {
        if sim_p.temp_enabled != 0u && p.ou_sigma > 0.0 {
            let step_mix = world_state.step_count * 22695477u + sim_p.base_seed * 1664525u;
            let next_seed = pcg_next(st.rng_state ^ step_mix ^ (idx * 1664525u + 1013904223u));
            v = p.ou_c * v_old + p.ou_sigma * sample_normal(next_seed);
            st.rng_state = next_seed;
        } else {
            v = p.ou_c * v_old;
        }
    }
    let dq_step = 0.5 * p.mass * (v_old * v_old - v * v);
    st.diss_step = dq_step;
    st.batch_diss += dq_step;

    var dw_clk = 0.0;
    let u_prev = world_state.cycle_u;
    let u_next = wrap_unit(u_prev + sim_p.dt * sim_p.inv_period);
    let d_end = p.drive_offset + p.drive_count;
    for (var d_i = p.drive_offset; d_i < d_end; d_i = d_i + 1u) {
        let drv = seg_drives[d_i];
        let kind = (drv.flags >> 20u) & 15u;
        if kind == 3u {
            continue;
        }
        let phase = drv.flags & 0xffffu;
        let channel = (drv.flags >> 16u) & 15u;
        let c0 = eval_clock_val_dtheta(phase, channel, u_prev).x;
        let c1 = eval_clock_val_dtheta(phase, channel, u_next).x;
        if c0 == c1 {
            continue;
        }
        if kind == 0u {
            let d0 = q_mid - c0;
            let d1 = q_mid - c1;
            dw_clk += 0.5 * drv.stiffness * (d1 * d1 - d0 * d0);
        } else if kind == 1u {
            let s0 = max(c0 - q_mid, 0.0);
            let s1 = max(c1 - q_mid, 0.0);
            dw_clk += 0.5 * drv.stiffness * (s1 * s1 - s0 * s0);
        } else if kind == 2u {
            let s0 = max(q_mid - (1.0 - c0), 0.0);
            let s1 = max(q_mid - (1.0 - c1), 0.0);
            dw_clk += 0.5 * drv.stiffness * (s1 * s1 - s0 * s0);
        }
    }
    if p.detent_barrier > 0.0 && p.detent_gate_phase != 0xffffffffu {
        let g0 = eval_clock_val_dtheta(p.detent_gate_phase, 3u, u_prev).x;
        let g1 = eval_clock_val_dtheta(p.detent_gate_phase, 3u, u_next).x;
        let dg = g1 - g0;
        if dg != 0.0 {
            let qc = clamp(q_mid, -0.15, 1.15);
            let om = 1.0 - qc;
            dw_clk += dg * 16.0 * p.detent_barrier * qc * qc * om * om;
        }
    }
    st.batch_clk_work += dw_clk;
    st.q = q_mid + sim_p.half_dt * v;
    st.v = v;
    seg_states[idx] = st;
}

// Fast 1-thread kinematic clock advance between `step_baoab_part1_fast` and `step_baoab_part2_fast`.
@compute @workgroup_size(1, 1, 1)
fn advance_kinematic_clock_fast() {
    world_state.time_red += sim_p.dt;
    let total_ticks = sim_p.du_ticks + world_state.sub_tick_err;
    let i_ticks = i32(round(total_ticks));
    world_state.sub_tick_err = total_ticks - f32(i_ticks);
    world_state.phase_u32 = world_state.phase_u32 + bitcast<u32>(i_ticks);
    world_state.cycle_u = f32(world_state.phase_u32) * INV_TWO_POW_32;
    world_state.fw_theta = world_state.cycle_u * TAU;
    world_state.step_count += 1u;
}

// Fast kinematic-only intermediate Pass 2: conservative forces + B2 with zero reduction overhead.
@compute @workgroup_size(256, 1, 1)
fn step_baoab_part2_fast(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * (MAX_WG_X * WG_SIZE);
    if idx >= sim_p.seg_count {
        return;
    }
    let p = seg_params[idx];
    var st = seg_states[idx];
    let qi = st.q;
    let u_now = world_state.cycle_u;

    var f_total = 0.0;
    var max_steric = 0.0;

    if p.detent_barrier > 0.0 {
        var g_scale = 1.0;
        if p.detent_gate_phase != 0xffffffffu {
            g_scale = eval_clock_val_dtheta(p.detent_gate_phase, 3u, u_now).x;
        }
        let eff_detent = p.detent_barrier * g_scale;
        if eff_detent > 0.0 && qi >= -0.15 && qi <= 1.15 {
            f_total += -32.0 * eff_detent * qi * (1.0 - qi) * (1.0 - 2.0 * qi);
        }
    }

    if sim_p.flexure_k_red > 0.0 {
        let n_seg = f32(max(rod_meta[p.rod_idx].seg_count, 1u));
        let k_flex_seg = sim_p.flexure_k_red / n_seg;
        f_total -= k_flex_seg * (qi - sim_p.flexure_rest_q);
    }

    if qi < p.travel_min {
        f_total += p.stop_k * (p.travel_min - qi);
    } else if qi > p.travel_max {
        f_total -= p.stop_k * (qi - p.travel_max);
    }

    if p.axial_k_prev > 0.0 && idx > 0u {
        f_total -= p.axial_k_prev * (qi - seg_states[idx - 1u].q);
    }
    if p.axial_k_next > 0.0 && (idx + 1u) < sim_p.seg_count {
        f_total += p.axial_k_next * (seg_states[idx + 1u].q - qi);
    }

    let d_end = p.drive_offset + p.drive_count;
    for (var d_i = p.drive_offset; d_i < d_end; d_i = d_i + 1u) {
        let drv = seg_drives[d_i];
        let phase = drv.flags & 0xffffu;
        let channel = (drv.flags >> 16u) & 15u;
        let kind = (drv.flags >> 20u) & 15u;
        if kind == 0u {
            let c_val = eval_clock_val_dtheta(phase, channel, u_now).x;
            f_total -= drv.stiffness * (qi - c_val);
        } else if kind == 1u {
            let c_val = eval_clock_val_dtheta(phase, channel, u_now).x;
            let s = max(c_val - qi, 0.0);
            if s > 0.0 {
                f_total += drv.stiffness * s;
            }
        } else if kind == 2u {
            let c_val = eval_clock_val_dtheta(phase, channel, u_now).x;
            let s = max(qi - (1.0 - c_val), 0.0);
            if s > 0.0 {
                f_total -= drv.stiffness * s;
            }
        } else {
            f_total -= drv.stiffness * (qi - drv.const_goal);
        }
    }

    let c_end = p.csr_offset + p.csr_count;
    for (var c_i = p.csr_offset; c_i < c_end; c_i = c_i + 1u) {
        let il = csr_interlocks[c_i];
        let other_seg = il.other_seg_flag & 0x7fffffffu;
        let is_rod_a = (il.other_seg_flag & 0x80000000u) != 0u;
        let q_other = seg_states[other_seg].q;
        let q_a = select(q_other, qi, is_rod_a);
        let q_b = select(qi, q_other, is_rod_a);
        let res = eval_steric_force(q_a, q_b, il);
        f_total += res.x;
        max_steric = max(max_steric, res.y);
    }

    st.f_cons = f_total;
    st.steric_force = max_steric;
    st.v = st.v + sim_p.half_dt * f_total * p.inv_mass;
    seg_states[idx] = st;
}

// Pass 3 (once per render frame): reduce segment states into shared `RodRenderState` buffer.
@compute @workgroup_size(256, 1, 1)
fn update_rod_render_states(@builtin(global_invocation_id) gid: vec3<u32>) {
    let rod_i = gid.x + gid.y * (MAX_WG_X * WG_SIZE);
    if rod_i >= sim_p.rod_count {
        return;
    }
    let info = rod_meta[rod_i];
    let count = max(info.seg_count, 1u);
    var q_sum = 0.0;
    var max_steric = 0.0;
    var diss_sum = 0.0;
    for (var s = 0u; s < count; s = s + 1u) {
        let st = seg_states[info.seg_start + s];
        q_sum += st.q;
        max_steric = max(max_steric, st.steric_force);
        diss_sum += st.diss_step;
    }
    let inv_dt = select(0.0, 1.0 / sim_p.dt, sim_p.dt > 0.0);
    var out_st: RodRenderState;
    out_st.q = q_sum / f32(count);
    out_st.steric_force = max_steric;
    out_st.diss_rate = diss_sum * inv_dt;
    out_st.angle_start = info.angle_start;
    out_st.pivot_x = info.pivot_x;
    out_st.pivot_y = info.pivot_y;
    out_st.pivot_z = info.pivot_z;
    out_st.angle_sweep = info.angle_sweep;
    rod_render[rod_i] = out_st;
}
