// WGSL BAOAB Langevin + zero-scatter CSR steric SDF compute physics for `steric-sim` (Phase 2 P4).
//
// Designed for 100k-1M+ rod nanomechanical fabrics with zero CPU->GPU state upload per frame:
// `update_rod_render_states` writes directly into the shared `RodGpuState` storage buffer read
// by `steric-app`'s wgpu CAD vertex shader.

struct SimUniforms {
    seg_count: u32,
    rod_count: u32,
    dt: f32,
    half_dt: f32,
    temp_enabled: u32,
    step_seed: u32,
    step_idx: u32,
    max_phases: u32,
}

// 64 bytes per segment (static after circuit load)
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

// 32 bytes per segment (dynamic state updated in-place on GPU)
struct SegState {
    q: f32,
    v: f32,
    f_cons: f32,
    steric_force: f32,
    diss_step: f32,
    rng_state: u32,
    _pad0: u32,
    _pad1: u32,
}

// 32 bytes per CSR interlock entry (zero-scatter per-segment adjacency)
struct CsrInterlock {
    other_seg: u32,
    is_rod_a: u32,
    bevel_radius: f32,
    stiffness: f32,
    a_lo: f32,
    a_hi: f32,
    b_lo: f32,
    b_hi: f32,
}

// 16 bytes per CSR-sorted clock/input drive entry
struct SegDrive {
    // bits 0..15: phase (0..63), bits 16..19: channel (0=Main,1=Push,2=Reset,3=DetentGate),
    // bits 20..23: kind (0=Bidirectional,1=PushForward,2=ResetBackward,3=ConstantTarget)
    flags: u32,
    const_goal: f32,
    stiffness: f32,
    _pad: f32,
}

// 32 bytes per rod (static metadata for render-state reduction)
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

// 32 bytes per rod: exact binary ABI shared with `steric-app/src/shaders.wgsl` (`RodGpuState`)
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

@group(0) @binding(0)
var<uniform> sim_u: SimUniforms;

@group(0) @binding(1)
var<storage, read> seg_params: array<SegParams>;

@group(0) @binding(2)
var<storage, read_write> seg_states: array<SegState>;

@group(0) @binding(3)
var<storage, read> csr_interlocks: array<CsrInterlock>;

@group(0) @binding(4)
var<storage, read> seg_drives: array<SegDrive>;

// Clock waveform lookup table: `clock_vals[step_idx * 64u + phase]` holds `vec4(Main, Push, Reset, DetentGate)`.
@group(0) @binding(5)
var<storage, read> clock_vals: array<vec4<f32>>;

@group(0) @binding(6)
var<storage, read> rod_meta: array<RodMeta>;

@group(0) @binding(7)
var<storage, read_write> rod_render: array<RodRenderState>;

// Deterministic PCG32 hash for per-segment Langevin thermal noise.
fn pcg_next(state_val: u32) -> u32 {
    let next_s = state_val * 747796405u + 2891336453u;
    let word = ((next_s >> ((next_s >> 28u) + 4u)) ^ next_s) * 277803737u;
    return (word >> 22u) ^ word;
}

fn sample_normal_pair(seed_in: u32) -> vec2<f32> {
    let r1 = pcg_next(seed_in);
    let r2 = pcg_next(r1);
    let u1 = max((f32(r1) + 0.5) * 2.3283064365e-10, 1.0e-7);
    let u2 = (f32(r2) + 0.5) * 2.3283064365e-10;
    let radius = sqrt(-2.0 * log(u1));
    let theta = 6.28318530718 * u2;
    return vec2<f32>(radius * cos(theta), f32(r2));
}

fn read_clock(phase: u32, channel: u32) -> f32 {
    let row = clock_vals[sim_u.step_idx * 64u + min(phase, 63u)];
    switch channel {
        case 0u: { return row.x; }
        case 1u: { return row.y; }
        case 2u: { return row.z; }
        default: { return row.w; }
    }
}

// Exact C^1-smooth 2D rounded-rectangle steric SDF matching `steric.rs::eval_steric_box`.
// Returns `vec2(force_on_this_seg, force_magnitude)`.
fn eval_steric_force(q_a: f32, q_b: f32, il: CsrInterlock) -> vec2<f32> {
    let c_a = 0.5 * (il.a_lo + il.a_hi);
    let c_b = 0.5 * (il.b_lo + il.b_hi);
    let h_a = 0.5 * abs(il.a_hi - il.a_lo);
    let h_b = 0.5 * abs(il.b_hi - il.b_lo);
    if h_a <= 0.0 || h_b <= 0.0 || il.stiffness <= 0.0 {
        return vec2<f32>(0.0, 0.0);
    }

    let r = clamp(il.bevel_radius, 0.0, min(h_a, h_b) * 0.99);
    let dx = q_a - c_a;
    let dy = q_b - c_b;
    let sx = select(-1.0, 1.0, dx >= 0.0);
    let sy = select(-1.0, 1.0, dy >= 0.0);

    let bx = max(h_a - r, 0.0);
    let by = max(h_b - r, 0.0);
    let px = abs(dx) - bx;
    let py = abs(dy) - by;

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
    } else if px > py {
        sdf = px - r;
        nx = sx;
        ny = 0.0;
    } else {
        sdf = py - r;
        nx = 0.0;
        ny = sy;
    }

    if sdf >= 0.0 {
        return vec2<f32>(0.0, 0.0);
    }

    let f_mag = il.stiffness * (-sdf);
    let f_self = select(f_mag * ny, f_mag * nx, il.is_rod_a != 0u);
    return vec2<f32>(f_self, f_mag);
}

// Pass 1: B (half-kick) -> A1 (half-drift) -> O (exact OU thermostat) -> A2 (half-drift).
@compute @workgroup_size(256, 1, 1)
fn step_baoab_part1(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 16776960u; // 65535 * 256
    if idx >= sim_u.seg_count {
        return;
    }
    let p = seg_params[idx];
    var st = seg_states[idx];

    // 1. Half kick B + first half drift A1.
    var v = st.v + sim_u.half_dt * st.f_cons * p.inv_mass;
    var q = st.q + sim_u.half_dt * v;

    // 2. Exact Ornstein-Uhlenbeck midpoint O-step.
    let v_old = v;
    if p.ou_c < 0.9999999 {
        if sim_u.temp_enabled != 0u && p.ou_sigma > 0.0 {
            let next_seed = pcg_next(st.rng_state ^ sim_u.step_seed ^ (idx * 1664525u + 1013904223u));
            let nrm = sample_normal_pair(next_seed);
            v = p.ou_c * v_old + p.ou_sigma * nrm.x;
            st.rng_state = next_seed;
        } else {
            v = p.ou_c * v_old;
        }
    }
    st.diss_step = 0.5 * p.mass * (v_old * v_old - v * v);

    // 3. Second half drift A2.
    q = q + sim_u.half_dt * v;

    st.q = q;
    st.v = v;
    seg_states[idx] = st;
}

// Pass 2: Zero-scatter force gather (axial + detent + travel stops + CSR drives + CSR steric SDF)
// followed by second half kick B.
@compute @workgroup_size(256, 1, 1)
fn step_baoab_part2(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 16776960u;
    if idx >= sim_u.seg_count {
        return;
    }
    let p = seg_params[idx];
    var st = seg_states[idx];
    let qi = st.q;
    var f_total = 0.0;
    var max_steric = 0.0;

    // 1. Bistable / adiabatically modulated detent potential `U = 16 * E_eff * q^2 * (1-q)^2`.
    if p.detent_barrier > 0.0 {
        var g_scale = 1.0;
        if p.detent_gate_phase != 0xffffffffu {
            g_scale = read_clock(p.detent_gate_phase, 3u);
        }
        let eff_detent = p.detent_barrier * g_scale;
        if eff_detent > 0.0 && qi >= -0.15 && qi <= 1.15 {
            f_total += -32.0 * eff_detent * qi * (1.0 - qi) * (1.0 - 2.0 * qi);
        }
    }

    // 2. Travel hard stops.
    if qi < p.travel_min {
        f_total += p.stop_k * (p.travel_min - qi);
    } else if qi > p.travel_max {
        f_total -= p.stop_k * (qi - p.travel_max);
    }

    // 3. Axial elastic springs to neighboring segments on the same rod.
    if p.axial_k_prev > 0.0 && idx > 0u {
        let q_prev = seg_states[idx - 1u].q;
        f_total -= p.axial_k_prev * (qi - q_prev);
    }
    if p.axial_k_next > 0.0 && (idx + 1u) < sim_u.seg_count {
        let q_next = seg_states[idx + 1u].q;
        f_total += p.axial_k_next * (q_next - qi);
    }

    // 4. Compliant clock and input drives (CSR slice per segment).
    let d_end = p.drive_offset + p.drive_count;
    for (var d_i = p.drive_offset; d_i < d_end; d_i = d_i + 1u) {
        let drv = seg_drives[d_i];
        let phase = drv.flags & 0xffffu;
        let channel = (drv.flags >> 16u) & 15u;
        let kind = (drv.flags >> 20u) & 15u;
        if kind == 0u {
            let c = read_clock(phase, channel);
            f_total -= drv.stiffness * (qi - c);
        } else if kind == 1u {
            let c = read_clock(phase, channel);
            let s = max(c - qi, 0.0);
            f_total += drv.stiffness * s;
        } else if kind == 2u {
            let c = read_clock(phase, channel);
            let s = max(qi - (1.0 - c), 0.0);
            f_total -= drv.stiffness * s;
        } else {
            f_total -= drv.stiffness * (qi - drv.const_goal);
        }
    }

    // 5. Zero-scatter CSR 2-body steric interlock force gather.
    let c_end = p.csr_offset + p.csr_count;
    for (var c_i = p.csr_offset; c_i < c_end; c_i = c_i + 1u) {
        let il = csr_interlocks[c_i];
        let q_other = seg_states[il.other_seg].q;
        let q_a = select(q_other, qi, il.is_rod_a != 0u);
        let q_b = select(qi, q_other, il.is_rod_a != 0u);
        let res = eval_steric_force(q_a, q_b, il);
        f_total += res.x;
        max_steric = max(max_steric, res.y);
    }

    // 6. Second half kick B.
    st.f_cons = f_total;
    st.steric_force = max_steric;
    st.v = st.v + sim_u.half_dt * f_total * p.inv_mass;
    seg_states[idx] = st;
}

// Pass 3 (once per render frame): reduce segment states into shared `RodRenderState` buffer.
@compute @workgroup_size(256, 1, 1)
fn update_rod_render_states(@builtin(global_invocation_id) gid: vec3<u32>) {
    let rod_i = gid.x + gid.y * 16776960u;
    if rod_i >= sim_u.rod_count {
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
    let inv_dt = select(0.0, 1.0 / sim_u.dt, sim_u.dt > 0.0);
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
