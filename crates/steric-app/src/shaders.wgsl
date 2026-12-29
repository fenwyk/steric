// Instanced CAD shader for steric rod logic (opaque rods/knobs, translucent guides, contact glyphs, GPU ID picking).

struct Uniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    clip_min: vec4<f32>,
    clip_max: vec4<f32>,
    // x = color_mode (0=Logic, 1=Phase, 2=Stress, 3=Heat), y = selected_rod + 1 (0=none),
    // z = guide_alpha, w = is_dark_theme (1.0=dark, 0.0=light)
    params: vec4<f32>,
    light_dir: vec4<f32>,
    // x = shaft_x, y = shaft_y_center, z = shaft_z, w = flywheel_theta_rad
    flywheel_pose: vec4<f32>,
    // x = normalized speed deviation (omega - target_omega) / target_omega,
    // y = is_resonant_flywheel (1.0 = resonant flywheel, 0.0 = kinematic camshaft),
    // z = vertical Z-layer explosion step in stroke units (0.0 = assembled),
    // w = build_plate_preview mode (1.0 = flat Z=0 build bed, 0.0 = live 3D assembly)
    flywheel_dyn: vec4<f32>,
    // x = phase isolation filter (-1.0 = off, >= 0.0 = show only clock phase N),
    // y = rod-neighborhood isolation active (1.0 = hide rods without bit 22 FLAG_ISOLATED),
    // z = screen-space world-units-per-pixel scale `2*tan(fov_y/2)/height` (0.0 during picking),
    // w = nominal track pitch in stroke units (for bounded sub-pixel anti-moire rod widening)
    isolation: vec4<f32>,
    // xyz = active theme selection highlight accent (sRGB 0..1), w = 1.0
    selection_accent: vec4<f32>,
    // Instantaneous phase clock-bus displacements c_p(theta) in stroke units for phases 0..3 and 4..7.
    phase_disp_lo: vec4<f32>,
    phase_disp_hi: vec4<f32>,
    // Clock-train kinematics: x = cam_ecc, y = shaft_x, z = shaft_z, w = reserved.
    clock_kin: vec4<f32>,
}

struct RodGpuState {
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
var<uniform> u: Uniforms;

@group(0) @binding(1)
var<storage, read> rod_states: array<RodGpuState>;

@group(0) @binding(2)
var<storage, read> rigid_transforms: array<mat4x4<f32>>;

@group(0) @binding(3)
var<storage, read> rigid_materials: array<vec4<f32>>;

struct VertexIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
}

struct InstanceIn {
    @location(2) base_center: vec3<f32>,
    @location(3) size: vec3<f32>,
    // bits 0..2: axis (0=X, 1=Y, 2=Z, 3=Static)
    // bits 4..7: kind (0=Rod, 1=Knob, 2=Guide, 3=Contact, 4=PivotPin, 5=CrankArm, 6=WristPin,
    //                  7=FlywheelRim, 8=FlywheelSpoke/Hub/Axle, 9=FlywheelNotch, 10=CamLobe, 11=CamBearing,
    //                  12=HexapodFrame, 13=HexapodStrutOuter, 14=HexapodStrutInner, 15=HexapodStylus)
    // bits 8..11: role (0=Input, 1=Logic, 2=Output, 3=ClockBar)
    // bits 12..15: phase (0..15)
    // bits 16..17: motion_mode (0=Linear, 1=Rotary, 2=ParallelCrank)
    // bit 18: custom rigid material flag (reads rigid_materials[rod_id])
    // bits 19..21: explode_layer (0=GuideFrame, 1=Tier0Lo, 2=Tier0Hi, 3=ZCoupler, 4=Tier1Lo, 5=Tier1Hi)
    // bit 22: FLAG_ISOLATED (included in active rod-neighborhood isolation set)
    // bits 23..25: clock_part (0=normal, 1=ScotchYokeFollower, 2=PhaseClockBus, 3=CompliantSpringTine, 4=ArticulatedLink)
    @location(4) flags: u32,
    @location(5) rod_id: u32,
    @location(6) extra: f32,
}

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) @interpolate(flat) flags: u32,
    @location(3) @interpolate(flat) rod_id: u32,
    @location(4) @interpolate(flat) q: f32,
    @location(5) @interpolate(flat) stress: f32,
    @location(6) @interpolate(flat) heat: f32,
    @location(7) @interpolate(flat) mat_color: vec4<f32>,
    @location(8) @interpolate(flat) aa_info: vec2<f32>,
}

fn axis_vec(axis_bits: u32) -> vec3<f32> {
    switch axis_bits {
        case 0u: { return vec3<f32>(1.0, 0.0, 0.0); }
        case 1u: { return vec3<f32>(0.0, 1.0, 0.0); }
        case 2u: { return vec3<f32>(0.0, 0.0, 1.0); }
        default: { return vec3<f32>(0.0, 0.0, 0.0); }
    }
}

fn phase_disp(phase: u32) -> f32 {
    switch phase & 7u {
        case 0u: { return u.phase_disp_lo.x; }
        case 1u: { return u.phase_disp_lo.y; }
        case 2u: { return u.phase_disp_lo.z; }
        case 3u: { return u.phase_disp_lo.w; }
        case 4u: { return u.phase_disp_hi.x; }
        case 5u: { return u.phase_disp_hi.y; }
        case 6u: { return u.phase_disp_hi.z; }
        default: { return u.phase_disp_hi.w; }
    }
}

@vertex
fn vs_main(v: VertexIn, inst: InstanceIn) -> VsOut {
    let axis_bits = inst.flags & 3u;
    let kind_bits = (inst.flags >> 4u) & 15u;
    let phase_bits = (inst.flags >> 12u) & 15u;
    let motion_bits = (inst.flags >> 16u) & 3u;
    let explode_layer = (inst.flags >> 19u) & 7u;
    let clock_part = (inst.flags >> 23u) & 7u;
    let is_plate_preview = u.flywheel_dyn.w > 0.5;
    let explode_z = select(u.flywheel_dyn.z, 0.0, is_plate_preview);

    var q = 0.0;
    var stress = inst.extra;
    var heat = 0.0;

    // Screen-space sub-pixel anti-moire rod width compensation: prevents periodic thin rods from
    // dropping below Nyquist into comb-aliasing stripes while keeping Z-layers strictly separated.
    var inst_size = inst.size;
    var aa_info = vec2<f32>(0.0, 1.0);
    let aa_px_scale = u.isolation.z;
    if clock_part == 0u && kind_bits == 0u && !is_plate_preview && aa_px_scale > 0.0 {
        let track_pitch = max(u.isolation.w, 1.0);
        let clip_c = u.view_proj * vec4<f32>(inst.base_center, 1.0);
        let world_per_px = max(clip_c.w, 0.1) * aa_px_scale;
        let target_w = min(world_per_px * 1.45, track_pitch * 0.86);
        let target_z = min(world_per_px * 1.10, 0.42);
        var orig_lat = inst_size.y;
        var eff_lat = inst_size.y;
        if axis_bits == 0u {
            orig_lat = inst_size.y;
            eff_lat = max(orig_lat, target_w);
            inst_size.y = eff_lat;
            inst_size.z = max(inst_size.z, target_z);
        } else if axis_bits == 1u {
            orig_lat = inst_size.x;
            eff_lat = max(orig_lat, target_w);
            inst_size.x = eff_lat;
            inst_size.z = max(inst_size.z, target_z);
        } else if axis_bits == 2u {
            orig_lat = min(inst_size.x, inst_size.y);
            eff_lat = max(orig_lat, target_w);
            inst_size.x = max(inst_size.x, target_w);
            inst_size.y = max(inst_size.y, target_w);
        }
        let minif = clamp((world_per_px / max(orig_lat, 0.05) - 0.45) / 1.8, 0.0, 1.0);
        let cov = clamp(orig_lat / max(eff_lat, orig_lat), 0.22, 1.0);
        aa_info = vec2<f32>(minif, cov);
    }

    let p0 = inst.base_center + v.pos * inst_size;
    let inv_size = 1.0 / max(inst_size, vec3<f32>(0.001));
    let n0 = normalize(v.normal * inv_size);

    var world_pos = p0;
    var world_normal = n0;
    var out_rod_id = inst.rod_id;
    var mat_color = vec4<f32>(-1.0, 0.0, 0.0, 0.0);

    if clock_part == 1u && !is_plate_preview {
        // Scotch-yoke cam follower & horizontal transfer pushrod: tracks exact X displacement
        // of eccentric cam lobe `p` (`cam_ecc * cos(theta + phase_angle)`).
        let dx_yoke = u.clock_kin.x * cos(u.flywheel_pose.w + inst.extra);
        world_pos = p0 + vec3<f32>(dx_yoke, 0.0, 0.0);
        out_rod_id = 0xffffffffu;
    } else if clock_part == 2u && !is_plate_preview {
        // Under-die phase clock-bus rail & feeder spine: translates along its phase drive axis
        // by the exact live schedule displacement `c_p(theta)`.
        let cp = phase_disp(phase_bits);
        world_pos = p0 + axis_vec(axis_bits) * cp;
        q = cp;
        out_rod_id = 0xffffffffu;
    } else if clock_part == 3u && !is_plate_preview {
        // Compliant spring drive tine coupling under-die phase bus (`v.pos.z = -0.5` -> `c_p`)
        // to the driven logic rod (`v.pos.z = +0.5` -> `rod_states[rod_id].q`).
        let cp = phase_disp(phase_bits);
        if inst.rod_id != 0xffffffffu {
            q = rod_states[inst.rod_id].q;
        } else {
            q = cp;
        }
        let dir = axis_vec(axis_bits);
        let t_vert = clamp(v.pos.z + 0.5, 0.0, 1.0);
        let disp = mix(cp, q, t_vert);
        world_pos = p0 + dir * disp;
        let dq = q - cp;
        let shear = dq / max(inst_size.z, 0.25);
        world_normal = normalize(n0 - shear * dot(n0, dir) * vec3<f32>(0.0, 0.0, 1.0));
        stress = abs(dq);
    } else if clock_part == 4u && !is_plate_preview {
        // Articulated connecting link spanning cleanly between the Scotch-yoke drop-leg wrist pin
        // (`base_center + [dx_yoke, 0, 0]`) and the phase bus-rail wrist pin
        // (`base_center + [size.x, 0, 0] + axis_vec(axis_bits) * c_p(theta)`).
        let dx_yoke = u.clock_kin.x * cos(u.flywheel_pose.w + inst.extra);
        let cp = phase_disp(phase_bits);
        var p_left = inst.base_center + vec3<f32>(dx_yoke, 0.0, 0.0);
        var p_right = inst.base_center + vec3<f32>(inst.size.x, 0.0, 0.0) + axis_vec(axis_bits) * cp;
        if explode_z > 0.0001 {
            p_left.x -= 1.6 * explode_z;
            p_right.z -= (1.5 + 0.35 * f32(phase_bits)) * explode_z;
        }
        let seg = p_right - p_left;
        let seg_len = max(length(seg), 0.05);
        let dir_x = seg / seg_len;
        let ref_up = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 1.0, 0.0), abs(dir_x.z) > 0.95);
        let dir_y = normalize(cross(ref_up, dir_x));
        let dir_z = cross(dir_x, dir_y);
        let u_along = v.pos.x + 0.5;
        world_pos = p_left
            + dir_x * (u_along * seg_len)
            + dir_y * (v.pos.y * inst.size.y)
            + dir_z * (v.pos.z * inst.size.z);
        world_normal = normalize(dir_x * v.normal.x + dir_y * v.normal.y + dir_z * v.normal.z);
        out_rod_id = 0xffffffffu;
    } else if kind_bits >= 12u {
        // Coupled 6-DOF Stewart Platform hexapod, external mechanisms (sorting rotors, valves,
        // articulated arms), and data-driven custom visual rigs transformed by `rigid_transforms`.
        if inst.rod_id != 0xffffffffu {
            let xform = rigid_transforms[inst.rod_id];
            world_pos = (xform * vec4<f32>(p0, 1.0)).xyz;
            let rot = mat3x3<f32>(xform[0].xyz, xform[1].xyz, xform[2].xyz);
            world_normal = normalize(rot * n0);
            if (inst.flags & (1u << 18u)) != 0u {
                mat_color = rigid_materials[inst.rod_id];
            }
        }
        out_rod_id = 0xffffffffu;
    } else if inst.rod_id != 0xffffffffu {
        let st = rod_states[inst.rod_id];
        q = st.q;
        stress = st.steric_force;
        heat = st.diss_rate;

        if kind_bits == 5u {
            // Swinging 4-bar crank arm anchored at fixed base pivot `inst.base_center`, length = `inst.size.x`.
            let local_p = (v.pos + vec3<f32>(0.5, 0.0, 0.0)) * inst.size;
            let theta = st.angle_start + q * st.angle_sweep;
            let c = cos(theta);
            let s = sin(theta);
            world_pos = inst.base_center + vec3<f32>(
                c * local_p.x - s * local_p.y,
                s * local_p.x + c * local_p.y,
                local_p.z
            );
            world_normal = normalize(vec3<f32>(
                c * n0.x - s * n0.y,
                s * n0.x + c * n0.y,
                n0.z
            ));
        } else if kind_bits <= 1u || kind_bits == 6u {
            if motion_bits == 2u {
                // ParallelCrank circular-arc translation (`st.pivot_x` holds `crank_radius`).
                let r = st.pivot_x;
                let theta0 = st.angle_start;
                let theta1 = st.angle_start + q * st.angle_sweep;
                let dx = r * (cos(theta1) - cos(theta0));
                let dy = r * (sin(theta1) - sin(theta0));
                world_pos = p0 + vec3<f32>(dx, dy, 0.0);
            } else if motion_bits == 1u || abs(st.angle_sweep) > 1.0e-5 {
                let theta = st.angle_start + q * st.angle_sweep;
                let c = cos(theta);
                let s = sin(theta);
                let rel = p0 - vec3<f32>(st.pivot_x, st.pivot_y, st.pivot_z);
                world_pos = vec3<f32>(
                    st.pivot_x + c * rel.x - s * rel.y,
                    st.pivot_y + s * rel.x + c * rel.y,
                    p0.z
                );
                world_normal = normalize(vec3<f32>(
                    c * n0.x - s * n0.y,
                    s * n0.x + c * n0.y,
                    n0.z
                ));
            } else {
                world_pos = p0 + axis_vec(axis_bits) * q;
            }
        }
    } else if kind_bits >= 7u && kind_bits <= 10u && !is_plate_preview {
        // Rotating resonant flywheel & phase-offset eccentric camshaft parts around the
        // horizontal Y-aligned shaft axis `(u.flywheel_pose.x, *, u.flywheel_pose.z)`.
        // `inst.extra` carries the per-spoke or per-cam-lobe fixed angular offset (`2*pi*p/N`).
        let theta = u.flywheel_pose.w + inst.extra;
        let c = cos(theta);
        let s = sin(theta);
        let rx = p0.x - u.flywheel_pose.x;
        let rz = p0.z - u.flywheel_pose.z;
        world_pos = vec3<f32>(
            u.flywheel_pose.x + c * rx + s * rz,
            p0.y,
            u.flywheel_pose.z - s * rx + c * rz
        );
        world_normal = normalize(vec3<f32>(
            c * n0.x + s * n0.z,
            n0.y,
            -s * n0.x + c * n0.z
        ));
    }

    // Apply vertical Z-layer explosion (and lateral camshaft pull-out) in assembled mode.
    if explode_z > 0.0001 {
        if clock_part == 1u {
            world_pos.x -= 1.6 * explode_z;
        } else if clock_part == 2u {
            world_pos.z -= (1.5 + 0.35 * f32(phase_bits)) * explode_z;
        } else if clock_part == 3u {
            let t_vert = clamp(v.pos.z + 0.5, 0.0, 1.0);
            let z_bot_off = -(1.5 + 0.35 * f32(phase_bits)) * explode_z;
            let z_top_off = select(0.0, f32(explode_layer - 1u) * explode_z, explode_layer > 1u);
            world_pos.z += mix(z_bot_off, z_top_off, t_vert);
        } else if clock_part == 4u {
            // Endpoint explosion already applied in exact pin-to-pin frame above.
        } else if kind_bits >= 7u && kind_bits <= 11u {
            world_pos.x -= 1.6 * explode_z;
        } else if kind_bits < 12u {
            if explode_layer == 0u {
                world_pos.z -= 1.2 * explode_z;
            } else if explode_layer > 1u {
                world_pos.z += f32(explode_layer - 1u) * explode_z;
            }
        }
    }

    var out: VsOut;
    var culled = false;
    if !is_plate_preview {
        if clock_part == 1u || clock_part == 2u || clock_part == 4u {
            if u.isolation.x >= 0.0 && phase_bits != u32(round(u.isolation.x)) {
                culled = true;
            }
        } else if clock_part == 3u {
            if u.isolation.x >= 0.0 && phase_bits != u32(round(u.isolation.x)) {
                culled = true;
            }
            if u.isolation.y > 0.5 && (inst.flags & (1u << 22u)) == 0u {
                culled = true;
            }
        } else if kind_bits < 7u && kind_bits != 2u && kind_bits != 3u {
            if u.isolation.x >= 0.0 && phase_bits != u32(round(u.isolation.x)) {
                culled = true;
            }
            if u.isolation.y > 0.5 && (inst.flags & (1u << 22u)) == 0u {
                culled = true;
            }
        }
    }
    if culled {
        out.clip_pos = vec4<f32>(0.0, 0.0, -2.0, 1.0);
    } else {
        out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    }
    out.world_pos = world_pos;
    out.world_normal = world_normal;
    out.flags = inst.flags;
    out.rod_id = out_rod_id;
    out.q = q;
    out.stress = stress;
    out.heat = heat;
    out.mat_color = mat_color;
    out.aa_info = aa_info;
    return out;
}

fn phase_palette(phase: u32) -> vec3<f32> {
    switch phase & 3u {
        case 0u: { return vec3<f32>(0.24, 0.56, 0.96); }
        case 1u: { return vec3<f32>(0.95, 0.68, 0.22); }
        case 2u: { return vec3<f32>(0.20, 0.78, 0.58); }
        default: { return vec3<f32>(0.90, 0.36, 0.54); }
    }
}

fn heat_ramp(t_in: f32) -> vec3<f32> {
    // Unified Lattice 4-stop Cryo-to-Thermal ramp (#2C3B4E -> #2B9EB3 -> #EAB348 -> #F25C54).
    let t = clamp(t_in, 0.0, 1.0);
    let c0 = vec3<f32>(0.173, 0.231, 0.306);
    let c1 = vec3<f32>(0.169, 0.620, 0.702);
    let c2 = vec3<f32>(0.918, 0.702, 0.282);
    let c3 = vec3<f32>(0.949, 0.361, 0.329);
    if t < 0.34 {
        return mix(c0, c1, t / 0.34);
    }
    if t < 0.68 {
        return mix(c1, c2, (t - 0.34) / 0.34);
    }
    return mix(c2, c3, (t - 0.68) / 0.32);
}

fn flywheel_dev_signal() -> f32 {
    if u.flywheel_dyn.y < 0.5 {
        return 0.0;
    }
    let x = u.flywheel_dyn.x * 400.0;
    return x / (1.0 + abs(x));
}

fn cam_phase_color(phase: u32) -> vec3<f32> {
    let base = phase_palette(phase);
    if (phase & 4u) != 0u {
        return clamp(mix(base, vec3<f32>(0.92, 0.90, 0.98), 0.28), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    return base;
}

fn is_phase_wedged(phase: u32) -> bool {
    let mask = u32(round(max(u.clock_kin.w, 0.0)));
    return (mask & (1u << min(phase, 23u))) != 0u;
}

fn compute_albedo(flags: u32, q_in: f32, stress: f32, heat: f32) -> vec3<f32> {
    let kind_bits = (flags >> 4u) & 15u;
    let role_bits = (flags >> 8u) & 15u;
    let phase_bits = (flags >> 12u) & 15u;
    let clock_part = (flags >> 23u) & 7u;
    let mode = i32(round(u.params.x));

    // Mechanical power-clock transmission (Scotch-yoke followers, moving wrist pins,
    // articulated connecting links, under-die phase bus rails, and flexing spring tines).
    if clock_part == 1u {
        if kind_bits == 11u {
            // Machined dark titanium wrist pin at the Scotch-yoke drop-leg joint.
            return vec3<f32>(0.28, 0.32, 0.38);
        }
        if kind_bits == 10u {
            if is_phase_wedged(phase_bits) {
                return vec3<f32>(0.98, 0.22, 0.18);
            }
            if mode == 4 {
                return vec3<f32>(0.18, 0.78, 0.62);
            }
            let phase_col = cam_phase_color(phase_bits);
            let blend = select(0.48, 0.90, mode == 1);
            return mix(vec3<f32>(0.42, 0.47, 0.54), phase_col, blend);
        }
        // Machined titanium-steel Scotch-yoke cheeks and transfer pushrods (crimson hazard if wedged).
        if is_phase_wedged(phase_bits) {
            return vec3<f32>(0.95, 0.30, 0.22);
        }
        if mode == 4 {
            return mix(vec3<f32>(0.44, 0.52, 0.56), vec3<f32>(0.18, 0.78, 0.62), 0.38);
        }
        return vec3<f32>(0.56, 0.61, 0.68);
    }
    if clock_part == 2u {
        if kind_bits == 11u {
            // Machined dark titanium wrist pin at the phase bus-rail joint.
            return vec3<f32>(0.28, 0.32, 0.38);
        }
        if is_phase_wedged(phase_bits) {
            return vec3<f32>(0.95, 0.26, 0.20);
        }
        let phase_col = cam_phase_color(phase_bits);
        let blend = select(select(0.42, 0.90, mode == 1), 0.22, mode >= 2);
        return mix(vec3<f32>(0.24, 0.28, 0.34), phase_col, blend);
    }
    if clock_part == 4u {
        // Brushed steel articulated connecting link between drop-leg pin and bus-rail pin.
        if is_phase_wedged(phase_bits) {
            return vec3<f32>(0.96, 0.32, 0.22);
        }
        let phase_col = cam_phase_color(phase_bits);
        let blend = select(0.18, 0.85, mode == 1);
        return mix(vec3<f32>(0.68, 0.73, 0.80), phase_col, blend);
    }
    if clock_part == 3u {
        // Compliant spring drive tine: phase-coded spring steel when tracking freely,
        // shifting smoothly to warm amber/coral as spring deflection |c_p - q| rises.
        let phase_col = cam_phase_color(phase_bits);
        let base = mix(
            vec3<f32>(0.52, 0.58, 0.66),
            phase_col,
            select(0.55, 0.92, mode == 1)
        );
        let strain = clamp(stress * 1.15, 0.0, 1.0);
        let warm = vec3<f32>(0.98, 0.62, 0.16);
        let hot = vec3<f32>(1.00, 0.34, 0.16);
        if strain < 0.55 {
            return mix(base, warm, strain / 0.55);
        }
        return mix(warm, hot, (strain - 0.55) / 0.45);
    }

    // Coupled overhead XY gantry + 6-DOF diamondoid Stewart Platform hexapod hardware.
    if kind_bits >= 12u {
        if kind_bits == 12u {
            // Anodized slate-titanium gantry rails, stanchions, XY carriage, and Stewart rings.
            return vec3<f32>(0.32, 0.37, 0.45);
        }
        if kind_bits == 13u {
            // Outer (10,10) telescoping carbon-nanotube sleeves.
            return vec3<f32>(0.18, 0.27, 0.38);
        }
        if kind_bits == 14u {
            // Inner (5,5) telescoping CNT pistons and machined joint collars.
            return vec3<f32>(0.54, 0.76, 0.86);
        }
        // kind_bits == 15u: diamondoid pusher stylus (crystalline cyan -> warm amber/coral under load).
        let load = clamp(stress * 0.42, 0.0, 1.0);
        let idle_diamond = vec3<f32>(0.62, 0.90, 0.98);
        let warm_load = vec3<f32>(1.00, 0.58, 0.16);
        let high_load = vec3<f32>(1.00, 0.24, 0.16);
        if load < 0.5 {
            return mix(idle_diamond, warm_load, load * 2.0);
        }
        return mix(warm_load, high_load, (load - 0.5) * 2.0);
    }

    // Power-clock flywheel & eccentric camshaft hardware keeps realistic metallic shading
    // across all diagnostic view modes while highlighting speed deviation and cam phases.
    if kind_bits >= 7u {
        let dev_sig = flywheel_dev_signal();
        if kind_bits == 7u {
            // Machined tungsten-steel flywheel rim with subtle load-dip / energy-return sheen.
            let base = vec3<f32>(0.54, 0.59, 0.66);
            let dip_tint = vec3<f32>(0.96, 0.44, 0.18);
            let ret_tint = vec3<f32>(0.20, 0.88, 0.68);
            let accent = select(dip_tint, ret_tint, dev_sig >= 0.0);
            return mix(base, accent, abs(dev_sig) * 0.24);
        }
        if kind_bits == 8u {
            // Brushed titanium spokes, hub boss, and horizontal camshaft axle.
            return vec3<f32>(0.64, 0.69, 0.76);
        }
        if kind_bits == 9u {
            // High-contrast flywheel rim index notch & speed-deviation indicator.
            let nominal = vec3<f32>(0.96, 0.78, 0.28);
            let dip_col = vec3<f32>(1.00, 0.36, 0.16);
            let ret_col = vec3<f32>(0.18, 0.94, 0.72);
            let dev_col = select(dip_col, ret_col, dev_sig >= 0.0);
            return mix(nominal, dev_col, abs(dev_sig) * 0.82);
        }
        if kind_bits == 10u {
            // Phase-offset eccentric cam lobe: crimson hazard when wedged, safe emerald in Jam Margin.
            if is_phase_wedged(phase_bits) {
                return vec3<f32>(0.98, 0.22, 0.18);
            }
            if mode == 4 {
                return vec3<f32>(0.18, 0.78, 0.62);
            }
            let phase_col = cam_phase_color(phase_bits);
            let blend = select(0.56, 0.92, mode == 1);
            return mix(vec3<f32>(0.48, 0.53, 0.60), phase_col, blend);
        }
        // kind_bits == 11u: static anodized bearing pillow blocks & journal collars.
        return vec3<f32>(0.26, 0.30, 0.36);
    }

    if mode == 1 {
        let base = phase_palette(phase_bits);
        let boost = mix(0.68, 1.08, clamp(q_in, 0.0, 1.0));
        if kind_bits == 1u {
            return clamp(base * 1.15, vec3<f32>(0.0), vec3<f32>(1.0));
        }
        return clamp(base * boost, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    if mode == 2 {
        return heat_ramp(stress * 0.12);
    }
    if mode == 3 {
        return heat_ramp(heat * 8.0);
    }
    if mode == 4 {
        // Desktop 3D-print Jam Margin Heatmap (0.0 = Safe Emerald -> 0.5 = Marginal Amber -> 1.0 = Jam Coral).
        if heat < -0.5 {
            return vec3<f32>(0.34, 0.40, 0.48);
        }
        let risk = clamp(heat, 0.0, 1.0);
        let safe_col = vec3<f32>(0.18, 0.78, 0.62);
        let warn_col = vec3<f32>(0.92, 0.70, 0.28);
        let jam_col = vec3<f32>(0.95, 0.36, 0.33);
        if risk < 0.5 {
            return mix(safe_col, warn_col, risk * 2.0);
        }
        return mix(warn_col, jam_col, (risk - 0.5) * 2.0);
    }

    if kind_bits == 4u || kind_bits == 6u {
        // Rotary pivot & wrist pins: machined dark titanium/steel
        return vec3<f32>(0.36, 0.40, 0.46);
    }
    if kind_bits == 5u {
        // Swinging 4-bar crank arm: brushed metallic titanium-silver
        return vec3<f32>(0.62, 0.68, 0.76);
    }
    if role_bits == 3u {
        return vec3<f32>(0.46, 0.54, 0.64);
    }
    if kind_bits == 1u {
        let brass_lo = vec3<f32>(0.72, 0.56, 0.30);
        let brass_hi = vec3<f32>(0.96, 0.78, 0.36);
        return mix(brass_lo, brass_hi, clamp(q_in, 0.0, 1.0));
    }

    let q = clamp(q_in, 0.0, 1.0);
    let low_col = vec3<f32>(0.27, 0.32, 0.40);
    let mid_col = vec3<f32>(0.88, 0.64, 0.24);
    let high_col = select(
        vec3<f32>(0.18, 0.78, 0.62),
        vec3<f32>(0.28, 0.62, 0.96),
        role_bits == 0u
    );
    if q < 0.5 {
        return mix(low_col, mid_col, smoothstep(0.20, 0.50, q));
    }
    return mix(mid_col, high_col, smoothstep(0.50, 0.80, q));
}

fn check_clip(wp: vec3<f32>) -> bool {
    return wp.x < u.clip_min.x || wp.y < u.clip_min.y || wp.z < u.clip_min.z
        || wp.x > u.clip_max.x || wp.y > u.clip_max.y || wp.z > u.clip_max.z;
}

@fragment
fn fs_cad(frag: VsOut) -> @location(0) vec4<f32> {
    // Evaluate screen-space normal derivatives in uniform control flow before any discard.
    let n_geom = normalize(frag.world_normal);
    let dn_x = dpdx(n_geom);
    let dn_y = dpdy(n_geom);
    let normal_var = dot(dn_x, dn_x) + dot(dn_y, dn_y);

    let kind_bits = (frag.flags >> 4u) & 15u;
    let clock_part = (frag.flags >> 23u) & 7u;
    if u.flywheel_dyn.w <= 0.5 && kind_bits < 7u && clock_part == 0u && check_clip(frag.world_pos) {
        discard;
    }

    // Smoothly filter sub-pixel box face normals toward the macro chip plane and attenuate
    // high-frequency specular/rim highlights via normal-derivative variance (anti-moire AA).
    let minif = frag.aa_info.x;
    let cov = frag.aa_info.y;
    let n = normalize(mix(n_geom, vec3<f32>(0.0, 0.0, 1.0), minif * 0.65));
    let v = normalize(u.camera_pos.xyz - frag.world_pos);
    let l_key = normalize(u.light_dir.xyz);
    let l_fill = normalize(vec3<f32>(-0.7, 0.5, 0.45));
    let l_rim = normalize(vec3<f32>(0.2, -0.85, 0.5));

    let has_custom_mat = frag.mat_color.x >= 0.0;
    let albedo = select(
        compute_albedo(frag.flags, frag.q, frag.stress, frag.heat),
        frag.mat_color.rgb,
        has_custom_mat
    );

    let diff_key = max(dot(n, l_key), 0.0);
    let diff_fill = max(dot(n, l_fill), 0.0);
    let hemi = 0.5 + 0.5 * n.z;
    let ambient = mix(vec3<f32>(0.16, 0.18, 0.23), vec3<f32>(0.34, 0.37, 0.42), hemi);

    let h_key = normalize(l_key + v);
    let is_machined_metal = (kind_bits >= 7u && kind_bits <= 10u) || kind_bits >= 12u || clock_part != 0u;
    let spec_pow = select(48.0, 64.0, is_machined_metal);
    let spec_mult = select(1.0, 1.35, is_machined_metal);
    let spec_aa = 1.0 / (1.0 + normal_var * 24.0 + minif * 5.0);
    let rim_aa = 1.0 - 0.85 * minif;
    let spec_key = pow(max(dot(n, h_key), 0.0), spec_pow) * spec_mult * spec_aa;
    let rim = pow(1.0 - max(dot(n, v), 0.0), 3.0) * max(dot(n, l_rim) * 0.5 + 0.5, 0.0) * rim_aa;

    let energy_scale = mix(1.0, pow(cov, 0.25), minif);
    var col = (albedo * (ambient + vec3<f32>(0.78, 0.76, 0.73) * diff_key + vec3<f32>(0.24, 0.28, 0.36) * diff_fill)
        + vec3<f32>(0.42, 0.45, 0.50) * spec_key
        + vec3<f32>(0.22, 0.28, 0.36) * rim) * energy_scale;

    if has_custom_mat {
        col += albedo * clamp(frag.mat_color.w, 0.0, 1.0) * 0.55;
    } else if clock_part == 3u {
        let strain = clamp(frag.stress * 1.15, 0.0, 1.0);
        col += albedo * (0.28 * strain);
    } else if (kind_bits == 10u || clock_part == 1u || clock_part == 2u || clock_part == 4u)
        && is_phase_wedged((frag.flags >> 12u) & 15u)
    {
        col += albedo * 0.34;
    } else if kind_bits == 9u {
        let dev_mag = abs(flywheel_dev_signal());
        col += albedo * (0.14 + 0.24 * dev_mag);
    } else if kind_bits == 15u {
        let load = clamp(frag.stress * 0.42, 0.0, 1.0);
        col += albedo * (0.10 + 0.55 * load);
    }

    let sel_id = i32(round(u.params.y)) - 1;
    if sel_id >= 0 && frag.rod_id != 0xffffffffu && frag.rod_id == u32(sel_id) {
        let fresnel = pow(1.0 - max(dot(n, v), 0.0), 1.6);
        col = mix(col, u.selection_accent.rgb, 0.34 + 0.56 * fresnel);
    }

    return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}

@fragment
fn fs_guide(frag: VsOut) -> @location(0) vec4<f32> {
    if check_clip(frag.world_pos) {
        discard;
    }
    let alpha = u.params.z;
    if alpha <= 0.01 {
        discard;
    }
    let n = normalize(frag.world_normal);
    let l_key = normalize(u.light_dir.xyz);
    let shade = 0.45 + 0.55 * max(dot(n, l_key), 0.0);
    let is_dark = u.params.w > 0.5;
    let base = select(vec3<f32>(0.42, 0.46, 0.52), vec3<f32>(0.55, 0.62, 0.72), is_dark);
    return vec4<f32>(base * shade, alpha);
}

@fragment
fn fs_contact(frag: VsOut) -> @location(0) vec4<f32> {
    if check_clip(frag.world_pos) {
        discard;
    }
    let n = normalize(frag.world_normal);
    let v = normalize(u.camera_pos.xyz - frag.world_pos);
    let core = 0.55 + 0.45 * max(dot(n, v), 0.0);
    let intensity = clamp(frag.stress * 0.14, 0.35, 1.0);
    let col = mix(vec3<f32>(1.0, 0.62, 0.15), vec3<f32>(1.0, 0.24, 0.18), intensity) * (0.85 + 0.4 * core);
    return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), 0.92);
}

@fragment
fn fs_pick(frag: VsOut) -> @location(0) u32 {
    if check_clip(frag.world_pos) || frag.rod_id == 0xffffffffu {
        discard;
    }
    return frag.rod_id + 1u;
}
