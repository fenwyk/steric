//! Dual-rail 4-phase sequential synthesis and feedback 3D Place & Route (`$_DFF_P_` support).
//!
//! In `ClockTopology::FourPhasePipelined`, forward-order reset requires pure `BlockOnOne`
//! inverting steric locks (`Not`, `Nor2`). Representing every signal as a dual-rail pair
//! `(pos, neg)` at matched topological levels eliminates the monotone/anti-tone parity trap
//! cleanly:
//! - `NOT` is a zero-cost rail swap.
//! - `BUF` (+1 phase delay) is two `NOT` locks `(NOT(neg), NOT(pos))`.
//! - Every 2-input Boolean gate (`NOR2`, `OR2`, `AND2`, `NAND2`, `XOR2`, `XNOR2`, `ANDNOT2`)
//!   lowers to exact uniform 2-phase dual-rail `NOT`/`NOR2` networks.
//! - Every `$_DFF_P_` feedback loop closes from odd level `4*K - 1` (Phase 3, Y-layer `z = 0.52`)
//!   directly back onto level `0` (Phase 0, X-layer `z = 0.0`) with zero extra routing layers.

use std::collections::{HashMap, VecDeque};

use serde::{Deserialize, Serialize};
use steric_sim::{
    Axis, BOLTZMANN_J_PER_K, CircuitSpec, ClockChannel, ClockDriveSpec, ClockSchedule,
    ClockTopology, DriveKind, GuideSpec, InterlockSpec, KnobSpec, MaterialPreset, MotionKind,
    Regime, RodRole, RodSpec,
};

use crate::netlist::{LogicGateKind, Netlist, NetlistError, StericCellKind, StericNode};
use crate::pdk::Pdk0Rules;

/// Target mechanical PDK family for sequential Place & Route.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SequentialPdk {
    /// `PDK-0`: Drexler sliding rods guided by linear sleeves.
    Pdk0Linear,
    /// `PDK-1`: Merkle rotary parallel-crank (4-bar) bars with zero sliding sleeves.
    Pdk1Rotary,
}

/// Compiled sequential physical layout with state-register rod mappings and cycle cadence.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SequentialLayout {
    /// Complete 4-phase feedback mechanical circuit ready for `SimWorld`.
    pub spec: CircuitSpec,
    /// Primary input `(port_name, pos_rod, neg_rod)` tuples (if any external inputs exist).
    pub input_rails: Vec<(String, usize, usize)>,
    /// State register `(ff_name, q_pos_rod, q_neg_rod)` tuples at Level 0 (Phase 0).
    pub state_rods: Vec<(String, usize, usize)>,
    /// Number of full 4-phase clock cycles per logical state update (`K` where loop = `4*K` stages).
    pub cycles_per_state_step: usize,
    /// Normalized cycle fraction (`0.37`) where Phase 0 state rods sit undisturbed in their detents.
    pub sample_cycle_fraction: f64,
}

impl SequentialLayout {
    /// Sets a dual-rail primary input (`pos` and `neg` complement — including any fan-out clones)
    /// in [`Self::spec`] before constructing `SimWorld`. Returns `true` if `name` was found.
    pub fn set_input_in_spec(&mut self, name: &str, value: bool) -> bool {
        let mut found = false;
        let q_pos = if value { 1.0 } else { 0.0 };
        let q_neg = 1.0 - q_pos;
        for &(ref n, pos, neg) in &self.input_rails {
            if n != name {
                continue;
            }
            found = true;
            if let Some(r) = self.spec.rods.get_mut(pos) {
                r.initial_q = q_pos;
            }
            if let Some(r) = self.spec.rods.get_mut(neg) {
                r.initial_q = q_neg;
            }
            for d in &mut self.spec.drives {
                if d.rod == pos {
                    d.constant_target = q_pos;
                } else if d.rod == neg {
                    d.constant_target = q_neg;
                }
            }
        }
        found
    }

    /// Updates a dual-rail primary input (`pos` and `neg` complement — including any fan-out clones)
    /// live in a running `SimWorld`. Returns `true` if `name` was found.
    pub fn set_input_live(
        &self,
        world: &mut steric_sim::SimWorld,
        name: &str,
        value: bool,
    ) -> bool {
        let mut found = false;
        let q_pos = if value { 1.0 } else { 0.0 };
        let q_neg = 1.0 - q_pos;
        for &(ref n, pos, neg) in &self.input_rails {
            if n != name {
                continue;
            }
            found = true;
            world.set_constant_input(pos, q_pos);
            world.set_constant_input(neg, q_neg);
        }
        found
    }
}

/// Internal dual-rail sequential graph prior to 3D placement.
#[derive(Debug, Clone)]
pub struct SequentialGraph {
    /// Circuit name.
    pub name: String,
    /// All nodes (level `0..=feedback_level`), purely `Input`, `Not`, and `Nor2`.
    pub nodes: Vec<StericNode>,
    /// Per-node initial `q` at `t = 0` (`1.0` on feedback phase-3 initial states, else `0.0`).
    pub initial_q: Vec<f64>,
    /// Primary input `(name, pos_node, neg_node)` tuples.
    pub input_rails: Vec<(String, usize, usize)>,
    /// State flip-flop `(name, q_pos_node, q_neg_node)` tuples at Level 0.
    pub state_rails: Vec<(String, usize, usize)>,
    /// Level of the feedback closing stage (`4*K - 1`, always odd / Phase 3).
    pub feedback_level: usize,
    /// Number of full 4-phase clock cycles per state transition (`K`).
    pub cycles_per_state_step: usize,
}

/// Lowers a sequential [`Netlist`] (with `$_DFF_P_` flip-flops) into a dual-rail pure `NOT`/`NOR2`
/// 4-phase feedback graph.
///
/// # Errors
/// Returns [`NetlistError`] if the combinational cone contains a cycle or undriven net.
pub fn lower_and_balance_sequential(netlist: &Netlist) -> Result<SequentialGraph, NetlistError> {
    // 1. Topological sort of combinational gates (inputs + FF Q nets are level-0 sources).
    let mut driver_of_net: HashMap<usize, Option<usize>> = HashMap::new();
    for &(_, net) in &netlist.inputs {
        driver_of_net.insert(net, None);
    }
    for ff in &netlist.flip_flops {
        driver_of_net.insert(ff.q_net, None);
    }
    for (idx, g) in netlist.gates.iter().enumerate() {
        driver_of_net.insert(g.output, Some(idx));
    }

    let mut in_degree = vec![0usize; netlist.gates.len()];
    let mut consumers: Vec<Vec<usize>> = vec![Vec::new(); netlist.gates.len()];
    for (idx, g) in netlist.gates.iter().enumerate() {
        for &in_net in &g.inputs {
            match driver_of_net.get(&in_net) {
                Some(Some(src_idx)) => {
                    in_degree[idx] += 1;
                    consumers[*src_idx].push(idx);
                }
                Some(None) => {}
                None => return Err(NetlistError::UndrivenNet(in_net)),
            }
        }
    }

    let mut ready = VecDeque::new();
    for (idx, &deg) in in_degree.iter().enumerate() {
        if deg == 0 {
            ready.push_back(idx);
        }
    }
    let mut topo = Vec::with_capacity(netlist.gates.len());
    while let Some(u) = ready.pop_front() {
        topo.push(u);
        for &v in &consumers[u] {
            in_degree[v] -= 1;
            if in_degree[v] == 0 {
                ready.push_back(v);
            }
        }
    }
    if topo.len() != netlist.gates.len() {
        return Err(NetlistError::CycleDetected);
    }

    // 2. Allocate dual-rail level-0 sources (primary inputs + flip-flop Q pairs).
    type RailPair = (usize, usize);
    type DelayCache = HashMap<(RailPair, usize), RailPair>;
    let mut nodes: Vec<StericNode> = Vec::new();
    let mut net_rails: HashMap<usize, RailPair> = HashMap::new();
    let mut delay_cache: DelayCache = HashMap::new();

    let mut push_node = |name: String,
                         kind: StericCellKind,
                         level: usize,
                         inputs: Vec<usize>,
                         is_output: bool|
     -> usize {
        let id = nodes.len();
        nodes.push(StericNode {
            id,
            name,
            kind,
            level,
            inputs,
            is_output,
        });
        id
    };

    let mut input_rails = Vec::with_capacity(netlist.inputs.len());
    for (name, net_id) in &netlist.inputs {
        let pos = push_node(
            format!("{name}_p"),
            StericCellKind::Input,
            0,
            Vec::new(),
            false,
        );
        let neg = push_node(
            format!("{name}_n"),
            StericCellKind::Input,
            0,
            Vec::new(),
            false,
        );
        net_rails.insert(*net_id, (pos, neg));
        input_rails.push((name.clone(), pos, neg));
    }

    let mut state_rails = Vec::with_capacity(netlist.flip_flops.len());
    for ff in &netlist.flip_flops {
        // Flip-flop Q rods at Level 0 are clocked Not gates fed by Phase-3 feedback rods!
        let pos = push_node(ff.name.clone(), StericCellKind::Not, 0, Vec::new(), true);
        let neg = push_node(
            format!("{}_n", ff.name),
            StericCellKind::Not,
            0,
            Vec::new(),
            false,
        );
        net_rails.insert(ff.q_net, (pos, neg));
        state_rails.push((ff.name.clone(), pos, neg));
    }

    // Helper: advance dual-rail pair `(p, n)` to `target_level` using pure `Not` repeaters.
    let advance_pair = |src: RailPair,
                        target_level: usize,
                        nodes: &mut Vec<StericNode>,
                        cache: &mut DelayCache|
     -> RailPair {
        let cur_lvl = nodes[src.0].level;
        if cur_lvl >= target_level {
            return src;
        }
        if let Some(&cached) = cache.get(&(src, target_level)) {
            return cached;
        }
        let mut cur = src;
        let base_name = nodes[src.0].name.clone();
        for lvl in (cur_lvl + 1)..=target_level {
            if let Some(&cached) = cache.get(&(src, lvl)) {
                cur = cached;
                continue;
            }
            let p_id = nodes.len();
            nodes.push(StericNode {
                id: p_id,
                name: format!("{base_name}_d{lvl}"),
                kind: StericCellKind::Not,
                level: lvl,
                inputs: vec![cur.1], // NOT(neg) = pos
                is_output: false,
            });
            let n_id = nodes.len();
            nodes.push(StericNode {
                id: n_id,
                name: format!("{base_name}_dn{lvl}"),
                kind: StericCellKind::Not,
                level: lvl,
                inputs: vec![cur.0], // NOT(pos) = neg
                is_output: false,
            });
            cur = (p_id, n_id);
            cache.insert((src, lvl), cur);
        }
        cur
    };

    // Helper: emit a 2-stage dual-rail NOR2(x+, y+) -> (pos = !(x|y), neg = x|y) at L+2.
    let emit_dual_nor = |tag: &str,
                         a: RailPair,
                         b: RailPair,
                         l: usize,
                         nodes: &mut Vec<StericNode>,
                         cache: &mut DelayCache|
     -> RailPair {
        let t_id = nodes.len();
        nodes.push(StericNode {
            id: t_id,
            name: format!("{tag}_t"),
            kind: StericCellKind::Nor2,
            level: l + 1,
            inputs: vec![a.0, b.0],
            is_output: false,
        });
        let a_adv = advance_pair(a, l + 1, nodes, cache);
        let b_adv = advance_pair(b, l + 1, nodes, cache);

        let pos_id = nodes.len();
        nodes.push(StericNode {
            id: pos_id,
            name: format!("{tag}_p"),
            kind: StericCellKind::Nor2,
            level: l + 2,
            inputs: vec![a_adv.0, b_adv.0],
            is_output: false,
        });
        let neg_id = nodes.len();
        nodes.push(StericNode {
            id: neg_id,
            name: format!("{tag}_n"),
            kind: StericCellKind::Not,
            level: l + 2,
            inputs: vec![t_id],
            is_output: false,
        });
        (pos_id, neg_id)
    };

    // 3. Lower every combinational gate in topological order into dual-rail pure NOT/NOR2.
    for g_idx in topo {
        let g = &netlist.gates[g_idx];
        let a_net = g.inputs.first().copied().unwrap_or(0);
        let a_raw = *net_rails
            .get(&a_net)
            .ok_or(NetlistError::UndrivenNet(a_net))?;

        let out_pair = match g.kind {
            LogicGateKind::Buf => a_raw,
            LogicGateKind::Not => (a_raw.1, a_raw.0), // Free rail swap!
            _ => {
                let b_net = g.inputs.get(1).copied().unwrap_or(0);
                let b_raw = *net_rails
                    .get(&b_net)
                    .ok_or(NetlistError::UndrivenNet(b_net))?;
                let lvl = nodes[a_raw.0].level.max(nodes[b_raw.0].level);
                let a = advance_pair(a_raw, lvl, &mut nodes, &mut delay_cache);
                let b = advance_pair(b_raw, lvl, &mut nodes, &mut delay_cache);

                match g.kind {
                    LogicGateKind::Nor2 => {
                        emit_dual_nor(&g.name, a, b, lvl, &mut nodes, &mut delay_cache)
                    }
                    LogicGateKind::Or2 => {
                        let (p, n) =
                            emit_dual_nor(&g.name, a, b, lvl, &mut nodes, &mut delay_cache);
                        (n, p)
                    }
                    LogicGateKind::And2 => emit_dual_nor(
                        &g.name,
                        (a.1, a.0),
                        (b.1, b.0),
                        lvl,
                        &mut nodes,
                        &mut delay_cache,
                    ),
                    LogicGateKind::Nand2 => {
                        let (p, n) = emit_dual_nor(
                            &g.name,
                            (a.1, a.0),
                            (b.1, b.0),
                            lvl,
                            &mut nodes,
                            &mut delay_cache,
                        );
                        (n, p)
                    }
                    LogicGateKind::AndNot2 => {
                        emit_dual_nor(&g.name, (a.1, a.0), b, lvl, &mut nodes, &mut delay_cache)
                    }
                    LogicGateKind::Xor2 | LogicGateKind::Xnor2 => {
                        let t00 = nodes.len();
                        nodes.push(StericNode {
                            id: t00,
                            name: format!("{}_t00", g.name),
                            kind: StericCellKind::Nor2,
                            level: lvl + 1,
                            inputs: vec![a.0, b.0],
                            is_output: false,
                        });
                        let t11 = nodes.len();
                        nodes.push(StericNode {
                            id: t11,
                            name: format!("{}_t11", g.name),
                            kind: StericCellKind::Nor2,
                            level: lvl + 1,
                            inputs: vec![a.1, b.1],
                            is_output: false,
                        });
                        let t10 = nodes.len();
                        nodes.push(StericNode {
                            id: t10,
                            name: format!("{}_t10", g.name),
                            kind: StericCellKind::Nor2,
                            level: lvl + 1,
                            inputs: vec![a.1, b.0],
                            is_output: false,
                        });
                        let t01 = nodes.len();
                        nodes.push(StericNode {
                            id: t01,
                            name: format!("{}_t01", g.name),
                            kind: StericCellKind::Nor2,
                            level: lvl + 1,
                            inputs: vec![a.0, b.1],
                            is_output: false,
                        });
                        let xor_p = nodes.len();
                        nodes.push(StericNode {
                            id: xor_p,
                            name: format!("{}_p", g.name),
                            kind: StericCellKind::Nor2,
                            level: lvl + 2,
                            inputs: vec![t00, t11],
                            is_output: false,
                        });
                        let xor_n = nodes.len();
                        nodes.push(StericNode {
                            id: xor_n,
                            name: format!("{}_n", g.name),
                            kind: StericCellKind::Nor2,
                            level: lvl + 2,
                            inputs: vec![t10, t01],
                            is_output: false,
                        });
                        if g.kind == LogicGateKind::Xor2 {
                            (xor_p, xor_n)
                        } else {
                            (xor_n, xor_p)
                        }
                    }
                    LogicGateKind::Buf | LogicGateKind::Not => a,
                }
            }
        };

        net_rails.insert(g.output, out_pair);
    }

    // 4. Choose feedback level = 4*K - 1 (always odd / Phase 3) >= max(D_levels).
    let mut max_d_lvl = 0usize;
    for ff in &netlist.flip_flops {
        let d_pair = *net_rails
            .get(&ff.d_net)
            .ok_or(NetlistError::UndrivenNet(ff.d_net))?;
        max_d_lvl = max_d_lvl.max(nodes[d_pair.0].level);
    }
    let cycles_per_state_step = (max_d_lvl / 4) + 1;
    let feedback_level = 4 * cycles_per_state_step - 1;

    // 5. Advance every flip-flop D pair to `feedback_level` and close feedback loops into Level 0!
    let mut feedback_init_pairs: Vec<(usize, usize, bool)> =
        Vec::with_capacity(netlist.flip_flops.len());

    for (ff_idx, ff) in netlist.flip_flops.iter().enumerate() {
        let d_raw = *net_rails
            .get(&ff.d_net)
            .ok_or(NetlistError::UndrivenNet(ff.d_net))?;
        let (d_pos, d_neg) = advance_pair(d_raw, feedback_level, &mut nodes, &mut delay_cache);
        let (_, q_pos, q_neg) = state_rails[ff_idx];
        // Close the 4-phase cyclic loop: Q+ = NOT(D-), Q- = NOT(D+).
        nodes[q_pos].inputs = vec![d_neg];
        nodes[q_neg].inputs = vec![d_pos];
        feedback_init_pairs.push((d_pos, d_neg, ff.initial_value));
    }

    // 6. Initialize primary inputs as valid dual-rail `(0, 1)` complements and Phase-3 feedback
    // rods to each flip-flop's `initial_value` (rest of pipeline starts at 0.0).
    let mut initial_q = vec![0.0_f64; nodes.len()];
    for &(_, pos, neg) in &input_rails {
        initial_q[pos] = 0.0;
        initial_q[neg] = 1.0;
    }
    for (d_pos, d_neg, init_bit) in feedback_init_pairs {
        initial_q[d_pos] = if init_bit { 1.0 } else { 0.0 };
        initial_q[d_neg] = if init_bit { 0.0 } else { 1.0 };
    }

    // 6b. Zero-latency fan-out legalization in reverse level order (`max_fanout = 6`).
    // Any rod driving > 6 downstream steric locks is cloned at the same level so fan-out stays
    // strictly within PDK force budgets with zero added clock cycles.
    const MAX_FANOUT: usize = 6;
    const TARGET_CHUNK: usize = 5;
    for lvl in (0..=feedback_level).rev() {
        let level_nodes: Vec<usize> = nodes
            .iter()
            .filter(|n| n.level == lvl)
            .map(|n| n.id)
            .collect();

        // Handle Level-0 primary input rails as matched `(pos, neg)` pairs so `input_rails` stays paired.
        if lvl == 0 {
            let orig_inputs = input_rails.clone();
            for (port_name, pos_id, neg_id) in orig_inputs {
                let mut pos_uses: Vec<(usize, usize)> = Vec::new();
                let mut neg_uses: Vec<(usize, usize)> = Vec::new();
                for dst in &nodes {
                    for (slot, &src) in dst.inputs.iter().enumerate() {
                        if src == pos_id {
                            pos_uses.push((dst.id, slot));
                        } else if src == neg_id {
                            neg_uses.push((dst.id, slot));
                        }
                    }
                }
                let max_u = pos_uses.len().max(neg_uses.len());
                if max_u > MAX_FANOUT {
                    let num_groups = max_u.div_ceil(TARGET_CHUNK);
                    let mut pos_group_ids = vec![pos_id];
                    let mut neg_group_ids = vec![neg_id];
                    for g in 1..num_groups {
                        let p_clone = nodes.len();
                        let mut p_node = nodes[pos_id].clone();
                        p_node.id = p_clone;
                        p_node.name = format!("{}_fo{g}", nodes[pos_id].name);
                        p_node.is_output = false;
                        nodes.push(p_node);
                        initial_q.push(initial_q[pos_id]);

                        let n_clone = nodes.len();
                        let mut n_node = nodes[neg_id].clone();
                        n_node.id = n_clone;
                        n_node.name = format!("{}_fo{g}", nodes[neg_id].name);
                        n_node.is_output = false;
                        nodes.push(n_node);
                        initial_q.push(initial_q[neg_id]);

                        pos_group_ids.push(p_clone);
                        neg_group_ids.push(n_clone);
                        input_rails.push((port_name.clone(), p_clone, n_clone));
                    }
                    for (idx, (dst_id, slot)) in pos_uses.into_iter().enumerate() {
                        let target = pos_group_ids[idx % pos_group_ids.len()];
                        nodes[dst_id].inputs[slot] = target;
                    }
                    for (idx, (dst_id, slot)) in neg_uses.into_iter().enumerate() {
                        let target = neg_group_ids[idx % neg_group_ids.len()];
                        nodes[dst_id].inputs[slot] = target;
                    }
                }
            }
        }

        for u in level_nodes {
            if nodes[u].kind == StericCellKind::Input {
                continue;
            }
            let mut uses: Vec<(usize, usize)> = Vec::new();
            for dst in &nodes {
                for (slot, &src) in dst.inputs.iter().enumerate() {
                    if src == u {
                        uses.push((dst.id, slot));
                    }
                }
            }
            if uses.len() > MAX_FANOUT {
                let num_groups = uses.len().div_ceil(TARGET_CHUNK);
                let mut group_ids = vec![u];
                for g in 1..num_groups {
                    let cid = nodes.len();
                    let mut clone_node = nodes[u].clone();
                    clone_node.id = cid;
                    clone_node.name = format!("{}_fo{g}", nodes[u].name);
                    clone_node.is_output = false;
                    nodes.push(clone_node);
                    initial_q.push(initial_q[u]);
                    group_ids.push(cid);
                }
                for (idx, (dst_id, slot)) in uses.into_iter().enumerate() {
                    let target = group_ids[idx % group_ids.len()];
                    nodes[dst_id].inputs[slot] = target;
                }
            }
        }
    }

    // 7. Re-index nodes in non-decreasing level order so Level 0 sits cleanly at the top.
    let mut order: Vec<usize> = (0..nodes.len()).collect();
    order.sort_by_key(|&i| (nodes[i].level, i));
    let mut old_to_new = vec![0usize; nodes.len()];
    for (new_idx, &old_idx) in order.iter().enumerate() {
        old_to_new[old_idx] = new_idx;
    }

    let mut sorted_nodes = Vec::with_capacity(nodes.len());
    let mut sorted_init = Vec::with_capacity(nodes.len());
    for (new_idx, &old_idx) in order.iter().enumerate() {
        let mut node = nodes[old_idx].clone();
        node.id = new_idx;
        for inp in &mut node.inputs {
            *inp = old_to_new[*inp];
        }
        sorted_nodes.push(node);
        sorted_init.push(initial_q[old_idx]);
    }

    let sorted_inputs = input_rails
        .into_iter()
        .map(|(n, p, ng)| (n, old_to_new[p], old_to_new[ng]))
        .collect();
    let sorted_states = state_rails
        .into_iter()
        .map(|(n, p, ng)| (n, old_to_new[p], old_to_new[ng]))
        .collect();

    Ok(SequentialGraph {
        name: netlist.name.clone(),
        nodes: sorted_nodes,
        initial_q: sorted_init,
        input_rails: sorted_inputs,
        state_rails: sorted_states,
        feedback_level,
        cycles_per_state_step,
    })
}

/// Places and routes a [`SequentialGraph`] onto a `PDK-0` 2-layer 3D staircase crossbar with
/// direct zero-overpass Phase-3 → Phase-0 steric feedback return intersections.
#[must_use]
pub fn place_and_route_sequential(
    graph: &SequentialGraph,
    rules: Pdk0Rules,
    period_reduced: f64,
) -> SequentialLayout {
    place_and_route_sequential_with_pdk(graph, rules, period_reduced, SequentialPdk::Pdk0Linear)
}

/// Places and routes a [`SequentialGraph`] onto a `PDK-1` Merkle rotary parallel-crank (4-bar)
/// fabric with zero sliding sleeves, covalent rotary joints, and zero-overpass feedback loops.
#[must_use]
pub fn place_and_route_sequential_pdk1(
    graph: &SequentialGraph,
    rules: Pdk0Rules,
    period_reduced: f64,
) -> SequentialLayout {
    place_and_route_sequential_with_pdk(graph, rules, period_reduced, SequentialPdk::Pdk1Rotary)
}

/// Places and routes a [`SequentialGraph`] targeting either [`SequentialPdk::Pdk0Linear`] or
/// [`SequentialPdk::Pdk1Rotary`].
#[must_use]
pub fn place_and_route_sequential_with_pdk(
    graph: &SequentialGraph,
    rules: Pdk0Rules,
    period_reduced: f64,
    pdk: SequentialPdk,
) -> SequentialLayout {
    let scale = rules.scale();
    let regime = match (pdk, rules.material) {
        (SequentialPdk::Pdk0Linear, MaterialPreset::DiamondNm) => Regime::Nanoscale {
            temp_k: 300.0,
            drag_kgps: 0.35 * scale.damping_kgps(),
        },
        (SequentialPdk::Pdk1Rotary, MaterialPreset::DiamondNm) => Regime::Nanoscale {
            temp_k: 300.0,
            // Single-bond covalent rotary joints eliminate sliding-sleeve friction.
            drag_kgps: 0.30 * scale.damping_kgps(),
        },
        (_, MaterialPreset::SiliconMemsUm) => Regime::MemsFlexure {
            temp_k: 300.0,
            squeeze_drag_kgps: 0.30 * scale.damping_kgps(),
            flexure_stiffness_npm: 0.12,
            flexure_rest_stroke: 0.5,
            flexure_beam_width_um: 0.25,
            flexure_beam_length_um: 28.0,
        },
        (SequentialPdk::Pdk0Linear, MaterialPreset::PolymerMm) => rules.material.regime(),
        (SequentialPdk::Pdk1Rotary, MaterialPreset::PolymerMm) => Regime::Macro {
            static_mu: 0.12,
            kinetic_mu: 0.08,
            sleeve_preload_n: 0.002,
            viscous_drag_kgps: 0.02,
            v_reg_mps: 0.01,
        },
    };
    let k0 = scale.stiffness_npm();
    let detent_barrier_j = match rules.material {
        MaterialPreset::DiamondNm => 45.0 * BOLTZMANN_J_PER_K * 300.0,
        MaterialPreset::SiliconMemsUm | MaterialPreset::PolymerMm => 0.15 * scale.energy_j(),
    };

    // PDK-1 parallel-crank (4-bar) rotary kinematics: exact 1.0-stroke chord with 0.083-stroke camber
    // and generous crank-to-crank clearance across adjacent tracks.
    let crank_radius = 1.55_f32;
    let angle_sweep_rad = 2.0 * (0.5_f32 / crank_radius).asin();
    let half_sweep = 0.5 * angle_sweep_rad;
    let perp_offset = crank_radius * half_sweep.cos();

    let pitch = match pdk {
        SequentialPdk::Pdk0Linear => rules.track_pitch,
        SequentialPdk::Pdk1Rotary => rules.track_pitch.max(2.30),
    };
    let layer_z = rules.layer_z;
    let knob_z = 0.5 * layer_z;

    let n = graph.nodes.len();
    let mut track_coord = vec![0.0_f32; n];
    let mut is_x_rod = vec![true; n];

    // 1. Barycenter track ordering + 2D Folded Serpentine Floorplan:
    //    - 4-pass forward/backward barycenter ordering clusters connected rods together within
    //      each level to minimize rod lengths and acoustic propagation delay.
    //    - `K == 1` (4 levels): compact 2x2 square.
    //    - `K == 2..=3` (8..12 levels): 2-row U-turn racetrack (`K + 1` columns x 4 Y-bands).
    //    - `K >= 4` (16+ levels, e.g. 4-bit ALU CPU): 4-row closed `S`-serpentine (`~K/2 + 2`
    //      columns x 8 Y-bands) turning the die into a compact near-square floorplan with
    //      zero overpasses and Phase-3 feedback landing right next to Level 0 (`C_0 -> C_1`).
    let k_cycles = graph.cycles_per_state_step.max(1);
    let num_levels = graph.feedback_level + 1;
    let mut level_nodes: Vec<Vec<usize>> = vec![Vec::new(); num_levels];
    for node in &graph.nodes {
        is_x_rod[node.id] = node.level % 2 == 0;
        if node.level < num_levels {
            level_nodes[node.level].push(node.id);
        }
    }

    // Build undirected adjacency across consecutive levels (including Phase-3 -> Phase-0 loop)
    // and run 4 alternating barycenter sweeps to minimize intra-stage rod span.
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for dst in &graph.nodes {
        for &src in &dst.inputs {
            adj[dst.id].push(src);
            adj[src].push(dst.id);
        }
    }
    let mut norm_pos = vec![0.5_f32; n];
    let update_norm = |ids: &[usize], norm: &mut [f32]| {
        let denom = ids.len().saturating_sub(1).max(1) as f32;
        for (idx, &id) in ids.iter().enumerate() {
            norm[id] = (idx as f32) / denom;
        }
    };
    for ids in &level_nodes {
        update_norm(ids, &mut norm_pos);
    }
    for _pass in 0..4 {
        for ids in &mut level_nodes {
            ids.sort_by(|&a, &b| {
                let score = |u: usize| -> f32 {
                    if adj[u].is_empty() {
                        norm_pos[u]
                    } else {
                        adj[u].iter().map(|&v| norm_pos[v]).sum::<f32>() / (adj[u].len() as f32)
                    }
                };
                score(a).total_cmp(&score(b)).then_with(|| a.cmp(&b))
            });
            update_norm(ids, &mut norm_pos);
        }
        for ids in level_nodes.iter_mut().rev() {
            ids.sort_by(|&a, &b| {
                let score = |u: usize| -> f32 {
                    if adj[u].is_empty() {
                        norm_pos[u]
                    } else {
                        adj[u].iter().map(|&v| norm_pos[v]).sum::<f32>() / (adj[u].len() as f32)
                    }
                };
                score(a).total_cmp(&score(b)).then_with(|| a.cmp(&b))
            });
            update_norm(ids, &mut norm_pos);
        }
    }

    if k_cycles == 1 {
        // Compact 2x2 layout for single-cycle (4-level) loops such as the 2-bit counter.
        let mut next_y = 0.0_f32;
        let mut next_x = 0.0_f32;
        for (lvl, ids) in level_nodes.iter().enumerate() {
            if ids.is_empty() {
                continue;
            }
            if lvl % 2 == 0 {
                for &id in ids {
                    track_coord[id] = next_y;
                    next_y += pitch;
                }
                next_y += 0.65 * pitch;
            } else {
                for &id in ids {
                    track_coord[id] = next_x;
                    next_x += pitch;
                }
                next_x += 0.65 * pitch;
            }
        }
    } else if k_cycles <= 3 {
        // 2-row U-turn racetrack (`K = 2..=3`).
        let num_cols = k_cycles + 1;
        let mut col_max_tracks = vec![0usize; num_cols];
        let mut band_max_tracks = [0usize; 4];

        let odd_col = |lvl: usize| -> usize {
            let j = lvl / 2;
            if j < k_cycles {
                j + 1
            } else {
                (2 * k_cycles - 1).saturating_sub(j)
            }
        };
        let even_band = |lvl: usize| -> usize {
            let m = lvl / 2;
            if m < k_cycles {
                m % 2
            } else {
                2 + ((m - k_cycles) % 2)
            }
        };

        for (lvl, ids) in level_nodes.iter().enumerate() {
            if lvl % 2 == 0 {
                let b = even_band(lvl);
                band_max_tracks[b] = band_max_tracks[b].max(ids.len());
            } else {
                let c = odd_col(lvl);
                col_max_tracks[c] = col_max_tracks[c].max(ids.len());
            }
        }

        let aisle_gap = 5.4_f32;
        let mut col_start_x = vec![0.0_f32; num_cols];
        let mut cur_x = 0.0_f32;
        for c in 0..num_cols {
            col_start_x[c] = cur_x;
            let count = col_max_tracks[c].max(1);
            cur_x += ((count - 1) as f32) * pitch + aisle_gap;
        }

        let mut band_start_y = [0.0_f32; 4];
        let mut cur_y = 0.0_f32;
        for b in 0..4 {
            band_start_y[b] = cur_y;
            let count = band_max_tracks[b].max(1);
            let gap = if b == 1 { aisle_gap } else { pitch };
            cur_y += ((count - 1) as f32) * pitch + gap;
        }

        for (lvl, ids) in level_nodes.iter().enumerate() {
            if lvl % 2 == 0 {
                let y0 = band_start_y[even_band(lvl)];
                for (k_idx, &id) in ids.iter().enumerate() {
                    track_coord[id] = y0 + (k_idx as f32) * pitch;
                }
            } else {
                let x0 = col_start_x[odd_col(lvl)];
                for (k_idx, &id) in ids.iter().enumerate() {
                    track_coord[id] = x0 + (k_idx as f32) * pitch;
                }
            }
        }
    } else {
        // 4-row closed `S`-serpentine (`K >= 4`): folds deep pipelines into 4 stacked rows
        // (8 Y-bands) across `w + 1` columns (`C_0` = feedback spine, `C_1..C_w` = serpentine).
        let w = k_cycles / 2 + 1;
        let is_odd_k = k_cycles % 2 == 1;
        let num_cols = w + 1;
        let mut col_max_tracks = vec![0usize; num_cols];
        let mut band_max_tracks = [0usize; 8];

        let s0_end = w;
        let s1_end = 2 * w - 1;
        let s2_end = if is_odd_k { 3 * w - 2 } else { 3 * w - 3 };
        let s3_end = 2 * k_cycles - 1;

        let odd_col = |lvl: usize| -> usize {
            let j = lvl / 2;
            if j < s0_end {
                1 + j
            } else if j < s1_end {
                (2 * w - 1) - j
            } else if j < s2_end {
                2 + (j - s1_end)
            } else if j < s3_end {
                let top_start = if is_odd_k { w - 1 } else { w - 2 };
                top_start.saturating_sub(j - s2_end)
            } else {
                0 // Left feedback return spine (`Level 4K - 1`)
            }
        };
        let even_band = |lvl: usize| -> usize {
            let m = lvl / 2;
            if m < s0_end {
                // Place Row-0 even-A (`Level 0`, `Level 4`, ...) on the upper sub-band (`1`)
                // so both Turn 0->1 (`C_w`) and Feedback (`C_0`) shorten by two full bands!
                1 - (m % 2)
            } else if m < s1_end {
                2 + ((m - s0_end) % 2)
            } else if m < s2_end {
                4 + ((m - s1_end) % 2)
            } else {
                6 + ((m - s2_end) % 2)
            }
        };

        for (lvl, ids) in level_nodes.iter().enumerate() {
            if lvl % 2 == 0 {
                let b = even_band(lvl);
                band_max_tracks[b] = band_max_tracks[b].max(ids.len());
            } else {
                let c = odd_col(lvl);
                col_max_tracks[c] = col_max_tracks[c].max(ids.len());
            }
        }

        let aisle_gap = 5.4_f32;
        let mut col_start_x = vec![0.0_f32; num_cols];
        let mut cur_x = 0.0_f32;
        for c in 0..num_cols {
            col_start_x[c] = cur_x;
            let count = col_max_tracks[c].max(1);
            cur_x += ((count - 1) as f32) * pitch + aisle_gap;
        }

        let mut band_start_y = [0.0_f32; 8];
        let mut cur_y = 0.0_f32;
        for b in 0..8 {
            band_start_y[b] = cur_y;
            let count = band_max_tracks[b].max(1);
            let gap = if b % 2 == 1 { aisle_gap } else { pitch };
            cur_y += ((count - 1) as f32) * pitch + gap;
        }

        for (lvl, ids) in level_nodes.iter().enumerate() {
            if lvl % 2 == 0 {
                let y0 = band_start_y[even_band(lvl)];
                for (k_idx, &id) in ids.iter().enumerate() {
                    track_coord[id] = y0 + (k_idx as f32) * pitch;
                }
            } else {
                let x0 = col_start_x[odd_col(lvl)];
                for (k_idx, &id) in ids.iter().enumerate() {
                    track_coord[id] = x0 + (k_idx as f32) * pitch;
                }
            }
        }
    }

    // Center layout neatly around (0, 0).
    let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
    let (mut min_y, mut max_y) = (f32::INFINITY, f32::NEG_INFINITY);
    for i in 0..n {
        if is_x_rod[i] {
            min_y = min_y.min(track_coord[i]);
            max_y = max_y.max(track_coord[i]);
        } else {
            min_x = min_x.min(track_coord[i]);
            max_x = max_x.max(track_coord[i]);
        }
    }
    let shift_x = if min_x.is_finite() {
        -0.5 * (min_x + max_x)
    } else {
        0.0
    };
    let shift_y = if min_y.is_finite() {
        -0.5 * (min_y + max_y)
    } else {
        0.0
    };
    for i in 0..n {
        if is_x_rod[i] {
            track_coord[i] += shift_y;
        } else {
            track_coord[i] += shift_x;
        }
    }

    // 2. Collect all knob/lug axial coordinates (including Phase-3 -> Phase-0 feedback edges!).
    let mut rod_knob_coords: Vec<Vec<(f32, bool)>> = vec![Vec::new(); n];
    let mut edges: Vec<(usize, usize, f32, f32)> = Vec::new();

    for dst in &graph.nodes {
        for &src_id in &dst.inputs {
            // Every edge connects an even level (X) to an odd level (Y) — including feedback
            // from `feedback_level = 4K - 1` (odd, Y) back into `level = 0` (even, X)!
            let (cross_x, cross_y) = if is_x_rod[src_id] {
                (track_coord[dst.id], track_coord[src_id])
            } else {
                (track_coord[src_id], track_coord[dst.id])
            };

            // Pure BlockOnOne inverting locks everywhere!
            let src_cross = if is_x_rod[src_id] { cross_x } else { cross_y };
            let dst_cross = if is_x_rod[dst.id] { cross_x } else { cross_y };

            rod_knob_coords[src_id].push((src_cross - 1.0, true));
            rod_knob_coords[dst.id].push((dst_cross - 0.50, false));
            edges.push((src_id, dst.id, cross_x, cross_y));
        }
    }

    // 3. Emit rods, knobs, guides, and 4-phase push/reset drives.
    let mut rods = Vec::with_capacity(n);
    let mut body_mins = vec![0.0_f32; n];
    let mut knobs = Vec::new();
    let mut drives = Vec::new();
    let mut guides = Vec::new();

    for node in &graph.nodes {
        let i = node.id;
        let is_x = is_x_rod[i];
        let perp = track_coord[i];
        let z = if is_x { 0.0_f32 } else { layer_z };
        let knob_dz = if is_x { knob_z } else { -knob_z };
        let phase = node.level % 4;

        let (raw_min, raw_max) = if rod_knob_coords[i].is_empty() {
            (-1.0_f32, 1.0_f32)
        } else {
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for &(c, _) in &rod_knob_coords[i] {
                lo = lo.min(c);
                hi = hi.max(c);
            }
            (lo, hi)
        };

        let min_len = match pdk {
            SequentialPdk::Pdk0Linear => 2.2_f32,
            SequentialPdk::Pdk1Rotary => 2.6_f32,
        };
        let mut body_min = raw_min - 0.38;
        let mut body_max = raw_max + 0.38;
        if body_max - body_min < min_len {
            let mid = 0.5 * (body_min + body_max);
            body_min = mid - 0.5 * min_len;
            body_max = mid + 0.5 * min_len;
        }
        let length = body_max - body_min;
        body_mins[i] = body_min;

        let origin = if is_x {
            [body_min, perp, z]
        } else {
            [perp, body_min, z]
        };
        let axis = if is_x { Axis::X } else { Axis::Y };
        let role = if node.kind == StericCellKind::Input {
            RodRole::Input
        } else if node.is_output {
            RodRole::Output
        } else {
            RodRole::Logic
        };

        let mut rod =
            RodSpec::default_for_scale(node.name.clone(), role, axis, phase, origin, length, scale);
        rod.cross_section = rules.rod_cross_section;
        rod.initial_q = graph.initial_q[i];

        if pdk == SequentialPdk::Pdk1Rotary {
            let s0 = body_min + 0.35;
            let s1 = body_max - 0.35;
            // Clear `rod_half_h (0.16) + arm_half_h (0.08) + min_body_clearance (0.12) = 0.36`.
            let crank_z = if is_x { -0.40_f32 } else { layer_z + 0.40_f32 };
            let (pivots, angle_start_rad) = if is_x {
                (
                    [
                        [s0 + 0.5, perp + perp_offset, crank_z],
                        [s1 + 0.5, perp + perp_offset, crank_z],
                    ],
                    -std::f32::consts::FRAC_PI_2 - half_sweep,
                )
            } else {
                (
                    [
                        [perp - perp_offset, s0 + 0.5, crank_z],
                        [perp - perp_offset, s1 + 0.5, crank_z],
                    ],
                    -half_sweep,
                )
            };
            rod.motion = MotionKind::ParallelCrank {
                pivots,
                crank_radius,
                angle_start_rad,
                angle_sweep_rad,
            };
        }

        // Keep long feedback rods stiff and responsive (discretize > 6.0 stroke rods into
        // 2-3 stiff diamondoid axial segments so acoustic delay is captured without sagging).
        let segs = ((length / 6.0).ceil() as usize).clamp(1, 3);
        rod.segments = segs;
        rod.axial_stiffness_npm = 420.0 * k0;
        if node.kind != StericCellKind::Input {
            rod.detent_barrier_j = detent_barrier_j;
        }

        for &(c, is_lock) in &rod_knob_coords[i] {
            let off = c - body_min;
            let local_offset = if is_x {
                [off, 0.0, knob_dz]
            } else {
                [0.0, off, knob_dz]
            };
            let size = if is_lock {
                [0.44, 0.44, 0.42]
            } else {
                [0.42, 0.42, 0.42]
            };
            knobs.push(KnobSpec {
                rod: i,
                local_offset,
                size,
            });
        }

        if rules.material != MaterialPreset::SiliconMemsUm {
            match (pdk, rod.motion) {
                (SequentialPdk::Pdk1Rotary, MotionKind::ParallelCrank { pivots, .. }) => {
                    // Zero sliding sleeves: emit compact anchor carrier pads beneath each rotary pivot.
                    let pad_z = if is_x { -0.56_f32 } else { layer_z + 0.56_f32 };
                    for pv in pivots {
                        guides.push(GuideSpec {
                            center: [pv[0], pv[1], pad_z],
                            size: [0.64, 0.64, 0.10],
                        });
                    }
                }
                _ => {
                    let guide = if is_x {
                        GuideSpec {
                            center: [0.5 * (body_min + body_max) + 0.5, perp, -0.30],
                            size: [length + 1.0, 0.56, 0.14],
                        }
                    } else {
                        GuideSpec {
                            center: [perp, 0.5 * (body_min + body_max) + 0.5, layer_z + 0.30],
                            size: [0.56, length + 1.0, 0.14],
                        }
                    };
                    guides.push(guide);
                }
            }
        }

        let drive_seg = segs / 2;
        if node.kind == StericCellKind::Input {
            drives.push(ClockDriveSpec {
                rod: i,
                segment: drive_seg,
                phase: 0,
                channel: ClockChannel::Main,
                kind: DriveKind::ConstantTarget,
                constant_target: graph.initial_q[i],
                stiffness_npm: 110.0 * k0,
            });
        } else {
            drives.push(ClockDriveSpec {
                rod: i,
                segment: drive_seg,
                phase,
                channel: ClockChannel::Push,
                kind: DriveKind::PushForward,
                constant_target: 0.0,
                stiffness_npm: 14.0 * k0,
            });
            drives.push(ClockDriveSpec {
                rod: i,
                segment: drive_seg,
                phase,
                channel: ClockChannel::Reset,
                kind: DriveKind::ResetBackward,
                constant_target: 0.0,
                stiffness_npm: 18.0 * k0,
            });
        }

        rods.push(rod);
    }

    // 4. Emit pure BlockOnOne steric interlocks for all combinational + feedback edges.
    let mut interlocks = Vec::with_capacity(edges.len());
    for (src_id, dst_id, cross_x, cross_y) in edges {
        let src_coord = if is_x_rod[src_id] { cross_x } else { cross_y };
        let dst_coord = if is_x_rod[dst_id] { cross_x } else { cross_y };
        let seg_a = seg_for(&rods[src_id], body_mins[src_id], src_coord);
        let seg_b = seg_for(&rods[dst_id], body_mins[dst_id], dst_coord);

        interlocks.push(InterlockSpec {
            rod_a: src_id,
            seg_a,
            rod_b: dst_id,
            seg_b,
            a_range: [0.50, 1.45],
            b_range: [0.06, 1.35],
            bevel_radius: 0.04,
            stiffness_npm: 240.0 * k0,
            world_anchor: [cross_x, cross_y, knob_z],
            pressure_angle_rad: 0.0,
        });
    }

    let (spec_name, pdk_tag) = match pdk {
        SequentialPdk::Pdk0Linear => (graph.name.clone(), "PDK-0 linear"),
        SequentialPdk::Pdk1Rotary => (format!("{}_pdk1", graph.name), "PDK-1 Merkle rotary 4-bar"),
    };
    let spec = CircuitSpec {
        name: spec_name,
        description: format!(
            "Sequential 4-phase dual-rail {pdk_tag} circuit ({} links, {} locks, 1 state step / {} clock cycle(s)).",
            rods.len(),
            interlocks.len(),
            graph.cycles_per_state_step
        ),
        scale,
        regime,
        clock: ClockSchedule::new(ClockTopology::FourPhasePipelined, period_reduced),
        dt_reduced: 0.004,
        rods,
        knobs,
        drives,
        interlocks,
        guides,
        steric_wall_law: steric_sim::StericWallLaw::Linear,
        io_metadata: Vec::new(),
        hexapod_actuator: None,
        mechanisms: Vec::new(),
    };

    SequentialLayout {
        spec,
        input_rails: graph.input_rails.clone(),
        state_rods: graph.state_rails.clone(),
        cycles_per_state_step: graph.cycles_per_state_step,
        sample_cycle_fraction: 0.37,
    }
}

fn seg_for(rod: &RodSpec, body_min: f32, coord: f32) -> usize {
    if rod.segments <= 1 {
        return 0;
    }
    let frac = ((coord - body_min) / rod.length.max(1.0e-4)).clamp(0.0, 0.999);
    ((frac * (rod.segments as f32)) as usize).min(rod.segments - 1)
}

/// Builds a 2-Bit Binary Counter (`Q0 <= !Q0`, `Q1 <= Q1 ^ Q0`) using `$_DFF_P_` registers.
#[must_use]
pub fn build_counter_2bit_netlist() -> Netlist {
    let mut b = crate::netlist::NetlistBuilder::new("counter_2bit");
    let (ff0, q0) = b.add_dff("q0", false);
    let (ff1, q1) = b.add_dff("q1", false);

    let d0 = b.add_unary("d0", LogicGateKind::Not, q0);
    let d1 = b.add_binary("d1", LogicGateKind::Xor2, q1, q0);

    b.connect_dff_next(ff0, d0);
    b.connect_dff_next(ff1, d1);
    b.add_output("q0", q0);
    b.add_output("q1", q1);
    b.build()
}

/// Builds a 4-Bit Mechanical Accumulator (`ACC[3:0] <= ACC[3:0] + 1` via ripple-carry half-adders)
/// using `$_DFF_P_` flip-flops.
#[must_use]
pub fn build_accumulator_4bit_netlist() -> Netlist {
    let mut b = crate::netlist::NetlistBuilder::new("accumulator_4bit");
    let (ff0, q0) = b.add_dff("acc0", false);
    let (ff1, q1) = b.add_dff("acc1", false);
    let (ff2, q2) = b.add_dff("acc2", false);
    let (ff3, q3) = b.add_dff("acc3", false);

    // ACC <= ACC + 1 (4-bit synchronous ripple incrementer: d0=!q0, c1=q0, d1=q1^c1, c2=q1&c1, ...)
    let d0 = b.add_unary("d0", LogicGateKind::Not, q0);
    let d1 = b.add_binary("d1", LogicGateKind::Xor2, q1, q0);
    let c2 = b.add_binary("c2", LogicGateKind::And2, q1, q0);
    let d2 = b.add_binary("d2", LogicGateKind::Xor2, q2, c2);
    let c3 = b.add_binary("c3", LogicGateKind::And2, q2, c2);
    let d3 = b.add_binary("d3", LogicGateKind::Xor2, q3, c3);

    b.connect_dff_next(ff0, d0);
    b.connect_dff_next(ff1, d1);
    b.connect_dff_next(ff2, d2);
    b.connect_dff_next(ff3, d3);

    b.add_output("acc0", q0);
    b.add_output("acc1", q1);
    b.add_output("acc2", q2);
    b.add_output("acc3", q3);
    b.build()
}

/// Builds a 4-Bit Programmable Mechanical ALU + Accumulator CPU (`alu_cpu_4bit`) with a
/// 4-bit Carry-Lookahead adder/subtractor, bitwise logic unit, and 4-bit `$_DFF_P_` state register.
///
/// Instruction set (`op = [op1, op0]`, 4-bit immediate `imm = [imm3..imm0]`):
/// - `00` (`ADD`): `ACC <= ACC + IMM`
/// - `01` (`SUB`): `ACC <= ACC - IMM` (two's complement via `IMM ^ op0` and `cin = op0`)
/// - `10` (`NOR`): `ACC <= ~(ACC | IMM)`
/// - `11` (`XOR`): `ACC <= ACC ^ IMM`
#[must_use]
pub fn build_alu_cpu_4bit_netlist() -> Netlist {
    let mut b = crate::netlist::NetlistBuilder::new("alu_cpu_4bit");
    let op0 = b.add_input("op0");
    let op1 = b.add_input("op1");
    let imm = [
        b.add_input("imm0"),
        b.add_input("imm1"),
        b.add_input("imm2"),
        b.add_input("imm3"),
    ];

    let (ff0, acc0) = b.add_dff("acc0", false);
    let (ff1, acc1) = b.add_dff("acc1", false);
    let (ff2, acc2) = b.add_dff("acc2", false);
    let (ff3, acc3) = b.add_dff("acc3", false);
    let ffs = [ff0, ff1, ff2, ff3];
    let acc = [acc0, acc1, acc2, acc3];

    let op0_n = b.add_unary("op0_n", LogicGateKind::Not, op0);
    let op1_n = b.add_unary("op1_n", LogicGateKind::Not, op1);

    // 1. Propagate / generate for 4-bit adder-subtractor (`b_eff = imm ^ op0`, `c0 = op0`).
    let mut p = [0usize; 4];
    let mut g = [0usize; 4];
    for i in 0..4 {
        let b_eff = b.add_binary(format!("beff{i}"), LogicGateKind::Xor2, imm[i], op0);
        p[i] = b.add_binary(format!("p{i}"), LogicGateKind::Xor2, acc[i], b_eff);
        g[i] = b.add_binary(format!("g{i}"), LogicGateKind::And2, acc[i], b_eff);
    }

    // 2. Carry-lookahead prefix tree (`c0 = op0`, `c1`, `c2`, `c3`).
    let c0 = op0;
    let p0_c0 = b.add_binary("p0_c0", LogicGateKind::And2, p[0], c0);
    let c1 = b.add_binary("c1", LogicGateKind::Or2, g[0], p0_c0);

    let p1_c1 = b.add_binary("p1_c1", LogicGateKind::And2, p[1], c1);
    let c2 = b.add_binary("c2", LogicGateKind::Or2, g[1], p1_c1);

    let p2_g1 = b.add_binary("p2_g1", LogicGateKind::And2, p[2], g[1]);
    let g21 = b.add_binary("g21", LogicGateKind::Or2, g[2], p2_g1);
    let p2_p1 = b.add_binary("p2_p1", LogicGateKind::And2, p[2], p[1]);
    let p21_c1 = b.add_binary("p21_c1", LogicGateKind::And2, p2_p1, c1);
    let c3 = b.add_binary("c3", LogicGateKind::Or2, g21, p21_c1);

    let carries = [c0, c1, c2, c3];

    // 3. Per-bit arithmetic sum, bitwise NOR/XOR logic unit, and 4:1 ALU output mux.
    for i in 0..4 {
        let sum_i = b.add_binary(format!("sum{i}"), LogicGateKind::Xor2, p[i], carries[i]);

        let nor_i = b.add_binary(format!("nor{i}"), LogicGateKind::Nor2, acc[i], imm[i]);
        let xor_i = b.add_binary(format!("xor{i}"), LogicGateKind::Xor2, acc[i], imm[i]);
        let sel_nor = b.add_binary(format!("selnor{i}"), LogicGateKind::And2, op0_n, nor_i);
        let sel_xor = b.add_binary(format!("selxor{i}"), LogicGateKind::And2, op0, xor_i);
        let logic_i = b.add_binary(format!("log{i}"), LogicGateKind::Or2, sel_nor, sel_xor);

        let sel_arith = b.add_binary(format!("selar{i}"), LogicGateKind::And2, op1_n, sum_i);
        let sel_log = b.add_binary(format!("sellog{i}"), LogicGateKind::And2, op1, logic_i);
        let next_i = b.add_binary(format!("next{i}"), LogicGateKind::Or2, sel_arith, sel_log);

        b.connect_dff_next(ffs[i], next_i);
        b.add_output(format!("acc{i}"), acc[i]);
    }

    b.build()
}

/// Builds a 4-Bit 2-Register Mechanical Mini-RISC CPU (`mini_risc_4bit`) with general-purpose
/// registers `R0[3:0]` (init `0`) and `R1[3:0]` (init `1`), operand muxes, a 4-bit Carry-Lookahead
/// adder/subtractor, and write-back register demux.
///
/// Control inputs:
/// - `dst`: `0` writes `R0`, `1` writes `R1`
/// - `op0`: `0` = `ADD`, `1` = `SUB`
/// - `use_imm`: `0` = register-register `R_dst <= R_dst +/- R_other`, `1` = `R_dst <= R_dst +/- IMM`
/// - `imm0..imm3`: 4-bit immediate operand
///
/// Toggling `dst = 0, 1, 0, 1, 0, 1` with `op0 = 0, use_imm = 0` computes the Fibonacci sequence
/// `(R0, R1) = (0,1) -> (1,1) -> (1,2) -> (3,2) -> (3,5) -> (8,5) -> (8,13)` physically!
#[must_use]
pub fn build_mini_risc_4bit_netlist() -> Netlist {
    let mut b = crate::netlist::NetlistBuilder::new("mini_risc_4bit");
    let dst = b.add_input("dst");
    let op0 = b.add_input("op0");
    let use_imm = b.add_input("use_imm");
    let imm = [
        b.add_input("imm0"),
        b.add_input("imm1"),
        b.add_input("imm2"),
        b.add_input("imm3"),
    ];

    // Two 4-bit general-purpose registers: R0 initialized to 0 (0000), R1 initialized to 1 (0001).
    let mut r0_ff = [0usize; 4];
    let mut r0 = [0usize; 4];
    let mut r1_ff = [0usize; 4];
    let mut r1 = [0usize; 4];
    for i in 0..4 {
        let (f0, q0) = b.add_dff(format!("r0_{i}"), false);
        let (f1, q1) = b.add_dff(format!("r1_{i}"), i == 0);
        r0_ff[i] = f0;
        r0[i] = q0;
        r1_ff[i] = f1;
        r1[i] = q1;
    }

    let dst_n = b.add_unary("dst_n", LogicGateKind::Not, dst);
    let use_imm_n = b.add_unary("use_imm_n", LogicGateKind::Not, use_imm);

    let mux2 = |b: &mut crate::netlist::NetlistBuilder,
                tag: &str,
                sel: usize,
                sel_n: usize,
                v0: usize,
                v1: usize|
     -> usize {
        let a0 = b.add_binary(format!("{tag}_a0"), LogicGateKind::And2, sel_n, v0);
        let a1 = b.add_binary(format!("{tag}_a1"), LogicGateKind::And2, sel, v1);
        b.add_binary(tag, LogicGateKind::Or2, a0, a1)
    };

    // 1. Operand select (`a = R_dst`, `other = R_src`, `b_op = use_imm ? imm : other`).
    let mut p = [0usize; 4];
    let mut g = [0usize; 4];
    for i in 0..4 {
        let a_i = mux2(&mut b, &format!("opa{i}"), dst, dst_n, r0[i], r1[i]);
        let other_i = mux2(&mut b, &format!("oth{i}"), dst, dst_n, r1[i], r0[i]);
        let b_i = mux2(
            &mut b,
            &format!("opb{i}"),
            use_imm,
            use_imm_n,
            other_i,
            imm[i],
        );
        let b_eff = b.add_binary(format!("beff{i}"), LogicGateKind::Xor2, b_i, op0);
        p[i] = b.add_binary(format!("p{i}"), LogicGateKind::Xor2, a_i, b_eff);
        g[i] = b.add_binary(format!("g{i}"), LogicGateKind::And2, a_i, b_eff);
    }

    // 2. 4-bit Carry-Lookahead prefix tree.
    let c0 = op0;
    let p0_c0 = b.add_binary("p0_c0", LogicGateKind::And2, p[0], c0);
    let c1 = b.add_binary("c1", LogicGateKind::Or2, g[0], p0_c0);

    let p1_c1 = b.add_binary("p1_c1", LogicGateKind::And2, p[1], c1);
    let c2 = b.add_binary("c2", LogicGateKind::Or2, g[1], p1_c1);

    let p2_g1 = b.add_binary("p2_g1", LogicGateKind::And2, p[2], g[1]);
    let g21 = b.add_binary("g21", LogicGateKind::Or2, g[2], p2_g1);
    let p2_p1 = b.add_binary("p2_p1", LogicGateKind::And2, p[2], p[1]);
    let p21_c1 = b.add_binary("p21_c1", LogicGateKind::And2, p2_p1, c1);
    let c3 = b.add_binary("c3", LogicGateKind::Or2, g21, p21_c1);

    let carries = [c0, c1, c2, c3];

    // 3. Result & register-file write-back demux (`dst=0 -> write R0`, `dst=1 -> write R1`).
    for i in 0..4 {
        let res_i = b.add_binary(format!("res{i}"), LogicGateKind::Xor2, p[i], carries[i]);
        let next_r0 = mux2(&mut b, &format!("wr0_{i}"), dst, dst_n, res_i, r0[i]);
        let next_r1 = mux2(&mut b, &format!("wr1_{i}"), dst, dst_n, r1[i], res_i);
        b.connect_dff_next(r0_ff[i], next_r0);
        b.connect_dff_next(r1_ff[i], next_r1);
        b.add_output(format!("r0_{i}"), r0[i]);
        b.add_output(format!("r1_{i}"), r1[i]);
    }

    b.build()
}
