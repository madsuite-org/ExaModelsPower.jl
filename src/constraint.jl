# cost1
function gen_cost(g, pg)
    return g.c[1] * pg^2 + g.c[2] * pg + g.c[3]
end

function c_ref_angle_polar(va)
    return va
end

function c_to_active_power_flow_polar(b, p_f, vm_f, vm_t, va_f, va_t)
    return p_f - b.c5 * vm_f^2 -
    b.c3 * (vm_f * vm_t * cos(va_f - va_t)) -
    b.c4 * (vm_f * vm_t * sin(va_f - va_t))
end

function c_to_reactive_power_flow_polar(b, q_f, vm_f, vm_t, va_f, va_t)
    return q_f +
    b.c6 * vm_f^2 +
    b.c4 * (vm_f * vm_t * cos(va_f - va_t)) -
    b.c3 * (vm_f * vm_t * sin(va_f - va_t))
end

function c_from_active_power_flow_polar(b, p_t, vm_f, vm_t, va_f, va_t)
    return p_t - b.c7 * vm_t^2 -
    b.c1 * (vm_t * vm_f * cos(va_t - va_f)) -
    b.c2 * (vm_t * vm_f * sin(va_t - va_f))
end

function c_from_reactive_power_flow_polar(b, q_t, vm_f, vm_t, va_f, va_t)
    return q_t +
    b.c8 * vm_t^2 +
    b.c2 * (vm_t * vm_f * cos(va_t - va_f)) -
    b.c1 * (vm_t * vm_f * sin(va_t - va_f))
end

function c_phase_angle_diff_polar(b, va_f, va_t)
    return va_f - va_t
end

function c_active_power_balance_demand_polar(b, vm)
    return b.pd + b.gs * vm^2
end

function c_reactive_power_balance_demand_polar(b, vm)
    return b.qd - b.bs * vm^2
end

#no coordinates specified
function c_thermal_limit(b, p,q)
    return p^2 + q^2 - b.rate_a^2
end

#only for mp
function c_ramp(pg0, pg1)
    return pg0 - pg1
end

#rectangular constraints
function c_ref_angle_rect(vr, vim)
    return atan(vim/vr)
end

function c_ref_angle_w(w)
    return 0.0
end

function c_to_active_power_flow_rect(b, p_f, vr_f, vr_t, vim_f, vim_t)
    return p_f - b.c5 * (vr_f^2+vim_f^2) -
    b.c3 * (vr_f*vr_t + vim_f*vim_t) -
    b.c4 * (vim_f*vr_t - vr_f*vim_t) 
end

function c_to_reactive_power_flow_rect(b, q_f, vr_f, vr_t, vim_f, vim_t)
    return q_f +
    b.c6 * (vr_f^2+vim_f^2) +
    b.c4 * (vr_f*vr_t + vim_f*vim_t) -
    b.c3 * (vim_f*vr_t - vr_f*vim_t)
end

function c_from_active_power_flow_rect(b, p_t, vr_f, vr_t, vim_f, vim_t)
    return  p_t - b.c7 * (vr_t^2+vim_t^2) -
    b.c1 * (vr_f*vr_t + vim_f*vim_t) -
    b.c2 * (vim_t*vr_f - vr_t*vim_f)
end

function c_from_reactive_power_flow_rect(b, q_t, vr_f, vr_t, vim_f, vim_t)
    return q_t +
        b.c8 * (vr_t^2+vim_t^2) +
        b.c2 * (vr_f*vr_t + vim_f*vim_t) -
        b.c1 * (vim_t*vr_f - vr_t*vim_f)
end

function c_phase_angle_diff_rect(b, vr_f, vr_t, vim_f, vim_t)
    return atan(vim_f/vr_f) - atan(vim_t/vr_t) 
end

function c_active_power_balance_demand_rect(b, vr, vim)
    return b.pd + b.gs * (vr^2 + vim^2)
end

function c_reactive_power_balance_demand_rect(b, vr, vim)
    return b.qd - b.bs * (vr^2 + vim^2)
end

function c_voltage_magnitude_rect(vr, vim)
    return vr^2 + vim^2
end

#storage constraints

#Formulation from Geth, Coffrin, Fobes (2020)
function c_active_stor_power(s, pst, pstd, pstc, I2)
    return pst + pstd - pstc - s.Pexts - s.Zr*I2
end

function c_active_storage_power_smooth(s, pst, pstd, I2)
    return pst + pstd - s.Pexts - s.Zr*I2
end

# DC storage: no current magnitude, so no resistive loss term. Everything else
# about the energy model is active power and carries over unchanged.
function c_active_stor_power_dc(s, pst, pstd, pstc)
    return pst + pstd - pstc - s.Pexts
end

function c_active_storage_power_smooth_dc(s, pst, pstd)
    return pst + pstd - s.Pexts
end

function c_reactive_stor_power(s, qst, qint, I2)
    return qst - qint - s.Qexts - s.Zim*I2
end

function c_ohms_polar(pst, qst, vm, I2)
    return pst^2 + qst^2 - (vm^2)*I2
end

function c_ohms_rect(pst, qst, vr, vim, I2)
    return pst^2 + qst^2 - (vr^2 + vim^2)*I2
end

function c_stor_state(s, E0, E1, pstc, pstd)
    return E0 - E1 - (s.charge_efficiency*pstc - pstd/s.discharge_efficiency)
end

function c_storage_state_smooth(s, E0, E1, discharge_func::Function, pstd)
    return E0 - E1 + discharge_func(pstd, s.thermal_rating)
end

function c_transfer_lim(s, pst, qst)
    return pst^2 + qst^2 - s.thermal_rating^2
end

#used for charge and discharge limits
function c_discharge_lim(pstd, pstc)
    return pstd - pstc
end

function c_discharge_limit_smooth(pstd)
    return pstd
end

function c_comp(pstd, pstc)
    return pstd*pstc
end

# DCOPF
#
# The susceptance is split out of the flow equation so a caller can compute it
# once, as data, and hand a MODIFIED value in. That is what makes a line outage
# expressible in DC: the AC outage zeroes the admittance coefficients c1..c8,
# but the DC flow is derived from `br_r`/`br_x`, and zeroing `br_x` gives 0/0 on
# the zero-resistance branches real cases contain (3 of 9 in case9, 9 of 186 in
# case118). Masking `bs` itself has no such hole.
dc_susceptance(br) = -br.br_x / (br.br_r^2 + br.br_x^2)

function c_ohms_law_dcopf(bs, pf, va_f, va_t)
    return -bs * (va_f - va_t) - pf
end

function c_active_power_balance_dc(b)
    return b.pd + b.gs
end

# DC with line losses (`DCLL`), as PowerModels' `DCPLLPowerModel`. The from end
# of each branch carries DC's flow (`c_ohms_law_dcopf`); the to end returns that
# flow less the line's loss, approximated as r p_f²: the r |I|² loss at unit
# voltage magnitude with the reactive flow neglected. PowerModels writes the
# coefficient as g / (g² + b²), which is `br_r` wherever the impedance is
# nonzero, and `br_r` is 0 rather than 0/0 where it is not.
#
# One-sided, p_f + p_t ≥ r p_f², so the row is convex. At the optimum it binds
# wherever dissipating more power would cost more generation.
function c_line_loss_dcll(br, p_f, p_t)
    return p_f + p_t - br.br_r * p_f^2
end

# ── SOC / QC W-space formulations ──────────────────────────────────────────────
#
# SOC (Second Order Cone) and QC (Quadratic Convex) relaxations use lifted voltage
# variables in the W-space:
#   - w[i]: voltage magnitude squared at bus i (w = |V|^2)
#   - wr[(i,j)]: real part of voltage product V_i * conj(V_j)
#   - wi[(i,j)]: imaginary part of voltage product V_i * conj(V_j)
#
# The power flow equations are linear in these variables. The relationship is:
#   w_i = vm_i^2
#   wr_ij = vm_i * vm_j * cos(va_i - va_j)
#   wi_ij = vm_i * vm_j * sin(va_i - va_j)
#
# Substituting into the polar form equations gives the W-space form, using the
# same precomputed admittance coefficients c1..c8.

function c_to_active_power_flow_w(b, p_f, w_f, wr, wi)
    return p_f - b.c5 * w_f - b.c3 * wr - b.c4 * wi
end

function c_to_reactive_power_flow_w(b, q_f, w_f, wr, wi)
    return q_f + b.c6 * w_f + b.c4 * wr - b.c3 * wi
end

function c_from_active_power_flow_w(b, p_t, w_t, wr, wi)
    return p_t - b.c7 * w_t - b.c1 * wr + b.c2 * wi
end

function c_from_reactive_power_flow_w(b, q_t, w_t, wr, wi)
    return q_t + b.c8 * w_t + b.c2 * wr + b.c1 * wi
end

# Active and reactive power balance demand in W-space
function c_active_power_balance_demand_w(b, w)
    return b.pd + b.gs * w
end

function c_reactive_power_balance_demand_w(b, w)
    return b.qd - b.bs * w
end

# SOC relaxation of voltage product constraint: w_i * w_j >= wr_ij^2 + wi_ij^2
# This is the rotated second-order cone form: ||[2*wr, 2*wi, w_i - w_j]||_2 <= w_i + w_j
# Which simplifies to the quadratic inequality: w_i * w_j >= wr^2 + wi^2
function c_soc_voltage_product(w_i, w_j, wr_ij, wi_ij)
    return w_i * w_j - wr_ij^2 - wi_ij^2
end


# W-space angle difference constraint placeholder (not used in optimization)
# The actual angle constraints are enforced through c_soc_angle_upper and c_soc_angle_lower
function c_phase_angle_diff_w(wr, wi)
    return 0.0
end

# SOC angle difference constraints
# Since tan(θ_i - θ_j) = wi / wr, we enforce angle limits through:
# wi <= tan(angmax) * wr  (upper bound on angle difference)
function c_soc_angle_upper(b, wr, wi)
    return wi - tan(b.angmax) * wr
end

# wi >= tan(angmin) * wr  (lower bound on angle difference)
function c_soc_angle_lower(b, wr, wi)
    return wi - tan(b.angmin) * wr
end

# ── QC ───────────────────────────────────────────────────────────────────────
#
# Coffrin, Hijazi & Van Hentenryck, "The QC Relaxation: A Theoretical and
# Computational Study on Optimal Power Flow", IEEE Trans. Power Syst. 31(4),
# 2016 — Model 5 (C-QC), in the extended form of its appendix (line charging,
# transformers). The W-space flow, balance and angle rows above are shared with
# SOC; these are the rows QC adds. `k` is a row of `data.qc.branch`, which
# carries every envelope coefficient — see `_qc_branch` in opf.jl.

# (22a) W_ii = ⟨v_i²⟩^T, (T-CONV): w ≥ vm², and w ≤ the secant over the bounds.
function c_qc_sqr(w, vm)
    return w - vm^2
end

function c_qc_sqr_secant(b, w, vm)
    return w - (b.vmax + b.vmin) * vm + b.vmax * b.vmin
end

# ⟨xy⟩^M (M-CONV): z minus the McCormick plane through the corner (xb, yb) of
# the box. Through (xˡ, yˡ) and (xᵘ, yᵘ) it bounds z from below (≥ 0); through
# (xˡ, yᵘ) and (xᵘ, yˡ) from above (≤ 0). Used for v_i v_j, and again for the
# outer product of the recursive McCormick in (22b)–(22c).
function c_mccormick(xb, yb, x, y, z)
    return z - (xb * y + yb * x - xb * yb)
end

# ⟨cos(θ_i − θ_j)⟩^C (C-CONV): cs ≤ 1 − k θ², and cs ≥ the secant over the
# angle bounds (the paper's cs ≥ cos(θᵘ) when the bounds are symmetric).
function c_qc_cos_upper(k, cs, va_f, va_t)
    return cs - 1 + k.cos_k * (va_f - va_t)^2
end

function c_qc_cos_lower(k, cs, va_f, va_t)
    return cs - k.cos_a * (va_f - va_t) - k.cos_b
end

# ⟨sin(θ_i − θ_j)⟩^S (S-CONV): si between two lines in θ.
function c_qc_sin_upper(k, si, va_f, va_t)
    return si - k.sin_ua * (va_f - va_t) - k.sin_ub
end

function c_qc_sin_lower(k, si, va_f, va_t)
    return si - k.sin_la * (va_f - va_t) - k.sin_lb
end

# The lifted current magnitude l_ij (`ccm`), as the paper's (40):
#   l = |Y|²(W_ii/|T|² − 2 Re(W_ij T*)/|T|² + W_jj) − |Y^c|² W_ii/|T|² + 2 Re(Y^c S_ij)
# with Y^c = g_fr + i b_fr (the paper's −b^c Im(S_ij) term when g_fr = 0).
# The paper states the loss equation (37), S_ij + S_ji = Z_ij(…), and shows in
# the proof of Theorem A.1 that this assignment satisfies it. Given the flow
# rows the two are equivalent, but (37) is two real rows and one of them is a
# linear combination of the flow rows — a rank-deficient Jacobian for an
# interior-point solver — so the one real row is written instead.
function c_qc_current_magnitude(k, ccm, w_f, w_t, wr, wi, p_f, q_f)
    return ccm - k.ym2 * (w_f / k.ttm + w_t - 2 * (k.tr * wr + k.ti * wi) / k.ttm) +
           (k.g_fr^2 + k.b_fr^2) * w_f / k.ttm - 2 * (k.g_fr * p_f - k.b_fr * q_f)
end

# (36) |S_ij|² ≤ W_ii l_ij / |T_ij|² — the current-based cone (C-SOC). With
# the flow rows it is equivalent to |W_ij|² ≤ W_ii W_jj (Theorem A.1), which is
# why Model 5 states no voltage-product cone of its own.
function c_qc_power_magnitude(k, p_f, q_f, w_f, ccm)
    return p_f^2 + q_f^2 - w_f * ccm / k.ttm
end

