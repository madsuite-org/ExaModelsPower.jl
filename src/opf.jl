function dummy_extension(core, vars, cons)
    return core, (;), (;)
end

# ── Recipe, arguments, model ──────────────────────────────────────────────────
#
# The AC OPF is written once, as a *recipe*: an `ExaCore` whose structure is
# fixed but whose data is left open, standing in as an `ExaModels.ArgSource`
# placeholder.  `opf_args` produces the data that closes it, and
# `ac_opf_model` is the two composed — so there is one definition of the model
# rather than two that can drift.
#
# The reason for the split is ahead-of-time compilation.  Writing a model
# against placeholders *is* what `ExaModelsC` needs in order to compile it into
# a shared library with the data left open; the author never has to reason
# about what `juliac --trim=safe` can digest.
#
# ── What the placeholder cannot do, the caller supplies ──
#
# A placeholder supports field access and deferred arithmetic — `data.bus`,
# `length(data.gen)`, `-data.rate_a` — and nothing else.  An array built to a
# deferred size, a broadcast, or a comprehension has no symbolic form, and
# `ExaModels` refuses them rather than silently mis-building.  Three things in
# this model were written that way before, and none of them is dropped: each
# becomes a value `opf_args` computes and passes in as ordinary data.
#
#   * starting points, previously `fill!(similar(data.bus, T), one(T))`;
#   * the rectangular form's squared voltage bounds, previously `data.vmin.^2`;
#   * the thermal limits' `-Inf` lower bounds, previously a filled array.
#
# `opf_args` is the adapter between what a *user* has — a case file, and
# preferences about how to start — and what the recipe (and, past it, the
# ExaModelsC boundary) can carry, which is data and only data.

"""
    opf_start(value, n, T)

Materialize a user-supplied starting point into a length-`n` `Vector{T}`.

`value` may be
- a scalar — the flat start, e.g. `one(T)` for voltage magnitude;
- an `AbstractVector` of length `n`;
- a `Base.Generator`, e.g. `Base.Generator(f, 1:n)` — note that `f` should be a
  *named* function rather than an anonymous one, so that the type survives
  ahead-of-time compilation and reads intelligibly in errors.

Generators and vectors are collected here, in `opf_args`, rather than being
referred to from the recipe: only data crosses into an instantiated model, so
resolving them at this point is what lets the same start work for an in-Julia
model and for a compiled library.
"""
opf_start(v::Number, n, ::Type{T}) where {T} = fill(T(v), n)
opf_start(g::Base.Generator, n, ::Type{T}) where {T} = _opf_start_check(collect(T, g), n)
opf_start(v::AbstractVector, n, ::Type{T}) where {T} =
    _opf_start_check(convert(Vector{T}, collect(v)), n)

function _opf_start_check(v, n)
    length(v) == n || throw(
        DimensionMismatch(
            "a starting point of length $(length(v)) was given for a variable " *
            "block of length $n",
        ),
    )
    return v
end

# The defaults are the ones this model has always used: a flat start of 1.0 for
# voltage magnitude, zero everywhere else (`zero(T)` is also `ExaModels`' own
# default for a variable with no `start`).
_default_start(::Type{T}) where {T} =
    (va = zero(T), vm = one(T), vr = one(T), vim = zero(T),
     pg = zero(T), qg = zero(T), p = zero(T), q = zero(T), pf = zero(T))

# A start entry may also be given as a function of the parsed data, which is how
# a caller warm-starts from the case's own operating point — `start = (; vm = d
# -> d.vm0, va = d -> d.va0)`.  Resolved before materialization, so the result
# is still ordinary data.
_resolve_start(f, data) = f(data)
_resolve_start(v::Union{Number,AbstractVector,Base.Generator}, data) = v

"""
    opf_args(filename; T = Float64, backend = nothing, start = (;))
        -> (data,)

Return the argument tuple that closes [`opf_recipe`](@ref) — the parsed case
together with everything the recipe cannot compute from a placeholder.

`start` overrides any of the starting points `va`, `vm`, `vr`, `vim`, `pg`,
`qg`, `p`, `q`. Each entry may be a scalar, a vector, a `Base.Generator`, or a
function of the parsed data (`d -> d.vm0` to warm-start from the case's own
operating point). `start = :case` takes the bus voltages and generator dispatch
from the case file ([`CASE_START`](@ref)); for a solved case, that is a warm
start from its solution. Defaults are a flat `1.0` voltage magnitude and zero
elsewhere, which is what this model used before the recipe split.

# Example
```julia
args = opf_args("pglib_opf_case118_ieee.m"; start = (vm = d -> d.vm0, va = d -> d.va0))
model = ExaModel(ac_opf_recipe()[1], args...)
```
"""
opf_args(filename; T::Type{TT} = Float64, backend = nothing, start = (;)) where {TT} =
    opf_args(filename, T, backend, start)

# The positional method is the one a compiled library calls: `::Type{T}` makes
# `T` a static parameter, where the keyword form leaves it a `Type`-typed value
# that nothing downstream can specialize on.
function _bus_sum(gen, v, nbus)
    s = zeros(eltype(v), nbus)
    for (k, g) in enumerate(gen)
        s[g.bus] += v[k]
    end
    return s
end

function opf_args(filename, ::Type{T}, backend = nothing, start = (;)) where {T}
    p = parse_ac_power_data(filename, T)
    s = merge(_default_start(T), _start_overrides(start))
    bus, gen, arc, branch = p.bus, p.gen, p.arc, p.branch
    nbus, ngen, narc, nbranch = length(bus), length(gen), length(arc), length(branch)

    # EXACTLY the fields the model bodies read, and no more. `map` over a
    # NamedTuple — which is what `convert_data` is — stays inferable up to 31
    # fields and gives up at 32 (measured, this Julia); passing the parse
    # through whole came to 35, and the result was a `NamedTuple` with concrete
    # names and no value types at all. That one abstract value was enough to
    # leave `ExaModel(CORE, data)` unresolved under `--trim=safe`.
    #
    # Nothing is lost by narrowing: the fields dropped here — `baseMVA`,
    # `storage`, `vm0`/`va0`/`pg0`/`qg0` and the storage ratings — are inputs to
    # the starting points, which are resolved just below and travel as the
    # `*_start` arrays.
    data = (;
        bus, gen, arc, branch,
        ref_buses = p.ref_buses,
        vmin = p.vmin, vmax = p.vmax,
        pmin = p.pmin, pmax = p.pmax,
        qmin = p.qmin, qmax = p.qmax,
        # the reactive limits summed over the generators of each bus, the range of a
        # reduced formulation's reactive balance
        bus_qmin = _bus_sum(p.gen, p.qmin, nbus), bus_qmax = _bus_sum(p.gen, p.qmax, nbus),
        angmin = p.angmin, angmax = p.angmax,
        rate_a = p.rate_a,
        # Per BRANCH, not per arc. `dcopf`'s `pf` is a branch-length block and
        # was bounded by the arc-length `rate_a`; that lands on the right
        # values only because the first `nbranch` arcs happen to be the
        # from-arcs in branch order (measured identical, 0 differences, on
        # case14, case118 and case9241_pegase). Correct by construction rather
        # than by that coincidence.
        branch_rate_a = [br.rate_a for br in p.branch],
        # Broadcasting a placeholder is refused by design, so the rectangular
        # form's squared voltage bounds are computed here, beside the parse.
        vmin2 = p.vmin .^ 2,
        vmax2 = p.vmax .^ 2,
        # The thermal limits are one-sided; the bound array used to be built
        # with `fill!(similar(...), -Inf)` against a length only known later.
        branch_ninf = fill(T(-Inf), nbranch),
        # Resolved against the FULL parse, so `start = (vm = d -> d.vm0,)`
        # still reaches a field the model itself never sees.
        va_start = opf_start(_resolve_start(s.va, p), nbus, T),
        vm_start = opf_start(_resolve_start(s.vm, p), nbus, T),
        vr_start = opf_start(_resolve_start(s.vr, p), nbus, T),
        vim_start = opf_start(_resolve_start(s.vim, p), nbus, T),
        pg_start = opf_start(_resolve_start(s.pg, p), ngen, T),
        qg_start = opf_start(_resolve_start(s.qg, p), ngen, T),
        p_start = opf_start(_resolve_start(s.p, p), narc, T),
        q_start = opf_start(_resolve_start(s.q, p), narc, T),
        pf_start = opf_start(_resolve_start(s.pf, p), nbranch, T),
    )

    return (convert_data(data, backend),)
end

# ── One body, three formulations ─────────────────────────────────────────────
#
# Polar, rectangular and DC all follow the same spine:
#
#   variables → objective → ref angle → flows → angle diff → balance → extras
#
# so there is one body and a method per formulation for the steps that differ.
# The order above is the order each formulation already used, which is what
# lets the merge be exact: every model built here is identical to the one its
# own builder produced, COO order included.
#
# The body takes the core and hands it back — `@add_var` and `@add_con` rebind
# their first argument, so a caller keeping its own binding is left with the
# blocks and stale counters, which fails much later at instantiation with
# `Nonsensical dimensions`. `data` is either an `ArgSource` placeholder (a
# recipe) or a concrete NamedTuple (an eager core); the body cannot tell.

"""
    OPFForm

The formulation a model is built in: [`Polar`](@ref), [`Rect`](@ref) or
[`DC`](@ref), each with or without branch flow variables (`reduced`). Passed as an
instance — `opf_model(file; form = Rect())` — so the choice is part of the TYPE the compiler sees. (Symbols were the pre-0.4
spelling; they made every call through them type-unstable and are gone.)
"""
abstract type OPFForm end

"""
    Polar(; reduced = true)

Polar-voltage AC: variables `va`, `vm`. With `reduced = true` (the default) the branch
flows are expressions of the voltages in the power balance and the thermal limits, and
the reactive generation is eliminated: the reactive balance at a bus is a range over the
reactive limits of its generators. With `reduced = false` the flows are variables `p`, `q`
defined by equality constraints, and `qg` a variable per generator. The two have the same
optimum; the reduced model has `2 × (number of arcs) + (number of generators)` fewer
variables, `2 × (number of arcs)` fewer equality constraints, and denser thermal-limit rows.
"""
struct Polar{R} <: OPFForm end
Polar(; reduced::Bool = true) = Polar{reduced}()

"""
    Rect(; reduced = true)

Rectangular-voltage AC: variables `vr`, `vim`, plus the voltage-magnitude rows. `reduced`
as in [`Polar`](@ref).
"""
struct Rect{R} <: OPFForm end
Rect(; reduced::Bool = true) = Rect{reduced}()

"""
    DC(; reduced = true)

The DC linearization: `va` only, no reactive half. With `reduced = true` (the default) the
branch flow is an expression of the angles and its bound a linear constraint
(`c_branch_flow_limit`); with `reduced = false` it is a variable `pf` per branch, defined
by Ohm's law.
"""
struct DC{R} <: OPFForm end
DC(; reduced::Bool = true) = DC{reduced}()

# The formulations whose branch flows are expressions rather than variables.
const ReducedForm = Union{Polar{true}, Rect{true}, DC{true}}



# ── variables ────────────────────────────────────────────────────────────────

function add_voltage!(core, ::Polar, d)
    @add_var(core, va, length(d.bus); start = d.va_start)
    @add_var(core, vm, length(d.bus); start = d.vm_start, lvar = d.vmin, uvar = d.vmax)
    return core, (; va, vm)
end

function add_voltage!(core, ::Rect, d)
    @add_var(core, vr, length(d.bus); start = d.vr_start)
    @add_var(core, vim, length(d.bus); start = d.vim_start)
    return core, (; vr, vim)
end

function add_generation!(core, ::Union{Polar,Rect}, d)
    @add_var(core, pg, length(d.gen); start = d.pg_start, lvar = d.pmin, uvar = d.pmax)
    @add_var(core, qg, length(d.gen); start = d.qg_start, lvar = d.qmin, uvar = d.qmax)
    return core, (; pg, qg)
end

function add_flows!(core, ::Union{Polar,Rect}, d)
    @add_var(core, p, length(d.arc); start = d.p_start, lvar = -d.rate_a, uvar = d.rate_a)
    @add_var(core, q, length(d.arc); start = d.q_start, lvar = -d.rate_a, uvar = d.rate_a)
    return core, (; p, q)
end

# ── the expressions that differ by formulation ──────────────────────────────

@inline c_ref(::Polar, V, i) = c_ref_angle_polar(V.va[i])
@inline c_ref(::Rect, V, i) = c_ref_angle_rect(V.vr[i], V.vim[i])

@inline c_angle(::Polar, b, V) = c_phase_angle_diff_polar(b, V.va[b.f_bus], V.va[b.t_bus])
@inline c_angle(::Rect, b, V) =
    c_phase_angle_diff_rect(b, V.vr[b.f_bus], V.vr[b.t_bus], V.vim[b.f_bus], V.vim[b.t_bus])

@inline c_bal_p(::Polar, b, V) = c_active_power_balance_demand_polar(b, V.vm[b.i])
@inline c_bal_p(::Rect, b, V) = c_active_power_balance_demand_rect(b, V.vr[b.i], V.vim[b.i])
@inline c_bal_q(::Polar, b, V) = c_reactive_power_balance_demand_polar(b, V.vm[b.i])
@inline c_bal_q(::Rect, b, V) = c_reactive_power_balance_demand_rect(b, V.vr[b.i], V.vim[b.i])

# The four AC branch flows, selected by a `Val` rather than by four more helper
# names per formulation. This is the one place the merged form reads worse than
# the duplicated one; it is eight one-line methods against eight inline
# expressions, and it keeps `add_flow_constraints!` shared.
@inline ac_flow(f, s::Symbol, b, F, V) = ac_flow(f, Val(s), b, F, V)
@inline ac_flow(::Polar, ::Val{:ta}, b, F, V) =
    c_to_active_power_flow_polar(b, F.p[b.f_idx], V.vm[b.f_bus], V.vm[b.t_bus], V.va[b.f_bus], V.va[b.t_bus])
@inline ac_flow(::Polar, ::Val{:tr}, b, F, V) =
    c_to_reactive_power_flow_polar(b, F.q[b.f_idx], V.vm[b.f_bus], V.vm[b.t_bus], V.va[b.f_bus], V.va[b.t_bus])
@inline ac_flow(::Polar, ::Val{:fa}, b, F, V) =
    c_from_active_power_flow_polar(b, F.p[b.t_idx], V.vm[b.f_bus], V.vm[b.t_bus], V.va[b.f_bus], V.va[b.t_bus])
@inline ac_flow(::Polar, ::Val{:fr}, b, F, V) =
    c_from_reactive_power_flow_polar(b, F.q[b.t_idx], V.vm[b.f_bus], V.vm[b.t_bus], V.va[b.f_bus], V.va[b.t_bus])
@inline ac_flow(::Rect, ::Val{:ta}, b, F, V) =
    c_to_active_power_flow_rect(b, F.p[b.f_idx], V.vr[b.f_bus], V.vr[b.t_bus], V.vim[b.f_bus], V.vim[b.t_bus])
@inline ac_flow(::Rect, ::Val{:tr}, b, F, V) =
    c_to_reactive_power_flow_rect(b, F.q[b.f_idx], V.vr[b.f_bus], V.vr[b.t_bus], V.vim[b.f_bus], V.vim[b.t_bus])
@inline ac_flow(::Rect, ::Val{:fa}, b, F, V) =
    c_from_active_power_flow_rect(b, F.p[b.t_idx], V.vr[b.f_bus], V.vr[b.t_bus], V.vim[b.f_bus], V.vim[b.t_bus])
@inline ac_flow(::Rect, ::Val{:fr}, b, F, V) =
    c_from_reactive_power_flow_rect(b, F.q[b.t_idx], V.vr[b.f_bus], V.vr[b.t_bus], V.vim[b.f_bus], V.vim[b.t_bus])

# The flows of a reduced formulation, as expressions of the voltages.
@inline ac_flow_expr(f, s::Symbol, b, V) = ac_flow_expr(f, Val(s), b, V)
@inline ac_flow_expr(::Polar, ::Val{:ta}, b, V) =
    to_active_power_flow_polar(b, V.vm[b.f_bus], V.vm[b.t_bus], V.va[b.f_bus], V.va[b.t_bus])
@inline ac_flow_expr(::Polar, ::Val{:tr}, b, V) =
    to_reactive_power_flow_polar(b, V.vm[b.f_bus], V.vm[b.t_bus], V.va[b.f_bus], V.va[b.t_bus])
@inline ac_flow_expr(::Polar, ::Val{:fa}, b, V) =
    from_active_power_flow_polar(b, V.vm[b.f_bus], V.vm[b.t_bus], V.va[b.f_bus], V.va[b.t_bus])
@inline ac_flow_expr(::Polar, ::Val{:fr}, b, V) =
    from_reactive_power_flow_polar(b, V.vm[b.f_bus], V.vm[b.t_bus], V.va[b.f_bus], V.va[b.t_bus])
@inline ac_flow_expr(::Rect, ::Val{:ta}, b, V) =
    to_active_power_flow_rect(b, V.vr[b.f_bus], V.vr[b.t_bus], V.vim[b.f_bus], V.vim[b.t_bus])
@inline ac_flow_expr(::Rect, ::Val{:tr}, b, V) =
    to_reactive_power_flow_rect(b, V.vr[b.f_bus], V.vr[b.t_bus], V.vim[b.f_bus], V.vim[b.t_bus])
@inline ac_flow_expr(::Rect, ::Val{:fa}, b, V) =
    from_active_power_flow_rect(b, V.vr[b.f_bus], V.vr[b.t_bus], V.vim[b.f_bus], V.vim[b.t_bus])
@inline ac_flow_expr(::Rect, ::Val{:fr}, b, V) =
    from_reactive_power_flow_rect(b, V.vr[b.f_bus], V.vr[b.t_bus], V.vim[b.f_bus], V.vim[b.t_bus])

# ── constraint groups ───────────────────────────────────────────────────────

function add_flow_constraints!(core, form::Union{Polar,Rect}, d, V, F)
    @add_con(core, c_to_active_power_flow, ac_flow(form, :ta, b, F, V) for b in d.branch)
    @add_con(core, c_to_reactive_power_flow, ac_flow(form, :tr, b, F, V) for b in d.branch)
    @add_con(core, c_from_active_power_flow, ac_flow(form, :fa, b, F, V) for b in d.branch)
    @add_con(core, c_from_reactive_power_flow, ac_flow(form, :fr, b, F, V) for b in d.branch)
    return core,
    (;
        c_to_active_power_flow,
        c_to_reactive_power_flow,
        c_from_active_power_flow,
        c_from_reactive_power_flow,
    )
end

function add_balance!(core, form::Union{Polar,Rect}, d, V, G, F)
    @add_con(core, c_active_power_balance, c_bal_p(form, b, V) for b in d.bus)
    @add_con(core, c_reactive_power_balance, c_bal_q(form, b, V) for b in d.bus)
    @add_con!(core, c_active_power_balance, a.bus => F.p[a.i] for a in d.arc)
    @add_con!(core, c_reactive_power_balance, a.bus => F.q[a.i] for a in d.arc)
    @add_con!(core, c_active_power_balance, g.bus => -G.pg[g.i] for g in d.gen)
    @add_con!(core, c_reactive_power_balance, g.bus => -G.qg[g.i] for g in d.gen)
    return core, (; c_active_power_balance, c_reactive_power_balance)
end

function add_extras!(core, ::Polar, d, V, F)
    @add_con(core, c_from_thermal_limit,
        c_thermal_limit(b, F.p[b.f_idx], F.q[b.f_idx]) for b in d.branch; lcon = d.branch_ninf)
    @add_con(core, c_to_thermal_limit,
        c_thermal_limit(b, F.p[b.t_idx], F.q[b.t_idx]) for b in d.branch; lcon = d.branch_ninf)
    return core, (; c_from_thermal_limit, c_to_thermal_limit)
end

function add_extras!(core, ::Rect, d, V, F)
    @add_con(core, c_from_thermal_limit,
        c_thermal_limit(b, F.p[b.f_idx], F.q[b.f_idx]) for b in d.branch; lcon = d.branch_ninf)
    @add_con(core, c_to_thermal_limit,
        c_thermal_limit(b, F.p[b.t_idx], F.q[b.t_idx]) for b in d.branch; lcon = d.branch_ninf)
    @add_con(core, c_voltage_magnitude,
        c_voltage_magnitude_rect(V.vr[b.i], V.vim[b.i]) for b in d.bus;
        lcon = d.vmin2, ucon = d.vmax2)
    return core, (; c_from_thermal_limit, c_to_thermal_limit, c_voltage_magnitude)
end

# ── the spine ───────────────────────────────────────────────────────────────

function build_opf(core, form::OPFForm, data, user_callback, ::Type{T}) where {T}
    core, V = add_voltage!(core, form, data)
    core, G = add_generation!(core, form, data)
    core, F = add_flows!(core, form, data)

    @add_obj(core, o, gen_cost(g, G.pg[g.i]) for g in data.gen)
    @add_con(core, c_ref_angle, c_ref(form, V, i) for i in data.ref_buses)
    core, flowcons = add_flow_constraints!(core, form, data, V, F)
    @add_con(core, c_phase_angle_diff, c_angle(form, b, V) for b in data.branch;
        lcon = data.angmin, ucon = data.angmax)
    core, balcons = add_balance!(core, form, data, V, G, F)
    core, extras = add_extras!(core, form, data, V, F)

    vars = merge(V, G, F)
    cons = merge((; c_ref_angle), flowcons, (; c_phase_angle_diff), balcons, extras)
    core, vars2, cons2 = user_callback(core, vars, cons)
    return core, (; vars..., vars2...), (; cons..., cons2...)
end

# A reduced formulation has its own body rather than methods of the spine's steps: a
# spine step that returned no flow variables would let the compiler consider the full
# formulations' balance constraints with an empty flow tuple, and compile them at run time.
function build_opf(core, form::ReducedForm, data, user_callback, ::Type{T}) where {T}
    f = form
    core, V = add_voltage!(core, f, data)
    core, G = add_generation_reduced!(core, f, data)

    @add_obj(core, o, gen_cost(g, G.pg[g.i]) for g in data.gen)
    @add_con(core, c_ref_angle, c_ref(f, V, i) for i in data.ref_buses)
    @add_con(core, c_phase_angle_diff, c_angle(f, b, V) for b in data.branch;
        lcon = data.angmin, ucon = data.angmax)
    core, balcons = add_balance_reduced!(core, f, data, V, G)
    core, extras = add_extras_reduced!(core, f, data, V)

    vars = merge(V, G)
    cons = merge((; c_ref_angle), (; c_phase_angle_diff), balcons, extras)
    core, vars2, cons2 = user_callback(core, vars, cons)
    return core, (; vars..., vars2...), (; cons..., cons2...)
end

# The reactive generation is not in the objective and enters only the reactive balance of
# its bus, so a reduced AC formulation has no `qg` either: the reactive balance at a bus
# is the range `Σ qmin ≤ qd - bs vm² + Σ flows ≤ Σ qmax` over the bus's generators (an
# equality at a bus without one). The individual `qg` are any split of the bus total
# within their bounds; `write_matpower_solution` splits it in proportion to the ranges.
add_generation_reduced!(core, ::Union{Polar, Rect}, d) =
    (@add_var(core, pg, length(d.gen); start = d.pg_start, lvar = d.pmin, uvar = d.pmax); (core, (; pg)))
add_generation_reduced!(core, f::DC, d) = add_generation!(core, f, d)

function add_balance_reduced!(core, f, d, V, G)
    @add_con(core, c_active_power_balance, c_bal_p(f, b, V) for b in d.bus)
    @add_con(core, c_reactive_power_balance, c_bal_q(f, b, V) for b in d.bus;
        lcon = d.bus_qmin, ucon = d.bus_qmax)
    @add_con!(core, c_active_power_balance, b.f_bus => ac_flow_expr(f, :ta, b, V) for b in d.branch)
    @add_con!(core, c_active_power_balance, b.t_bus => ac_flow_expr(f, :fa, b, V) for b in d.branch)
    @add_con!(core, c_reactive_power_balance, b.f_bus => ac_flow_expr(f, :tr, b, V) for b in d.branch)
    @add_con!(core, c_reactive_power_balance, b.t_bus => ac_flow_expr(f, :fr, b, V) for b in d.branch)
    @add_con!(core, c_active_power_balance, g.bus => -G.pg[g.i] for g in d.gen)
    return core, (; c_active_power_balance, c_reactive_power_balance)
end

function add_thermal_reduced!(core, f, d, V)
    @add_con(core, c_from_thermal_limit,
        c_thermal_limit(b, ac_flow_expr(f, :ta, b, V), ac_flow_expr(f, :tr, b, V)) for b in d.branch;
        lcon = d.branch_ninf)
    @add_con(core, c_to_thermal_limit,
        c_thermal_limit(b, ac_flow_expr(f, :fa, b, V), ac_flow_expr(f, :fr, b, V)) for b in d.branch;
        lcon = d.branch_ninf)
    return core, (; c_from_thermal_limit, c_to_thermal_limit)
end

add_extras_reduced!(core, f::Polar, d, V) = add_thermal_reduced!(core, f, d, V)

function add_balance_reduced!(core, f::DC, d, V, G)
    @add_con(core, c_active_power_balance, c_bal_p(f, b, V) for b in d.bus)
    @add_con!(core, c_active_power_balance, g.bus => -G.pg[g.i] for g in d.gen)
    @add_con!(core, c_active_power_balance,
        br.f_bus => active_power_flow_dc(br, V.va[br.f_bus], V.va[br.t_bus]) for br in d.branch)
    @add_con!(core, c_active_power_balance,
        br.t_bus => -active_power_flow_dc(br, V.va[br.f_bus], V.va[br.t_bus]) for br in d.branch)
    return core, (; c_active_power_balance)
end

# The bound of the eliminated flow variable `pf`, as a constraint.
function add_extras_reduced!(core, ::DC, d, V)
    @add_con(core, c_branch_flow_limit,
        active_power_flow_dc(br, V.va[br.f_bus], V.va[br.t_bus]) for br in d.branch;
        lcon = -d.branch_rate_a, ucon = d.branch_rate_a)
    return core, (; c_branch_flow_limit)
end

function add_extras_reduced!(core, f::Rect, d, V)
    core, th = add_thermal_reduced!(core, f, d, V)
    @add_con(core, c_voltage_magnitude,
        c_voltage_magnitude_rect(V.vr[b.i], V.vim[b.i]) for b in d.bus;
        lcon = d.vmin2, ucon = d.vmax2)
    return core, (; th..., c_voltage_magnitude)
end

"""
    ac_opf_recipe(; backend, T, form, user_callback) -> (core, variables, constraints)

Return the AC OPF *recipe* — an `ExaCore` holding the model's structure with its
data left open — together with the variable and constraint handles.

Close it with [`opf_args`](@ref):

```julia
core, vars, cons = ac_opf_recipe()
model = ExaModel(core, opf_args("pglib_opf_case118_ieee.m")...)
```

The same recipe instantiates at any case; it is not consumed by the first use.

# Arguments
- `backend`: the array backend to build against. Default `nothing` (CPU).
- `T`: the numeric type (default `Float64`).
- `form`: the formulation, an [`OPFForm`](@ref) instance — `Polar()` (default), `Rect()` or `DC()`.
- `user_callback`: user function that extends the model.
"""
function opf_recipe(;
    backend = nothing,
    T::Type{TT} = Float64,
    form::OPFForm = Polar(),
    user_callback::UC = dummy_extension,
) where {TT, UC}
    # `T` and `user_callback` are typed by static parameters so that the keyword body is
    # specialized on them: Julia does not specialize on a `Type` or a function that is
    # only passed through, and the body compiled for an abstract `T` is both slower to
    # infer and open to invalidation by packages loaded later. Same in `opf_model`.
    core, data = ExaCore(T; backend = backend, nargs = Val(1))
    return build_opf(core, form, data, user_callback, T)
end

"""
    ac_opf_model(filename; backend, T, form, user_callback, start, kwargs...)

Return `ExaModel`, variables, and constraints for a static AC Optimal Power Flow
(ACOPF) problem from the given file.

Defined as [`opf_recipe`](@ref) instantiated at [`opf_args`](@ref), so the
model solved here and the model compiled by `ExaModelsC` are built from one
definition rather than two.

# Arguments
- `filename::String`: Path to the data file.
- `backend`: The solver backend to use. Default if nothing.
- `T`: The numeric type to use (default is `Float64`).
- `form`: the formulation, an [`OPFForm`](@ref) instance — `Polar()` (default), `Rect()` or `DC()`.
- `user_callback`: User function that extends the model
- `start`: Starting-point overrides; see [`opf_args`](@ref).
- `kwargs...`: Additional keyword arguments passed to the model builder.

# Returns
A vector `(model, variables, constraints)`:
- `model`: An `ExaModel` object.
- `variables`: NamedTuple of model variables.
- `constraints`: NamedTuple of model constraints.
"""
function opf_model(
    filename;
    backend = nothing,
    T::Type{TT} = Float64,
    form::OPFForm = Polar(),
    user_callback::UC = dummy_extension,
    start = (;),
    kwargs...,
) where {TT, UC}
    core, vars, cons =
        opf_recipe(; backend = backend, T = T, form = form, user_callback = user_callback)
    # positional: a keyword `T` would arrive as a `DataType` and lose its value
    args = opf_args(filename, T, backend, start)
    model = ExaModel(core, args...; prod = true, kwargs...)
    # The handles come out of the RECIPE, so their offsets are ArgNode
    # expressions; `solution(result, v)` cannot index with those. Resolve them
    # against the same arguments the model was built from. This was lost once
    # already, in the entry-point unification — test_solution_handles is the
    # regression test that catches it.
    return model,
           ExaModels.instantiate(vars, args...),
           ExaModels.instantiate(cons, args...)
end

# Takes the core and hands it back: `@add_var` and `@add_con` rebind their
# first argument, so a caller keeping its own binding is left with the blocks
# and stale counters. `data` is either an `ArgSource` placeholder (the recipe)
# or a concrete NamedTuple (the eager core) — one body serves both.
# ── DC: the methods that differ from the AC spine ───────────────────────────
#
# The body is `build_opf` in opf.jl; only these differ. DC has no reactive
# half, its flows are per branch rather than per arc, and it has no thermal
# limits — so `add_extras!` is where the merge would start costing more than it
# saves if a formulation needed several such no-ops. It needs one.

function add_voltage!(core, ::DC, d)
    @add_var(core, va, length(d.bus); start = d.va_start)
    return core, (; va)
end

function add_generation!(core, ::DC, d)
    @add_var(core, pg, length(d.gen); start = d.pg_start, lvar = d.pmin, uvar = d.pmax)
    return core, (; pg)
end

function add_flows!(core, ::DC, d)
    @add_var(core, pf, length(d.branch); start = d.pf_start,
        lvar = -d.branch_rate_a, uvar = d.branch_rate_a)
    return core, (; pf)
end

@inline c_ref(::DC, V, i) = c_ref_angle_polar(V.va[i])
@inline c_angle(::DC, b, V) = c_phase_angle_diff_polar(b, V.va[b.f_bus], V.va[b.t_bus])
# The DC active balance takes no voltage; `V` is carried for uniformity with
# the other formulations.
@inline c_bal_p(::DC, b, V) = c_active_power_balance_dc(b)

function add_flow_constraints!(core, ::DC, d, V, F)
    @add_con(core, c_ohms_law,
        c_ohms_law_dcopf(br, F.pf[br.i], V.va[br.f_bus], V.va[br.t_bus]) for br in d.branch)
    return core, (; c_ohms_law)
end

function add_balance!(core, form::DC, d, V, G, F)
    @add_con(core, c_active_power_balance, c_bal_p(form, b, V) for b in d.bus)
    @add_con!(core, c_active_power_balance, g.bus => -G.pg[g.i] for g in d.gen)
    @add_con!(core, c_active_power_balance, br.f_bus => F.pf[br.i] for br in d.branch)
    @add_con!(core, c_active_power_balance, br.t_bus => -F.pf[br.i] for br in d.branch)
    return core, (; c_active_power_balance)
end

add_extras!(core, ::DC, d, V, F) = (core, (;))

# ── DC entry points ─────────────────────────────────────────────────────────
#
# The body, the arguments and the three entry points are shared with AC; these
# are the DC-named spellings of them, kept because `dcopf_model(file)` reads
# better than `opf_model(file; form = :dc)` at a call site that only ever wants
# DC.

dcopf_recipe(; kwargs...) = opf_recipe(; form = DC(), kwargs...)
dcopf_model(filename; kwargs...) = opf_model(filename; form = DC(), kwargs...)

# ── The old names ───────────────────────────────────────────────────────────
#
# `ac_opf_*` and `dcopf_*` are one family now — the body is the same and the
# formulation is an argument — so these are the shared entry points under the
# names callers already use. `DC()` is a formulation like any other, so
# `ac_opf_model(f; form = DC())` is legal and means what it says; `dcopf_model`
# is the spelling that says it in the name.

ac_opf_recipe(; form = Polar(), kwargs...) = opf_recipe(; form = form, kwargs...)
ac_opf_model(filename; form = Polar(), kwargs...) = opf_model(filename; form = form, kwargs...)
ac_opf_args(filename; kwargs...) = opf_args(filename; kwargs...)
