module ExaModelsPowerExaModelsCompilerExt

# ExaModelsPower's side of the `compile_all` contract. It lives in an extension
# so the package never depends on the compiler: `using ExaModelsCompiler`
# activates this, and nothing changes for anyone who only builds models.
#
# The shape this package needs, and why it differs from a size-parameterized
# provider: an OPF model is not instantiated at a SIZE, it is instantiated at a
# CASE. Every model here carries an argument function — `opf_args` for the
# static formulations, `mpopf_args_default` for multi-period — which the
# compiled library calls with a matpower path, so what crosses the C boundary
# is a string rather than an integer. `sizes` has nothing to mean here;
# `cases` does.

using ExaModelsPower
using ExaModelsCompiler

# The models this package can compile, each with the instantiation spec it
# needs. Multi-period bakes (N, curve, Nbus) into its recipe, so its entry is
# per-case in a way the static ones are not — the spec belongs to the model,
# not to the call.
function _emp_models(case::AbstractString; T = Float64, N = length(ExaModelsPower.MPOPF_DEFAULT_CURVE))
    static(form) = (ExaModelsPower.opf_recipe(; form = form, T = T)[1],
                    ExaModelsPower.opf_args, case)
    multi(form) = (ExaModelsPower.mpopf_recipe(; N = N, form = form, T = T)[1],
                   ExaModelsPower.mpopf_args_default, case)
    return [
        # `acp`, `acr`, `dcp` (and their multi-period `mp*`) keep the branch flow
        # variables, as before `reduced`; the names ending in `r` are the reduced forms
        :acp   => static(ExaModelsPower.Polar(reduced = false)),
        :acr   => static(ExaModelsPower.Rect(reduced = false)),
        :dcp   => static(ExaModelsPower.DC(reduced = false)),
        :acpr  => static(ExaModelsPower.Polar(reduced = true)),
        :acrr  => static(ExaModelsPower.Rect(reduced = true)),
        :dcpr  => static(ExaModelsPower.DC(reduced = true)),
        :mpacp => multi(ExaModelsPower.Polar(reduced = false)),
        :mpacr => multi(ExaModelsPower.Rect(reduced = false)),
        :mpdcp => multi(ExaModelsPower.DC(reduced = false)),
        :mpacpr => multi(ExaModelsPower.Polar(reduced = true)),
        :mpacrr => multi(ExaModelsPower.Rect(reduced = true)),
        :mpdcpr => multi(ExaModelsPower.DC(reduced = true)),
    ]
end

"""
    compile_all(ExaModelsPower; path = "@emp", case, T, N, only, exclude, kwargs...)

Compile this package's models into one shared library.

`case` is the matpower file the recipes are built against — its TYPES are what
the compiler needs, not its values, so the resulting library instantiates any
case at run time from a path. The multi-period models additionally bake `N` and the
load curve, which is why they are per-`N` in a way the static ones are not.

`path` defaults to the shared depot entry `"@emp"`.

The static models (`acp`, `acr`, `dcp` and the reduced `acpr`, `acrr`, `dcpr`) also carry
three writers, each called as `acp_write_<name>(id, out, x, y, zl, zu, objective, status)`
(likewise for the others):

- `matpower`, [`write_matpower_solution`](@ref): a solved MATPOWER case for the case file
  the instance was built from.
- `violations`, [`write_violations`](@ref): the largest constraint and bound violation of
  each group.
- `start`, [`write_case_start`](@ref): the starting point taken from the case file's
  voltages and dispatch, one number per line, which a program solving with the library
  reads back to warm-start from a solved case. It does not read `x`, `y`, `zl`, `zu`, but
  they must be valid arrays of the model's sizes.

They also carry reports, printed by `cnlp solve` around a solve:
[`opf_report_instance`](@ref) (the case, its buses, generators and branches, the model's
size) and [`opf_report_solution`](@ref) (the generation cost and the largest violation of
each group).

```julia
compile_all(ExaModelsPower)                        # all twelve, into "@emp"
compile_all(ExaModelsPower; only = [:acp, :dcp])
```
"""
function ExaModelsCompiler.compile_all(
    ::Val{ExaModelsPower};
    path = "@emp",
    case::AbstractString = "pglib_opf_case14_ieee.m",
    T::Type = Float64,
    N::Integer = length(ExaModelsPower.MPOPF_DEFAULT_CURVE),
    only = nothing,
    exclude = (),
    kwargs...,
)
    models = _emp_models(case; T = T, N = N)
    chosen = ExaModelsCompiler.select(models; only = only, exclude = exclude)
    names = first.(chosen)
    writers = [name => (:matpower => ExaModelsPower.write_matpower_solution,
                        :violations => ExaModelsPower.write_violations,
                        :start => ExaModelsPower.write_case_start)
               for name in (:acp, :acr, :dcp, :acpr, :acrr, :dcpr) if name in names]
    # reports (text before and after a solve, which `cnlp solve` prints), when this
    # ExaModelsCompiler compiles them
    statics = [name for name in (:acp, :acr, :dcp, :acpr, :acrr, :dcpr) if name in names]
    if hasmethod(ExaModelsCompiler.compile_library, Tuple{String, Vararg{Pair{Symbol}}}, (:reports,))
        reports = [name => (instance = ExaModelsPower.opf_report_instance,
                            solution = ExaModelsPower.opf_report_solution) for name in statics]
        return ExaModelsCompiler.compile_library(path, chosen...; writers, reports, kwargs...)
    end
    return ExaModelsCompiler.compile_library(path, chosen...; writers, kwargs...)
end

end # module
