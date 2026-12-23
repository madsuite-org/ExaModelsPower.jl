# ExaModelsPower.jl
ExaModelsPower.jl builds optimal power flow models with ExaModels.jl, to be solved on CPUs and GPUs.

[![CI](https://github.com/madsuite-org/ExaModelsPower.jl/actions/workflows/ci.yml/badge.svg)](https://github.com/madsuite-org/ExaModelsPower.jl/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![doc](https://img.shields.io/badge/docs-stable-blue.svg)](https://madsuite.org/ExaModelsPower.jl/stable/) 
[![doc](https://img.shields.io/badge/docs-dev-blue.svg)](https://madsuite.org/ExaModelsPower.jl/dev/) 
[![codecov](https://codecov.io/gh/madsuite-org/ExaModelsPower.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/madsuite-org/ExaModelsPower.jl)

## Usage
A case is a path to a MATPOWER file or the name of a PGLib-OPF case, which is downloaded
once. Every model constructor returns the model, its variables and its constraints.

### Static optimal power flow
```julia
using ExaModelsPower, MadNLP

# AC OPF, in polar coordinates (the default) or rectangular ones (form = Rect())
model, vars, cons = ac_opf_model("pglib_opf_case118_ieee.m"; form = Polar())
result = madnlp(model; tol = 1e-6)

# The same problem without the branch flow variables, which become expressions of the
# voltages, and without the reactive generation; reduced = false is the default
model, vars, cons = ac_opf_model("pglib_opf_case118_ieee.m"; form = Polar(reduced = true))
result = madnlp(model; tol = 1e-6)

# DC OPF; DC(reduced = true) makes the branch flows expressions of the angles
model, vars, cons = dcopf_model("pglib_opf_case118_ieee.m")
result = madnlp(model; tol = 1e-6)
```

`Rect` takes `reduced` too, and so do the multi-period models.

On an NVIDIA GPU, build the model with `backend = CUDABackend()` and solve it with
[CuMadNLP](https://github.com/madsuite-org/MadNLP.jl):
```julia
using ExaModelsPower, CuMadNLP, CUDA

model, vars, cons = ac_opf_model("pglib_opf_case118_ieee.m"; backend = CUDABackend())
result = madnlp(model; tol = 1e-6)
```

### Security-constrained optimal power flow
```julia
# This model is based on the GOC3 formulation of the SCOPF problem
# https://www.pnnl.gov/publications/grid-optimization-competition-challenge-3-problem-formulation

# The current implementation requires a UC solution to be provided, which is then parsed with
# the other input data to generate a structure of named tuples which can then interface with
# ExaModels to generate the full model. We do not make any relaxations or decompositions for this problem
using ExaModelsPower, CuMadNLP, CUDA

data = joinpath(pkgdir(ExaModelsPower), "data")
case = joinpath(data, "C3E4N00073D1_scenario_303.json")
uc = joinpath(data, "C3E4N00073D1_scenario_303_solution.json")

model, cons, vars, lengths, sc_data_array = goc3_model(case, uc; backend = CUDABackend())
result = madnlp(model; tol = 1e-4)

# A solution can be used to warm start another solve
model, cons, vars, lengths, sc_data_array = goc3_model(
    case, uc; backend = CUDABackend(), result_set = [result, vars]
)
result = madnlp(model; tol = 1e-4)

# The problem can also be built without contingencies
model, cons, vars, lengths, sc_data_array = goc3_model(case, uc; backend = CUDABackend(), include_ctg = false)
result = madnlp(model; tol = 1e-4)
```

### Multi-period optimal power flow
```julia
using ExaModelsPower, MadNLP

data = joinpath(pkgdir(ExaModelsPower), "data")
pd = joinpath(data, "case3_5split.Pd") # active load per bus (rows) and period (columns)
qd = joinpath(data, "case3_5split.Qd") # reactive load per bus and period

model, vars, cons = mpopf_model("pglib_opf_case3_lmbd.m", pd, qd)
result = madnlp(model; tol = 1e-6)

# Alternatively, scale the case's demand by a curve, one value per period
model, vars, cons = mpopf_model(
    "pglib_opf_case3_lmbd.m",
    [.64, .60, .58, .56, .56, .58, .64, .76, .87, .95, .99, 1.0, .99, 1.0, 1.0,
    .97, .96, .96, .93, .92, .92, .93, .87, .72, .64];
    corrective_action_ratio = 0.3,
)
result = madnlp(model; tol = 1e-6)

# A case with storage devices adds the storage model: charging and discharging are separate
# variables, and storage_complementarity_constraint = true adds the complementarity
# constraint between them
storage_case = joinpath(data, "pglib_opf_case3_lmbd_mod.m")
model, vars, cons = mpopf_model(storage_case, pd, qd)
result = madnlp(model; tol = 1e-6)

# Alternatively, a smooth function of the discharge rate d (negative when charging) and the
# storage rating, giving the energy drawn from the storage, replaces them with one rate
discharge_func(d, srating) = d + 20 / srating * d^2
model, vars, cons = mpopf_model(storage_case, pd, qd, discharge_func)
result = madnlp(model; tol = 1e-6)

# More multi-period data
# https://github.com/mit-shin-group/multi-period-opf-data
```

### User extension modeling
A `user_callback` extends a model after it is built. It receives the `ExaCore` and the
model's variables and constraints, and returns the core with the variables and constraints
it adds, which are merged into those the constructor returns.
```julia
using ExaModelsPower, ExaModels

curve = [1, .9, .95]
# Electrolyzer data, one NamedTuple per device and period
untimed_elec_data = [(i = 1, bus = 1, cost = -5000), (i = 2, bus = 2, cost = -2000)]
Ntime = length(curve); Nbus = 3 # buses in pglib_opf_case3_lmbd
elec_data = [(; b..., t = t) for b in untimed_elec_data, t in 1:Ntime]
elec_min = zeros(size(elec_data)); elec_max = fill(50.0, size(elec_data)); elec_scale = 10.0

function add_electrolyzers(core, vars, cons)
    # Add the electrolyzer power
    @add_var(core, p_elec, size(elec_data, 1), size(elec_data, 2); lvar = elec_min, uvar = elec_max)

    # Objectives are additive. Add a secondary objective
    @add_obj(core, o2, e.cost * p_elec[e.i, e.t] for e in elec_data)

    # Add the electrolyzer load to the power balance of its bus in each period
    @add_con!(core, cons.c_active_power_balance, e.bus + Nbus * (e.t - 1) => p_elec[e.i, e.t] for e in elec_data)

    # Ramping limit over time
    @add_con(core, c_elec_ramp, p_elec[e.i, e.t] - p_elec[e.i, e.t - 1] for e in elec_data[:, 2:Ntime];
        lcon = -elec_scale, ucon = elec_scale)

    # Set the initial electrolyzer power to 0
    @add_con(core, c_elec_ramp_init, p_elec[e.i, e.t] for e in elec_data[:, 1])

    # Return the core and the new variables and constraints to be tracked
    return core, (; p_elec), (; c_elec_ramp, c_elec_ramp_init)
end

model, vars, cons = mpopf_model("pglib_opf_case3_lmbd.m", curve; user_callback = add_electrolyzers)
```

## Compiled library

The OPF models (`acp`, `acr`, `dcp`, and the multi-period `mpacp`, `mpacr`, `mpdcp`, with the
branch flow variables; `acpr`, `acrr`, `dcpr`, `mpacpr`, `mpacrr`, `mpdcpr`, the reduced
forms) are also published as one compiled shared library implementing the
[cnlp ABI](https://cnlplib.madsuite.org), with CPU and CUDA evaluation and no Julia needed
to use it. Each model is instantiated from a MATPOWER case file, and the static models
write MATPOWER solutions. The `nightly` release is built from `main`, and each registered
version gets its own release; `cnlp install emp` installs the latest release, or
`emp@nightly` when there is none.

```sh
curl -fsSL https://cnlplib.madsuite.org/install | sh   # the cnlp command
cnlp install emp pglib ipopt     # the library, the PGLib-OPF cases and the Ipopt solver
cnlp install emp@nightly         # the latest build of main
cnlp solve @emp:acp pglib_opf_case118_ieee -o matpower:sol.m
```

From Julia, through [CNLPLib.jl](https://github.com/madsuite-org/CNLPLib.jl)
(`Pkg.add(url = "https://github.com/madsuite-org/CNLPLib.jl")`). The library takes the path
of a case file:

```julia
using CNLPLib, MadNLP
cnlplib = get(ENV, "CNLPLIB_HOME", joinpath(homedir(), ".cnlplib"))
case = joinpath(cnlplib, "data", "pglib", "pglib_opf_case118_ieee.m") # from `cnlp install pglib`
madnlp(CNLPModel("@emp", :acp, case))
```

To build the library yourself, on Julia 1.13 or newer and with ExaModelsCompiler loaded:
`compile_all(ExaModelsPower; path = "emp", bundle = true)` (add `device = :cuda`, with
CUDACore and GPUCompiler loaded, for the CUDA tier).

## Citing ExaModelsPower.jl

If you use ExaModelsPower.jl in your research, we would greatly appreciate your citing it.

```bibtex
@misc{ExaModelsPower-2025,
  title  = {{ExaModelsPower.jl: A GPU-Compatible Modeling Library for Nonlinear Power System Optimization}},
  author = {Sanjay Johnson and Dirk Lauinger and Sungho Shin and François Pacaud},
  year   = {2025},
  url    = {https://arxiv.org/abs/2510.12897}, 
}
```
