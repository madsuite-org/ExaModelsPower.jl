```@meta
EditURL = "opf_demo.jl"
```

# [Static OPF](@id opf_demo)

ExaModelsPower.jl can model large-scale optimal power flow (OPF) problems using the ExaModels package to generate models that can be solved using either CPU or GPU. This tutorial will demonstrate how ExaModelsPower.jl can be leveraged to solve different versions of the OPF, and how the user can customize the solving technique to better match their needs. The models represent the full AC OPF formulation without approximations. By default (`reduced = true`) the branch flows are written as expressions of the voltages and the reactive generation is aggregated per bus, which gives the same optimum with fewer variables; `Polar(reduced = false)` and `Rect(reduced = false)` keep the branch flows and reactive generation as variables.

The latest version of ExaModelsPower can be installed in julia as so. Additionally, in order to develop models that can be solved on the GPU, CUDA is required.

````julia
using ExaModelsPower, CUDA
````

In order to solve the ExaModels developed by ExaModelsPower, an NLP solver is required. ExaModels is compatible with MadNLP and Ipopt, but this tutorial will focus on MadNLP to demonstrate GPU solving capabilities.

````julia
using MadNLP, MadNLPGPU #, NLPModelsIpopt
````

Finally, we install ExaModels to allow solved models to be unpacked.

````julia
using ExaModels
````

We will begin by constructing and solving a static OPF using the function opf_model. For the static OPF, the only input required is the filename for the OPF matpower file. The file does not need to be locally installed, and it will be automatically downloaded from __[power-grid-library](https://github.com/power-grid-lib/pglib-opf)__ if the file is not found in the user's data folder. If keywords are not specified, the numerical type will default to Float64, the backend will default to nothing (used on CPU) and the form will default to polar coordinates.

````julia
model, vars, cons = ac_opf_model(
    "pglib_opf_case118_ieee.m";
    backend = CUDABackend(),
    form = Polar(),
    T = Float64
);
model
````

````
An ExaModel{Float64, CUDA.CuArray{Float64, 1, CUDA.DeviceMemory}, ...}

  Problem name: Generic
   All variables: ████████████████████ 1088   All constraints: ████████████████████ 1539  
            free: ███⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅ 118               free: ⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅ 0     
           lower: ⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅ 0                lower: ⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅ 0     
           upper: ⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅ 0                upper: █████⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅ 372   
         low/upp: ██████████████████⋅⋅ 935            low/upp: ███⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅ 186   
           fixed: █⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅ 35               fixed: █████████████⋅⋅⋅⋅⋅⋅⋅ 981   
          infeas: ⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅ 0               infeas: ⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅ 0     
            nnzh: ( 98.57% sparsity)   8474            linear: ⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅ 0     
                                                    nonlinear: ████████████████████ 1539  
                                                         nnzj: ( 99.65% sparsity)   5925  


````

Once the model is built, we can generate a solution using MadNLP.

````julia
result = madnlp(model; tol=1e-6)
````

````
"Execution stats: Optimal Solution Found (tol = 1.0e-06)."
````

Once a solution has been generated, the values of any of the variables in the model can be unpacked using the vars NamedTuple.

````julia
solution(result, vars.vm)[1:10]
````

````
10-element CUDA.CuArray{Float64, 1, CUDA.DeviceMemory}:
 1.0580725147180055
 1.0115214146056677
 1.0371945440876782
 1.012711563923005
 1.0170524545913904
 1.0544369316430553
 1.0575146839020113
 1.0303511034471369
 1.041850151876181
 1.0519359527784276
````

Result also stores the objective value.

````julia
result.objective
````

````
97210.50257420744
````

ExaModelsPower supports solving the OPF in either polar or rectangular coordinates.

````julia
model, vars, cons = ac_opf_model(
    "pglib_opf_case118_ieee.m";
    form = Rect()
)
result = madnlp(model; tol=1e-6)
result.objective
````

````
97213.56501338647
````

In this case, the objective value and performance speed is comparable. However, for some cases, MadNLP can only solve the problem on one of the two available coordinate systems.

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

