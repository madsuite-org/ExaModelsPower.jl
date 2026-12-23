# Reduced(form): the formulation without branch flow variables. Its constraints, at a
# solution of `form` with the flow variables dropped, take the values of the constraints
# of `form`; and it solves to the optimum of `form`.
_blk(b, v) = v[(b.offset + 1):(b.offset + ExaModels.total(b.size))]

function test_reduced(case)
    for (name, form) in (("polar", Polar()), ("rect", Rect()), ("dc", DC()))
        @testset "Reduced($name)" begin
            m, v, c = opf_model(case; form)
            mr, vr, cr = opf_model(case; form = Reduced(form))
            flows = form isa DC ? (:pf,) : (:p, :q)
            nflow = sum(k -> ExaModels.total(getfield(v, k).size), flows)
            @test !any(k -> hasfield(typeof(vr), k), flows)
            @test mr.meta.nvar == m.meta.nvar - nflow
            # AC: the flow equations go; DC: each Ohm's law row becomes a flow-limit row
            @test mr.meta.ncon == m.meta.ncon - (form isa DC ? 0 : nflow)

            r = madnlp(m; print_level = MadNLP.ERROR, tol = 1e-8)
            @test r.status == MadNLP.SOLVE_SUCCEEDED

            # The flow variables come last, so dropping them gives a point of the reduced model.
            @test getfield(v, first(flows)).offset == mr.meta.nvar
            x = Array(r.solution)[1:mr.meta.nvar]
            cf = similar(x, m.meta.ncon); ExaModels.cons!(m, Array(r.solution), cf)
            cred = similar(x, mr.meta.ncon); ExaModels.cons!(mr, x, cred)
            for k in keys(cr)
                hasfield(typeof(c), k) || continue
                @test _blk(getfield(cr, k), cred) ≈ _blk(getfield(c, k), cf) atol = 1e-6
            end
            if form isa DC
                # the flow-limit rows are the flow variables of the full model
                @test _blk(cr.c_branch_flow_limit, cred) ≈ _blk(v.pf, Array(r.solution)) atol = 1e-6
            end

            rr = madnlp(mr; print_level = MadNLP.ERROR, tol = 1e-8)
            @test rr.status == MadNLP.SOLVE_SUCCEEDED
            @test rr.objective ≈ r.objective rtol = 1e-6
            for k in (form isa DC ? (:pg,) : (:pg, :qg))
                @test Array(solution(rr, getfield(vr, k))) ≈ Array(solution(r, getfield(v, k))) atol = 1e-4
            end
            @test all(w -> 0 <= w < 1e-6, opf_violations(mr, rr.solution))

            @test length(case_start(case, mr)) == mr.meta.nvar
            @test_throws ArgumentError write_matpower_solution(tempname(), case, mr, rr.solution,
                rr.multipliers, rr.multipliers_L, rr.multipliers_U)
        end
    end
end
