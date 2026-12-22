# Reduced(form): the AC formulation without branch flow variables. Its constraints, at a
# solution of `form` with the flow variables dropped, take the values of the constraints
# of `form`; and it solves to the optimum of `form`.
_blk(b, v) = v[(b.offset + 1):(b.offset + ExaModels.total(b.size))]

function test_reduced(case)
    for (name, form) in (("polar", Polar()), ("rect", Rect()))
        @testset "Reduced($name)" begin
            m, v, c = opf_model(case; form)
            mr, vr, cr = opf_model(case; form = Reduced(form))
            narc = ExaModels.total(v.p.size)
            @test !hasfield(typeof(vr), :p) && !hasfield(typeof(vr), :q)
            @test mr.meta.nvar == m.meta.nvar - 2narc
            @test mr.meta.ncon == m.meta.ncon - 2narc

            r = madnlp(m; print_level = MadNLP.ERROR, tol = 1e-8)
            @test r.status == MadNLP.SOLVE_SUCCEEDED

            # The flow variables come last, so dropping them gives a point of the reduced model.
            @test v.p.offset == mr.meta.nvar && v.q.offset == mr.meta.nvar + narc
            x = Array(r.solution)[1:mr.meta.nvar]
            cf = similar(x, m.meta.ncon); ExaModels.cons!(m, Array(r.solution), cf)
            cred = similar(x, mr.meta.ncon); ExaModels.cons!(mr, x, cred)
            for k in keys(cr)
                @test _blk(getfield(cr, k), cred) ≈ _blk(getfield(c, k), cf) atol = 1e-6
            end

            rr = madnlp(mr; print_level = MadNLP.ERROR, tol = 1e-8)
            @test rr.status == MadNLP.SOLVE_SUCCEEDED
            @test rr.objective ≈ r.objective rtol = 1e-6
            for k in (:pg, :qg)
                @test Array(solution(rr, getfield(vr, k))) ≈ Array(solution(r, getfield(v, k))) atol = 1e-4
            end
            @test all(w -> 0 <= w < 1e-6, opf_violations(mr, rr.solution))

            @test length(case_start(case, mr)) == mr.meta.nvar
            @test_throws ArgumentError write_matpower_solution(tempname(), case, mr, rr.solution,
                rr.multipliers, rr.multipliers_L, rr.multipliers_U)
        end
    end
end
