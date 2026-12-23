# reduced = true (the default): the formulation without branch flow variables, and in AC
# without reactive generation. Its constraints, at a solution of the full form with those
# variables dropped, take the values of the full form's constraints (the reactive balance
# shifted by the bus's reactive generation); and it solves to the full form's optimum.
_blk(b, v) = v[(b.offset + 1):(b.offset + ExaModels.total(b.size))]

function test_reduced(case)
    for (name, full, reduced) in (("polar", Polar(reduced = false), Polar()), ("rect", Rect(reduced = false), Rect()),
                                  ("dc", DC(reduced = false), DC()))
        @testset "reduced == full, $name" begin
            ac = !(full isa DC)
            m, v, c = opf_model(case; form = full)
            mr, vr, cr = opf_model(case; form = reduced)
            dropped = ac ? (:qg, :p, :q) : (:pf,)
            ndrop = sum(k -> ExaModels.total(getfield(v, k).size), dropped)
            @test !any(k -> hasfield(typeof(vr), k), dropped)
            @test mr.meta.nvar == m.meta.nvar - ndrop
            # AC: the flow equations go; DC: each Ohm's law row becomes a flow-limit row
            nflowcons = ac ? ExaModels.total(v.p.size) + ExaModels.total(v.q.size) : 0
            @test mr.meta.ncon == m.meta.ncon - nflowcons

            r = madnlp(m; print_level = MadNLP.ERROR, tol = 1e-8)
            @test r.status == MadNLP.SOLVE_SUCCEEDED
            xf = Array(r.solution)

            # The dropped variables come last, so the leading block is a point of the reduced model.
            @test getfield(v, first(dropped)).offset == mr.meta.nvar
            x = xf[1:mr.meta.nvar]
            cf = similar(x, m.meta.ncon); ExaModels.cons!(m, xf, cf)
            cred = similar(x, mr.meta.ncon); ExaModels.cons!(mr, x, cred)
            nbus = ExaModels.total(cr.c_active_power_balance.size)
            qbus = zeros(nbus)
            if ac
                data = only(ExaModelsPower.opf_args(case, Float64, nothing))
                for (k, g) in enumerate(data.gen)
                    qbus[g.bus] += _blk(v.qg, xf)[k]
                end
            end
            for k in keys(cr)
                hasfield(typeof(c), k) || continue
                want = _blk(getfield(c, k), cf)
                k === :c_reactive_power_balance && (want = want .+ qbus)
                @test _blk(getfield(cr, k), cred) ≈ want atol = 1e-6
            end
            if !ac
                # the flow-limit rows are the flow variables of the full model
                @test _blk(cr.c_branch_flow_limit, cred) ≈ _blk(v.pf, xf) atol = 1e-6
            end

            rr = madnlp(mr; print_level = MadNLP.ERROR, tol = 1e-8)
            @test rr.status == MadNLP.SOLVE_SUCCEEDED
            @test rr.objective ≈ r.objective rtol = 1e-6
            @test Array(solution(rr, vr.pg)) ≈ Array(solution(r, v.pg)) atol = 1e-4
            if ac
                # the reactive injection of each bus is the full model's reactive generation there
                cr2 = similar(x, mr.meta.ncon); ExaModels.cons!(mr, Array(rr.solution), cr2)
                @test _blk(cr.c_reactive_power_balance, cr2) ≈ qbus atol = 1e-4
            end
            @test all(w -> 0 <= w < 1e-6, opf_violations(mr, rr.solution))

            @test length(case_start(case, mr)) == mr.meta.nvar
            # the instance report counts the same buses, generators and branches
            @test first(split(opf_report_instance(case, mr), ';')) == first(split(opf_report_instance(case, m), ';'))
        end
    end
end

# The multi-period models: reduced (the default) and full give the same optimum, with and
# without storage.
function test_reduced_mp(case, case_storage, curve)
    for (name, full, reduced) in (("polar", Polar(reduced = false), Polar()), ("rect", Rect(reduced = false), Rect()),
                                  ("dc", DC(reduced = false), DC()))
        for (label, file) in (("", case), (", storage", case_storage))
            @testset "multi-period reduced == full, $name$label" begin
                m, v, _ = mpopf_model(file, curve; form = full)
                mr, vr, _ = mpopf_model(file, curve; form = reduced)
                @test mr.meta.nvar < m.meta.nvar
                @test !any(k -> hasfield(typeof(vr), k), (:qg, :p, :q, :pf))
                r = madnlp(m; print_level = MadNLP.ERROR, tol = 1e-8)
                rr = madnlp(mr; print_level = MadNLP.ERROR, tol = 1e-8)
                @test r.status == MadNLP.SOLVE_SUCCEEDED
                @test rr.status == MadNLP.SOLVE_SUCCEEDED
                @test rr.objective ≈ r.objective rtol = 1e-6
                @test Array(solution(rr, vr.pg)) ≈ Array(solution(r, v.pg)) atol = 1e-4
            end
        end
    end
end
