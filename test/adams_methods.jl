@testset "Lecture 15 Adams formulas, startup and work counts" begin
    f(x,y) = y-x^2+1
    exact(x) = (x+1)^2-0.5exp(x)
    for method in (:ab4,:predictor_corrector)
        errors = Float64[]
        for N in (20,40,80)
            calls = Ref(0)
            counted(x,y) = (calls[] += 1; f(x,y))
            r = adams_solve(counted,0.,2.,0.5,N;method=method)
            @test length(r.x)==length(r.y)==N+1
            @test r.x[1]==0 && r.x[end]==2
            @test r.startup_steps==3
            @test r.rhs_calls==calls[]==(method==:ab4 ? N+13 : 2N+10)
            start = ode_solve(f,0.,3r.h,0.5,3;method=:rk4)
            @test r.y[1:4] ≈ start.y
            slopes = f.(r.x[1:4],r.y[1:4])
            prediction = r.y[4]+r.h/24*(55slopes[4]-59slopes[3]+37slopes[2]-9slopes[1])
            next = method==:ab4 ? prediction : r.y[4]+r.h/24*(
                9f(r.x[5],prediction)+19slopes[4]-5slopes[3]+slopes[2])
            @test r.y[5] ≈ next atol=1e-14
            push!(errors,maximum(abs.(r.y-exact.(r.x))))
        end
        @test abs(log2(errors[end-1]/errors[end])-4)<0.35
        # Independent exactness check: integrate a cubic slope over a shifted interval.
        cubic = adams_solve((x,y)->x^3,1.,2.,0.25,13;method=method)
        @test cubic.y ≈ cubic.x.^4/4 atol=2e-13
    end
    @test_throws ArgumentError adams_solve(f,0.,1.,0.5,3)
    @test_throws ArgumentError adams_solve(f,1.,0.,0.5,10)
    @test_throws ArgumentError adams_solve(f,0.,1.,Inf,10)
    @test_throws ArgumentError adams_solve(f,0.,1.,0.5,10;method=:unknown)
    @test_throws ArgumentError adams_solve((x,y)->NaN,0.,1.,0.5,10)
end
