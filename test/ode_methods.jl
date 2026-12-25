@testset "Lecture 13 explicit scalar ODE methods" begin
    f(x,y) = y-x^2+1
    exact(x) = (x+1)^2-0.5exp(x)
    fx(x,y) = -2x
    fy(x,y) = 1.0
    expected = Dict(:euler=>0.8,:midpoint=>0.828,:modified_euler=>0.826,
                    :rk2_two_thirds=>0.8273333333333334,:rk4=>0.8292933333333333)
    for (method,value) in expected
        r = ode_solve(f,0.0,2.0,0.5,10;method=method)
        @test r.y[2] ≈ value atol=1e-14
        @test length(r.x)==length(r.y)==11
        @test r.x[1]==0 && r.x[end]==2 && r.y[1]==0.5
        stages = method==:euler ? 1 : method==:rk4 ? 4 : 2
        @test r.rhs_calls == 10stages
        @test r.derivative_calls == 0
    end
    taylor = ode_solve(f,0.0,2.0,0.5,10;method=:taylor2,fx=fx,fy=fy)
    @test taylor.y[2] ≈ 0.83
    @test taylor.rhs_calls == 10 && taylor.derivative_calls == 20
    for (method,coeffs) in ((:midpoint,(0.,1.,0.5,0.5)),
                            (:modified_euler,(0.5,0.5,1.,1.)),
                            (:rk2_two_thirds,(0.25,0.75,2/3,2/3)))
        @test ode_solve(f,0.,2.,0.5,20;method=method).y ≈
              ode_solve(f,0.,2.,0.5,20;method=:rk2,rk2_coeffs=coeffs).y
    end
    for (method,order) in ((:euler,1),(:taylor2,2),(:midpoint,2),(:modified_euler,2),(:rk2_two_thirds,2),(:rk4,4))
        errors = Float64[]
        for N in (40,80)
            r = ode_solve(f,0.,2.,0.5,N;method=method,fx=fx,fy=fy)
            push!(errors,maximum(abs.(r.y-exact.(r.x))))
        end
        @test abs(log2(errors[1]/errors[2])-order)<0.12
    end
    # An independent exact integration check: RK4 integrates y'=x^2 exactly.
    @test ode_solve((x,y)->x^2,0.,1.,0.,7;method=:rk4).y[end] ≈ 1/3 atol=1e-14
    @test ode_solve((x,y)->2.,0.,1.,3.,7;method=:euler).y[end] ≈ 5.0
    # y'=y has the classical RK4 stability polynomial for a single step.
    h = 0.1
    @test ode_solve((x,y)->y,0.,h,1.,1;method=:rk4).y[end] ≈
          1+h+h^2/2+h^3/6+h^4/24 atol=1e-14
    @test_throws ArgumentError ode_solve(f,0.,2.,0.5,0)
    @test_throws ArgumentError ode_solve(f,2.,0.,0.5,10)
    @test_throws ArgumentError ode_solve(f,0.,2.,Inf,10)
    @test_throws ArgumentError ode_solve(f,0.,2.,0.5,10;method=:unknown)
    @test_throws ArgumentError ode_solve(f,0.,2.,0.5,10;method=:taylor2)
    @test_throws ArgumentError ode_solve(f,0.,2.,0.5,10;method=:rk2,rk2_coeffs=(1.,2.))
    @test_throws ArgumentError ode_solve((x,y)->NaN,0.,1.,1.,4)
    @test_throws ArgumentError ode_solve((x,y)->[y],0.,1.,1.,4)
end
