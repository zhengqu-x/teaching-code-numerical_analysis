@testset "Lecture 13 interpolation and IVP references" begin
    # Trigonometric polynomials within the recoverable frequency range.
    for N in (8,9)
        nodes = 2pi.*collect(0:N-1)./N
        signal(x) = 1+0.5cos(x)-0.3sin(2x)+0.2cos(4x)
        c = dft_direct(signal.(nodes))
        @test maximum(abs(trig_value(c,x)-signal(x)) for x in range(0.,2pi,length=101)) < 1e-12
    end
    @test trig_value([3.0],0.7) == 3.0
    @test_throws ArgumentError trig_value(Float64[],0.0)

    # Constant slopes have an exact linear solution, including nonzero a.
    for method in (:euler,:taylor2,:midpoint,:modified_euler,:rk2_two_thirds,:rk4)
        r = ode_solve((x,y)->2.0,1.,2.,3.,8;method=method,
                      fx=(x,y)->0.0,fy=(x,y)->0.0)
        @test maximum(abs.(r.y.-(3 .+ 2 .* (r.x.-1)))) < 1e-13
    end

    # Independent analytic reference for the nonautonomous classroom IVP.
    f(x,y) = y-x^2+1
    exact(x) = (x+1)^2-0.5exp(x)
    for (method,first,p) in ((:euler,0.8,1),(:taylor2,0.83,2),
                             (:midpoint,0.828,2),(:modified_euler,0.826,2))
        calls = Ref(0)
        derivative_calls = Ref(0)
        counted_f(x,y) = (calls[]+=1; f(x,y))
        counted_fx(x,y) = (derivative_calls[]+=1; -2x)
        counted_fy(x,y) = (derivative_calls[]+=1; 1.0)
        first_mesh = ode_solve(counted_f,0.,2.,0.5,10;method=method,
                              fx=counted_fx,fy=counted_fy)
        @test first_mesh.y[2] ≈ first atol=1e-14
        @test first_mesh.rhs_calls == calls[]
        @test first_mesh.derivative_calls == derivative_calls[]
        errors = Float64[]
        for N in (80,160)
            r = ode_solve(f,0.,2.,0.5,N;method=method,
                          fx=(x,y)->-2x,fy=(x,y)->1.0)
            push!(errors,maximum(abs.(r.y-exact.(r.x))))
        end
        @test abs(log2(errors[1]/errors[2])-p) < 0.06
    end
    @test_throws ArgumentError ode_solve(f,0.,2.,0.5,0)
    @test_throws ArgumentError ode_solve(f,0.,2.,0.5,10;method=:taylor2)
    @test_throws ArgumentError ode_solve(f,0.,2.,0.5,10;method=:unknown)
end
