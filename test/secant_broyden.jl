@testset "Lecture 11 secant and Broyden solvers" begin
    # A known simple root validates convergence without relying on another solver.
    calls = Ref(0)
    f(x) = (calls[]+=1; x^2-2)
    r = secant_solve(f,1.,2.;atol=1e-13)
    @test r.converged && r.status == :residual
    @test abs(r.x-sqrt(2.)) < 1e-13
    @test r.calls == calls[] == r.iterations+2
    @test length(r.iterates) == length(r.residuals) == length(r.step_norms) == r.iterations+2
    @test length(r.slopes) == r.iterations
    @test r.iterates[1:2] == [1.,2.]
    @test secant_solve(identity,0.,1.).calls == 1
    @test secant_solve(identity,1.,0.).iterations == 0
    @test secant_solve(x->1.,0.,1.).status == :zero_secant_slope
    @test secant_solve(x->x^2-2,1.,1.).status == :stagnation
    @test !secant_solve(x->x^2-2,1.,2.;maxiter=0).converged
    @test secant_solve(x->Inf,0.,1.).status == :nonfinite
    @test_throws ArgumentError secant_solve(identity,NaN,1.)
    @test_throws ArgumentError secant_solve(identity,0.,1.;atol=0)
    @test_throws ArgumentError secant_solve(x->[x],0.,1.)
    # Higher precision distinguishes superlinear convergence from rounding.
    setprecision(512) do
        rb = secant_solve(x->x^2-2,big"1",big"2";atol=big"1e-100")
        E = abs.(rb.iterates .- sqrt(big"2"))
        orders = [log(E[j+1]/E[j])/log(E[j]/E[j-1]) for j in 2:length(E)-1
                  if E[j-1]>E[j]>E[j+1]>100eps(big"2.0")]
        @test rb.converged && abs(rb.x-sqrt(big"2")) < big"1e-100"
        @test abs(orders[end]-(1+sqrt(big"5"))/2) < big"1e-3"
    end

    # Linear equations should be solved in one step with an exact initial matrix.
    M = [3. 1.;1. 2.]; root = [2.,-1.]; A0 = copy(M)
    Fcalls = Ref(0)
    F(x) = (Fcalls[]+=1; M*(x-root))
    b = broyden_system(F,A0,zeros(2);atol=1e-12)
    @test b.converged && b.iterations == 1
    @test b.x ≈ root atol=1e-14
    @test b.calls == Fcalls[] == b.iterations+1
    @test A0 == M
    # Successful termination precedes any unnecessary rank-one matrix update.
    @test b.A == A0 && isempty(b.secant_defects)
    @test iszero(b.last_step) && iszero(b.last_difference)
    @test norm(b.A*b.last_step-b.last_difference,Inf) < 1e-13
    @test size(b.iterates) == (2,b.iterations+1)
    @test length(b.residuals) == length(b.step_norms) == b.iterations+1

    # A nonlinear problem has an independently known root and analytic Jacobian.
    F3(x) = [3x[1]-cos(x[2]*x[3])-.5,
        x[1]^2-81(x[2]+.1)^2+sin(x[3])+1.06,
        exp(-x[1]*x[2])+20x[3]+(10pi-3)/3]
    J3(x) = [3. x[3]*sin(x[2]*x[3]) x[2]*sin(x[2]*x[3]);
        2x[1] -162(x[2]+.1) cos(x[3]);
        -x[2]*exp(-x[1]*x[2]) -x[1]*exp(-x[1]*x[2]) 20.]
    x0 = [.1,.1,-.1]
    b3 = broyden_system(F3,J3(x0),x0)
    @test b3.converged && norm(b3.x-[.5,0.,-pi/6],Inf) < 1e-10
    @test norm(F3(b3.x),Inf) <= 1e-12
    @test maximum(b3.secant_defects) < 1e-12
    @test norm(b3.A*b3.last_step-b3.last_difference,Inf) < 1e-12
    @test length(b3.secant_defects) == b3.iterations-1
    @test broyden_system(x->x.+1,zeros(2,2),zeros(2)).status == :singular_approximation
    @test broyden_system(x->fill(Inf,2),Matrix{Float64}(I,2,2),zeros(2)).status == :nonfinite
    @test broyden_system(identity,Matrix{Float64}(I,2,2),zeros(2)).iterations == 0
    @test !broyden_system(x->x.^2 .- 2,Matrix{Float64}(I,2,2),ones(2);maxiter=0).converged
    @test_throws DimensionMismatch broyden_system(identity,ones(3,3),zeros(2))
    @test_throws DimensionMismatch broyden_system(x->[x[1]],ones(2,2),zeros(2))
    @test_throws ArgumentError broyden_system(identity,fill(Inf,2,2),zeros(2))
    @test_throws ArgumentError broyden_system(identity,zeros(0,0),Float64[])
    @test_throws ArgumentError broyden_system(identity,ones(2,2),zeros(2);maxiter=-1)

    # Broyden uses only function values after the supplied starting matrix.
    W = [.35 .10;-.05 .30]; input = .5*[1.,-.5]
    T(z) = tanh.(W*z+input)
    G(z) = z-T(z)
    deq = broyden_system(G,Matrix{Float64}(I,2,2),zeros(2))
    certified = fixedpoint_solve(T,zeros(2);contraction=opnorm(W,Inf),atol=1e-12)
    @test deq.converged && certified.converged
    @test norm(deq.x-certified.x,Inf) <= 2e-12
end
