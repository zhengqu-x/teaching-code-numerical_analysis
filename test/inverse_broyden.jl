@testset "Inverse form of good Broyden" begin
    M = [3. 1.;1. 2.]; root = [2.,-1.]; H0 = inv(M)
    calls = Ref(0)
    F(x) = (calls[]+=1; M*(x-root))
    r = inverse_broyden_system(F,H0,zeros(2);atol=1e-12)
    @test r.converged && r.iterations == 1 && r.calls == calls[] == 2
    @test r.x ≈ root atol=1e-14
    @test r.H == H0
    @test iszero(r.last_step) && iszero(r.last_difference)
    @test size(r.iterates) == (2,r.iterations+1)

    # Compare the inverse update with the direct good-Broyden matrix update.
    G(x) = [x[1]^2+x[2]-3,x[1]+x[2]^2-3]
    x0 = [1.2,1.1]; A0 = [2.4 1.;1. 2.2]
    direct = broyden_system(G,A0,x0;atol=1e-12)
    inverse = inverse_broyden_system(G,inv(A0),x0;atol=1e-12)
    exact = (sqrt(13.)-1)/2
    @test inverse.converged && direct.converged
    @test inverse.x ≈ [exact,exact] atol=1e-12
    @test inverse.iterates ≈ direct.iterates atol=1e-12
    @test norm(inverse.H*inverse.last_difference-inverse.last_step,Inf) < 1e-12
    @test inverse.H ≈ inv(direct.A) atol=1e-10
    light = inverse_broyden_system(G,inv(A0),x0;atol=1e-12,store_history=false)
    @test light.iterates === nothing
    @test light.x == inverse.x && light.residuals == inverse.residuals
    @test length(light.residuals) == length(light.step_norms) == light.iterations+1

    # Nonzero vectors can have y' H g=0, making the inverse update undefined.
    # Here x0=0, F(x0)=[1,0], x1=[-1,0], and g=[0,1].
    singular_update = inverse_broyden_system(x->[1.,-x[1]],Matrix{Float64}(I,2,2),zeros(2))
    @test !singular_update.converged && singular_update.status == :update_breakdown
    @test singular_update.iterations == 1
    @test inverse_broyden_system(x->x.+1,zeros(2,2),zeros(2)).status == :stagnation
    @test inverse_broyden_system(x->fill(Inf,2),Matrix{Float64}(I,2,2),zeros(2)).status == :nonfinite
    @test inverse_broyden_system(identity,Matrix{Float64}(I,2,2),zeros(2)).iterations == 0
    @test !inverse_broyden_system(G,inv(A0),x0;maxiter=0).converged
    @test_throws DimensionMismatch inverse_broyden_system(identity,ones(3,3),zeros(2))
    @test_throws DimensionMismatch inverse_broyden_system(x->[x[1]],ones(2,2),zeros(2))
    @test_throws ArgumentError inverse_broyden_system(identity,fill(Inf,2,2),zeros(2))
    @test_throws ArgumentError inverse_broyden_system(identity,zeros(0,0),Float64[])
    @test_throws ArgumentError inverse_broyden_system(identity,ones(2,2),zeros(2);atol=0)
    # A small midpoint discretization verifies the published integral-equation
    # example without imposing a machine-dependent speedup requirement.
    n=32; c=0.9; mu=((1:n).-0.5)./n
    K=(c/(2n)).*mu./(mu .+ transpose(mu))
    HF(x)=x.-1.0./(1.0.-K*x)
    HJ(x)=Matrix{Float64}(I,n,n).- (1.0./(1.0.-K*x)).^2 .* K
    xstart=ones(n); direction=collect(1.:n)./n; h=1e-6
    @test norm(HJ(xstart)*direction-(HF(xstart+h*direction)-HF(xstart-h*direction))/(2h),Inf)<1e-8
    hn=newton_system(HF,HJ,xstart;atol=1e-10)
    hb=inverse_broyden_system(HF,Matrix{Float64}(I,n,n),xstart;atol=1e-10,store_history=false)
    @test hn.converged && hb.converged
    @test norm(HF(hn.x),Inf)<=1e-10 && norm(HF(hb.x),Inf)<=1e-10
    @test norm(hn.x-hb.x,Inf)<1e-8
    setprecision(128) do
        rb = inverse_broyden_system(x->[x[1]^2-2],reshape(big"0.5".*ones(1),1,1),[big"1.0"];atol=big"1e-30")
        @test rb.converged && abs(rb.x[1]-sqrt(big"2.0")) < big"1e-30"
    end
end
