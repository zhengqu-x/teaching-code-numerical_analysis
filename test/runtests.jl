# Run from the repository root: julia --project=. test/runtests.jl
ENV["GKSwstype"] = "100"
using Test
include(joinpath(@__DIR__, "..", "helper.jl"))

# Test plots without opening GUI windows or exporting images.
struct QuietPlots <: AbstractDisplay end
Base.display(::QuietPlots, ::Plots.Plot) = nothing
pushdisplay(QuietPlots())

const CODE_ROOT = normpath(joinpath(@__DIR__, ".."))

function fresh_scope(label)
    scope = Module(gensym(label))
    Core.eval(scope, :(include(path) = Base.include(@__MODULE__, path)))
    return scope
end

@testset "Lecture 2 instructor regression checks" begin
    scope = fresh_scope(:Lecture2Checks)
    Base.include(scope, joinpath(CODE_ROOT, "Lecture2", "lecture2_activities.jl"))
    Base.invokelatest() do
        @test scope.run_lecture2_checks() === nothing
    end
end

@testset "Retained interpolation and timing helpers" begin
    nodes = [0.0,0.5,1.0]
    values = nodes.^2
    @test dd_last_recursive(nodes, values) == dd_last_table(nodes, values) == 1.0
    @test dd_seconds(dd_last_table, nodes, values; batch=1) >= 0
    result = only(dd_cost_experiment([4]))
    @test (result.recursive_updates,result.table_updates) == (15,10)
    @test dd_table_scaling([4,8]) === nothing
    @test_throws ArgumentError dd_cost_experiment([21])
    for count in 2:4
        xs = collect(range(0.0,pi/2,length=count))
        coefficients = hermite_coefficients(xs,sin.(xs),cos.(xs))
        derivative = [k*coefficients[k+1] for k in 1:length(coefficients)-1]
        @test maximum(abs(evalpoly(x,coefficients)-sin(x)) for x in xs) < 1e-11
        @test maximum(abs(evalpoly(x,derivative)-cos(x)) for x in xs) < 1e-11
        for z in range(0.0,pi/2,length=21)
            @test hermite(xs,sin.(xs),cos.(xs),z) ≈ evalpoly(z,coefficients) atol=1e-11
        end
    end
    @test hermite([1.0],[2.0],[3.0],2.0) == 5.0
    @test_throws DimensionMismatch hermite(nodes,values,[1.0],0.3)
    for z in range(0.0,1.0,length=21)
        @test piecewise_hermite(nodes,nodes.^3,3nodes.^2,z) ≈ z^3 atol=1e-14
    end
    for count in 2:4
        @test plot_hermite_sine(count) isa Plots.Plot
        @test plot_hermite_lagrange_sine(count) isa Plots.Plot
    end
end

@testset "Lecture 4 spline regression checks" begin
    scope = fresh_scope(:Lecture4Checks)
    Base.include(scope, joinpath(CODE_ROOT,"Lecture4","lecture4_spline_checks.jl"))
    Base.invokelatest() do
        @test scope.run_lecture4_checks() === nothing
    end
end

@testset "B-splines, barycentric interpolation, and Remez" begin
    for n in (1,2,6), p in 1:4
        knots = uniform_knots(n,p)
        @test length(knots) == n+2p+1
        for x in range(0.0,1.0,length=31)
            basis = [bspline_basis(x,i,p,knots) for i in 1:n+p]
            @test minimum(basis) >= -1e-14
            @test sum(basis) ≈ 1.0 atol=1e-12
        end
    end
    local_knots = collect(0.0:0.25:1.0)
    @test [bspline_basis(x,1,3,local_knots) for x in local_knots] ≈ [0,1/6,2/3,1/6,0]
    @test bspline_basis(-0.1,1,3,local_knots) == 0.0
    @test bspline_basis(1.1,1,3,local_knots) == 0.0
    @test plot_cubic_bspline() isa Plots.Plot
    @test plot_cubic_bspline_basis(2) isa Plots.Plot
    @test plot_cubic_bspline_basis(2;full_support=true) isa Plots.Plot
    @test length(plot_bspline_degrees(6).subplots) == 4

    nodes = chebyshev_roots(8)
    weights = barycentric_weights(nodes)
    values = nodes.^3 .- 2nodes .+ 1
    @test issorted(nodes)
    @test all(abs.(nodes) .< 1)
    for x in vcat(nodes,collect(range(-1.0,1.0,length=41)))
        @test barycentric_value(nodes,values,weights,x) ≈ x^3-2x+1 atol=1e-12
    end

    result = remez_relu7()
    @test result.max_error ≈ 0.0229645310334314 atol=1e-12
    @test result.coefficients[[4,6,8]] == zeros(3)
    @test length(result.extrema) == 9
    @test maximum(abs.(abs.(result.errors).-result.max_error)) < 1e-12
    @test all(result.errors[1:end-1] .* result.errors[2:end] .< 0)
    @test maximum(abs(max(0.0,x)-evalpoly(x,result.coefficients))
                  for x in range(-1.0,1.0,length=10001)) <= result.max_error+1e-12
    @test plot_relu_remez7(result) isa Plots.Plot
end

@testset "Classroom activities run in order and independently" begin
    for (relative_path, count) in (("Lecture2/lecture2_support.jl",6),
                                    ("Lecture3/Lecture3_support.jl",5),
                                    ("Lecture4/Lecture4_support.jl",7),
                                    ("Lecture7/Lecture7_support.jl",4),
                                    ("Lecture8/Lecture8_support.jl",6),
                                    ("Lecture9/Lecture9_support.jl",6),
                                    ("Lecture10/Lecture10_support.jl",5),
                                    ("Lecture11/Lecture11_support.jl",6),
                                    ("Lecture12/Lecture12_support.jl",6),
                                    ("Lecture13/Lecture13_support.jl",4),
                                    ("Lecture14/Lecture14_support.jl",4),
                                    ("Lecture15/Lecture15_support.jl",3))
        path = joinpath(CODE_ROOT,relative_path)
        source = read(path,String)
        pattern = r"(?ms)^#(?: %% Activity| ACTIVITY) (\d+):[^\n]*\n.*?^[ \t]*#=\n(.*?)^[ \t]*=#"
        blocks = collect(eachmatch(pattern,source))
        @test [parse(Int,m.captures[1]) for m in blocks] == collect(1:count)
        sequential = fresh_scope(:SequentialActivities)
        Base.include(sequential,path)
        # grid is exported by Plots; mc belongs to a classroom activity.
        @test !Base.invokelatest(isdefined,sequential,:mc)
        for m in blocks
            @test begin
                Base.include_string(sequential,m.captures[2],path)
                true
            end
            independent = fresh_scope(:IndependentActivity)
            Base.include(independent,path)
            @test begin
                Base.include_string(independent,m.captures[2],path)
                true
            end
        end
    end
end

@testset "Lecture 1 example and compatibility entry point" begin
    first_lecture = fresh_scope(:Lecture1)
    @test Base.include(first_lecture,joinpath(CODE_ROOT,"Lecture1","test.jl")) === nothing
    compatibility = fresh_scope(:HermiteCompatibility)
    Base.include(compatibility,joinpath(CODE_ROOT,"Lecture3","hermite_comparison.jl"))
    @test isdefined(compatibility,:plot_hermite_lagrange_sine)
end

include("adaptive_simpson.jl")


@testset "Tensor quadrature with a rule per coordinate" begin
    rx = mapped_gauss_rule(-1.,2.,3)
    ry = mapped_gauss_rule(0.,2.,3)
    polynomial(x) = x[1]^4*x[2]^2
    r = tensor_quadrature(polynomial,[rx,ry])
    @test r.value ≈ ((2.0^5+1)/5)*(2.0^3/3) rtol=1e-13
    @test r.value ≈ tensor_quadrature((x,y)->x^4*y^2,rx,ry).value rtol=1e-14
    @test r.evaluations == 9
    rule = mapped_gauss_rule(0.,1.,3)
    sampled = Set{NTuple{8,Float64}}()
    calls = Ref(0)
    counted(x) = (calls[]+=1;push!(sampled,Tuple(x));exp(sum(x)/8))
    G = tensor_quadrature(counted,fill(rule,8))
    @test G.evaluations == calls[] == length(sampled) == 6561
    # Separability supplies an independent check; the helper still visits every node.
    @test G.value ≈ sum(rule.weights.*exp.(rule.nodes./8))^8 rtol=1e-14
    @test abs(G.value-(8expm1(1/8))^8) < 3e-11
    @test_throws ArgumentError tensor_quadrature(sum,[])
    @test_throws DimensionMismatch tensor_quadrature(sum,[(nodes=[0.,1.],weights=[1.])])
end

include("stationary_iteration.jl")

include("nonlinear_equations.jl")

include("secant_broyden.jl")

include("inverse_broyden.jl")

include("fourier.jl")
include("initial_value_problems.jl")
include("ode_methods.jl")

include("adams_methods.jl")

println("All teaching-code tests passed.")
