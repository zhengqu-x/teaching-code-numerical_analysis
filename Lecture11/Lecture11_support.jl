# Lecture 11 (27 November 2026): nonlinear systems, secant and Broyden methods.
# Start in the repository with julia --project=.
# include("Lecture11/Lecture11_support.jl")
# Loading imports the shared helper only; run one #= ... =# activity at a time.
# All six activities are self-contained after loading this file.
include(joinpath(@__DIR__, "..", "helper.jl"))
lecture11_figure_dir = normpath(joinpath(@__DIR__, "..", "figures", "Lecture11"))
# Before optional figure exports, run mkpath(lecture11_figure_dir).

# ACTIVITY 1: The Three-Variable Fixed-Point Example.
# This square-root branch corresponds to x[2] >= -0.1.
# The original F=0 has another solution on the other square-root branch.
# The supplied contraction q is a proven bound on [-1,1]^3; the helper cannot
# verify such a global hypothesis from sampled values.
#=
T(x) = [cos(x[2]*x[3])/3+1/6,
        sqrt(x[1]^2+sin(x[3])+1.06)/9-0.1,
        -exp(-x[1]*x[2])/20-(10pi-3)/60]
xstar = [0.5,0.0,-pi/6]
q = 2sin(1)/3
r = fixedpoint_solve(T,zeros(3);contraction=q,atol=1e-10)
println("bounds are certified error bounds conditional on the proven contraction and invariant-set hypotheses.")
println((root=r.x,iterations=r.iterations,bound=r.bounds[end],
         actual_error=norm(r.x-xstar,Inf),fixed_point_residual=r.residuals[end],status=r.status))
errors = [norm(r.iterates[:,k]-xstar,Inf) for k in axes(r.iterates,2)]
ks = collect(0:r.iterations)
fig = plot(ks,max.(errors,1e-16);label="Actual error",markershape=:circle,
    xlabel="iteration k",ylabel="infinity norm",yscale=:log10,
    title="Fixed-point iteration and its error bound",size=(1100,510),guidefontsize=17,
    tickfontsize=13,titlefontsize=18,legendfontsize=13,left_margin=12Plots.mm,
    bottom_margin=11Plots.mm,right_margin=6Plots.mm,top_margin=6Plots.mm)
plot!(fig,ks,max.(r.bounds,1e-16);label="Contraction error bound",linestyle=:dash,linewidth=2)
display(fig)
# Optional export: savefig(fig,joinpath(lecture11_figure_dir,"activity1.pdf"))

# EXERCISE: Find the other solution (after the positive-branch plot).
# Copy the map T above to Tminus and change ONLY its second component
# to select the branch x[2] + 0.1 < 0. Keep the first and third components.
# Before reusing contraction=q, justify self-mapping on [-1,1]^3 and the
# same derivative bound for the modified map.
# Then complete and run:
# rminus = fixedpoint_solve(Tminus,zeros(3);contraction=q,atol=1e-10)
# (rminus.x, rminus.iterations, rminus.bounds[end])
# Check x[2] < -0.1 and substitute the computed vector into all three
# original equations. Report the solution and iteration count.
=#

# ACTIVITY 2: Newton for the Three-Variable System.
# The Jacobian solve uses DF(x) \ F(x), never inv(DF(x)).
#=
F(x) = [3x[1]-cos(x[2]*x[3])-0.5,
        x[1]^2-81(x[2]+0.1)^2+sin(x[3])+1.06,
        exp(-x[1]*x[2])+20x[3]+(10pi-3)/3]
DF(x) = [3.0 x[3]*sin(x[2]*x[3]) x[2]*sin(x[2]*x[3]);
         2x[1] -162(x[2]+0.1) cos(x[3]);
         -x[2]*exp(-x[1]*x[2]) -x[1]*exp(-x[1]*x[2]) 20.0]
T(x) = [cos(x[2]*x[3])/3+1/6,
        sqrt(x[1]^2+sin(x[3])+1.06)/9-0.1,
        -exp(-x[1]*x[2])/20-(10pi-3)/60]
x0 = [0.1,0.1,-0.1]
xstar = [0.5,0.0,-pi/6]
nr = newton_system(F,DF,x0;atol=1e-12)
fp = fixedpoint_solve(T,x0;contraction=2sin(1)/3,atol=1e-12)
println((Newton=nr.x,iterations=nr.iterations,residual=nr.residuals[end],status=nr.status))
println((Fixed_point=fp.x,iterations=fp.iterations,bound=fp.bounds[end],status=fp.status))
fig = plot(;xlabel="iteration k",ylabel="actual error in infinity norm",yscale=:log10,
    title="The original three-variable example",size=(1100,510),guidefontsize=17,
    tickfontsize=13,titlefontsize=18,legendfontsize=13,left_margin=12Plots.mm,
    bottom_margin=11Plots.mm,right_margin=6Plots.mm,top_margin=6Plots.mm)
for (name,r) in (("Fixed point",fp),("Newton",nr))
    local errors = [norm(r.iterates[:,k]-xstar,Inf) for k in axes(r.iterates,2)]
    plot!(fig,0:r.iterations,max.(errors,1e-16);label=name,markershape=:circle,linewidth=2)
end
display(fig)
# Optional export: savefig(fig,joinpath(lecture11_figure_dir,"activity2.pdf"))
=#

# ACTIVITY 3: Secant Slopes and the Golden-Ratio Order.
# A secant update uses the two most recent function values, with no derivative.
# iterations counts new points AFTER x0 and x1; the history includes both.
# The order estimate is meaningful only before rounding dominates the errors.
# The normalized-ratio calculation follows the slide "Why the Golden Ratio Appears".
# Classical logarithmic-recurrence argument: Potra (1989), Section 3, Eqs. (35)-(39).
# https://doi.org/10.1007/BF00939805
#=
f(x) = x^3-2x-5
df(x) = 3x^2-2
sr = secant_solve(f,2.0,3.0;atol=1e-12)
nr = newton_solve(f,df,2.5;atol=1e-12)
println("Secant: two initial values, then one new function call per update.")
println((root=sr.x,updates=sr.iterations,function_calls=sr.calls,
         residual=sr.residuals[end],status=sr.status))
println("The recorded secant slopes (one per new iterate):")
println(sr.slopes)
reference = setprecision(512) do
    newton_solve(f,df,big"2.5";atol=big"1e-140").x
end
secant_errors = [Float64(abs(BigFloat(x)-reference)) for x in sr.iterates]
newton_errors = [Float64(abs(BigFloat(x)-reference)) for x in nr.iterates]
x0,x1 = 2.0,3.0
slope = (f(x1)-f(x0))/(x1-x0)
x2 = x1-f(x1)/slope
line(x) = f(x1)+slope*(x-x1)
grid = range(1.9,3.1,length=401)
geometry = plot(grid,f.(grid);label="f(x)",linewidth=2,
    xlabel="x",ylabel="function / secant value",title="The first secant update",legend=:topleft)
plot!(geometry,grid,line.(grid);label="Secant through x0 and x1",linestyle=:dash,linewidth=2)
hline!(geometry,[0.0];label=false,color=:gray)
scatter!(geometry,[x0,x1],[f(x0),f(x1)];label="Two known values",markersize=5)
scatter!(geometry,[x2],[0.0];label="Next iterate x2",markershape=:diamond,markersize=6)
errors = plot(0:length(sr.iterates)-1,max.(secant_errors,1e-17);label="Secant (x0=2, x1=3)",
    markershape=:circle,linewidth=2,xlabel="iterate index k",ylabel="actual absolute error",
    yscale=:log10,title="The same cubic: secant and Newton",legend=:bottomleft)
plot!(errors,0:nr.iterations,max.(newton_errors,1e-17);label="Newton (x0=2.5)",markershape=:diamond,linewidth=2)
fig = plot(geometry,errors;layout=(1,2),size=(1450,530),guidefontsize=17,
    tickfontsize=13,titlefontsize=18,legendfontsize=11,left_margin=12Plots.mm,
    bottom_margin=12Plots.mm,right_margin=6Plots.mm,top_margin=6Plots.mm)
display(fig)
# Optional export: savefig(fig,joinpath(lecture11_figure_dir,"activity3.pdf"))

setprecision(512) do
    local r = secant_solve(f,big"2.0",big"3.0";atol=big"1e-100",maxiter=30)
    local E = abs.(r.iterates .- reference)
    local p = (1+sqrt(big"5"))/2
    local mu_limit = abs(6reference/(2*(3reference^2-2)))
    println("Observed orders target p=(1+sqrt(5))/2; R_k=E[k+1]/E[k]^p targets mu^(p-1).")
    println((p=Float64(p),mu_limit=Float64(mu_limit),R_limit=Float64(mu_limit^(p-1))))
    println("The log-recurrence residual checks log(R_k)=log(mu_k)-(p-1)*log(R_(k-1)).")
    for j in 2:length(E)-1
        if E[j-1]>E[j]>E[j+1]>100eps(reference)
            local order = log(E[j+1]/E[j])/log(E[j]/E[j-1])
            local a,b = r.iterates[j-1],r.iterates[j]
            # For f(x)=x^3-2x-5, the divided differences are known exactly:
            # f[a,b,reference]=a+b+reference; f[a,b]=a^2+a*b+b^2-2.
            local mu = abs((a+b+reference)/(a^2+a*b+b^2-2))
            local Rprevious = E[j]/E[j-1]^p
            local Rcurrent = E[j+1]/E[j]^p
            local gap = abs(log(Rcurrent)-(log(mu)-(p-1)*log(Rprevious)))
            println((k=j-1,estimated_order=Float64(order),R=Float64(Rcurrent),
                     mu=Float64(mu),log_recurrence_residual=Float64(gap)))
        end
    end
end
# Counts of iterations alone do not compare work: Newton also evaluates df.
=#

# ACTIVITY 4: Broyden and Newton for the Same Three-Variable System.
# Broyden uses DF(x0) once for initialization; its subsequent updates use F only.
# The secant equation A_new*y=g makes the new linear model interpolate both
# observed function values, as explained in "The Vector Secant Condition".
# Both solvers use the same starting point and residual tolerance.
#=
F(x) = [3x[1]-cos(x[2]*x[3])-0.5,
        x[1]^2-81(x[2]+0.1)^2+sin(x[3])+1.06,
        exp(-x[1]*x[2])+20x[3]+(10pi-3)/3]
DF(x) = [3.0 x[3]*sin(x[2]*x[3]) x[2]*sin(x[2]*x[3]);
         2x[1] -162(x[2]+0.1) cos(x[3]);
         -x[2]*exp(-x[1]*x[2]) -x[1]*exp(-x[1]*x[2]) 20.0]
x0 = [0.1,0.1,-0.1]
xstar = [0.5,0.0,-pi/6]
A0 = DF(x0)
br = broyden_system(F,A0,x0;atol=1e-12)
newton_F_calls = Ref(0)
newton_DF_calls = Ref(0)
counted_F(x) = (newton_F_calls[]+=1; F(x))
counted_DF(x) = (newton_DF_calls[]+=1; DF(x))
nr = newton_system(counted_F,counted_DF,x0;atol=1e-12)
println("Broyden initializes its matrix with one Jacobian evaluation, then uses rank-one updates.")
println((method="Broyden",root=br.x,steps=br.iterations,function_calls=br.calls,
         Jacobian_calls=1,residual=br.residuals[end],status=br.status))
println((method="Newton",root=nr.x,steps=nr.iterations,function_calls=newton_F_calls[],
         Jacobian_calls=newton_DF_calls[],residual=nr.residuals[end],status=nr.status))
println("Check the most recent stored secant equation A*y=g (the terminal update is skipped):")
println(norm(br.A*br.last_step-br.last_difference,Inf))
fig = plot(;xlabel="iteration k",ylabel="actual error in infinity norm",yscale=:log10,
    title="Newton and Broyden: the same nonlinear system",size=(1100,510),guidefontsize=17,
    tickfontsize=13,titlefontsize=18,legendfontsize=13,left_margin=12Plots.mm,
    bottom_margin=11Plots.mm,right_margin=6Plots.mm,top_margin=6Plots.mm)
for (name,r) in (("Newton",nr),("Broyden",br))
    local E = [norm(r.iterates[:,j]-xstar,Inf) for j in axes(r.iterates,2)]
    plot!(fig,0:r.iterations,max.(E,1e-16);label=name,markershape=:circle,linewidth=2)
end
display(fig)
# Optional export: savefig(fig,joinpath(lecture11_figure_dir,"activity4.pdf"))
# An iteration count alone does not include Jacobian evaluation or factorization cost.
=#

# ACTIVITY 5: A Published Integral Equation and Measured Solver Runtime.
# Source: Atkinson, A Survey of Numerical Methods for Solving Nonlinear
# Integral Equations, Journal of Integral Equations and Applications, 1992,
# Equation (1.3): H(t)=1+(c/2)*integral_0^1 t*H(t)*H(s)/(t+s) ds.
# https://homepage.math.uiowa.edu/~atkinson/papers/NonlinearSurvey.pdf
# We choose c=0.9 and derive a composite-midpoint discretization here.
# The following timings are measurements on your computer, not paper results.
#=
# Rearrange as H(t)=1/(1-(c/2)*integral_0^1 t*H(s)/(t+s) ds).
# With mu_i=(i-0.5)/n and x_i≈H(mu_i), K_ij=c/(2n)*mu_i/(mu_i+mu_j).
# Thus F(x)=x-1./(1-K*x), and DF(x)=I-Diagonal((1./(1-K*x)).^2)*K.
dimensions = [128,256,512,1024]
atol = 1e-10
repeats = 7
largest_dimension = maximum(dimensions)
repeat_label = repeats == 7 ? "Seven" : string(repeats)

println("Chandrasekhar H equation, c=0.9; composite midpoint nodes mu_i=(i-0.5)/n.")
println("Julia ",VERSION,"; CPU: ",Sys.CPU_NAME,"; architecture: ",Sys.ARCH)
println("Both methods start from ones(n), use residual tolerance ",atol," and maxiter=100.")
println("Wall time is the median of ",repeats," warmed solves with one BLAS thread.")
println("Newton includes the analytic Jacobian and a dense linear solve at every step.")
println("Inverse good Broyden includes allocation of H0=I and its copy; each update is O(n^2).")
println("Shared K construction, compilation, printing and plotting are excluded from timing.")
println("Newton retains its short iterate history; timed Broyden does not retain vector history.")
println("The table reports dimension, steps, F/DF calls, residual, median milliseconds, and speedup.")
println("Timings depend on the computer and linear-algebra library. BLAS settings are restored afterward.")
old_blas_threads = BLAS.get_num_threads()
runtime_rows = NamedTuple[]
runtime_newton = nothing
runtime_broyden = nothing
BLAS.set_num_threads(1)
try
    println("BLAS configuration: ",BLAS.get_config())
    for n in dimensions
        local warmed_median = run -> begin
            run() # compile and warm this solver before starting the clock
            local samples = Float64[]
            for repeat in 1:repeats
                GC.gc() # outside the timed region
                push!(samples,@elapsed run())
            end
            sort(samples)[(repeats+1)÷2]
        end
        local c = 0.9
        local mu = ((1:n) .- 0.5)./n
        local K = (c/(2n)).*mu./(mu .+ transpose(mu))
        local F = x -> x .- 1.0./(1.0 .- K*x)
        local DF = x -> Matrix{Float64}(I,n,n) .- (1.0./(1.0 .- K*x)).^2 .* K
        local nr = newton_system(F,DF,ones(n);atol=atol,maxiter=100)
        local br = inverse_broyden_system(F,Matrix{Float64}(I,n,n),ones(n);
            atol=atol,maxiter=100,store_history=false)
        local F_calls,DF_calls = Ref(0),Ref(0)
        local counted_F = x -> (F_calls[]+=1; F(x))
        local counted_DF = x -> (DF_calls[]+=1; DF(x))
        newton_system(counted_F,counted_DF,ones(n);atol=atol,maxiter=100)
        local newton_time = warmed_median(() ->
            newton_system(F,DF,ones(n);atol=atol,maxiter=100))
        local broyden_time = warmed_median(() ->
            inverse_broyden_system(F,Matrix{Float64}(I,n,n),ones(n);
                atol=atol,maxiter=100,store_history=false))
        local newton_residual,broyden_residual = norm(F(nr.x),Inf),norm(F(br.x),Inf)
        local row = (n=n,newton_steps=nr.iterations,broyden_steps=br.iterations,
            newton_F_calls=F_calls[],newton_DF_calls=DF_calls[],broyden_F_calls=br.calls,
            broyden_DF_calls=0,newton_residual=newton_residual,broyden_residual=broyden_residual,
            newton_ms=1000newton_time,broyden_ms=1000broyden_time,speedup=newton_time/broyden_time,
            state_agreement=norm(nr.x-br.x,Inf),newton_status=nr.status,broyden_status=br.status)
        push!(runtime_rows,row)
        println(row)
        if !nr.converged || !br.converged
            error("A solver failed its residual test; inspect statuses before comparing runtimes.")
        end
        if n == largest_dimension
            global runtime_newton = nr
            global runtime_broyden = br
        end
    end
finally
    BLAS.set_num_threads(old_blas_threads)
    println("Restored BLAS thread count: ",BLAS.get_num_threads())
end

ns = [r.n for r in runtime_rows]
runtimeplot = plot(ns,[r.newton_ms for r in runtime_rows];label="Newton: dense analytic Jacobian",
    markershape=:circle,linewidth=2,xscale=:log10,yscale=:log10,
    xlabel="dimension n",ylabel="median wall time (ms)",title="$(repeat_label) warmed solves, BLAS threads = 1",
    xticks=(ns,string.(ns)),legend=:topleft)
plot!(runtimeplot,ns,[r.broyden_ms for r in runtime_rows];label="Inverse good Broyden",
    markershape=:diamond,linewidth=2)
resplot = plot(0:runtime_newton.iterations,max.(runtime_newton.residuals,1e-16);
    label="Newton",markershape=:circle,linewidth=2,yscale=:log10,
    xlabel="iteration k",ylabel="nonlinear residual",title="n = $(largest_dimension): same stopping tolerance")
plot!(resplot,0:runtime_broyden.iterations,max.(runtime_broyden.residuals,1e-16);
    label="Inverse good Broyden",markershape=:diamond,linewidth=2)
hline!(resplot,[atol];label=@sprintf("Tolerance %g",atol),linestyle=:dash,color=:gray)
fig = plot(runtimeplot,resplot;layout=(1,2),size=(1450,550),guidefontsize=17,
    tickfontsize=13,titlefontsize=17,legendfontsize=10,left_margin=12Plots.mm,
    bottom_margin=12Plots.mm,right_margin=6Plots.mm,top_margin=6Plots.mm)
display(fig)
# Optional export: savefig(fig,joinpath(lecture11_figure_dir,"activity5.pdf"))
# Here Broyden can take more iterations and still finish sooner because it avoids
# repeated dense factorizations. This is a dense-solver comparison, not a claim
# about the fastest available specialized solver for this integral equation.
=#

# ACTIVITY 6: Three Solvers for an Equilibrium Layer.
# A toy DEQ with fixed coefficients and no training.
# Bai, Kolter and Koltun, Deep Equilibrium Models, NeurIPS 2019:
# https://proceedings.neurips.cc/paper/2019/hash/01386bd6d8e091c2ab4c7c7de644d37b-Abstract.html
#=
W = [0.35 0.10;-0.05 0.30]
b = [1.0,-0.5]
u = 0.5
T(z) = tanh.(W*z+u*b)
F(z) = z-T(z)
DF(z) = I-Diagonal(1 .- T(z).^2)*W
q = opnorm(W,Inf) # 0.45: maximum absolute row sum
fp = fixedpoint_solve(T,zeros(2);contraction=q,atol=1e-12)
nr = newton_system(F,DF,zeros(2);atol=1e-12)
br = broyden_system(F,Matrix{Float64}(I,2,2),zeros(2);atol=1e-12)
println("All three methods solve z=tanh(W*z+u*b); the hidden state is the same.")
for (name,r) in (("Fixed point",fp),("Newton",nr),("Broyden",br))
    println((method=name,state=r.x,steps=r.iterations,residual=r.residuals[end],status=r.status))
end
println((state_agreement=norm(fp.x-br.x,Inf),fixed_point_error_bound=fp.bounds[end]))
stateplot = plot(0:fp.iterations,transpose(fp.iterates);label=["state z_1" "state z_2"],
    xlabel="fixed-point iteration k",ylabel="state value",title="Equilibrium state",linewidth=2)
resplot = plot(;xlabel="iteration k",ylabel="nonlinear residual",yscale=:log10,
    title="Three solvers for the same equilibrium",legend=:topright)
for (name,r) in (("Fixed point",fp),("Newton",nr),("Broyden",br))
    plot!(resplot,0:r.iterations,max.(r.residuals,1e-16);label=name,markershape=:circle,linewidth=2)
end
fig = plot(stateplot,resplot;layout=(1,2),size=(1450,530),guidefontsize=17,
    tickfontsize=13,titlefontsize=18,legendfontsize=12,left_margin=12Plots.mm,
    bottom_margin=12Plots.mm,right_margin=6Plots.mm,top_margin=6Plots.mm)
display(fig)
# Optional export: savefig(fig,joinpath(lecture11_figure_dir,"activity6.pdf"))
# Fixed-point bounds require the global contraction proof from the slide.
# Newton and Broyden stop using the equation residual; they do not certify error.
# This two-state example illustrates solver behavior, not a training benchmark.
=#
