# Lecture 15: Runge-Kutta and Adams methods (25 December 2026).
# Start from the repository folder with julia --project=.
# include("Lecture15/Lecture15_support.jl")
# Run the code INSIDE one #= ... =# block at a time, in slide order.
# Every activity defines its own problem; exact is a supplied reference solution.
# Loading this file defines functions only; it does not run the activities.
include(joinpath(@__DIR__, "..", "helper.jl"))
lecture15_figure_dir = normpath(joinpath(@__DIR__, "..", "figures", "Lecture15"))
# Before optional exports: mkpath(lecture15_figure_dir).

# ACTIVITY 1: Check the Two-Stage Runge-Kutta Coefficients.
# Carried forward from the material after Lecture 14 page 30.
# E_N is the maximum absolute error at N+1 grid points; the ratio is E_N/E_(2N).
#=
f(x,y) = y-x^2+1
exact(x) = (x+1)^2-0.5exp(x)
sizes = [10,20,40,80,160]
choices = [("Midpoint",(0.0,1.0,0.5,0.5),:forestgreen),
           ("Modified Euler",(0.5,0.5,1.0,1.0),:royalblue),
           ("Two-thirds stage",(0.25,0.75,2/3,2/3),:purple),
           ("Failed order-2 conditions",(0.5,0.5,0.5,0.5),:orangered)]
coefficient_results = NamedTuple[]
fig = plot(;xlabel="step size h",ylabel="maximum grid error E_N",
    xscale=:log10,yscale=:log10,title="Two stages do not guarantee order two",
    legend=:topleft)
println("IVP: y'=y-x^2+1, y(0)=0.5, 0 <= x <= 2.")
println("E_N is the maximum absolute grid error. Doubling N halves h.")
println("Ratio = E_N/E_(2N); log2(ratio) estimates the global order.")
for (name,coeffs,color) in choices
    local c1,c2,a2,b21 = coeffs
    local errors = Float64[]
    println("\n",name,"; (c1+c2,c2*a2,c2*b21) = ",(c1+c2,c2*a2,c2*b21))
    for N in sizes
        local r = ode_solve(f,0.0,2.0,0.5,N;method=:rk2,rk2_coeffs=coeffs)
        push!(errors,maximum(abs.(r.y-exact.(r.x))))
    end
    for j in eachindex(sizes)
        local ratio = j<length(sizes) ? errors[j]/errors[j+1] : missing
        println((N=sizes[j],h=2/sizes[j],error=errors[j],ratio_to_next=ratio))
    end
    local order = log2(errors[end-1]/errors[end])
    println("Estimated order from the finest two grids: ",order)
    push!(coefficient_results,(;name,coeffs,errors,order))
    plot!(fig,2.0./sizes,errors;label=name,color=color,markershape=:circle,linewidth=2)
end
plot!(fig;size=(1200,560),guidefontsize=18,tickfontsize=14,titlefontsize=19,
    legendfontsize=13,left_margin=13Plots.mm,bottom_margin=13Plots.mm,
    right_margin=6Plots.mm,top_margin=6Plots.mm)
display(fig)
# Optional export: savefig(fig,joinpath(lecture15_figure_dir,"activity1.pdf"))
=#

# ACTIVITY 2: RK4 Accuracy and Function-Evaluation Cost.
# Compare Euler, midpoint and RK4 on the same IVP, first at equal step counts
# and then at equal budgets of f evaluations. Exact is not passed to ode_solve.
#=
f(x,y) = y-x^2+1
exact(x) = (x+1)^2-0.5exp(x)
methods = [("Euler",:euler,1),("Midpoint",:midpoint,2),("RK4",:rk4,4)]
sizes = [10,20,40,80,160]
rk4_results = NamedTuple[]
grid = range(0.0,2.0,length=501)
curves = plot(grid,exact.(grid);label="Exact solution",linewidth=3,
    xlabel="x",ylabel="y",title="10 steps per method",legend=:topleft)
costs = plot(;xlabel="number of f evaluations",ylabel="maximum grid error E_N",
    xscale=:log10,yscale=:log10,title="Accuracy versus work",legend=:topright)
println("Compare maximum grid error on [0,2]. Each Euler/midpoint/RK4 step uses 1/2/4 f evaluations.")
println("Ratios E_N/E_(2N) tend to 2, 4 and 16 for global orders 1, 2 and 4.")
for (name,method,stages,color) in (("Euler",:euler,1,:orangered),
                                 ("Midpoint",:midpoint,2,:forestgreen),
                                 ("RK4",:rk4,4,:purple))
    local errors,counts = Float64[],Int[]
    for N in sizes
        local r = ode_solve(f,0.0,2.0,0.5,N;method=method)
        push!(errors,maximum(abs.(r.y-exact.(r.x)))); push!(counts,r.rhs_calls)
        if N==10
            plot!(curves,r.x,r.y;label=name,color=color,markershape=:circle,markersize=3,linewidth=1.5)
        end
    end
    local order = log2(errors[end-1]/errors[end])
    push!(rk4_results,(name=name,estimated_order=order,errors=errors,counts=counts))
    println((method=name,estimated_order=order,finest_error=errors[end],f_calls=counts[end]))
    plot!(costs,counts,errors;label=name,color=color,markershape=:circle,linewidth=2)
end
println("Equal-work table: budget is the number of f evaluations, not the number of steps.")
budget_rows = NamedTuple[]
for budget in [40,80,160,320], (name,method,stages) in methods
    local N = budget÷stages
    local r = ode_solve(f,0.0,2.0,0.5,N;method=method)
    push!(budget_rows,(budget=budget,method=name,N=N,h=r.h,
                      error=maximum(abs.(r.y-exact.(r.x))),calls=r.rhs_calls))
end
foreach(println,budget_rows)
fig = plot(curves,costs;layout=(1,2),size=(1450,540),guidefontsize=18,
    tickfontsize=14,titlefontsize=19,legendfontsize=13,left_margin=14Plots.mm,
    bottom_margin=14Plots.mm,right_margin=8Plots.mm,top_margin=7Plots.mm)
display(fig)
# Optional export: savefig(fig,joinpath(lecture15_figure_dir,"activity2.pdf"))
=#

# ACTIVITY 3: Reuse Past Slopes with Adams Methods.
# adams_solve uses three RK4 startup steps. The predictor-corrector performs
# ONE AM3 correction, followed by evaluation at the accepted corrected state.
# Cached slopes are reused; startup work and the final cached slope are counted.
#=
f(x,y) = y-x^2+1
exact(x) = (x+1)^2-0.5exp(x)
sizes = [10,20,40,80,160]
adams_results = NamedTuple[]
grid = range(0.0,2.0,length=501)
curves = plot(grid,exact.(grid);label="Exact solution",linewidth=3,
    xlabel="x",ylabel="y",title="20 steps; same RK4 startup",legend=:topleft)
costs = plot(;xlabel="f evaluations (including startup)",ylabel="maximum grid error E_N",
    xscale=:log10,yscale=:log10,title="Accuracy versus work",legend=:topright)
println("All runs solve y'=y-x^2+1, y(0)=0.5 on [0,2]. E_N is the maximum grid error.")
println("AB4 and predictor-corrector use 3 RK4 startup steps and 4 initial cached slopes (16 calls).")
println("After startup: AB4 uses 1 new call per step; one-correction predictor-corrector uses 2.")
println("Counts include evaluation at every accepted state, including the final one.")
for (name,method,color) in (("AB4",:ab4,:orangered),
                           ("AB4 + one AM3 correction",:predictor_corrector,:royalblue),
                           ("RK4",:rk4,:purple))
    local errors,counts = Float64[],Int[]
    for N in sizes
        local r = method==:rk4 ? ode_solve(f,0.0,2.0,0.5,N;method=:rk4) :
            adams_solve(f,0.0,2.0,0.5,N;method=method)
        push!(errors,maximum(abs.(r.y-exact.(r.x)))); push!(counts,r.rhs_calls)
        if N==20
            plot!(curves,r.x,r.y;label=name,color=color,linewidth=1.8,
                markershape=:circle,markersize=2)
        end
        println((method=name,N=N,error=errors[end],f_calls=counts[end]))
    end
    local order = log2(errors[end-1]/errors[end])
    println("Estimated order for ",name,": ",order)
    push!(adams_results,(;name,method,errors,counts,order))
    plot!(costs,counts,errors;label=name,color=color,markershape=:circle,linewidth=2)
end
println("The corrected value is accepted after one correction; the implicit AM3 equation is not solved exactly.")
fig = plot(curves,costs;layout=(1,2),size=(1450,540),guidefontsize=18,
    tickfontsize=14,titlefontsize=19,legendfontsize=12,left_margin=14Plots.mm,
    bottom_margin=14Plots.mm,right_margin=8Plots.mm,top_margin=7Plots.mm)
display(fig)
# Optional export: savefig(fig,joinpath(lecture15_figure_dir,"activity3.pdf"))
=#
