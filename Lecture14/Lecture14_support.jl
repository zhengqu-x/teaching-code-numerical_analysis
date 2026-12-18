# Lecture 14: 18 December 2026. Euler, error analysis, Taylor and two-stage RK.
# Begin after existence and well-posedness; RK4 is reserved for Lecture 15.
# Start in the repository with julia --project=.
# include("Lecture14/Lecture14_support.jl")
# Run the code INSIDE one #= ... =# block at a time, in slide order.
# Each block is independent after loading this file.
include(joinpath(@__DIR__, "..", "helper.jl"))
lecture14_figure_dir = normpath(joinpath(@__DIR__, "..", "figures", "Lecture14"))
# Before optional exports: mkpath(lecture14_figure_dir).


# ACTIVITY 1: Forward, Backward and Central Euler versus Explicit Midpoint.
# Same IVP and h=0.2 as the hand calculations. Mathematical y_i is at index i+1.
# Backward Euler is solved algebraically for this particular f.
# Central Euler starts with one forward Euler step; it is a two-step method.
#=
f(x,y) = y-x^2+1
exact(x) = (x+1)^2-0.5exp(x)
N = 10
forward = ode_solve(f,0.0,2.0,0.5,N;method=:euler)
midpoint = ode_solve(f,0.0,2.0,0.5,N;method=:midpoint)
x,h = forward.x,forward.h
backward = zeros(N+1); backward[1] = 0.5
central = zeros(N+1); central[1] = 0.5
central[2] = central[1]+h*f(x[1],central[1])
for i in 1:N
    backward[i+1] = (backward[i]+h*(1-x[i+1]^2))/(1-h)
end
for i in 2:N
    central[i+1] = central[i-1]+2h*f(x[i],central[i])
end
println("N counts subintervals: N+1 nodes. Mathematical y_i is stored at index i+1.")
println("Predict at h=0.2: forward y1=0.8, backward y1=0.865, midpoint y1=0.828.")
println("Central Euler starts with forward y1=0.8; its first two-step update gives y2=1.204.")
println((forward_y1=forward.y[2],backward_y1=backward[2],central_y2=central[3],
         midpoint_y1=midpoint.y[2],exact_y1=exact(x[2])))
println((Euler_f_calls=forward.rhs_calls,midpoint_f_calls=midpoint.rhs_calls))
println("Errors below use the exact solution at the N+1 mesh points on [0,2].")
methods = [("Forward Euler",forward.y,:orangered),
           ("Backward Euler",backward,:forestgreen),
           ("Central Euler",central,:sienna),
           ("Explicit midpoint",midpoint.y,:purple)]
for (name,values,color) in methods
    println((method=name,N=N,h=h,endpoint=values[end],max_error=maximum(abs.(values-exact.(x)))))
end
grid = range(0.0,2.0,length=501)
curves = plot(grid,exact.(grid);label="Exact solution",color=:deepskyblue3,linewidth=3,
    xlabel="x",ylabel="y",title="The same IVP, h=0.2",legend=:topleft)
errors = plot(;xlabel="mesh point x_i",ylabel="absolute grid error",title="Errors at the nodes",legend=:topleft)
for (name,values,color) in methods
    plot!(curves,x,values;label=name,color=color,markershape=:circle,markersize=3,linewidth=1.5)
    plot!(errors,x,abs.(values-exact.(x));label=name,color=color,markershape=:circle,markersize=3,linewidth=2)
end
fig = plot(curves,errors;layout=(1,2),size=(1450,560),guidefontsize=19,
    tickfontsize=15,titlefontsize=20,legendfontsize=13,left_margin=14Plots.mm,
    bottom_margin=14Plots.mm,right_margin=8Plots.mm,top_margin=7Plots.mm)
display(fig)
# Optional export: savefig(fig,joinpath(lecture14_figure_dir,"activity1.pdf"))
=#

# ACTIVITY 2: Local Defect and Global Error Have Different Orders.
# T_(i+1)=y(x_(i+1))-y(x_i)-h*f(x_i,y(x_i)) is NOT divided by h.
# The local defect starts from the exact value; global error uses computed values.
#=
f(x,y) = y-x^2+1
exact(x) = (x+1)^2-0.5exp(x)
sizes = [10,20,40,80,160]
error_rows = NamedTuple[]
for N in sizes
    local r = ode_solve(f,0.0,2.0,0.5,N;method=:euler)
    local truth = exact.(r.x)
    local defects = [truth[i+1]-truth[i]-r.h*f(r.x[i],truth[i]) for i in 1:N]
    push!(error_rows,(N=N,h=r.h,local_defect=maximum(abs.(defects)),
                      global_error=maximum(abs.(r.y-truth))))
end
println("Local defect uses exact starting data at every node. Global error follows all numerical steps.")
println("Halving h should reduce the maximum local defect by about 4, and the global Euler error by about 2.")
foreach(println,error_rows)
for j in 2:length(error_rows)
    local prev,current = error_rows[j-1],error_rows[j]
    println((N=current.N,local_ratio=prev.local_defect/current.local_defect,
             global_ratio=prev.global_error/current.global_error))
end
hs = getproperty.(error_rows,:h)
defects = getproperty.(error_rows,:local_defect)
global_errors = getproperty.(error_rows,:global_error)
local_plot = plot(hs,defects;xscale=:log10,yscale=:log10,
    label="max |T_(i+1)|",markershape=:circle,linewidth=2,
    xlabel="step size h",ylabel="local defect",title="Euler: local O(h^2)",legend=:topleft)
plot!(local_plot,hs,defects[1].*(hs./hs[1]).^2;label="Reference slope 2",linestyle=:dash,linewidth=2)
global_plot = plot(hs,global_errors;xscale=:log10,yscale=:log10,
    label="max grid error",markershape=:circle,linewidth=2,
    xlabel="step size h",ylabel="global error",title="Euler: global O(h)",legend=:topleft)
plot!(global_plot,hs,global_errors[1].*(hs./hs[1]);label="Reference slope 1",linestyle=:dash,linewidth=2)
fig = plot(local_plot,global_plot;layout=(1,2),size=(1450,540),guidefontsize=19,
    tickfontsize=15,titlefontsize=20,legendfontsize=14,left_margin=14Plots.mm,
    bottom_margin=14Plots.mm,right_margin=8Plots.mm,top_margin=7Plots.mm)
display(fig)
# Optional export: savefig(fig,joinpath(lecture14_figure_dir,"activity2.pdf"))
=#

# ACTIVITY 3: Second-Order Taylor Includes the Total Derivative.
# y''=f_x+f_y*f, not just f_x. Here f_x=-2x and f_y=1.
#=
f(x,y) = y-x^2+1
fx(x,y) = -2x
fy(x,y) = 1.0
exact(x) = (x+1)^2-0.5exp(x)
N = 10
euler = ode_solve(f,0.0,2.0,0.5,N;method=:euler)
taylor = ode_solve(f,0.0,2.0,0.5,N;method=:taylor2,fx=fx,fy=fy)
println("Predict the first Taylor step: 0.5 + 0.2*1.5 + (0.2^2/2)*1.5 = 0.83.")
println((Euler_y1=euler.y[2],Taylor2_y1=taylor.y[2],exact_y1=exact(taylor.x[2])))
println("Taylor2 evaluates f, f_x and f_y at each step; derivative calls are counted separately.")
println((f_calls=taylor.rhs_calls,derivative_calls=taylor.derivative_calls))
fig = plot(;xlabel="x_i",ylabel="absolute grid error",title="Euler and second-order Taylor, h=0.2",
    legend=:topleft,size=(1100,520),guidefontsize=17,tickfontsize=13,titlefontsize=18,
    legendfontsize=12,left_margin=15Plots.mm,bottom_margin=14Plots.mm,right_margin=8Plots.mm,top_margin=7Plots.mm)
for (name,r) in (("Euler",euler),("Taylor order 2",taylor))
    plot!(fig,r.x,abs.(r.y-exact.(r.x));label=name,markershape=:circle,linewidth=2)
end
display(fig)
# Optional export: savefig(fig,joinpath(lecture14_figure_dir,"activity3.pdf"))
=#

# ACTIVITY 4: Two Stages Do Not Automatically Give Order Two.
# The tuple is (c1,c2,a2,b21), exactly as in the slides.
# Conditions for order two: c1+c2=1, c2*a2=1/2, c2*b21=1/2.
#=
f(x,y) = y-x^2+1
exact(x) = (x+1)^2-0.5exp(x)
sizes = [10,20,40,80,160]
choices = [("Midpoint",(0.0,1.0,0.5,0.5)),
           ("Modified Euler",(0.5,0.5,1.0,1.0)),
           ("Two-thirds stage",(0.25,0.75,2/3,2/3)),
           ("Incorrect order-2 claim",(0.5,0.5,0.5,0.5))]
rk2_results = NamedTuple[]
fig = plot(;xlabel="step size h",ylabel="maximum grid error",xscale=:log10,yscale=:log10,
    title="Two-stage formulas, different accuracy",legend=:topleft,size=(1100,540),guidefontsize=17,
    tickfontsize=13,titlefontsize=18,legendfontsize=11,left_margin=15Plots.mm,
    bottom_margin=14Plots.mm,right_margin=8Plots.mm,top_margin=7Plots.mm)
println("All four formulas use two f evaluations per step. Check their coefficient conditions before running.")
for (name,coeffs) in choices
    local errors = Float64[]
    for N in sizes
        local r = ode_solve(f,0.0,2.0,0.5,N;method=:rk2,rk2_coeffs=coeffs)
        push!(errors,maximum(abs.(r.y-exact.(r.x))))
    end
    local c1,c2,a2,b21 = coeffs
    local order = log2(errors[end-1]/errors[end])
    push!(rk2_results,(name=name,conditions=(c1+c2,c2*a2,c2*b21),estimated_order=order,errors=errors))
    println(last(rk2_results))
    plot!(fig,2.0./sizes,errors;label=name,markershape=:circle,linewidth=2)
end
display(fig)
# Optional export: savefig(fig,joinpath(lecture14_figure_dir,"activity4.pdf"))
=#
