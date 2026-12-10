# Lecture 13 (11 December 2026): Fourier methods, IVP error analysis, Taylor and RK2.
# The IVP extension follows the 2025 lectures and keeps their common scalar example.
# Activities reproduce the Fourier and IVP examples in the Lecture 13 slides.
# Start in the repository with julia --project=.
# include("Lecture13/Lecture13_support.jl")
# Loading defines shared functions only. Run the code INSIDE one #= ... =#
# block at a time. All four activities are independent after loading.
include(joinpath(@__DIR__, "..", "helper.jl"))
lecture13_figure_dir = normpath(joinpath(@__DIR__, "..", "figures", "Lecture13"))
# Before optional figure exports: mkpath(lecture13_figure_dir).

# ACTIVITY 1: From Samples to a Real Trigonometric Interpolant.
# trig_value(c,x) uses c=dft_direct(a), with periodic indices and the even-N cosine term.
# The sampled function is f(x)=f4(x)+0.5sin(4x), a degree-four trigonometric polynomial.
# Its extra sine term is invisible on the four-point grid.
#=
f4(x) = 1+0.5cos(x)+0.5sin(x)-0.5cos(2x)
signal(x) = f4(x)+0.5sin(4x)
grid = range(0.0,2pi,length=801)
N4 = 4
nodes4 = 2pi.*collect(0:N4-1)./N4
a4 = [1.0,2.0,0.0,1.0]
c4 = dft_direct(a4)
values4 = real.(trig_value.(Ref(c4),grid))
N9 = 9
nodes9 = 2pi.*collect(0:N9-1)./N9
a9 = signal.(nodes9)
c9 = dft_direct(a9)
values9 = real.(trig_value.(Ref(c9),grid))
println("N counts distinct periodic sample points; the endpoint 2pi is not sampled twice.")
println("At N=4, f and f4 have the same data. At N=9, degree-four trigonometric interpolation recovers f.")
println((N=4,node_error=maximum(abs.(trig_value.(Ref(c4),nodes4).-a4)),
         between_nodes_error=maximum(abs.(values4-signal.(grid)))))
println((N=9,node_error=maximum(abs.(trig_value.(Ref(c9),nodes9).-a9)),
         between_nodes_error=maximum(abs.(values9-signal.(grid)))))
println((formula_check=maximum(abs.(values4-f4.(grid))),
         invisible_sine_at_four_nodes=maximum(abs.(sin.(4 .* nodes4)))))
panels = Plots.Plot[]
for (N,nodes,data,values) in ((N4,nodes4,a4,values4),(N9,nodes9,a9,values9))
    local p = plot(grid,signal.(grid);label="Sampled function f",color=:deepskyblue3,linewidth=3,
        xlabel="x (radians)",ylabel="function value",title="N=$N sample points",legend=:bottomleft,
        xticks=([0,pi/2,pi,3pi/2,2pi],["0","pi/2","pi","3pi/2","2pi"]))
    plot!(p,grid,values;label="Interpolant f_N",color=:orangered,linestyle=:dash,linewidth=2)
    scatter!(p,nodes,data;label="Samples",markershape=:circle,markersize=5,
        markercolor=:white,markerstrokecolor=:black,markerstrokewidth=1.5)
    push!(panels,p)
end
fig = plot(panels...;layout=(1,2),size=(1450,560),guidefontsize=19,
    tickfontsize=14,titlefontsize=20,legendfontsize=13,left_margin=14Plots.mm,
    bottom_margin=14Plots.mm,right_margin=8Plots.mm,top_margin=7Plots.mm)
display(fig)
# Optional export: savefig(fig,joinpath(lecture13_figure_dir,"activity1.pdf"))
=#

# ACTIVITY 2: Direct DFT versus FFT as the Input Length Increases.
# Both classroom algorithms compute the same unnormalized negative-exponent DFT.
# For each n, use the SAME input and take the median of five warmed runs.
# Input generation, accuracy checks, printing and plotting are outside the timers.
# Allocations and root generation inside each algorithm are included.
#=
function time_median(f,a)
    f(a) # warm up before measuring: exclude first-call compilation
    return sort([@elapsed f(a) for repeat in 1:5])[3]
end
rng = MersenneTwister(1302)
sizes = 2 .^(5:12) # n=32,64,...,4096; radix-2 FFT needs powers of two
timing_rows = NamedTuple[]
for n in sizes
    local a = randn(rng,n)
    local td = time_median(dft_direct,a)
    local tf = time_median(fft_radix2,a)
    local direct,fast = dft_direct(a),fft_radix2(a)
    local difference = norm(direct-fast,Inf)/max(norm(direct,Inf),eps())
    push!(timing_rows,(n=n,DFT_ms=1e3*td,FFT_ms=1e3*tf,
                      speedup=td/tf,relative_difference=difference))
end
println("Median of five warmed runs; times in milliseconds. Both methods use the same input.")
println("DFT ratio / FFT ratio: time at n divided by time at n/2 (first row is blank).")
println("Rel.diff = norm(DFT-FFT,Inf)/norm(DFT,Inf); this checks agreement, not an exact-solution error.")
@printf("%6s %11s %11s %9s %11s %11s %11s\n",
        "n","DFT (ms)","FFT (ms)","speedup","DFT ratio","FFT ratio","Rel.diff")
for i in eachindex(timing_rows)
    local row = timing_rows[i]
    local d_ratio = i==1 ? "" : @sprintf("%.2f",row.DFT_ms/timing_rows[i-1].DFT_ms)
    local f_ratio = i==1 ? "" : @sprintf("%.2f",row.FFT_ms/timing_rows[i-1].FFT_ms)
    @printf("%6d %11.4f %11.4f %9.2f %11s %11s %11.2e\n",
            row.n,row.DFT_ms,row.FFT_ms,row.speedup,d_ratio,f_ratio,row.relative_difference)
end
println("Predict: doubling n multiplies n^2 by 4 and n*log2(n) by 2*log2(2n)/log2(n).")
println("Measured ratios fluctuate: these classroom implementations include allocation and recursion costs.")
direct_ms = getproperty.(timing_rows,:DFT_ms)
fft_ms = getproperty.(timing_rows,:FFT_ms)
timings = plot(sizes,direct_ms;xscale=:log2,yscale=:log10,
    label="Direct DFT",markershape=:circle,color=:orangered,linewidth=2.5,
    xlabel="input length n",ylabel="median time (ms)",
    title="Measured times and growth",legend=:topleft)
plot!(timings,sizes,fft_ms;label="Radix-2 FFT",markershape=:diamond,
    color=:deepskyblue3,linewidth=2.5)
# Scale the reference curves to the measured times at the largest n.
plot!(timings,sizes,direct_ms[end].*(sizes./sizes[end]).^2;
    label="n^2 reference",color=:orangered,linestyle=:dash,linewidth=1.5)
plot!(timings,sizes,fft_ms[end].*(sizes.*log2.(sizes))./(sizes[end]*log2(sizes[end]));
    label="n log2(n) reference",color=:deepskyblue3,linestyle=:dash,linewidth=1.5)
speedups = plot(sizes,getproperty.(timing_rows,:speedup);xscale=:log2,
    label="DFT time / FFT time",markershape=:circle,color=:forestgreen,linewidth=2.5,
    xlabel="input length n",ylabel="speedup",title="How much faster is FFT?",legend=:topleft)
hline!(speedups,[1.0];label="Equal time",color=:gray,linestyle=:dash)
fig = plot(timings,speedups;layout=(1,2),size=(1450,560),guidefontsize=19,
    tickfontsize=14,titlefontsize=20,legendfontsize=12,left_margin=14Plots.mm,
    bottom_margin=14Plots.mm,right_margin=8Plots.mm,top_margin=7Plots.mm)
display(fig)
# Optional export:
# mkpath(lecture13_figure_dir)
# savefig(fig,joinpath(lecture13_figure_dir,"activity2.pdf"))
=#

# ACTIVITY 3: Forward Euler, Backward Euler and Explicit Midpoint.
# Original classroom example: y'=y-x^2+1, y(0)=0.5, 0<=x<=2, h=0.2.
# Backward Euler has a closed-form implicit solve for this particular f.
#=
f(x,y) = y-x^2+1
exact(x) = (x+1)^2-0.5exp(x)
N = 10
forward = ode_solve(f,0.0,2.0,0.5,N;method=:euler)
midpoint = ode_solve(f,0.0,2.0,0.5,N;method=:midpoint)
x,h = forward.x,forward.h
backward = fill(0.0,N+1); backward[1] = 0.5
for i in 1:N
    backward[i+1] = (backward[i]+h*(1-x[i+1]^2))/(1-h)
end
println("Here N counts subintervals, giving N+1 mesh points. Mathematical y_i is stored at index i+1.")
println("At h=0.2, predict forward y1=0.8, backward y1=0.865 and midpoint y1=0.828.")
println((forward_y1=forward.y[2],backward_y1=backward[2],midpoint_y1=midpoint.y[2],exact_y1=exact(x[2])))
println((Euler_f_calls=forward.rhs_calls,midpoint_f_calls=midpoint.rhs_calls))
println("Errors below use the supplied exact solution at the N+1 mesh points.")
for (name,values) in (("Forward Euler",forward.y),("Backward Euler",backward),("Explicit midpoint",midpoint.y))
    println((method=name,N=N,h=h,endpoint=values[end],max_error=maximum(abs.(values-exact.(x)))))
end
grid = range(0.0,2.0,length=501)
curves = plot(grid,exact.(grid);label="Exact solution",color=:deepskyblue3,linewidth=3,
    xlabel="x",ylabel="y",title="The same IVP, h=0.2",legend=:topleft)
errors = plot(;xlabel="mesh point x_i",ylabel="absolute grid error",title="Errors at the nodes",legend=:topleft)
for (name,values,color) in (("Forward Euler",forward.y,:orangered),
                          ("Backward Euler",backward,:forestgreen),
                          ("Explicit midpoint",midpoint.y,:purple))
    plot!(curves,x,values;label=name,color=color,markershape=:circle,markersize=3,linewidth=1.5)
    plot!(errors,x,abs.(values-exact.(x));label=name,color=color,markershape=:circle,markersize=3,linewidth=2)
end
fig = plot(curves,errors;layout=(1,2),size=(1450,560),guidefontsize=19,
    tickfontsize=15,titlefontsize=20,legendfontsize=13,left_margin=14Plots.mm,
    bottom_margin=14Plots.mm,right_margin=8Plots.mm,top_margin=7Plots.mm)
display(fig)
# Optional export: savefig(fig,joinpath(lecture13_figure_dir,"activity3.pdf"))
=#

# ACTIVITY 4: Compare Convergence Orders of Euler, Taylor2 and Two-Stage RK.
# Same IVP as Activity 3; double N to halve h and measure maximum grid errors.
# Ratios compare the previous row's error with the current row's error.
# Taylor2 evaluates f_x and f_y once per step; count these separately from f.
#=
f(x,y) = y-x^2+1
fx(x,y) = -2x
fy(x,y) = 1.0
exact(x) = (x+1)^2-0.5exp(x)
sizes = [10,20,40,80,160]
methods = [("Euler",:euler),("Taylor2",:taylor2),
           ("Midpoint",:midpoint),("Modified Euler",:modified_euler)]
colors = [:orangered,:forestgreen,:deepskyblue3,:purple]
markers = [:circle,:diamond,:utriangle,:square]
refinement_rows = NamedTuple[]
fig = plot(;xlabel="subintervals N (h=2/N)",
    ylabel="max. grid error",xscale=:log2,yscale=:log10,
    title="Convergence on the same IVP",legend=:outerright,
    xticks=(sizes,string.(sizes)),size=(1450,600),guidefontsize=26,
    tickfontsize=22,titlefontsize=26,legendfontsize=18,
    left_margin=14Plots.mm,bottom_margin=12Plots.mm,
    right_margin=8Plots.mm,top_margin=7Plots.mm)
println("E_N = maximum error at the N+1 mesh points; exact initial data for all methods.")
println("Ratio = E_(N/2)/E_N; order = log2(ratio). The first row is blank.")
println("f calls count the right-hand side; d calls count evaluations of f_x and f_y combined.")
for (m,(name,method)) in enumerate(methods)
    local results = [ode_solve(f,0.0,2.0,0.5,N;method=method,fx=fx,fy=fy) for N in sizes]
    local errors = [maximum(abs.(r.y-exact.(r.x))) for r in results]
    println("\n$name; first-step value at h=0.2: ",results[1].y[2])
    @printf("%5s %8s %12s %8s %8s %9s %9s\n",
            "N","h","E_N","ratio","order","f calls","d calls")
    for j in eachindex(sizes)
        local r = results[j]
        local ratio = j==1 ? nothing : errors[j-1]/errors[j]
        local order = j==1 ? nothing : log2(ratio)
        local ratio_text = ratio===nothing ? "" : @sprintf("%.3f",ratio)
        local order_text = order===nothing ? "" : @sprintf("%.3f",order)
        @printf("%5d %8.4f %12.4e %8s %8s %9d %9d\n",sizes[j],r.h,errors[j],
                ratio_text,order_text,r.rhs_calls,r.derivative_calls)
        push!(refinement_rows,(method=method,N=sizes[j],h=r.h,error=errors[j],
            ratio=ratio,order=order,first_step=r.y[2],
            f_calls=r.rhs_calls,derivative_calls=r.derivative_calls))
    end
    plot!(fig,sizes,errors;label=name,color=colors[m],markershape=markers[m],
          markersize=5,linewidth=2.5)
end
# Reference curves are scaled to the last Euler and Taylor2 error, respectively.
euler_last = only(filter(row -> row.method==:euler && row.N==sizes[end],refinement_rows))
taylor_last = only(filter(row -> row.method==:taylor2 && row.N==sizes[end],refinement_rows))
plot!(fig,sizes,euler_last.error.*(sizes[end]./sizes);
    label="Order 1 reference",color=:orangered,linestyle=:dash,linewidth=1.5)
plot!(fig,sizes,taylor_last.error.*(sizes[end]./sizes).^2;
    label="Order 2 reference",color=:forestgreen,linestyle=:dash,linewidth=1.5)
println("\nExpect ratios tending to 2 for Euler and 4 for Taylor2, midpoint and modified Euler.")
println("The observed order estimates the exponent p in E_N approximately C*h^p.")
println("Equal N gives the same mesh; it does not give equal computational work.")
display(fig)
# Optional export:
# mkpath(lecture13_figure_dir)
# savefig(fig,joinpath(lecture13_figure_dir,"activity4.pdf"))
=#
