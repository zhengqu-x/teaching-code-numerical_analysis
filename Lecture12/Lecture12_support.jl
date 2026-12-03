# Lecture 12 (4 December 2026): Broyden convergence and FFT.
# Start in the repository with julia --project=.
# include("Lecture12/Lecture12_support.jl")
# Loading imports shared functions only. Run the code INSIDE one #= ... =#
# block at a time. Each activity is independent after loading this file.
# Activity 1 accompanies the slides. Activities 2-6 are optional FFT examples;
# the lecture uses the original 2025 FFT slides and has no numbered FFT activities.
include(joinpath(@__DIR__, "..", "helper.jl"))
lecture12_figure_dir = normpath(joinpath(@__DIR__, "..", "figures", "Lecture12"))
# Before optional exports, run mkpath(lecture12_figure_dir).

# ACTIVITY 1: Directional Jacobian Error and Broyden's Convergence.
# Known root xstar=0 and J=DF(xstar)=diag(1,2).
# All vector norms here are Euclidean; norm(matrix) is the Frobenius norm.
# Higher precision lets us observe ratios before rounding dominates.
# The exact identity eta_next^2=eta^2-psi^2+beta^2 follows from the update.
#=
diagnostics = setprecision(256) do
    local F = x -> [x[1]+x[1]^2/5,2x[2]+x[2]^2/10]
    local J = BigFloat[1 0; 0 2]
    local A = J+BigFloat[0.05 0.02; -0.01 0.03]
    local x = BigFloat[0.1,-0.1]
    local rows = NamedTuple[]
    for k in 0:24
        local e = norm(x)
        e < big"1e-55" && break
        local y = -(A\F(x))
        iszero(norm(y)) && break
        local next = x+y
        local g = F(next)-F(x)
        local E = A-J
        local eta = norm(E)
        local psi = norm(E*y)/norm(y)
        local beta = norm(g-J*y)/norm(y)
        local Anew = A+((g-A*y)/dot(y,y))*transpose(y)
        local identity_gap = abs(norm(Anew-J)^2-(eta^2-psi^2+beta^2))
        push!(rows,(k=k,error=Float64(e),ratio=Float64(norm(next)/e),
                    eta=Float64(eta),psi=Float64(psi),beta=Float64(beta),
                    identity_gap=Float64(identity_gap)))
        x,A = next,Anew
    end
    rows
end
println("Broyden at a known root. k: step index; error=||x_k||_2; ratio=e_(k+1)/e_k.")
println("eta=||A_k-J||_F; psi=||(A_k-J)y_k||_2/||y_k||_2; beta=||g_k-J*y_k||_2/||y_k||_2.")
println("identity_gap checks eta_next^2 = eta^2 - psi^2 + beta^2 at 256-bit precision.")
foreach(println,diagnostics)
ks = getproperty.(diagnostics,:k)
ratios = plot(ks,getproperty.(diagnostics,:ratio);yscale=:log10,
    label="e_(k+1) / e_k",markershape=:circle,linewidth=2,
    xlabel="iteration k",ylabel="error ratio",title="Superlinear convergence")
accuracy = plot(ks,getproperty.(diagnostics,:eta);yscale=:log10,
    label="Full matrix error eta_k",markershape=:diamond,linewidth=2,
    xlabel="iteration k",ylabel="Jacobian error",title="Accuracy along the current step")
plot!(accuracy,ks,max.(getproperty.(diagnostics,:psi),1e-65);
    label="Directional error psi_k",markershape=:circle,linewidth=2)
fig = plot(ratios,accuracy;layout=(1,2),size=(1450,520),guidefontsize=17,
    tickfontsize=13,titlefontsize=18,legendfontsize=11,left_margin=13Plots.mm,
    bottom_margin=12Plots.mm,right_margin=8Plots.mm,top_margin=6Plots.mm)
display(fig)
# Optional export: savefig(fig,joinpath(lecture12_figure_dir,"activity1.pdf"))
# Inspect psi_k and the error ratios. The proof does not require eta_k -> 0.
=#

# ACTIVITY 2: The DFT, Its Inverse, and Parseval's Identity.
# Mathematical c_k is c[k+1] in Julia. No normalization in the forward DFT.
#=
a = [1.0,2.0,0.0,1.0]
c = dft_direct(a)
restored = idft_direct(c)
println("Entries below are c_0,...,c_3; the imaginary unit in Julia is im.")
println(c)
println("Expected DFT: [4, 1-im, -2, 1+im].")
println((inverse_error=norm(restored-a,Inf),
         Parseval_difference=abs(sum(abs2,c)-length(a)*sum(abs2,a))))
# Predict first, then verify the DFT of [1,1,1,1] and [1,0,0,0].
println((constant=dft_direct(ones(4)),impulse=dft_direct([1,0,0,0])))
=#

# ACTIVITY 3: Radix-2 FFT, Accuracy and Complexity.
# Both algorithms compute the SAME negative-exponent DFT.
# Timings include each classroom implementation's allocations and root generation.
# We warm both methods and report the median of five runs, with no plotting timed.
#=
a = [1.0,2.0,0.0,1.0]
println("Compare FFT with the direct DFT, then reconstruct the input:")
println((c=fft_radix2(a),difference=norm(fft_radix2(a)-dft_direct(a),Inf),
         inverse_error=norm(ifft_radix2(fft_radix2(a))-a,Inf)))
rng = MersenneTwister(1203)
sizes = [64,128,256,512,1024]
timing_rows = NamedTuple[]
for N in sizes
    local values = randn(rng,N)+im*randn(rng,N)
    dft_direct(values); fft_radix2(values) # compile and warm before timing
    local direct_times = [@elapsed dft_direct(values) for repeat in 1:5]
    local fft_times = [@elapsed fft_radix2(values) for repeat in 1:5]
    local relative_difference = norm(fft_radix2(values)-dft_direct(values),Inf)/
                                max(norm(dft_direct(values),Inf),eps())
    push!(timing_rows,(N=N,direct_ms=1e3*sort(direct_times)[3],
                      fft_ms=1e3*sort(fft_times)[3],relative_difference=relative_difference))
end
println("N: vector length; direct_ms / fft_ms: warmed median milliseconds; difference is relative infinity norm.")
foreach(println,timing_rows)
counts = plot(sizes,sizes.^2;xscale=:log2,yscale=:log10,label="Direct: N^2",
    markershape=:circle,linewidth=2,xlabel="vector length N",ylabel="complex multiplications",
    title="Operation-count model",legend=:topleft)
plot!(counts,sizes,(sizes./2).*log2.(sizes);label="Radix 2: (N/2) log2(N)",
    markershape=:diamond,linewidth=2)
timings = plot(sizes,getproperty.(timing_rows,:direct_ms);xscale=:log2,yscale=:log10,
    label="Direct DFT",markershape=:circle,linewidth=2,xlabel="vector length N",
    ylabel="median time (ms)",title="Two classroom implementations",legend=:topleft)
plot!(timings,sizes,getproperty.(timing_rows,:fft_ms);label="Recursive FFT",
    markershape=:diamond,linewidth=2)
fig = plot(counts,timings;layout=(1,2),size=(1450,520),guidefontsize=17,
    tickfontsize=13,titlefontsize=18,legendfontsize=11,left_margin=13Plots.mm,
    bottom_margin=12Plots.mm,right_margin=8Plots.mm,top_margin=6Plots.mm)
display(fig)
# Optional export: savefig(fig,joinpath(lecture12_figure_dir,"activity3.pdf"))
# Times depend on your machine. This recursive FFT is not an optimized library.
=#

# ACTIVITY 4: Frequencies, Reconstruction and Aliasing.
# N samples at t_j=j/N, j=0,...,N-1. Do not repeat the endpoint t=1.
# The signal has 3 and 5 cycles per unit interval.
#=
N = 64
t = collect(0:N-1)./N
signal(z) = cos(2pi*3z)+0.5sin(2pi*5z)
a = signal.(t)
c = fft_radix2(a)
restored = real.(ifft_radix2(c))
amplitudes = 2abs.(c[1:N÷2+1])./N
amplitudes[1] /= 2; amplitudes[end] /= 2 # do not double the DC/Nyquist terms
println("One-sided amplitudes: bin k is stored at index k+1; expected peaks (3,1) and (5,0.5).")
println((amplitude_at_3=amplitudes[4],amplitude_at_5=amplitudes[6],
         reconstruction_error=norm(restored-a,Inf)))
grid = range(0.0,1.0,length=801)
samples = plot(grid,signal.(grid);label="cos(2pi*3t) + 0.5sin(2pi*5t)",linewidth=2,
    xlabel="t",ylabel="signal",title="64 equally spaced samples",legend=:bottomleft)
scatter!(samples,t,a;label="Samples",markersize=3)
spectrum = plot(0:N÷2,amplitudes;seriestype=:sticks,markershape=:circle,markersize=4,
    label="One-sided amplitude",xlabel="frequency k (cycles per unit interval)",
    ylabel="amplitude",title="Two frequencies in the DFT",xlims=(-0.5,16.5),legend=false)
fig = plot(samples,spectrum;layout=(1,2),size=(1450,520),guidefontsize=17,
    tickfontsize=13,titlefontsize=18,legendfontsize=10,left_margin=13Plots.mm,
    bottom_margin=13Plots.mm,right_margin=8Plots.mm,top_margin=6Plots.mm)
display(fig)
# Optional export: savefig(fig,joinpath(lecture12_figure_dir,"activity4.pdf"))

N_alias = 16
t_alias = collect(0:N_alias-1)./N_alias
println("Aliasing: frequencies 3 and 19 differ by N=16 and have the same samples.")
println(norm(cos.(2pi*3 .* t_alias)-cos.(2pi*19 .* t_alias),Inf))
# Increasing arithmetic precision cannot recover information absent from samples.
=#

# ACTIVITY 5: Circular Convolution and Zero Padding.
# An FFT computes circular convolution at the chosen transform length.
# For ordinary convolution, pad to N >= length(f)+length(g)-1; here choose N=8.
#=
f = [1.0,2.0,3.0]
g = [1.0,-1.0,2.0]
linear = linear_convolution_fft(f,g)
expected = [1.0,1.0,3.0,1.0,6.0]
fp = vcat(f,0.0); gp = vcat(g,0.0)
wrapped = circular_convolution_fft(fp,gp)
println("The linear convolution has 3+3-1=5 entries. Zero padding selects an 8-point FFT.")
println((linear=real.(linear),error=norm(linear-expected,Inf)))
println("A 4-point circular convolution wraps coefficient 6 from index 4 into index 0:")
println(real.(wrapped)) # [7,1,3,1]
ordinary = plot(0:4,expected;seriestype=:sticks,markershape=:circle,linewidth=2,
    label="Exact linear convolution",xlabel="coefficient index",ylabel="coefficient",
    title="Padding to N=8 preserves all 5 terms",legend=:topright,ylims=(-0.5,8))
scatter!(ordinary,0:4,real.(linear);label="FFT result",markershape=:diamond,markersize=5)
circular = plot(0:3,real.(wrapped);seriestype=:sticks,markershape=:circle,linewidth=2,
    label="4-point circular convolution",xlabel="coefficient index",ylabel="coefficient",
    title="N=4 wraps the last term to index 0",legend=:topright,ylims=(-0.5,8))
fig = plot(ordinary,circular;layout=(1,2),size=(1450,520),guidefontsize=17,
    tickfontsize=13,titlefontsize=18,legendfontsize=10,left_margin=13Plots.mm,
    bottom_margin=12Plots.mm,right_margin=8Plots.mm,top_margin=6Plots.mm)
display(fig)
# Optional export: savefig(fig,joinpath(lecture12_figure_dir,"activity5.pdf"))
=#

# ACTIVITY 6: A Fourier Multiplier, the Linear Operation Inside a Spectral Layer.
# Prescribed weights retain |k|<=8. There is no model training in this example.
# Symmetric real weights preserve the conjugate symmetry of a real signal's DFT.
#=
N = 128
t = collect(0:N-1)./N
target = sin.(2pi*3 .* t)+0.4cos.(2pi*7 .* t)
a = target+0.25sin.(2pi*23 .* t)
weights = [min(k,N-k)<=8 ? 1.0 : 0.0 for k in 0:N-1]
c = fft_radix2(a)
filtered_complex = ifft_radix2(weights.*c)
filtered = real.(filtered_complex)
kernel = ifft_radix2(weights)
via_convolution = circular_convolution_fft(kernel,a)
println("Retain frequencies |k|<=8: remove the 23-cycle component, keep the 3- and 7-cycle components.")
println((target_error=norm(filtered-target,Inf),
         convolution_identity_error=norm(filtered_complex-via_convolution,Inf),
         imaginary_roundoff=norm(imag.(filtered_complex),Inf)))
signals = plot(t,a;label="Input: frequencies 3, 7 and 23",linewidth=1.5,
    xlabel="t",ylabel="signal",title="A prescribed spectral filter",legend=:bottomleft)
plot!(signals,t,target;label="Target: frequencies 3 and 7",linestyle=:dash,linewidth=2)
plot!(signals,t,filtered;label="FFT -> weights -> inverse FFT",linewidth=2)
response = plot(0:N÷2,weights[1:N÷2+1];seriestype=:steppost,
    label="Multiplier R_k",linewidth=2,xlabel="nonnegative frequency k",
    ylabel="weight r_k",title="Keep low frequencies",xlims=(0,32),ylims=(-0.1,1.15),legend=false)
fig = plot(signals,response;layout=(1,2),size=(1450,520),guidefontsize=17,
    tickfontsize=13,titlefontsize=18,legendfontsize=10,left_margin=13Plots.mm,
    bottom_margin=12Plots.mm,right_margin=8Plots.mm,top_margin=6Plots.mm)
display(fig)
# Optional export: savefig(fig,joinpath(lecture12_figure_dir,"activity6.pdf"))
# An FNO layer learns its Fourier multipliers from data and combines them with
# channel mixing and a nonlinear activation. This block isolates its linear part.
=#
