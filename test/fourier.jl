@testset "Lecture 12 DFT, radix-2 FFT and convolution" begin
    rng = MersenneTwister(1212)
    for N in (1,2,4,8,16,32), real_data in (true,false)
        a = real_data ? randn(rng,N) : randn(rng,N)+im*randn(rng,N)
        before = copy(a)
        reference = [sum(a[j+1]*exp(-2pi*im*k*j/N) for j in 0:N-1) for k in 0:N-1]
        direct,fast = dft_direct(a),fft_radix2(a)
        @test direct ≈ reference atol=2e-11
        @test fast ≈ reference atol=2e-11
        @test idft_direct(direct) ≈ a atol=2e-12
        @test ifft_radix2(fast) ≈ a atol=2e-12
        @test sum(abs2,fast) ≈ N*sum(abs2,a) atol=2e-10
        @test a == before
        if real_data
            @test all(isapprox(fast[N-k+1],conj(fast[k+1]);atol=1e-12) for k in 1:N-1)
        end
    end
    for N in (3,5,7)
        a = randn(rng,N)
        @test idft_direct(dft_direct(a)) ≈ a atol=1e-12
        @test_throws ArgumentError fft_radix2(a)
    end
    @test fft_radix2([1,2,0,1]) ≈ [4,1-im,-2,1+im]
    @test fft_radix2(ones(8)) ≈ [8;zeros(7)] atol=1e-12
    @test fft_radix2([1;zeros(7)]) ≈ ones(8)
    @test_throws ArgumentError dft_direct(Float64[])
    @test_throws ArgumentError fft_radix2(Float64[])
    @test_throws ArgumentError fft_radix2([1,Inf])
    @test_throws ArgumentError dft_direct([NaN])
    @test_throws DimensionMismatch circular_convolution_fft(ones(4),ones(8))
    @test_throws ArgumentError linear_convolution_fft(Float64[],[1.0])

    for r in (1,2,3,5), s in (1,2,4)
        f,g = randn(rng,r),randn(rng,s)
        exact = [sum(f[j+1]*g[ell-j+1] for j in 0:r-1 if 0<=ell-j<s)
                 for ell in 0:r+s-2]
        @test linear_convolution_fft(f,g) ≈ exact atol=2e-12
    end
    @test linear_convolution_fft([1,2,3],[1,-1,2]) ≈ [1,1,3,1,6] atol=1e-12
    @test circular_convolution_fft([1,2,3,0],[1,-1,2,0]) ≈ [7,1,3,1] atol=1e-12

    # A prescribed multiplier must agree with convolution by its inverse DFT.
    N = 32
    a = randn(rng,N)
    weights = [min(k,N-k)<=4 ? 1.0 : 0.0 for k in 0:N-1]
    filtered = ifft_radix2(weights.*fft_radix2(a))
    @test filtered ≈ circular_convolution_fft(ifft_radix2(weights),a) atol=1e-12
    @test norm(imag.(filtered),Inf) < 1e-12
end

@testset "Lecture 13 trigonometric interpolation" begin
    rng = MersenneTwister(1313)
    for N in (1,2,3,4,5,8,9)
        a = randn(rng,N)
        nodes = 2pi.*collect(0:N-1)./N
        c = dft_direct(a)
        @test trig_value.(Ref(c),nodes) ≈ a atol=3e-12
        values = trig_value.(Ref(c),range(0.,2pi,length=31))
        @test maximum(abs.(imag.(values))) < 3e-12
    end
    f4(x) = 1+0.5cos(x)+0.5sin(x)-0.5cos(2x)
    signal(x) = f4(x)+0.5sin(4x)
    grid = range(0.,2pi,length=81)
    c4 = dft_direct([1.,2.,0.,1.])
    @test trig_value.(Ref(c4),grid) ≈ f4.(grid) atol=3e-12
    nodes9 = 2pi.*collect(0:8)./9
    @test trig_value.(Ref(dft_direct(signal.(nodes9))),grid) ≈ signal.(grid) atol=3e-12
    # The even-N endpoint mode is a single cosine, not two equal exponential terms.
    @test trig_value(dft_direct([1.,-1.,1.,-1.]),pi/4) ≈ 0 atol=1e-12
    @test trig_value(dft_direct([1.,-1.,1.,-1.]),pi/2) ≈ -1 atol=1e-12
    @test_throws ArgumentError trig_value(ComplexF64[],0.)
    @test_throws ArgumentError trig_value([1.,NaN],0.)
    @test_throws ArgumentError trig_value([1.],Inf)
end
