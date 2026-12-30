#pragma once

#include "deltaf.hpp"
#include <cstdlib>
#include <cstdio>

#ifdef KOKKOS_ENABLE_CUDA
#include <cufft.h>
#else
#include <fftw3.h>
#endif

// Keep one Fourier half-plane of a complex transverse vector. For
// Bx + i By ~ exp[i(omega*t-k*z)], positive k corresponds to negative
// FFT indices. E/J have N+1 nodes, B has N centers. Their independent
// transforms leave the absorbing B ghosts alone.
namespace ow {
#ifdef KOKKOS_ENABLE_CUDA
using Z = cufftDoubleComplex;
KOKKOS_INLINE_FUNCTION double& real_part(Z& z) { return z.x; }
KOKKOS_INLINE_FUNCTION double& imag_part(Z& z) { return z.y; }

inline void check(cufftResult r) {
    if (r != CUFFT_SUCCESS) {
        std::fprintf(stderr, "cuFFT error %d\n", int(r));
        std::abort();
    }
}
#else
using Z = fftw_complex;
inline double& real_part(Z& z) { return z[0]; }
inline double& imag_part(Z& z) { return z[1]; }
#endif

struct Plan {
    const int n, batch;
    Z* data;
#ifdef KOKKOS_ENABLE_CUDA
    cufftHandle handle;
#else
    fftw_plan forward, backward;
#endif

    Plan(int length, int count) : n(length), batch(count) {
        if (n < 1 || batch < 1) Kokkos::abort("Invalid FFT shape");
#ifdef KOKKOS_ENABLE_CUDA
        data = static_cast<Z*>(Kokkos::kokkos_malloc<Kokkos::CudaSpace>(
            "Fourier scratch", sizeof(Z)*n*batch));
        check(cufftPlan1d(&handle, n, CUFFT_Z2Z, batch));
        // Kokkos kernels and cuFFT queue work on the same default stream.
        check(cufftSetStream(handle, Kokkos::Cuda().cuda_stream()));
#else
        data = fftw_alloc_complex(static_cast<size_t>(n)*batch);
        if (!data) Kokkos::abort("FFTW scratch allocation failed");
        // Each batch occupies n consecutive complex values, including for
        // odd node counts. Plan once and reuse the same in-place buffer.
        forward = fftw_plan_many_dft(1, &n, batch, data, nullptr, 1, n,
            data, nullptr, 1, n, FFTW_FORWARD, FFTW_ESTIMATE);
        backward = fftw_plan_many_dft(1, &n, batch, data, nullptr, 1, n,
            data, nullptr, 1, n, FFTW_BACKWARD, FFTW_ESTIMATE);
        if (!forward || !backward) Kokkos::abort("FFTW plan creation failed");
#endif
    }

    Plan(const Plan&) = delete;
    Plan& operator=(const Plan&) = delete;

    void project(int ksign) {
#ifdef KOKKOS_ENABLE_CUDA
        check(cufftExecZ2Z(handle, data, data, CUFFT_FORWARD));
#else
        Kokkos::fence();
        fftw_execute(forward);
#endif
        const int N = n;
        auto d = data;
        Kokkos::parallel_for("signed k projection", batch*N, KOKKOS_LAMBDA(int i) {
            const int m = i % N;
            // Drop DC and the even-length Nyquist bin. Both backends
            // use unnormalized transforms, so apply 1/N exactly once.
            const bool keep = ksign < 0 ? (m > 0 && m <= (N-1)/2) : (m > N/2);
            const double scale = keep ? 1.0/N : 0.0;
            real_part(d[i]) *= scale;
            imag_part(d[i]) *= scale;
        });
#ifdef KOKKOS_ENABLE_CUDA
        check(cufftExecZ2Z(handle, data, data, CUFFT_INVERSE));
#else
        Kokkos::fence();
        fftw_execute(backward);
#endif
    }

    ~Plan() {
        Kokkos::fence();
#ifdef KOKKOS_ENABLE_CUDA
        check(cufftDestroy(handle));
        Kokkos::kokkos_free<Kokkos::CudaSpace>(data);
#else
        fftw_destroy_plan(forward);
        fftw_destroy_plan(backward);
        fftw_free(data);
#endif
    }
};

struct Projector {
    Plan b, e, j;
    int sign;
    Projector(int nz, int dir) : b(nz, 1), e(nz+1, 1), j(nz+1, 2), sign(dir) {}

    void currents(field_array_t* fa) {
        auto F = fa->k_f_d;
        auto J = chorus_df::state->jf;
        const int n = j.n;
        auto buf = j.data;
        Kokkos::parallel_for("gather transverse currents", n, KOKKOS_LAMBDA(int i) {
            real_part(buf[i]) = J(i,0);
            imag_part(buf[i]) = J(i,1);
            real_part(buf[n+i]) = J(i,2);
            imag_part(buf[n+i]) = J(i,3);
        });
        j.project(sign);
        // Retain the raw hot moment for diagnostics. The cold current is
        // a dynamical variable and must be projected before the next step.
        Kokkos::parallel_for("retained current in Ampere", n, KOKKOS_LAMBDA(int i) {
            J(i,2) = real_part(buf[n+i]);
            J(i,3) = imag_part(buf[n+i]);
            const float x = real_part(buf[i]) + real_part(buf[n+i]);
            const float y = imag_part(buf[i]) + imag_part(buf[n+i]);
            for (int l=9*(i+1); l<9*(i+2); l++) {
                F(l,field_var::jfx) = x;
                F(l,field_var::jfy) = y;
            }
        });
    }

    void fields(field_array_t* fa) {
        auto F = fa->k_f_d;
        const int n = b.n;
        auto B = b.data;
        auto E = e.data;
        Kokkos::parallel_for("gather transverse fields", n+1, KOKKOS_LAMBDA(int j) {
            const int i = 9*(j+1)+4;
            real_part(E[j]) = F(i,field_var::ex);
            imag_part(E[j]) = F(i,field_var::ey);
            if (j<n) {
                real_part(B[j]) = F(i,field_var::cbx);
                imag_part(B[j]) = F(i,field_var::cby);
            }
        });
        b.project(sign);
        e.project(sign);
        Kokkos::parallel_for("retained fields before interpolation", n+1, KOKKOS_LAMBDA(int j) {
            for (int i=9*(j+1); i<9*(j+2); i++) {
                F(i,field_var::ex) = real_part(E[j]);
                F(i,field_var::ey) = imag_part(E[j]);
                if (j<n) {
                    F(i,field_var::cbx) = real_part(B[j]);
                    F(i,field_var::cby) = imag_part(B[j]);
                }
            }
        });
    }
};
} // namespace ow
