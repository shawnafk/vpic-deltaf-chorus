#pragma once
#include <cmath>
#include <random>

namespace chorus_df {
// Specify the conversion to double and the order of the two polar samples.
// std::normal_distribution selects a different order on libc++ vs libstdc++.
inline double uniform(std::mt19937_64 &rng) {
    const double x = std::ldexp(static_cast<double>(rng()), -64);
    return x < 1.0 ? x : std::nextafter(1.0, 0.0);
}
class Gaussian {
    bool cached = false;
    double other = 0;
public:
    double operator()(std::mt19937_64 &rng) {
        if (cached) {
            cached = false;
            return other;
        }
        double x, y, s;
        do {
            x = 2*uniform(rng) - 1;
            y = 2*uniform(rng) - 1;
            s = x*x + y*y;
        } while (s >= 1 || s == 0);
        const double scale = std::sqrt(-2*std::log(s)/s);
        other = x*scale;
        cached = true;
        return y*scale;
    }
};
}
