#pragma once

#include "tao/Coincidence.hpp"
#include <array>
#include <cstdint>
#include <vector>

class TFile;

namespace tao {
// Aggregates only; never owns a 100M event tree. X/Y include both ROOT flows.
class CoincidenceMatrices {
public:
    static constexpr std::size_t bins=2400, cells=bins+2;
    CoincidenceMatrices();
    void add(const CoincidenceEvent& event);
    void write(TFile& file) const;
private:
    struct Moments {
        std::vector<std::uint64_t> count;
        std::vector<double> w,w2;
        explicit Moments(std::size_t n):count(n),w(n),w2(n) {}
        void add(std::size_t cell,double weight);
    };
    struct Stage {
        Moments matrix{cells*cells}, row{cells};
    };
    struct Sample {
        std::uint16_t x{};
        std::uint16_t y{};
        std::uint8_t flags{}; // bit0: InFV800, bit1: InFV650, bit2: PassAll
        double weight{};
    };
    std::vector<Sample> samples_;
    Moments generated_{cells}, cutflow_{7}, status_{5};
    // Compact diagnostic marginals with count/W/W2, including their own flows.
    Moments time_{202}, distance_{102}, delayed_{242}, radius_pre_{82}, radius_post_{82},
            radius_fine_pre_{802}, radius_fine_post_{802};
};
} // namespace tao
