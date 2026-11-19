#include "engine/metal/ops.hpp"
#include "engine/math.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <random>
using namespace engine;
using nlohmann::json;
int main(int argc, char** argv) {
    json report{{"passed", false}, {"atol", 1e-4}, {"rtol", 1e-5}, {"cases", json::array()}};
    try {
        metal::Runtime runtime; report["device"] = runtime.name();
        auto compare = [&](const std::string& name, std::span<const float> got, std::span<const float> expected, bool exact = false) {
            if (got.size() != expected.size()) throw std::runtime_error("packed comparison shape mismatch");
            double error = 0, fraction = 0; std::size_t violations = 0;
            for (std::size_t i = 0; i < got.size(); ++i) {
                const double diff = std::abs(static_cast<double>(got[i]) - expected[i]);
                const double bound = exact ? 0 : 1e-4 + 1e-5 * std::abs(expected[i]);
                error = std::max(error, diff); if (bound > 0) fraction = std::max(fraction, diff / bound);
                if (!std::isfinite(got[i]) || diff > bound) ++violations;
            }
            report["cases"].push_back({{"name", name}, {"values", got.size()}, {"max_abs_error", error},
                {"max_tolerance_fraction", fraction}, {"violations", violations}, {"exact", exact}});
            if (violations) throw std::runtime_error(name + " mismatch");
        };
        std::mt19937 random(19);
        for (auto format : {WeightStorage::f16, WeightStorage::q4_0})
        for (std::size_t width : {1U,31U,32U,33U,896U,3584U,18944U}) {
            constexpr std::size_t out = 37;
            const auto row_bytes = format == WeightStorage::f16 ? width * 2 : q4_row_bytes(width);
            std::vector<std::byte> raw(out * row_bytes);
            std::vector<float> row(width), decoded(out * width);
            for (std::size_t r = 0; r < out; ++r) {
                for (float& v : row) v = (static_cast<float>(random() % 2001) / 1000.F - 1) * .1F;
                if (r == 0) std::fill(row.begin(), row.end(), 0.F);
                if (r == 1) for (std::size_t i = 0; i < width; ++i) row[i] = half_to_float(static_cast<std::uint16_t>(i % 1024));
                if (format == WeightStorage::q4_0) quantize_q4_row(row, std::span(raw).subspan(r * row_bytes, row_bytes));
                else for (std::size_t i = 0; i < width; ++i) { const auto h = float_to_half(row[i]); std::memcpy(raw.data() + r * row_bytes + 2 * i, &h, 2); }
            }
            FloatView view(raw.data(), out * width, format, width);
            for (std::size_t i = 0; i < decoded.size(); ++i) decoded[i] = view[i];
            auto weights = runtime.buffer((raw.size() + 3) / 4);
            std::memcpy(weights.host().data(), raw.data(), raw.size());
            const std::vector<int> ids{0,1,36}; auto id_buffer = runtime.buffer(ids.size()), gathered = runtime.buffer(ids.size() * width);
            std::memcpy(id_buffer.host().data(), ids.data(), ids.size() * sizeof(int));
            { metal::Batch b(runtime); metal::embedding(b, weights, id_buffer, gathered, ids.size(), width, format); b.finish(); }
            std::vector<float> expected;
            for (int id : ids) expected.insert(expected.end(), decoded.begin() + id * static_cast<std::ptrdiff_t>(width), decoded.begin() + (id + 1) * static_cast<std::ptrdiff_t>(width));
            compare(std::string(storage_name(format)) + "-embedding-" + std::to_string(width), gathered.host(), expected, true);
            for (std::size_t rows : {1U,3U,17U}) {
                std::vector<float> x(rows * width), bias(out);
                for (float& v : x) v = (static_cast<float>(random() % 2001) / 1000.F - 1);
                for (float& v : bias) v = .125F;
                auto bx = runtime.upload(x), bb = runtime.upload(bias), by = runtime.buffer(rows * out);
                for (bool has_bias : {false,true}) {
                    { metal::Batch b(runtime); metal::linear(b, bx, weights, has_bias ? &bb : nullptr, by, rows, width, out, 0, format); b.finish(); }
                    compare(std::string(storage_name(format)) + "-linear-" + std::to_string(rows) + "x" + std::to_string(width) + (has_bias ? "-bias" : ""),
                        by.host(), math::linear_transposed(x, rows, width, decoded, out, has_bias ? FloatView(bias) : FloatView(nullptr,0)));
                }
                { metal::Batch b(runtime); metal::linear(b, bx, weights, nullptr, by, 1, width, out, (rows - 1) * width, format); b.finish(); }
                compare("packed-last-row-offset", by.host().first(out), math::linear_transposed(std::span(x).last(width), 1, width, decoded, out));
            }
        }
        // Keep the original fixtures and RNG stream above unchanged. Exercise
        // complete-block tails, output-row pairs and unaligned input offsets in
        // the new vector path, including guard values beyond the output.
        std::mt19937 block_random(20261119);
        for (std::size_t width : {32U,64U,96U,128U,3584U,18944U})
        for (std::size_t out : {1U,2U,3U,7U,8U,9U,17U}) {
            std::vector<std::byte> raw(out * q4_row_bytes(width));
            std::vector<float> row(width), decoded(out * width), input(width + 1), bias(out);
            for (std::size_t r = 0; r < out; ++r) {
                for (float& v : row) v = (static_cast<float>(block_random() % 2001) / 1000.F - 1) * .1F;
                if (r == 0) for (std::size_t i = 0; i < width; ++i)
                    row[i] = half_to_float(static_cast<std::uint16_t>(i % 1024));
                quantize_q4_row(row, std::span(raw).subspan(r * q4_row_bytes(width), q4_row_bytes(width)));
            }
            FloatView view(raw.data(), out * width, WeightStorage::q4_0, width);
            for (std::size_t i = 0; i < decoded.size(); ++i) decoded[i] = view[i];
            for (float& v : input) v = static_cast<float>(block_random() % 2001) / 1000.F - 1;
            for (float& v : bias) v = -.125F;
            auto weights = runtime.buffer((raw.size() + 3) / 4);
            std::memcpy(weights.host().data(), raw.data(), raw.size());
            auto bx = runtime.upload(input), bb = runtime.upload(bias), by = runtime.buffer(out + 3);
            for (bool has_bias : {false,true}) {
                std::fill(by.host().begin(), by.host().end(), 12345.F);
                { metal::Batch b(runtime); metal::linear(b, bx, weights, has_bias ? &bb : nullptr, by,
                    1, width, out, 1, WeightStorage::q4_0); b.finish(); }
                const auto name = "q4-block-offset-1-" + std::to_string(width) + "x" + std::to_string(out) + (has_bias ? "-bias" : "");
                compare(name, by.host().first(out), math::linear_transposed(std::span(input).subspan(1), 1,
                    width, decoded, out, has_bias ? FloatView(bias) : FloatView(nullptr,0)));
                const std::vector<float> guards(3, 12345.F);
                compare(name + "-guard", by.host().subspan(out), guards, true);
            }
        }
        report["passed"] = true;
    } catch (const std::exception& e) { report["error"] = e.what(); }
    if (argc == 2) { std::ofstream out(argv[1]); out << report.dump(2) << '\n'; if (!out) return 2; }
    std::cout << report.dump(2) << '\n'; return report["passed"].get<bool>() ? 0 : 1;
}
