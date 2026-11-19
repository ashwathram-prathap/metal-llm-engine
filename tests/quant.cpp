#include "engine/quant.hpp"
#include "engine/safetensors.hpp"
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <random>
using namespace engine;
namespace {
std::size_t checks = 0;
void check(bool result) { ++checks; if (!result) throw std::runtime_error("quantization check failed"); }
template<class F> void rejects(F f) { bool threw = false; try { f(); } catch (const std::exception&) { threw = true; } check(threw); }
void file(const std::filesystem::path& p, const nlohmann::json& header, std::span<const std::byte> payload) {
    const auto text = header.dump(); const std::uint64_t n = text.size();
    std::ofstream out(p, std::ios::binary); out.write(reinterpret_cast<const char*>(&n), 8); out << text;
    out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
}
}
int main() {
    try {
        for (std::uint32_t i = 0; i < 65536; ++i) {
            const auto h = static_cast<std::uint16_t>(i); const auto f = half_to_float(h);
            if (std::isnan(f)) check(std::isnan(half_to_float(float_to_half(f))));
            else check(float_to_half(f) == h);
        }
        check(half_to_float(1) == std::ldexp(1.F, -24));
        check(float_to_half(1.F + std::ldexp(1.F, -11)) == 0x3c00);
        check(float_to_half(1.F + 3 * std::ldexp(1.F, -11)) == 0x3c02);
        check(float_to_half(65504.F) == 0x7bff);
        check(std::isinf(half_to_float(float_to_half(1e10F))));
        std::vector<float> values(32); for (std::size_t i = 0; i < 32; ++i) values[i] = static_cast<float>(i % 16) - 8;
        std::vector<std::byte> packed(18); quantize_q4_row(values, packed);
        check(std::to_integer<unsigned>(packed[0]) == 0 && std::to_integer<unsigned>(packed[1]) == 0x3c);
        for (std::size_t i = 0; i < 16; ++i) check(std::to_integer<unsigned>(packed[i + 2]) == i * 17);
        for (std::size_t i = 0; i < 32; ++i) check(q4_value(packed.data(), i, 32) == values[i]);
        std::mt19937 rng(2026);
        for (std::size_t width : {1U, 31U, 32U, 33U, 896U, 18944U}) {
            std::vector<float> row(width);
            for (auto& x : row) x = (static_cast<float>(rng() % 2001) - 1000.F) / 1000.F;
            std::vector<std::byte> bytes(q4_row_bytes(width)); quantize_q4_row(row, bytes);
            for (std::size_t start = 0; start < width; start += 32) {
                float endpoint = 0;
                for (std::size_t i = start; i < std::min(width, start + 32); ++i)
                    if (std::abs(row[i]) > std::abs(endpoint)) endpoint = row[i];
                const float d = endpoint / -8.F, stored = half_to_float(float_to_half(d));
                for (std::size_t i = start; i < std::min(width, start + 32); ++i)
                    check(std::abs(q4_value(bytes.data(), i, width) - row[i]) <= std::abs(d) + 8 * std::abs(stored - d) + 1e-6F);
            }
        }
        for (float v : {0.F, 1e-40F, -1e-40F, 1e-8F}) {
            std::fill(values.begin(), values.end(), v); quantize_q4_row(values, packed);
            for (std::size_t i = 0; i < 32; ++i) check(std::isfinite(q4_value(packed.data(), i, 32)));
        }
        values[0] = INFINITY; rejects([&]{quantize_q4_row(values, packed);});
        values[0] = std::numeric_limits<float>::quiet_NaN(); rejects([&]{quantize_q4_row(values, packed);});
        values[0] = 1e20F; rejects([&]{quantize_q4_row(values, packed);});
        rejects([&]{quantize_q4_row({}, packed);});
        rejects([&]{quantize_q4_row(std::span(values).first(1), {});});
        rejects([&]{(void)q4_row_bytes(std::numeric_limits<std::size_t>::max());});
        const auto directory = std::filesystem::temp_directory_path() / ("quant-tests-" + std::to_string(rng()));
        std::filesystem::create_directory(directory);
        struct Cleanup { std::filesystem::path p; ~Cleanup() { std::error_code e; std::filesystem::remove_all(p, e); } } cleanup{directory};
        const auto path = directory / "test.safetensors";
        using nlohmann::json;
        std::vector<std::uint16_t> halves{0x0001, 0x3c00, 0xbc00, 0x7bff};
        const json h{{"x", {{"dtype", "F16"}, {"shape", {2,2}}, {"data_offsets", {0,8}}}}};
        file(path, h, std::as_bytes(std::span(halves)));
        { SafeTensors tensors(path); check(tensors.at("x").values.storage() == WeightStorage::f16);
          for (std::size_t i = 0; i < halves.size(); ++i) check(tensors.at("x").values[i] == half_to_float(halves[i])); }
        std::fill(values.begin(), values.end(), 1.F); quantize_q4_row(values, packed);
        const json q{{"__metadata__", {{"llm_engine_quantization", "q4_0_v1"}, {"llm_engine_q4_columns", "{\"x\":32}"}}},
                     {"x", {{"dtype", "U8"}, {"shape", {1,1,18}}, {"data_offsets", {0,18}}}}};
        file(path, q, packed);
        { SafeTensors tensors(path); check(tensors.at("x").shape == std::vector<std::size_t>({1,32}));
          for (std::size_t i = 0; i < 32; ++i) check(tensors.at("x").values[i] == 1.F); }
        std::weak_ptr<std::vector<std::byte>> owner;
        { SafeTensors tensors(path, {}, [&](const std::string&, WeightStorage storage, std::size_t n) {
            check(storage == WeightStorage::q4_0); auto p = std::make_shared<std::vector<std::byte>>(n); owner = p;
            return PackedAllocation{p, *p}; }); check(!owner.expired()); check(tensors.at("x").values[31] == 1.F); }
        check(owner.expired());
        rejects([&]{SafeTensors t(path, {}, [](const std::string&, WeightStorage, std::size_t){return PackedAllocation{};});});
        for (auto bad : {json("{\"x\":0}"), json("{\"x\":33}"), json("{}")}) {
            auto broken = q; broken["__metadata__"]["llm_engine_q4_columns"] = bad; file(path, broken, packed);
            rejects([&]{SafeTensors t(path);});
        }
        std::cout << checks << " quantization checks passed\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
