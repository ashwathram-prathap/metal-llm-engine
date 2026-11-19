// Independent row-wise conversion. Source shards are processed one at a time;
// neither quantization nor FP16 conversion requires a full F32 large model.
#include "engine/qwen2.hpp"
#include "engine/quant.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <nlohmann/json.hpp>
#include <set>

using nlohmann::json;
namespace {
struct Plan { std::string name, shard; std::vector<std::size_t> shape; std::size_t count, bytes, offset; bool matrix; };
json read_header(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    std::uint64_t n = 0; input.read(reinterpret_cast<char*>(&n), 8);
    if (!input || !n || n > 100'000'000) throw std::runtime_error("invalid source header");
    std::string text(static_cast<std::size_t>(n), '\0'); input.read(text.data(), static_cast<std::streamsize>(n));
    if (!input) throw std::runtime_error("truncated source header");
    return json::parse(text);
}
std::size_t multiply(std::size_t a, std::size_t b) {
    if (b && a > std::numeric_limits<std::size_t>::max() / b) throw std::runtime_error("tensor size overflow");
    return a * b;
}
}
int main(int argc, char** argv) {
    try {
        if (argc != 4) throw std::invalid_argument("usage: llm_quantize SOURCE_DIR OUTPUT_DIR f16|q4_0");
        const std::filesystem::path source = argv[1], output = argv[2];
        const std::string mode = argv[3];
        if (mode != "f16" && mode != "q4_0") throw std::invalid_argument("format must be f16 or q4_0");
        const auto config = engine::read_qwen2_config(source / "config.json");
        const auto target = output / "model.safetensors", temporary = output / "model.safetensors.partial";
        if (std::filesystem::exists(target) || std::filesystem::exists(temporary)) throw std::runtime_error("output already exists; choose a fresh conversion directory");
        std::set<std::string> shards;
        json index;
        if (std::filesystem::exists(source / "model.safetensors")) shards.insert("model.safetensors");
        else {
            std::ifstream stream(source / "model.safetensors.index.json");
            if (!stream) throw std::runtime_error("missing safetensors file/index");
            index = json::parse(stream).at("weight_map");
            for (const auto& value : index) {
                const auto name = value.get<std::string>();
                if (name.empty() || std::filesystem::path(name).filename() != name || !name.ends_with(".safetensors"))
                    throw std::runtime_error("unsafe shard filename");
                shards.insert(name);
            }
        }
        std::vector<Plan> plans; std::set<std::string> names;
        std::size_t payload = 0, parameters = 0, matrix_parameters = 0;
        json header, columns = json::object();
        for (const auto& shard : shards) {
          const auto source_header = read_header(source / shard);
          for (const auto& [name, item] : source_header.items()) {
            if (name == "__metadata__") continue;
            if (!names.insert(name).second || (!index.is_null() && index.at(name) != shard)) throw std::runtime_error("duplicate/misindexed tensor");
            const auto dtype = item.at("dtype").get<std::string>();
            if (dtype != "F32" && dtype != "F16" && dtype != "BF16") throw std::runtime_error("conversion requires unquantized input");
            std::vector<std::size_t> shape;
            std::size_t count = 1;
            for (const auto& dimension : item.at("shape")) {
                if (!dimension.is_number_unsigned() || dimension.get<std::size_t>() == 0) throw std::runtime_error("invalid source dimension");
                const auto n = dimension.get<std::size_t>(); shape.push_back(n); count = multiply(count, n);
            }
            const bool matrix = shape.size() == 2;
            if (!matrix && shape.size() != 1) throw std::runtime_error("Qwen tensors must have rank one or two");
            const auto bytes = matrix ? (mode == "f16" ? multiply(count, 2) : multiply(shape[0], engine::q4_row_bytes(shape[1]))) : multiply(count, 4);
            if (payload > std::numeric_limits<std::size_t>::max() - bytes || parameters > std::numeric_limits<std::size_t>::max() - count)
                throw std::runtime_error("model size overflow");
            auto stored_shape = shape;
            const std::string stored_type = matrix ? (mode == "f16" ? "F16" : "U8") : "F32";
            if (matrix && mode == "q4_0") { stored_shape = {shape[0], (shape[1] + 31) / 32, 18}; columns[name] = shape[1]; }
            header[name] = {{"dtype", stored_type}, {"shape", stored_shape}, {"data_offsets", {payload, payload + bytes}}};
            plans.push_back({name, shard, shape, count, bytes, payload, matrix});
            payload += bytes; parameters += count; if (matrix) matrix_parameters += count;
        }
        }
        if (!index.is_null() && index.size() != plans.size()) throw std::runtime_error("incomplete shard index");
        header["__metadata__"] = {{"llm_engine_format", mode == "f16" ? "F16" : "Q4_0"}};
        if (mode == "q4_0") {
            header["__metadata__"]["llm_engine_quantization"] = "q4_0_v1";
            header["__metadata__"]["llm_engine_q4_columns"] = columns.dump();
        }
        auto text = header.dump(); text.append((8 - text.size() % 8) % 8, ' ');
        const std::uint64_t header_bytes = text.size();
        std::filesystem::create_directories(output);
        std::ofstream file(temporary, std::ios::binary);
        file.write(reinterpret_cast<const char*>(&header_bytes), 8); file << text;
        for (const auto& shard : shards) {
            engine::SafeTensors tensors(source / shard);
            for (const auto& p : plans) if (p.shard == shard) {
                const auto& tensor = tensors.at(p.name);
                if (tensor.shape != p.shape || tensor.values.size() != p.count) throw std::runtime_error("source shape changed");
                const auto width = p.matrix ? p.shape[1] : p.count, rows = p.matrix ? p.shape[0] : 1;
                std::vector<float> row(width);
                std::vector<std::byte> packed(p.bytes / rows);
                for (std::size_t r = 0; r < rows; ++r) {
                    for (std::size_t i = 0; i < width; ++i) {
                        row[i] = tensor.values[r * width + i];
                        if (!std::isfinite(row[i])) throw std::runtime_error("nonfinite source weight");
                    }
                    if (!p.matrix) std::memcpy(packed.data(), row.data(), p.bytes);
                    else if (mode == "q4_0") engine::quantize_q4_row(row, packed);
                    else for (std::size_t i = 0; i < width; ++i) {
                        const auto bits = engine::float_to_half(row[i]);
                        if (!std::isfinite(engine::half_to_float(bits))) throw std::runtime_error("weight exceeds FP16 range");
                        std::memcpy(packed.data() + i * 2, &bits, 2);
                    }
                    file.write(reinterpret_cast<const char*>(packed.data()), static_cast<std::streamsize>(packed.size()));
                    if (!file) throw std::runtime_error("cannot write converted weights");
                }
            }
            std::cerr << "Converted " << shard << '\n';
        }
        file.close(); if (!file) throw std::runtime_error("cannot finish converted weights");
        { engine::SafeTensors check(temporary); engine::validate_qwen2_weights(config, check); }
        for (const auto* name : {"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "LICENSE", "README.md"})
            if (std::filesystem::exists(source / name)) std::filesystem::copy_file(source / name, output / name, std::filesystem::copy_options::overwrite_existing);
        std::filesystem::rename(temporary, target);
        const json report{{"format", mode == "f16" ? "F16" : "Q4_0"}, {"format_version", 1}, {"source_directory", source.generic_string()},
            {"parameters", parameters}, {"matrix_parameters", matrix_parameters}, {"weight_payload_bytes", payload}, {"file_bytes", 8 + text.size() + payload},
            {"group_size", mode == "q4_0" ? json(32) : json(nullptr)}, {"scale_dtype", mode == "q4_0" ? "F16" : "none"},
            {"matrix_policy", "all rank-two weights, including embedding and untied output"}, {"other_tensors", "F32"},
            {"activation_and_cache_dtype", "F32"}, {"source_shards", shards}};
        std::ofstream(output / "quantization.json") << report.dump(2) << '\n';
        std::cout << report.dump(2) << '\n';
    } catch (const std::exception& error) { std::cerr << "error: " << error.what() << '\n'; return 1; }
}
