#include "engine/gpt2.hpp"
#include "engine/math.hpp"
#include "engine/safetensors.hpp"
#include "engine/tokenizer.hpp"
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <random>
#include <stdexcept>
#include <utility>

namespace {
using nlohmann::json;
int checks = 0;
void check(bool ok, const char* message) { ++checks; if (!ok) throw std::runtime_error(message); }
void near(float a, float b, float epsilon = 1e-5F) { check(std::isfinite(a) && std::abs(a - b) < epsilon, "numeric mismatch"); }
template<class F> void rejects(F f) { bool threw = false; try { f(); } catch (const std::exception&) { threw = true; } check(threw, "invalid input was accepted"); }
struct Scratch {
    std::filesystem::path path;
    Scratch() {
        std::random_device random;
        for (int attempt = 0; attempt < 10; ++attempt) {
            path = std::filesystem::temp_directory_path() / ("llm-tests-" + std::to_string(random()) + "-" + std::to_string(random()));
            if (std::filesystem::create_directory(path)) return;
        }
        throw std::runtime_error("cannot create test scratch directory");
    }
    ~Scratch() { std::error_code error; std::filesystem::remove_all(path, error); }
};
void write_tensor_file(const std::filesystem::path& path, std::string header, const std::vector<float>& data, bool aligned = true) {
    if (aligned) { while (header.size() % 8) header += ' '; }
    else { while (header.size() % 4 != 3) header += ' '; }
    const auto length = static_cast<std::uint64_t>(header.size());
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&length), sizeof(length));
    out << header;
    out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(float)));
}
void loader(const std::filesystem::path& dir) {
    const auto p = dir / "sample.safetensors";
    const json valid = {{"x", {{"dtype", "F32"}, {"shape", {2}}, {"data_offsets", {0, 8}}}}};
    write_tensor_file(p, valid.dump(), {2, -3});
    { engine::SafeTensors file(p); check(file.at("x").shape == std::vector<std::size_t>{2}, "shape"); near(file.at("x").values[1], -3); rejects([&] { (void)file.at("missing"); }); }
    write_tensor_file(p, valid.dump(), {2, -3}, false);
    { engine::SafeTensors file(p); near(file.at("x").values[0], 2); near(file.at("x").values[1], -3); }
    for (const auto& bad : std::vector<json>{
        {{"x", {{"dtype", "F16"}, {"shape", {2}}, {"data_offsets", {0, 8}}}}},
        {{"x", {{"dtype", "F32"}, {"shape", {-1}}, {"data_offsets", {0, 8}}}}},
        {{"x", {{"dtype", "F32"}, {"shape", {3}}, {"data_offsets", {0, 8}}}}},
        {{"x", {{"dtype", "F32"}, {"shape", {2}}, {"data_offsets", {0, 12}}}}},
        {{"x", {{"dtype", "F32"}, {"shape", {1}}, {"data_offsets", {4, 8}}}}},
        {{"x", {{"dtype", "F32"}, {"shape", {1}}, {"data_offsets", {8, 4}}}}},
        {{"x", {{"dtype", "F32"}, {"shape", {1}}, {"data_offsets", {1, 5}}}}},
        {{"x", {{"dtype", "F32"}, {"shape", {std::numeric_limits<std::uint64_t>::max(), 2}}, {"data_offsets", {0, 8}}}}}
    }) { write_tensor_file(p, bad.dump(), {2, -3}); rejects([&] { engine::SafeTensors file(p); }); }
    auto overlap = valid; overlap["y"] = valid["x"];
    write_tensor_file(p, overlap.dump(), {2, -3}); rejects([&] { engine::SafeTensors file(p); });
    int allocations = 0;
    const engine::TensorAllocator allocate = [&](const std::string&, std::size_t count) {
        ++allocations; auto values = std::make_shared<std::vector<float>>(count); return engine::TensorAllocation{values, *values}; };
    const engine::PackedAllocator packed = [&](const std::string&, engine::WeightStorage, std::size_t bytes) {
        ++allocations; auto values = std::make_shared<std::vector<std::byte>>(bytes); return engine::PackedAllocation{values, *values}; };
    for (const auto* dtype : {"F32", "F16"}) {
        const json tensor = {{"dtype", dtype}, {"shape", {dtype == std::string("F32") ? 2 : 4}}, {"data_offsets", {0, 8}}};
        write_tensor_file(p, json{{"x", tensor}}.dump(), {2, -3}); { engine::SafeTensors file(p, allocate, packed); }
        check(std::exchange(allocations, 0) == 1, "one allocation for one tensor");
        write_tensor_file(p, json{{"x", tensor}, {"y", tensor}}.dump(), {2, -3}); rejects([&] { engine::SafeTensors file(p, allocate, packed); });
        check(allocations == 0, "overlapping tensors rejected before allocation");
    }
    write_tensor_file(p, "{\"x\":{},\"x\":{}}", {}); rejects([&] { engine::SafeTensors file(p); });
    // JSON allows no raw NUL, and only spaces may pad the header.
    const std::string nul(1, '\0');
    for (const auto& tail : {nul, nul + "junk", nul + "{\"x\":1}", " " + nul + " ", nul + nul + nul}) {
        write_tensor_file(p, valid.dump() + tail, {2, -3}); rejects([&] { engine::SafeTensors file(p); });
    }
    write_tensor_file(p, R"({"__metadata__":{"note":"\u0000"},)" + valid.dump().substr(1) + "   ", {2, -3});
    { engine::SafeTensors file(p); near(file.at("x").values[1], -3); } // An escaped NUL is legal.
    // Names repeat at any depth and after unescaping, but may recur in separate objects.
    for (const auto* repeated : {R"({"x":{"a":1,"a":2}})", R"({"x":{"y":[{"a":1},{"b":{},"b":1}]}})", R"({"\u0078":{},"x":{}})", R"({"":1,"":1})"}) {
        write_tensor_file(p, repeated, {});
        try { engine::SafeTensors file(p); check(false, "duplicate name accepted"); }
        catch (const std::exception& e) { check(std::string(e.what()).find("duplicate") != std::string::npos, "duplicate name reported"); }
    }
    write_tensor_file(p, R"({"x":{"dtype":"F32","shape":[2],"data_offsets":[0,8],"more":[{"x":1},{"x":{"x":2}}]}})", {2, -3});
    { engine::SafeTensors file(p); near(file.at("x").values[1], -3); }
    // Load time must grow with the header, not its square, so compare it with one plain parse.
    json many = json::object();
    for (int i = 0; i < 50'000; ++i) many["t" + std::to_string(i)] = {{"dtype", "F32"}, {"shape", {0}}, {"data_offsets", {0, 0}}};
    const auto header = many.dump();
    write_tensor_file(p, header, {});
    const auto seconds = [](auto f) {
        const auto start = std::chrono::steady_clock::now(); f();
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    };
    const auto parse = seconds([&] { check(json::parse(header).size() == 50'000, "many names"); });
    const auto load = seconds([&] { engine::SafeTensors file(p); check(file.tensors().size() == 50'000, "many tensors"); });
    check(load < 30 * parse, "header load time grows too fast");
    // Nesting is limited by the header size, not by the stack.
    for (const auto& [open, close] : {std::pair<std::string, std::string>{"[", "]"}, {"{\"a\":", "}"}}) {
        std::string nested = "{\"__metadata__\":{\"a\":";
        for (int i = 0; i < 200'000; ++i) nested += open;
        nested += "\"\"";
        for (int i = 0; i < 200'000; ++i) nested += close;
        write_tensor_file(p, nested + "}}", {}); rejects([&] { engine::SafeTensors file(p); });
    }
    write_tensor_file(p, valid.dump(), {2, -3, 4}); rejects([&] { engine::SafeTensors file(p); });
    std::ofstream(p, std::ios::binary) << "short"; rejects([&] { engine::SafeTensors file(p); });
    { std::ofstream out(p, std::ios::binary); std::uint64_t huge = 100'000'001; out.write(reinterpret_cast<char*>(&huge), 8); }
    rejects([&] { engine::SafeTensors file(p); });
    write_tensor_file(p, json{{"scalar", {{"dtype", "F32"}, {"shape", json::array()}, {"data_offsets", {0, 4}}}},
        {"empty", {{"dtype", "F32"}, {"shape", {0}}, {"data_offsets", {4, 4}}}}}.dump(), {7});
    engine::SafeTensors file(p); near(file.at("scalar").values[0], 7); check(file.at("empty").values.empty(), "empty tensor");
}
void math_tests() {
    const std::vector<float> x{1, 2, 3, 4}, w{1, 2, 3, 4, 5, 6}, b{1, -1, 2};
    const auto y = engine::math::linear(x, 2, 2, w, 3, b);
    const std::vector<float> expected{10, 11, 17, 20, 25, 35};
    for (std::size_t i = 0; i < y.size(); ++i) near(y[i], expected[i]);
    const std::vector<float> cancellation{1e8F, 1, -1e8F}, unit_weights(3, 1), zero_bias(1, 0);
    near(engine::math::linear(cancellation, 1, 3, unit_weights, 1, zero_bias)[0], 1);
    rejects([&] { (void)engine::math::linear(x, 2, 3, w, 3, b); });
    const std::vector<float> input{1, 2, 3, 5, 5, 5}, ones(3, 1), zeros(3, 0);
    const auto norm = engine::math::layer_norm(input, 3, ones, zeros, 1e-5F);
    near(norm[0], -1.0F / std::sqrt(2.0F / 3 + 1e-5F)); near(norm[1], 0); near(norm[2], -norm[0]);
    for (std::size_t i = 3; i < 6; ++i) near(norm[i], 0);
    rejects([&] { (void)engine::math::layer_norm(input, 3, ones, zeros, std::numeric_limits<float>::infinity()); });
    std::vector<float> probabilities{1000, 1001, 999}; engine::math::softmax(probabilities);
    near(probabilities[0], 0.24472847F); near(probabilities[1], 0.66524096F); near(probabilities[2], 0.09003057F);
    rejects([] { engine::math::softmax({}); });
    std::vector<float> activations{-1, 0, 1}; engine::math::gelu(activations);
    near(activations[0], -0.158808F); near(activations[1], 0); near(activations[2], 0.841192F);
    std::vector<float> qkv{0, 0, 0, 0, 2, 4, 0, 0, 0, 0, 6, 8};
    auto attention = engine::math::causal_attention(qkv, 2, 2, 1);
    near(attention[0], 2); near(attention[1], 4); near(attention[2], 4); near(attention[3], 6);
    qkv[10] = 900; attention = engine::math::causal_attention(qkv, 2, 2, 2);
    near(attention[0], 2); near(attention[1], 4); near(attention[2], 451); near(attention[3], 6);
    const std::vector<float> nonuniform{1, 2, 3, 4, 5, 6, 2, -1, 1, -2, 7, 8};
    const auto weighted = engine::math::causal_attention(nonuniform, 2, 2, 2);
    const float p = 1 / (1 + std::exp(-4.0F)), q = 1 / (1 + std::exp(6.0F));
    near(weighted[0], 5); near(weighted[1], 6);
    near(weighted[2], 5 * p + 7 * (1 - p)); near(weighted[3], 6 * q + 8 * (1 - q));
    rejects([&] { (void)engine::math::causal_attention(qkv, 2, 2, 3); });
    std::vector<float> logits{2, 4, 4, -1}; check(engine::greedy(logits) == 1, "argmax tie rule");
    logits[0] = std::numeric_limits<float>::quiet_NaN(); rejects([&] { (void)engine::greedy(logits); });
    rejects([] { (void)engine::greedy({}); });
    std::vector<float> residual{2, -3}; const std::vector<float> addition{1, 4};
    engine::math::add_in_place(residual, addition); near(residual[0], 3); near(residual[1], 1);
    rejects([&] { engine::math::add_in_place(residual, {}); });
}
std::string byte_symbol(unsigned b, unsigned& next) {
    const unsigned cp = ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174) ? b : next++;
    if (cp < 128) return std::string(1, static_cast<char>(cp));
    return {static_cast<char>(0xc0 | (cp >> 6)), static_cast<char>(0x80 | (cp & 63))};
}
void tokenizer_tests(const std::filesystem::path& dir) {
    json vocab = json::object(); unsigned next = 256;
    for (unsigned b = 0; b < 256; ++b) vocab[byte_symbol(b, next)] = b;
    vocab["ab"] = 256; vocab["bc"] = 257; vocab["abc"] = 258; vocab["aa"] = 259; vocab["aaaa"] = 260; vocab["<|endoftext|>"] = 261;
    std::ofstream(dir / "vocab.json") << vocab.dump();
    std::ofstream(dir / "merges.txt") << "#version: 0.2\na b\nb c\nab c\na a\naa aa\n";
    engine::Tokenizer t(dir);
    check(t.encode("abc") == std::vector<int>{258}, "ranked merge order");
    check(t.encode("aaaaa") == std::vector<int>({260, 97}), "overlapping repeated merges");
    check(t.encode("<|endoftext|>") == std::vector<int>{261}, "special token");
    check(t.encode("").empty(), "empty tokenizer input");
    for (const std::string& text : std::vector<std::string>{"a b", "café 日本語 👋", "\t\n abc  ", "abc<|endoftext|>aaaaa", "I'm WE'RE", std::string("a\0b", 3)})
        check(t.decode(t.encode(text)) == text, "UTF-8 byte roundtrip");
    rejects([&] { (void)t.encode(std::string("\xff", 1)); });
    const int bad[] = {-1}; rejects([&] { (void)t.decode(bad); });
    vocab["ab"] = 4'294'967'552ULL;
    std::ofstream(dir / "vocab.json") << vocab.dump();
    rejects([&] { engine::Tokenizer invalid(dir); });
}
void model_tests(const std::filesystem::path& dir) {
    json config{{"model_type", "gpt2"}, {"activation_function", "gelu_new"}, {"n_embd", 4}, {"n_layer", 1},
        {"n_head", 2}, {"n_positions", 4}, {"vocab_size", 3}, {"layer_norm_epsilon", 1e-5}};
    std::ofstream(dir / "config.json") << config.dump();
    json header; std::vector<float> data;
    auto tensor = [&](const std::string& name, std::vector<int> shape, std::vector<float> values) {
        const auto begin = data.size() * 4; data.insert(data.end(), values.begin(), values.end());
        header[name] = {{"dtype", "F32"}, {"shape", shape}, {"data_offsets", {begin, data.size() * 4}}};
    };
    tensor("wte.weight", {3, 4}, {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0});
    tensor("wpe.weight", {4, 4}, std::vector<float>(16));
    for (const auto* name : {"ln_f", "h.0.ln_1", "h.0.ln_2"}) {
        tensor(std::string(name) + ".weight", {4}, std::vector<float>(4, 1));
        tensor(std::string(name) + ".bias", {4}, std::vector<float>(4));
    }
    for (const auto& [name, in, out] : std::vector<std::tuple<std::string, int, int>>{
        {"attn.c_attn", 4, 12}, {"attn.c_proj", 4, 4}, {"mlp.c_fc", 4, 16}, {"mlp.c_proj", 16, 4}}) {
        tensor("h.0." + name + ".weight", {in, out}, std::vector<float>(static_cast<std::size_t>(in * out)));
        tensor("h.0." + name + ".bias", {out}, std::vector<float>(static_cast<std::size_t>(out)));
    }
    write_tensor_file(dir / "model.safetensors", header.dump(), data);
    engine::GPT2 model(dir); const int ids[] = {0, 1};
    const auto output = model.logits(ids, true);
    const float hi = 0.75F / std::sqrt(0.1875F + 1e-5F), lo = -0.25F / std::sqrt(0.1875F + 1e-5F);
    near(output[0], hi); near(output[1], lo); near(output[2], lo); near(output[3], lo); near(output[4], hi); near(output[5], lo);
    const auto last = model.logits(ids); for (std::size_t i = 0; i < 3; ++i) near(last[i], output[3 + i]);
    rejects([&] { (void)model.logits({}); });
    const int bad[] = {3}; rejects([&] { (void)model.logits(bad); });
    const int long_ids[] = {0, 0, 0, 0, 0}; rejects([&] { (void)model.logits(long_ids); });
    const int full[] = {0, 0, 0, 0}; check(model.logits(full).size() == 3, "full context accepted");
    config["add_cross_attention"] = true; std::ofstream(dir / "config.json") << config.dump();
    rejects([&] { engine::GPT2 invalid(dir); });
    config.erase("add_cross_attention");
    config["n_head"] = 3; std::ofstream(dir / "config.json") << config.dump();
    rejects([&] { engine::GPT2 invalid(dir); });
}
}
int main() {
    try {
        Scratch scratch; loader(scratch.path); math_tests(); tokenizer_tests(scratch.path); model_tests(scratch.path);
        std::cout << checks << " component checks passed\n";
    } catch (const std::exception& e) { std::cerr << "FAIL after " << checks << " checks: " << e.what() << '\n'; return 1; }
}
