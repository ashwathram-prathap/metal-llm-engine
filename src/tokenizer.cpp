#include "engine/tokenizer.hpp"
#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>
#include <CoreFoundation/CoreFoundation.h>
#include <array>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>

namespace engine {
namespace {
std::string utf8(unsigned cp) {
    if (cp < 128) return std::string(1, static_cast<char>(cp));
    return {static_cast<char>(0xc0U | (cp >> 6U)), static_cast<char>(0x80U | (cp & 63U))};
}
std::string pair_key(const std::string& a, const std::string& b) { return a + '\0' + b; }
constexpr std::string_view special = "<|endoftext|>";
std::string normalize_nfc(std::string_view text) {
    // The pinned Qwen tokenizer specifies NFC. Use the OS Unicode implementation,
    // not a partial handwritten composition table; BPE remains independent.
    if (text.size() > static_cast<std::size_t>(std::numeric_limits<CFIndex>::max())) throw std::length_error("tokenizer input too large");
    const std::unique_ptr<std::remove_pointer_t<CFStringRef>, decltype(&CFRelease)> original(
        CFStringCreateWithBytes(nullptr, reinterpret_cast<const UInt8*>(text.data()),
            static_cast<CFIndex>(text.size()), kCFStringEncodingUTF8, false), CFRelease);
    if (!original) throw std::runtime_error("tokenizer: invalid UTF-8");
    const std::unique_ptr<std::remove_pointer_t<CFMutableStringRef>, decltype(&CFRelease)> normalized(
        CFStringCreateMutableCopy(nullptr, 0, original.get()), CFRelease);
    if (!normalized) throw std::bad_alloc();
    CFStringNormalize(normalized.get(), kCFStringNormalizationFormC);
    const auto range = CFRangeMake(0, CFStringGetLength(normalized.get()));
    CFIndex bytes = 0;
    CFStringGetBytes(normalized.get(), range, kCFStringEncodingUTF8, 0, false, nullptr, 0, &bytes);
    std::string result(static_cast<std::size_t>(bytes), '\0');
    CFStringGetBytes(normalized.get(), range, kCFStringEncodingUTF8, 0, false,
        reinterpret_cast<UInt8*>(result.data()), bytes, nullptr);
    // CoreFoundation drops one leading byte order mark; NFC never changes U+FEFF, so put it back.
    if (text.starts_with("\xef\xbb\xbf")) result.insert(0, "\xef\xbb\xbf");
    return result;
}
}
struct Tokenizer::Impl {
    std::array<std::string, 256> bytes;
    std::unordered_map<std::string, int> vocab;
    std::vector<std::string> decoded;
    std::unordered_map<std::string, std::size_t> ranks;
    std::unique_ptr<pcre2_code, decltype(&pcre2_code_free)> pattern{nullptr, pcre2_code_free};
    int eos_id;
    bool qwen = false;
    std::unordered_map<std::string, int> added;
    explicit Impl(const std::filesystem::path& dir) {
        std::unordered_map<std::string, char> reverse;
        unsigned next = 256;
        for (unsigned b = 0; b < 256; ++b) {
            const bool visible = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
            bytes[b] = utf8(visible ? b : next++);
            reverse.emplace(bytes[b], static_cast<char>(b));
        }
        std::ifstream input(dir / "vocab.json");
        if (!input) throw std::runtime_error("cannot open vocab.json");
        const auto json = nlohmann::json::parse(input);
        if (!json.is_object() || json.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw std::runtime_error("tokenizer: invalid vocabulary object");
        decoded.resize(json.size());
        std::vector<bool> seen(json.size());
        for (const auto& [word, value] : json.items()) {
            if (!value.is_number_integer() || value.get<std::int64_t>() < 0
                || value.get<std::uint64_t>() >= json.size())
                throw std::runtime_error("tokenizer: invalid vocabulary ID");
            const auto id = value.get<int>();
            if (id < 0 || static_cast<std::size_t>(id) >= decoded.size() || seen[static_cast<std::size_t>(id)])
                throw std::runtime_error("tokenizer: vocabulary IDs must be dense and unique");
            seen[static_cast<std::size_t>(id)] = true;
            vocab.emplace(word, id);
            if (word == special) { decoded[static_cast<std::size_t>(id)] = word; continue; }
            for (std::size_t pos = 0; pos < word.size();) {
                const auto length = static_cast<unsigned char>(word[pos]) < 128 ? 1U : 2U;
                decoded[static_cast<std::size_t>(id)] += reverse.at(word.substr(pos, length));
                pos += length;
            }
        }
        std::ifstream config_file(dir / "tokenizer_config.json");
        nlohmann::json config = config_file ? nlohmann::json::parse(config_file) : nlohmann::json::object();
        qwen = config.value("tokenizer_class", "") == "Qwen2Tokenizer";
        if (qwen) {
            for (const auto& [id_text, entry] : config.at("added_tokens_decoder").items()) {
                const auto id = std::stoul(id_text);
                if (id >= json.size() + config.at("added_tokens_decoder").size())
                    throw std::runtime_error("tokenizer: invalid added token ID");
                const auto word = entry.at("content").get<std::string>();
                if (entry.value("lstrip", false) || entry.value("rstrip", false) || entry.value("single_word", false)
                    || entry.value("normalized", false) || word.empty())
                    throw std::runtime_error("tokenizer: unsupported added token behavior");
                if (decoded.size() <= id) decoded.resize(id + 1);
                if (!decoded[id].empty() || !added.emplace(word, static_cast<int>(id)).second)
                    throw std::runtime_error("tokenizer: duplicate added token");
                decoded[id] = word;
            }
            for (const auto& word : decoded) if (word.empty()) throw std::runtime_error("tokenizer: sparse added tokens");
            eos_id = added.at(config.at("eos_token").get<std::string>());
        } else {
            eos_id = vocab.at(std::string(special));
            added.emplace(special, eos_id);
        }
        for (const auto& byte : bytes) if (!vocab.contains(byte)) throw std::runtime_error("tokenizer: missing byte token");
        std::ifstream merges(dir / "merges.txt");
        if (!merges) throw std::runtime_error("cannot open merges.txt");
        std::string line;
        if (!std::getline(merges, line)) throw std::runtime_error("tokenizer: empty merges file");
        if (!line.starts_with("#version:")) {
            if (!qwen) throw std::runtime_error("tokenizer: invalid merges header");
            merges.clear(); merges.seekg(0); // Qwen's pinned merges file has no header.
        }
        while (std::getline(merges, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            const auto space = line.find(' ');
            if (space == std::string::npos || line.find(' ', space + 1) != std::string::npos)
                throw std::runtime_error("tokenizer: invalid merge pair");
            const auto a = line.substr(0, space), b = line.substr(space + 1);
            if (!vocab.contains(a) || !vocab.contains(b) || !vocab.contains(a + b)
                || !ranks.emplace(pair_key(a, b), ranks.size()).second)
                throw std::runtime_error("tokenizer: invalid or duplicate merge");
        }
        // Regex only splits text; the byte alphabet and ranked BPE are our code.
        const auto* expression = qwen
            ? R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)"
            : R"('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+)";
        int error = 0;
        PCRE2_SIZE position = 0;
        pattern.reset(pcre2_compile(reinterpret_cast<PCRE2_SPTR>(expression), PCRE2_ZERO_TERMINATED,
            PCRE2_UTF | PCRE2_UCP, &error, &position, nullptr));
        if (!pattern) throw std::runtime_error("tokenizer: regex compilation failed");
    }
    void bpe(std::string_view piece, std::vector<int>& output) const {
        std::vector<std::string> symbols;
        for (char byte : piece) symbols.push_back(bytes[static_cast<unsigned char>(byte)]);
        while (symbols.size() > 1) {
            std::size_t best = std::numeric_limits<std::size_t>::max(), index = 0;
            for (std::size_t i = 0; i + 1 < symbols.size(); ++i) {
                const auto it = ranks.find(pair_key(symbols[i], symbols[i + 1]));
                if (it != ranks.end() && it->second < best) { best = it->second; index = i; }
            }
            if (best == std::numeric_limits<std::size_t>::max()) break;
            const auto left = symbols[index], right = symbols[index + 1];
            std::vector<std::string> merged;
            for (std::size_t i = 0; i < symbols.size();) {
                if (i + 1 < symbols.size() && symbols[i] == left && symbols[i + 1] == right) {
                    merged.push_back(left + right); i += 2;
                } else { merged.push_back(std::move(symbols[i])); ++i; }
            }
            symbols = std::move(merged);
        }
        for (const auto& word : symbols) output.push_back(vocab.at(word));
    }
    void ordinary(std::string_view text, std::vector<int>& result) const {
        std::unique_ptr<pcre2_match_data, decltype(&pcre2_match_data_free)> match(
            pcre2_match_data_create_from_pattern(pattern.get(), nullptr), pcre2_match_data_free);
        if (!match) throw std::bad_alloc();
        for (std::size_t offset = 0; offset < text.size();) {
            const int rc = pcre2_match(pattern.get(), reinterpret_cast<PCRE2_SPTR>(text.data()), text.size(),
                offset, PCRE2_ANCHORED, match.get(), nullptr);
            if (rc < 0) throw std::runtime_error("tokenizer: invalid UTF-8 or regex resource limit");
            const auto range = pcre2_get_ovector_pointer(match.get());
            if (range[0] != offset || range[1] <= offset) throw std::runtime_error("tokenizer: unmatched input");
            bpe(text.substr(offset, range[1] - offset), result);
            offset = range[1];
        }
    }
};
Tokenizer::Tokenizer(const std::filesystem::path& path) : impl_(std::make_unique<Impl>(path)) {}
Tokenizer::~Tokenizer() = default;
std::vector<int> Tokenizer::encode(std::string_view text, bool recognize_special) const {
    const std::string normalized = impl_->qwen ? normalize_nfc(text) : std::string();
    if (impl_->qwen) text = normalized;
    std::vector<int> result;
    if (!recognize_special) { impl_->ordinary(text, result); return result; }
    while (!text.empty()) {
        auto boundary = std::string_view::npos;
        std::string_view spelling;
        int id = -1;
        for (const auto& [word, token] : impl_->added) {
            const auto found = text.find(word);
            if (found < boundary || (found == boundary && found != std::string_view::npos && word.size() > spelling.size())) {
                boundary = found; spelling = word; id = token;
            }
        }
        impl_->ordinary(text.substr(0, boundary), result);
        if (boundary == std::string_view::npos) break;
        result.push_back(id);
        text.remove_prefix(boundary + spelling.size());
    }
    return result;
}
std::string Tokenizer::decode(std::span<const int> ids) const {
    std::string result;
    for (const auto id : ids) {
        if (id < 0) throw std::out_of_range("negative token ID");
        result += impl_->decoded.at(static_cast<std::size_t>(id));
    }
    return result;
}
int Tokenizer::eos() const { return impl_->eos_id; }
int Tokenizer::special_id(std::string_view spelling) const { return impl_->added.at(std::string(spelling)); }
bool Tokenizer::is_qwen() const { return impl_->qwen; }
std::size_t Tokenizer::size() const { return impl_->decoded.size(); }
}
