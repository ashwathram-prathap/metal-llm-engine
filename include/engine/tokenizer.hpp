#pragma once
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace engine {
class Tokenizer {
public:
    explicit Tokenizer(const std::filesystem::path& directory);
    ~Tokenizer();
    // Plain text bypasses ALL added/control-token recognition, including tool markers.
    std::vector<int> encode(std::string_view text, bool recognize_special = true) const;
    // Returns raw UTF-8 bytes; an individual token can end inside a code point.
    std::string decode(std::span<const int> ids) const;
    int eos() const;
    int special_id(std::string_view spelling) const;
    bool is_qwen() const;
    std::size_t size() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
