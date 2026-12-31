#include "engine/safetensors.hpp"
#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_set>

namespace engine {
namespace {
struct Mapping {
    const std::byte* data = nullptr;
    std::size_t size = 0;
    explicit Mapping(const std::filesystem::path& path) {
        const int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("open " + path.string() + ": " + std::strerror(errno));
        struct stat info{};
        if (fstat(fd, &info) != 0 || info.st_size < 8 || !S_ISREG(info.st_mode)) {
            close(fd);
            throw std::runtime_error("safetensors: expected a regular file of at least 8 bytes");
        }
        size = static_cast<std::size_t>(info.st_size);
        void* address = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        const int error = errno;
        close(fd); // The mapping keeps its own reference to the underlying file.
        if (address == MAP_FAILED) throw std::runtime_error(std::string("mmap: ") + std::strerror(error));
        data = static_cast<const std::byte*>(address);
    }
    ~Mapping() { if (data) munmap(const_cast<std::byte*>(data), size); }
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;
};
std::size_t nonnegative(const nlohmann::json& v) {
    if (!v.is_number_integer() || (v.is_number_integer() && !v.is_number_unsigned() && v.get<std::int64_t>() < 0))
        throw std::runtime_error("safetensors: expected nonnegative integer");
    const auto n = v.get<std::uint64_t>();
    if (n > std::numeric_limits<std::size_t>::max()) throw std::runtime_error("safetensors: integer overflow");
    return static_cast<std::size_t>(n);
}
struct UniqueKeys : nlohmann::json_sax<nlohmann::json> {
    std::vector<std::unordered_set<std::string>> keys;
    bool null() override { return true; }
    bool boolean(bool) override { return true; }
    bool number_integer(number_integer_t) override { return true; }
    bool number_unsigned(number_unsigned_t) override { return true; }
    bool number_float(number_float_t, const string_t&) override { return true; }
    bool string(string_t&) override { return true; }
    bool binary(binary_t&) override { return true; }
    bool start_object(std::size_t) override { keys.emplace_back(); return true; }
    bool key(string_t& name) override {
        if (!keys.back().insert(name).second) throw std::runtime_error("safetensors: duplicate JSON key");
        return true;
    }
    bool end_object() override { keys.pop_back(); return true; }
    bool start_array(std::size_t) override { return true; }
    bool end_array() override { return true; }
    // Stop here; the full parse that follows reports the syntax error.
    bool parse_error(std::size_t, const std::string&, const nlohmann::detail::exception&) override { return false; }
};
}
struct SafeTensors::Impl {
    std::unique_ptr<Mapping> mapping;
    std::unordered_map<std::string, std::vector<float>> expanded;
    std::vector<std::shared_ptr<void>> allocated;
    std::unordered_map<std::string, TensorView> tensors;
    explicit Impl(const std::filesystem::path& path, const TensorAllocator& allocate, const PackedAllocator& packed)
        : mapping(std::make_unique<Mapping>(path)) {
        static_assert(std::endian::native == std::endian::little);
        static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
        std::uint64_t header_length = 0;
        std::memcpy(&header_length, mapping->data, 8);
        if (header_length == 0 || header_length > 100'000'000 || header_length > mapping->size - 8)
            throw std::runtime_error("safetensors: invalid header length");
        const auto begin = reinterpret_cast<const char*>(mapping->data + 8);
        if (*begin != '{') throw std::runtime_error("safetensors: header must begin with an object");
        // The parser takes a NUL for the end of input and would ignore whatever follows it.
        if (std::memchr(begin, 0, header_length)) throw std::runtime_error("safetensors: NUL byte in header");
        // A separate pass finds repeated names: a parse callback would rescan the
        // parent object after every child, which is quadratic in the tensor count.
        UniqueKeys unique;
        (void)nlohmann::json::sax_parse(begin, begin + header_length, &unique);
        const auto header = nlohmann::json::parse(begin, begin + header_length);
        const auto offset = 8 + static_cast<std::size_t>(header_length);
        const auto available = mapping->size - offset;
        // Packed GPU payloads are read directly into shared storage. Touching a
        // second mmap copy of all large-model weights would inflate the load peak.
        std::ifstream packed_input;
        if (packed) { packed_input.open(path, std::ios::binary); if (!packed_input) throw std::runtime_error("cannot read packed weights"); }
        // Copying a json value recurses once per nesting level, so refer to the metadata in place.
        const auto no_metadata = nlohmann::json::object();
        const auto& metadata = header.contains("__metadata__") ? header.at("__metadata__") : no_metadata;
        const bool q4 = metadata.value("llm_engine_quantization", std::string{}) == "q4_0_v1";
        const auto q4_columns = q4 ? nlohmann::json::parse(metadata.at("llm_engine_q4_columns").get<std::string>()) : nlohmann::json::object();
        bool borrows_mapping = false;
        struct Entry { std::string name, dtype; std::vector<std::size_t> shape; std::size_t first, last, count, columns; };
        std::vector<Entry> entries;
        std::vector<std::pair<std::size_t, std::size_t>> ranges;
        // Check every tensor before allocating any: overlapping claims could
        // otherwise make a small file demand many times its own size.
        for (const auto& [name, item] : header.items()) {
            if (name == "__metadata__") {
                if (!item.is_object()) throw std::runtime_error("safetensors: invalid metadata");
                for (const auto& value : item) if (!value.is_string()) throw std::runtime_error("safetensors: metadata values must be strings");
                continue;
            }
            const auto dtype = item.at("dtype").get<std::string>();
            if (dtype != "F32" && dtype != "BF16" && dtype != "F16" && !(dtype == "U8" && q4))
                throw std::runtime_error("safetensors: unsupported dtype/quantization");
            const std::size_t element_bytes = dtype == "U8" ? 1 : ((dtype == "BF16" || dtype == "F16") ? 2 : 4);
            if (!item.at("shape").is_array() || !item.at("data_offsets").is_array() || item.at("data_offsets").size() != 2)
                throw std::runtime_error("safetensors: invalid shape/offsets");
            std::size_t count = 1;
            std::vector<std::size_t> shape;
            for (const auto& dimension : item.at("shape")) {
                const auto n = nonnegative(dimension);
                if (n != 0 && count > std::numeric_limits<std::size_t>::max() / n)
                    throw std::runtime_error("safetensors: shape overflow");
                count *= n;
                shape.push_back(n);
            }
            const auto first = nonnegative(item.at("data_offsets")[0]);
            const auto last = nonnegative(item.at("data_offsets")[1]);
            if (last < first || last > available || count > std::numeric_limits<std::size_t>::max() / sizeof(float)
                || last - first != count * element_bytes)
                throw std::runtime_error("safetensors: invalid tensor range");
            std::size_t columns = 0;
            if (dtype == "U8") {
                columns = nonnegative(q4_columns.at(name));
                if (shape.size() != 3 || !shape[0] || shape[2] != q4_block_bytes || shape[1] != q4_row_bytes(columns) / q4_block_bytes
                    || shape[0] > std::numeric_limits<std::size_t>::max() / columns)
                    throw std::runtime_error("invalid packed Q4 shape");
                shape = {shape[0], columns}; count = shape[0] * columns;
            }
            ranges.emplace_back(first, last);
            entries.push_back({name, dtype, std::move(shape), first, last, count, columns});
        }
        std::sort(ranges.begin(), ranges.end());
        std::size_t cursor = 0;
        for (const auto& [first, last] : ranges) {
            if (first != cursor) throw std::runtime_error("safetensors: overlapping tensors or data holes");
            cursor = last;
        }
        if (cursor != available) throw std::runtime_error("safetensors: unclaimed trailing data");
        for (auto& [name, dtype, shape, first, last, count, columns] : entries) {
            const auto* data = mapping->data + offset + first;
            if (dtype == "F16" || dtype == "U8") {
                const auto storage = dtype == "F16" ? WeightStorage::f16 : WeightStorage::q4_0;
                if (packed) {
                    auto allocation = packed(name, storage, last - first);
                    if (!allocation.owner || allocation.bytes.size() != last - first || (last != first && !allocation.bytes.data()))
                        throw std::runtime_error("invalid packed backend allocation");
                    packed_input.seekg(static_cast<std::streamoff>(offset + first));
                    packed_input.read(reinterpret_cast<char*>(allocation.bytes.data()), static_cast<std::streamsize>(allocation.bytes.size()));
                    if (!packed_input) throw std::runtime_error("cannot read packed tensor payload");
                    data = allocation.bytes.data(); allocated.push_back(std::move(allocation.owner));
                } else borrows_mapping = true;
                tensors.emplace(name, TensorView{std::move(shape), FloatView(data, count, storage, columns)});
            } else if (dtype == "BF16" || allocate) {
                std::span<float> values;
                if (allocate) {
                    auto storage = allocate(name, count);
                    if (!storage.owner || storage.values.size() != count || (count && !storage.values.data()))
                        throw std::runtime_error("safetensors: invalid backend allocation");
                    values = storage.values;
                    allocated.push_back(std::move(storage.owner));
                } else {
                    auto& owned = expanded[name];
                    owned.resize(count);
                    values = owned;
                }
                if (dtype == "F32") {
                    if (count) std::memcpy(values.data(), data, count * sizeof(float));
                }
                else for (std::size_t i = 0; i < count; ++i) {
                        std::uint16_t bits;
                        std::memcpy(&bits, data + 2 * i, 2);
                        values[i] = std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U);
                    }
                tensors.emplace(name, TensorView{std::move(shape), FloatView(values)});
            } else {
                borrows_mapping = true;
                tensors.emplace(name, TensorView{std::move(shape), {data, count}});
            }
        }
        // An all-BF16 checkpoint no longer needs the original mapping after expansion.
        if (!borrows_mapping) mapping.reset();
    }
};
SafeTensors::SafeTensors(const std::filesystem::path& path, TensorAllocator allocate, PackedAllocator packed)
    : impl_(std::make_unique<Impl>(path, allocate, packed)) {}
SafeTensors::~SafeTensors() = default;
const TensorView& SafeTensors::at(const std::string& name) const { return impl_->tensors.at(name); }
const std::unordered_map<std::string, TensorView>& SafeTensors::tensors() const { return impl_->tensors; }
}
