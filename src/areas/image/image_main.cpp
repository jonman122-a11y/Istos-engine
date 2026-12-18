// Standalone, CPU-only safetensors image model inspection.
#include <charconv>
#include <cstdio>
#include <map>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "areas/image/families.hpp"
#include "areas/image/st_file.hpp"

namespace {

using namespace qe::image;

constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
constexpr int kPatchStride = 16;
constexpr int kMaxDimension = 8192;

void usage(std::FILE* out) {
    std::fprintf(out,
                 "Usage: istos-image inspect [--width W] [--height H] [--] FILE [FILE ...]\n"
                 "Inspect safetensors headers on the CPU. Width and height default to 1024 and must be\n"
                 "multiples of %d from %d through %d. Use -- before a filename beginning with '-'.\n",
                 kPatchStride, kPatchStride, kMaxDimension);
}

bool parse_dimension(const std::string& arg, int& dimension) {
    const char* const end = arg.data() + arg.size();
    int value = 0;
    const auto result = std::from_chars(arg.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end || value < kPatchStride || value > kMaxDimension ||
        value % kPatchStride != 0)
        return false;
    dimension = value;
    return true;
}

bool print_zimage(const StFile& f, const std::string& prefix, int width, int height) {
    ZImageConfig c;
    std::vector<std::string> problems;
    if (!zimage_config(f, prefix, c, problems)) {
        std::fprintf(stderr, "istos-image: %s: invalid Z-Image configuration (%zu problem(s))\n", f.path.c_str(),
                     problems.size());
        for (size_t i = 0; i < problems.size() && i < 20; ++i)
            std::fprintf(stderr, "  %s\n", problems[i].c_str());
        return false;
    }

    std::printf("  config: width %d, %d heads x %d, ff %d, %d layers + %d noise refiner + %d context refiner\n",
                c.dim, c.heads, c.head_dim, c.ff, c.layers, c.noise_refiner, c.context_refiner);
    std::printf("          patch input %d, caption width %d, timestep %d -> %d -> %d, matrices %s\n", c.patch_in,
                c.cap_dim, c.t_freq, c.t_hidden, c.adaln_in, c.dtype.c_str());
    std::printf("  %.2f B parameters, %.2f GiB as stored\n", c.params / 1e9, c.bytes / kGiB);
    std::printf("  every tensor present with the expected shape; nothing unexpected\n");

    // 8x VAE downsampling and 2x2 patches, with 128 extra tokens assumed for the caption.
    const int tokens = (width / kPatchStride) * (height / kPatchStride);
    const double d = c.dim, n = static_cast<double>(tokens) + 128;
    const double per_block = 2 * n * (4 * d * d + 3 * d * c.ff) + 4 * n * n * d;
    const double flops = per_block * (c.layers + c.noise_refiner);
    std::printf("  ESTIMATED at %dx%d: %d image tokens, %.1f TFLOP per step (cfg 1), %.2f s/step at 60 TFLOP/s\n",
                width, height, tokens, flops / 1e12, flops / 60e12);
    return true;
}

int inspect(const std::vector<std::string>& args) {
    int width = 1024, height = 1024;
    bool has_width = false, has_height = false, options = true;
    std::vector<std::string> files;
    for (size_t i = 0; i < args.size(); ++i) {
        const auto& arg = args[i];
        if (options && arg == "--") {
            options = false;
        } else if (options && (arg == "--width" || arg == "--height")) {
            int& dimension = arg == "--width" ? width : height;
            bool& seen = arg == "--width" ? has_width : has_height;
            if (seen) {
                std::fprintf(stderr, "istos-image: repeated option: %s\n", arg.c_str());
                return 2;
            }
            if (++i == args.size() || !parse_dimension(args[i], dimension)) {
                std::fprintf(stderr, "istos-image: %s requires a multiple of %d from %d through %d\n", arg.c_str(),
                             kPatchStride, kPatchStride, kMaxDimension);
                return 2;
            }
            seen = true;
        } else if (options && !arg.empty() && arg.front() == '-') {
            std::fprintf(stderr, "istos-image: unknown option: %s\n", arg.c_str());
            return 2;
        } else {
            files.push_back(arg);
        }
    }
    if (files.empty()) {
        usage(stderr);
        return 2;
    }

    bool all_ok = true;
    for (const auto& path : files) {
        StFile f;
        std::string err;
        if (!read_safetensors(path, f, err)) {
            std::fprintf(stderr, "istos-image: %s\n", err.c_str());
            all_ok = false;
            continue;
        }
        const Detected detected = detect(f);
        std::map<std::string, std::pair<size_t, double>> types;
        for (const auto& tensor : f.tensors) {
            auto& type = types[tensor.dtype];
            ++type.first;
            type.second += static_cast<double>(tensor.bytes());
        }
        std::printf("%s\n  family: %s%s, %zu tensors, header %llu bytes, file %.2f GiB\n  types:", path.c_str(),
                    family_name(detected.family), detected.prefix.empty() ? "" : " (checkpoint)", f.tensors.size(),
                    static_cast<unsigned long long>(f.header_bytes), static_cast<double>(f.file_bytes) / kGiB);
        for (const auto& [name, type] : types)
            std::printf(" %s %zu (%.2f GiB)", name.c_str(), type.first, type.second / kGiB);
        std::printf("\n");

        if (detected.family == Family::ZImage) {
            if (!print_zimage(f, detected.prefix, width, height)) all_ok = false;
        } else if (detected.family == Family::Unknown) {
            std::fprintf(stderr, "istos-image: %s: unknown image model family\n", path.c_str());
            all_ok = false;
        }
    }
    return all_ok ? 0 : 1;
}

bool is_help(const std::string& arg) { return arg == "--help" || arg == "-h"; }

}  // namespace

int main(int argc, char** argv) {
    const std::vector<std::string> args(argv + 1, argv + argc);
    if ((args.size() == 1 && is_help(args[0])) ||
        (args.size() == 2 && args[0] == "inspect" && is_help(args[1]))) {
        usage(stdout);
        return 0;
    }
    if (!args.empty() && args[0] == "inspect")
        return inspect({args.begin() + 1, args.end()});
    usage(stderr);
    return 2;
}
