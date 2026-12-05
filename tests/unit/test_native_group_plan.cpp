#include "model/native_group_plan.hpp"
#include "qe_test.hpp"

#include <algorithm>
#include <array>

namespace {

TEST(native_group_plan_roundtrips_each_supported_group_and_entry_count) {
    using qe::model::NativeGroupPlan;
    constexpr int max_entries = 8 * 10;
    constexpr size_t sentinel_bytes = 8;
    alignas(unsigned long long) std::array<unsigned char, 20 * max_entries + 8 + sentinel_bytes> host{}, device{};
    for (int entries = 1; entries <= max_entries; ++entries) {
        for (int groups = 1; groups <= entries; ++groups) {
            std::vector<unsigned long long> ptr;
            std::vector<int32_t> start, dst, tok;
            for (int g = 0; g < groups; ++g) {
                ptr.push_back(0x123400000000ull + 256ull * g);
                start.push_back(g * entries / groups);
            }
            start.push_back(entries);
            for (int e = 0; e < entries; ++e) {
                dst.push_back(entries - 1 - e);
                tok.push_back(dst.back() / 10);
            }
            host.fill(0xa5);
            device.fill(0x5a);
            const size_t bytes = NativeGroupPlan::bytes(groups, entries);
            NativeGroupPlan::at(host.data(), groups, entries).write(ptr, start, dst, tok);
            std::memcpy(device.data(), host.data(), bytes);
            const auto plan = NativeGroupPlan::at(device.data(), groups, entries);
            CHECK(*plan.groups == groups);
            CHECK(std::equal(ptr.begin(), ptr.end(), plan.ptr));
            CHECK(std::equal(start.begin(), start.end(), plan.start));
            CHECK(std::equal(dst.begin(), dst.end(), plan.dst));
            CHECK(std::equal(tok.begin(), tok.end(), plan.tok));
            CHECK(reinterpret_cast<unsigned char*>(plan.groups + 1) == device.data() + bytes);
            CHECK(std::all_of(host.begin() + bytes, host.end(), [](unsigned char v) { return v == 0xa5; }));
            CHECK(std::all_of(device.begin() + bytes, device.end(), [](unsigned char v) { return v == 0x5a; }));
        }
    }
}

}  // namespace
