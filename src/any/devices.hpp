// istos-any --devices: the graphics cards of this PC, a line of JSON each, in the order --gpu counts them. No card or no Vulkan
// loader: no lines. A card is opened as for a model, so "usable" and "free" are what a load would find.
#pragma once
#include "../vulkan_direct/vk_device.hpp"
#include <cstdio>

namespace any {

inline std::string in_quotes(const std::string& s) {
    std::string out = "\"";
    for (const char c : s) {
        if (c == '"' || c == '\\') { out += '\\'; out += c; }
        else if (static_cast<unsigned char>(c) < 32) { char code[8]; std::snprintf(code, sizeof code, "\\u%04x", unsigned(c)); out += code; }
        else out += c;
    }
    return out + '"';
}

inline int list_devices() {
    struct Card { std::string name; bool own; uint64_t total; };
    std::vector<Card> cards;
    VkApplicationInfo application{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    application.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo create{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    create.pApplicationInfo = &application;
    VkInstance instance = VK_NULL_HANDLE;
    if (vkCreateInstance(&create, nullptr, &instance) != VK_SUCCESS) return 0;   // a loader without a driver
    uint32_t count = 0;
    std::vector<VkPhysicalDevice> all;
    if (vkEnumeratePhysicalDevices(instance, &count, nullptr) == VK_SUCCESS && count) {
        all.resize(count);
        if (vkEnumeratePhysicalDevices(instance, &count, all.data()) < 0) count = 0;
        all.resize(count);
    }
    for (const auto each : all) {
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(each, &p);
        if (p.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU && p.deviceType != VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) continue;   // as Device counts
        VkPhysicalDeviceMemoryProperties m{};
        vkGetPhysicalDeviceMemoryProperties(each, &m);
        uint64_t total = 0;
        for (uint32_t i = 0; i < m.memoryHeapCount; ++i) if (m.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) total = (std::max)(total, uint64_t(m.memoryHeaps[i].size));
        cards.push_back({p.deviceName, p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, total});
    }
    vkDestroyInstance(instance, nullptr);
    for (size_t i = 0; i < cards.size(); ++i) {
        uint64_t free = 0;
        std::string why;
        try {
            Device card{int(i)};
            free = card.free_bytes;
            if (!card.arithmetic) why = "this GPU lacks subgroup arithmetic";
        } catch (const std::exception& error) { why = error.what(); }
        std::printf("{\"gpu\":%zu,\"name\":%s,\"kind\":\"%s\",\"total_bytes\":%llu,\"free_bytes\":%llu,\"usable\":%s,\"why\":%s}\n", i, in_quotes(cards[i].name).c_str(),
                    cards[i].own ? "discrete" : "integrated", static_cast<unsigned long long>(cards[i].total), static_cast<unsigned long long>(free), why.empty() ? "true" : "false", in_quotes(why).c_str());
    }
    return 0;
}

}  // namespace any
