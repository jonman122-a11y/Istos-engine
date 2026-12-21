#pragma once

#include <vulkan/vulkan.h>

#include <bit>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace istos_vk {

struct Adapter {
    std::uint32_t vendor = 0;
    std::uint32_t device = 0;
    std::uint32_t driver = 0;
    std::uint32_t api = 0;
    std::uint32_t ordinal = 0;
    std::uint64_t free_mib = 0;
    std::uint64_t total_mib = 0;
    std::string key;
};

namespace detail {

struct Instance {
    VkInstance handle = VK_NULL_HANDLE;
    ~Instance() {
        if (handle != VK_NULL_HANDLE) {
            vkDestroyInstance(handle, nullptr);
        }
    }
};

inline bool api_supported(std::uint32_t version) {
    return VK_API_VERSION_VARIANT(version) == 0 && version >= VK_API_VERSION_1_2;
}

inline bool has_compute_queue(VkPhysicalDevice physical) {
    std::uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, nullptr);
    std::vector<VkQueueFamilyProperties> queues(count);
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, queues.data());
    for (const auto& queue : queues) {
        if (queue.queueCount != 0 && (queue.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
            return true;
        }
    }
    return false;
}

inline bool has_memory_budget(VkPhysicalDevice physical) {
    std::uint32_t count = 0;
    if (vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, nullptr) != VK_SUCCESS) {
        throw std::runtime_error("Vulkan device extension enumeration failed");
    }
    std::vector<VkExtensionProperties> extensions(count);
    if (vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, extensions.data()) != VK_SUCCESS) {
        throw std::runtime_error("Vulkan device extension enumeration changed");
    }
    extensions.resize(count);
    for (const auto& extension : extensions) {
        if (std::strcmp(extension.extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) == 0) {
            return true;
        }
    }
    return false;
}

inline bool read_budget(VkPhysicalDevice physical, Adapter& adapter) {
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
    budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
    VkPhysicalDeviceMemoryProperties2 memory{};
    memory.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
    memory.pNext = &budget;
    vkGetPhysicalDeviceMemoryProperties2(physical, &memory);

    // Use the main device-local heap. Budgets on separate heaps are not interchangeable.
    const auto& props = memory.memoryProperties;
    std::uint32_t main_heap = props.memoryHeapCount;
    for (std::uint32_t i = 0; i < props.memoryHeapCount; ++i) {
        const auto& heap = props.memoryHeaps[i];
        if ((heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0 && heap.size != 0 &&
            (main_heap == props.memoryHeapCount || heap.size > props.memoryHeaps[main_heap].size)) {
            main_heap = i;
        }
    }
    if (main_heap == props.memoryHeapCount || budget.heapBudget[main_heap] == 0) {
        return false;
    }
    constexpr std::uint64_t mib = 1024u * 1024u;
    const VkDeviceSize total = props.memoryHeaps[main_heap].size;
    const VkDeviceSize ceiling = budget.heapBudget[main_heap] < total ? budget.heapBudget[main_heap] : total;
    const VkDeviceSize usage = budget.heapUsage[main_heap];
    adapter.total_mib = total / mib;
    adapter.free_mib = (usage < ceiling ? ceiling - usage : 0) / mib;
    return true;
}

inline bool append_uuid(std::string& key, const std::uint8_t (&uuid)[VK_UUID_SIZE]) {
    constexpr char hex[] = "0123456789abcdef";
    bool nonzero = false;
    for (const auto byte : uuid) {
        nonzero |= byte != 0;
        key.push_back(hex[byte >> 4]);
        key.push_back(hex[byte & 0x0f]);
    }
    return nonzero;
}

}  // namespace detail

inline Adapter probe() {
    const auto enumerate_version = std::bit_cast<PFN_vkEnumerateInstanceVersion>(
        vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkEnumerateInstanceVersion"));
    std::uint32_t loader_api = 0;
    if (!enumerate_version || enumerate_version(&loader_api) != VK_SUCCESS || !detail::api_supported(loader_api)) {
        throw std::runtime_error("Vulkan 1.2 loader required");
    }
    const VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "ggml-vulkan", 1,
                                nullptr, 0, loader_api};
    VkInstanceCreateInfo create{};
    create.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    create.pApplicationInfo = &app;
    detail::Instance instance;
    if (vkCreateInstance(&create, nullptr, &instance.handle) != VK_SUCCESS) {
        throw std::runtime_error("Vulkan instance creation failed");
    }

    std::uint32_t count = 0;
    if (vkEnumeratePhysicalDevices(instance.handle, &count, nullptr) != VK_SUCCESS || count == 0) {
        throw std::runtime_error("Vulkan physical device enumeration failed or empty");
    }
    std::vector<VkPhysicalDevice> devices(count);
    if (vkEnumeratePhysicalDevices(instance.handle, &count, devices.data()) != VK_SUCCESS) {
        throw std::runtime_error("Vulkan physical device enumeration changed");
    }
    Adapter selected;
    for (std::uint32_t ordinal = 0; ordinal < count; ++ordinal) {
        const auto physical = devices[ordinal];
        VkPhysicalDeviceProperties basic{};
        vkGetPhysicalDeviceProperties(physical, &basic);
        if (basic.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU || !detail::api_supported(basic.apiVersion)) {
            continue;
        }

        VkPhysicalDeviceDriverProperties driver{};
        driver.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
        VkPhysicalDeviceIDProperties identity{};
        identity.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
        identity.pNext = &driver;
        VkPhysicalDeviceProperties2 props{};
        props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props.pNext = &identity;
        vkGetPhysicalDeviceProperties2(physical, &props);
        if (driver.driverID == 0 || driver.driverID == VK_DRIVER_ID_GOOGLE_SWIFTSHADER ||
            driver.driverID == VK_DRIVER_ID_MESA_LLVMPIPE) {
            continue;
        }

        VkPhysicalDeviceVulkan11Features vulkan11{};
        vulkan11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        VkPhysicalDeviceFeatures2 features{};
        features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        features.pNext = &vulkan11;
        vkGetPhysicalDeviceFeatures2(physical, &features);
        if (!vulkan11.storageBuffer16BitAccess || !detail::has_compute_queue(physical) ||
            !detail::has_memory_budget(physical)) {
            continue;
        }

        Adapter candidate;
        candidate.vendor = basic.vendorID;
        candidate.device = basic.deviceID;
        candidate.driver = basic.driverVersion;
        candidate.api = basic.apiVersion;
        candidate.ordinal = ordinal;
        if (!detail::append_uuid(candidate.key, identity.deviceUUID) ||
            !detail::append_uuid(candidate.key, identity.driverUUID) ||
            !detail::read_budget(physical, candidate)) {
            continue;
        }
        if (!selected.key.empty()) {
            throw std::runtime_error("Vulkan adapter selection is ambiguous");
        }
        selected = candidate;
    }
    if (selected.key.empty()) {
        throw std::runtime_error("No eligible discrete Vulkan adapter with a measured local budget");
    }
    return selected;
}

}  // namespace istos_vk
