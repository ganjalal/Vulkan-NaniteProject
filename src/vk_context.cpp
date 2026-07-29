#include "vk_context.h"

#include <iostream>
#include <set>

// ---------------------------------------------------------------
// Validation
// ---------------------------------------------------------------

static const std::vector<const char*> validationLayers = {
    "VK_LAYER_KHRONOS_validation"
};

static const std::vector<const char*> deviceExtensions = {
    VK_KHR_SWAPCHAIN_EXTENSION_NAME,

    // Layer 3. Mesh shaders are still an extension rather than core Vulkan,
    // so unlike everything else in this project they have to be asked for by
    // name AND enabled as a feature — two separate steps, and forgetting the
    // second gives you a device that advertises the entry points and rejects
    // the pipeline.
    VK_EXT_MESH_SHADER_EXTENSION_NAME
};

static VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT type,
    const VkDebugUtilsMessengerCallbackDataEXT* pCallbackData,
    void* pUserData)
{
    // Breakpoint here to catch the offending call in the debugger.
    std::cerr << "[validation] " << pCallbackData->pMessage << "\n\n";
    return VK_FALSE;
}

static void populateDebugMessengerCreateInfo(VkDebugUtilsMessengerCreateInfoEXT& info) {
    info = {};
    info.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
    info.messageSeverity =
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    info.messageType =
        VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    info.pfnUserCallback = debugCallback;
}

// With volk, extension entry points are already loaded as real symbols after
// volkLoadInstance — no more manual vkGetInstanceProcAddr for each one. This
// is the single most visible day-to-day benefit, and it's why mesh shaders
// later will Just Work instead of needing a hand-written loader.

static bool checkValidationLayerSupport() {
    uint32_t count = 0;
    vkEnumerateInstanceLayerProperties(&count, nullptr);
    std::vector<VkLayerProperties> available(count);
    vkEnumerateInstanceLayerProperties(&count, available.data());

    for (const char* wanted : validationLayers) {
        bool found = false;
        for (const auto& layer : available) {
            if (strcmp(wanted, layer.layerName) == 0) {
                found = true;
                break;
            }
        }
        if (!found) return false;
    }
    return true;
}

static std::vector<const char*> getRequiredExtensions() {
    uint32_t glfwCount = 0;
    const char** glfwExts = glfwGetRequiredInstanceExtensions(&glfwCount);

    std::vector<const char*> extensions(glfwExts, glfwExts + glfwCount);

    if (enableValidation) {
        extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    }
    return extensions;
}

// ---------------------------------------------------------------
// Instance / surface
// ---------------------------------------------------------------

static void createInstance(VulkanContext& ctx) {
    if (enableValidation && !checkValidationLayerSupport()) {
        throw std::runtime_error("validation layers requested but not available");
    }

    VkApplicationInfo appInfo{};
    appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    appInfo.pApplicationName = "Vulkan Nanite Project";
    appInfo.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    appInfo.pEngineName = "No Engine";
    appInfo.engineVersion = VK_MAKE_VERSION(1, 0, 0);
    appInfo.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    createInfo.pApplicationInfo = &appInfo;

    auto extensions = getRequiredExtensions();
    createInfo.enabledExtensionCount = (uint32_t)extensions.size();
    createInfo.ppEnabledExtensionNames = extensions.data();

    // Must outlive vkCreateInstance — pNext holds a pointer to it.
    VkDebugUtilsMessengerCreateInfoEXT debugInfo{};

    if (enableValidation) {
        createInfo.enabledLayerCount = (uint32_t)validationLayers.size();
        createInfo.ppEnabledLayerNames = validationLayers.data();
        populateDebugMessengerCreateInfo(debugInfo);
        createInfo.pNext = &debugInfo;
    }
    else {
        createInfo.enabledLayerCount = 0;
        createInfo.pNext = nullptr;
    }

    VK_CHECK(vkCreateInstance(&createInfo, nullptr, &ctx.instance));

    // volk step 2 of 3. Loads every instance-level entry point, including
    // extensions. Nothing but vkCreateInstance / vkEnumerate* works before
    // this call — forget it and you get an immediate null-pointer crash.
    volkLoadInstance(ctx.instance);
}

static void setupDebugMessenger(VulkanContext& ctx) {
    if (!enableValidation) return;

    VkDebugUtilsMessengerCreateInfoEXT info;
    populateDebugMessengerCreateInfo(info);

    VK_CHECK(vkCreateDebugUtilsMessengerEXT(ctx.instance, &info, nullptr, &ctx.debugMessenger));
}

static void createSurface(VulkanContext& ctx) {
    VK_CHECK(glfwCreateWindowSurface(ctx.instance, ctx.window, nullptr, &ctx.surface));
}

// ---------------------------------------------------------------
// Physical device
// ---------------------------------------------------------------

static QueueFamilyIndices findQueueFamilies(VkPhysicalDevice dev, VkSurfaceKHR surface) {
    QueueFamilyIndices indices;

    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(dev, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(dev, &count, families.data());

    for (uint32_t i = 0; i < count; i++) {
        if (families[i].queueCount == 0) continue;

        if (families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) {
            indices.graphicsFamily = i;
        }

        VkBool32 presentSupport = VK_FALSE;
        vkGetPhysicalDeviceSurfaceSupportKHR(dev, i, surface, &presentSupport);
        if (presentSupport) {
            indices.presentFamily = i;
        }

        if (indices.isComplete()) break;
    }

    return indices;
}

static bool checkDeviceExtensionSupport(VkPhysicalDevice dev) {
    uint32_t count = 0;
    vkEnumerateDeviceExtensionProperties(dev, nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> available(count);
    vkEnumerateDeviceExtensionProperties(dev, nullptr, &count, available.data());

    for (const char* wanted : deviceExtensions) {
        bool found = false;
        for (const auto& ext : available) {
            if (strcmp(wanted, ext.extensionName) == 0) {
                found = true;
                break;
            }
        }
        if (!found) return false;
    }
    return true;
}

SwapChainSupportDetails querySwapChainSupport(VkPhysicalDevice dev, VkSurfaceKHR surface) {
    SwapChainSupportDetails details;

    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(dev, surface, &details.capabilities);

    uint32_t formatCount = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(dev, surface, &formatCount, nullptr);
    if (formatCount != 0) {
        details.formats.resize(formatCount);
        vkGetPhysicalDeviceSurfaceFormatsKHR(dev, surface, &formatCount, details.formats.data());
    }

    uint32_t modeCount = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(dev, surface, &modeCount, nullptr);
    if (modeCount != 0) {
        details.presentModes.resize(modeCount);
        vkGetPhysicalDeviceSurfacePresentModesKHR(dev, surface, &modeCount, details.presentModes.data());
    }

    return details;
}

static bool isDeviceSuitable(VkPhysicalDevice dev, VkSurfaceKHR surface) {
    if (!findQueueFamilies(dev, surface).isComplete()) return false;
    if (!checkDeviceExtensionSupport(dev))              return false;

    // Only safe to query after confirming the swapchain extension exists.
    SwapChainSupportDetails support = querySwapChainSupport(dev, surface);
    if (support.formats.empty() || support.presentModes.empty()) return false;

    // GPU-driven rendering needs these three. Every desktop GPU of the last
    // decade has them, but the spec makes them optional, so they are checked
    // here rather than assumed.
    VkPhysicalDeviceMeshShaderFeaturesEXT supportedMesh{};
    supportedMesh.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT;

    VkPhysicalDeviceVulkan12Features supported12{};
    supported12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    supported12.pNext = &supportedMesh;

    VkPhysicalDeviceFeatures2 supported2{};
    supported2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    supported2.pNext = &supported12;
    vkGetPhysicalDeviceFeatures2(dev, &supported2);

    if (!supported2.features.samplerAnisotropy)          return false;
    if (!supported2.features.multiDrawIndirect)          return false;
    if (!supported2.features.drawIndirectFirstInstance)  return false;
    if (!supported12.drawIndirectCount)                  return false;

    // Hard requirement from Layer 3 onward. Ada, Ampere and Turing have it;
    // Pascal and older, and most integrated parts, do not. A production
    // renderer would keep the vertex pipeline as a fallback path — this one
    // deliberately does not, because maintaining two geometry paths would
    // double the surface area of everything that follows.
    if (!supportedMesh.meshShader)                       return false;

    return true;
}

static void pickPhysicalDevice(VulkanContext& ctx) {
    uint32_t count = 0;
    vkEnumeratePhysicalDevices(ctx.instance, &count, nullptr);
    if (count == 0) {
        throw std::runtime_error("no GPUs with Vulkan support found");
    }

    std::vector<VkPhysicalDevice> devices(count);
    vkEnumeratePhysicalDevices(ctx.instance, &count, devices.data());

    std::cout << "Found " << count << " Vulkan device(s):\n";
    for (const auto& dev : devices) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(dev, &props);
        std::cout << "  - " << props.deviceName
            << (isDeviceSuitable(dev, ctx.surface) ? "  [suitable]" : "  [not suitable]")
            << "\n";
    }

    // Prefer a discrete GPU, otherwise take the first suitable one.
    for (const auto& dev : devices) {
        if (!isDeviceSuitable(dev, ctx.surface)) continue;

        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(dev, &props);
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            ctx.physicalDevice = dev;
            break;
        }
        if (ctx.physicalDevice == VK_NULL_HANDLE) {
            ctx.physicalDevice = dev;
        }
    }

    if (ctx.physicalDevice == VK_NULL_HANDLE) {
        throw std::runtime_error("no suitable GPU found");
    }

    ctx.queueIndices = findQueueFamilies(ctx.physicalDevice, ctx.surface);

    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(ctx.physicalDevice, &props);

    std::cout << "\nChose: " << props.deviceName << "\n";
    std::cout << "  Vulkan " << VK_VERSION_MAJOR(props.apiVersion)
        << "." << VK_VERSION_MINOR(props.apiVersion)
        << "." << VK_VERSION_PATCH(props.apiVersion) << "\n";
    std::cout << "  min UBO alignment: "
        << props.limits.minUniformBufferOffsetAlignment << " bytes\n";
    std::cout << "  max sampler anisotropy: "
        << props.limits.maxSamplerAnisotropy << "x\n";
    std::cout << "  max push constants: "
        << props.limits.maxPushConstantsSize << " bytes\n";
    std::cout << "  max draw indirect count: "
        << props.limits.maxDrawIndirectCount << "\n";
    std::cout << "  max compute workgroup invocations: "
        << props.limits.maxComputeWorkGroupInvocations << "\n";

    // ---- timestamp query calibration ----
    ctx.timestampPeriod = props.limits.timestampPeriod;

    uint32_t familyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(ctx.physicalDevice, &familyCount, nullptr);
    std::vector<VkQueueFamilyProperties> families(familyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(ctx.physicalDevice, &familyCount, families.data());

    // timestampValidBits is a QUEUE FAMILY property, not a device one: a
    // transfer-only queue may support no timestamps at all while the
    // graphics queue supports 64 bits. Ours all go on the graphics queue.
    ctx.timestampValidBits = families[ctx.queueIndices.graphicsFamily.value()].timestampValidBits;

    std::cout << "  timestamp period: " << ctx.timestampPeriod << " ns/tick, "
        << ctx.timestampValidBits << " valid bits\n";
}

// ---------------------------------------------------------------
// Logical device
// ---------------------------------------------------------------

static void createLogicalDevice(VulkanContext& ctx) {
    // Dedupe: graphics and present are often the same family.
    std::set<uint32_t> uniqueFamilies = {
        ctx.queueIndices.graphicsFamily.value(),
        ctx.queueIndices.presentFamily.value()
    };

    float queuePriority = 1.0f;
    std::vector<VkDeviceQueueCreateInfo> queueCreateInfos;

    for (uint32_t family : uniqueFamilies) {
        VkDeviceQueueCreateInfo qInfo{};
        qInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qInfo.queueFamilyIndex = family;
        qInfo.queueCount = 1;
        qInfo.pQueuePriorities = &queuePriority;
        queueCreateInfos.push_back(qInfo);
    }

    // Optional features stay OFF unless requested here, even when the GPU
    // supports them. Using an unrequested feature is undefined behaviour.
    //
    // Three of these are new, and all three are required by GPU-driven
    // rendering:
    //   multiDrawIndirect         - lets ONE vkCmdDrawIndexedIndirect* call
    //                               issue many draws. Without it, drawCount
    //                               must be 1 and the whole approach is dead.
    //   drawIndirectFirstInstance - lets an indirect command set a non-zero
    //                               firstInstance. That field is how the
    //                               vertex shader finds its transform after
    //                               culling reorders the list.
    //   drawIndirectCount (1.2)   - the count-from-a-buffer variant. Without
    //                               it you must pass a CPU-known draw count,
    //                               which defeats the point.
    VkPhysicalDeviceFeatures baseFeatures{};
    baseFeatures.samplerAnisotropy = VK_TRUE;
    baseFeatures.multiDrawIndirect = VK_TRUE;
    baseFeatures.drawIndirectFirstInstance = VK_TRUE;

    // Vulkan 1.1+ features live in structs chained through pNext rather than
    // in the flat VkPhysicalDeviceFeatures struct, which ran out of room.
    // The pattern: build the chain, point VkPhysicalDeviceFeatures2 at it,
    // and hand THAT to the device via pNext — leaving pEnabledFeatures null.
    // Chained after features12. taskShader stays FALSE on purpose: this
    // renderer culls meshlets in a compute pass and dispatches mesh
    // workgroups directly, so there is no amplification stage. Enabling a
    // feature you do not use is not free — some drivers take a slower path
    // when task shaders are live.
    VkPhysicalDeviceMeshShaderFeaturesEXT meshFeatures{};
    meshFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT;
    meshFeatures.meshShader = VK_TRUE;
    meshFeatures.taskShader = VK_FALSE;

    VkPhysicalDeviceVulkan12Features features12{};
    features12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    features12.drawIndirectCount = VK_TRUE;
    features12.pNext = &meshFeatures;

    VkPhysicalDeviceFeatures2 features2{};
    features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    features2.features = baseFeatures;
    features2.pNext = &features12;

    VkDeviceCreateInfo createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    createInfo.queueCreateInfoCount = (uint32_t)queueCreateInfos.size();
    createInfo.pQueueCreateInfos = queueCreateInfos.data();

    // pEnabledFeatures MUST be null when using the pNext chain — passing
    // both is a validation error, and a confusing one.
    createInfo.pEnabledFeatures = nullptr;
    createInfo.pNext = &features2;

    createInfo.enabledExtensionCount = (uint32_t)deviceExtensions.size();
    createInfo.ppEnabledExtensionNames = deviceExtensions.data();

    // Device layers are deprecated; ignored by modern loaders.
    createInfo.enabledLayerCount = 0;

    VK_CHECK(vkCreateDevice(ctx.physicalDevice, &createInfo, nullptr, &ctx.device));

    // volk step 3 of 3, and the one that actually buys performance. Without
    // it, every vkCmd* call goes through the loader's dispatch table, which
    // costs an indirection per call. volkLoadDevice swaps in direct pointers
    // to the driver. That's invisible at 12 draws and very visible at 12,000.
    //
    // Caveat worth knowing before multi-GPU: this rebinds the GLOBAL function
    // pointers, so one device at a time. volkLoadDeviceTable is the per-device
    // alternative.
    volkLoadDevice(ctx.device);

    // Queues already exist — this just retrieves handles.
    vkGetDeviceQueue(ctx.device, ctx.queueIndices.graphicsFamily.value(), 0, &ctx.graphicsQueue);
    vkGetDeviceQueue(ctx.device, ctx.queueIndices.presentFamily.value(), 0, &ctx.presentQueue);

    std::cout << "\nLogical device created (samplerAnisotropy enabled, volk loaded).\n";
}

static void createCommandPool(VulkanContext& ctx) {
    VkCommandPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;

    // Lets us reset individual buffers instead of the whole pool.
    poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    poolInfo.queueFamilyIndex = ctx.queueIndices.graphicsFamily.value();

    VK_CHECK(vkCreateCommandPool(ctx.device, &poolInfo, nullptr, &ctx.commandPool));
}

static void createAllocator(VulkanContext& ctx) {
    // Because VMA_STATIC_VULKAN_FUNCTIONS is 0, VMA has no symbols to call.
    // Handing it the two proc-address functions lets it fetch everything else
    // itself. Skip this with volk and you crash inside vmaCreateAllocator.
    VmaVulkanFunctions vulkanFunctions{};
    vulkanFunctions.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
    vulkanFunctions.vkGetDeviceProcAddr = vkGetDeviceProcAddr;

    VmaAllocatorCreateInfo allocatorInfo{};
    allocatorInfo.vulkanApiVersion = VK_API_VERSION_1_3;
    allocatorInfo.physicalDevice = ctx.physicalDevice;
    allocatorInfo.device = ctx.device;
    allocatorInfo.instance = ctx.instance;
    allocatorInfo.pVulkanFunctions = &vulkanFunctions;

    VK_CHECK(vmaCreateAllocator(&allocatorInfo, &ctx.allocator));

    std::cout << "VMA allocator created.\n";
}

// ---------------------------------------------------------------
// Lifetime
// ---------------------------------------------------------------

void createContext(VulkanContext& ctx, GLFWwindow* window) {
    ctx.window = window;

    // volk step 1 of 3. Opens the Vulkan loader library and fetches
    // vkGetInstanceProcAddr plus the handful of functions that exist before
    // an instance does. NOTHING Vulkan works before this returns.
    VK_CHECK(volkInitialize());

    createInstance(ctx);
    setupDebugMessenger(ctx);
    createSurface(ctx);
    pickPhysicalDevice(ctx);
    createLogicalDevice(ctx);
    createCommandPool(ctx);
    createAllocator(ctx);
}

void destroyContext(VulkanContext& ctx) {
    // Reverse creation order. The caller is responsible for having called
    // vkDeviceWaitIdle and destroyed everything that depends on the device.
    //
    // The allocator must outlive every buffer and image it created, and die
    // before the device. If it complains about leaked allocations on
    // shutdown, that's VMA telling you a destroy* call was missed — a much
    // friendlier error than the silent leak raw vkFreeMemory gave you.
    vmaDestroyAllocator(ctx.allocator);

    vkDestroyCommandPool(ctx.device, ctx.commandPool, nullptr);
    vkDestroyDevice(ctx.device, nullptr);

    vkDestroySurfaceKHR(ctx.instance, ctx.surface, nullptr);
    if (enableValidation) {
        vkDestroyDebugUtilsMessengerEXT(ctx.instance, ctx.debugMessenger, nullptr);
    }
    vkDestroyInstance(ctx.instance, nullptr);

    ctx = {};
}

// ---------------------------------------------------------------
// One-shot command buffers
// ---------------------------------------------------------------

VkCommandBuffer beginSingleTimeCommands(const VulkanContext& ctx) {
    VkCommandBufferAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandPool = ctx.commandPool;
    allocInfo.commandBufferCount = 1;

    VkCommandBuffer cmd;
    VK_CHECK(vkAllocateCommandBuffers(ctx.device, &allocInfo, &cmd));

    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;   // hint: used once
    VK_CHECK(vkBeginCommandBuffer(cmd, &beginInfo));

    return cmd;
}

void endSingleTimeCommands(const VulkanContext& ctx, VkCommandBuffer cmd) {
    VK_CHECK(vkEndCommandBuffer(cmd));

    VkSubmitInfo submitInfo{};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &cmd;

    VK_CHECK(vkQueueSubmit(ctx.graphicsQueue, 1, &submitInfo, VK_NULL_HANDLE));

    // Blunt: stalls the whole queue. Fine for one-off load-time work,
    // wrong for anything per-frame — use a fence there instead.
    vkQueueWaitIdle(ctx.graphicsQueue);

    vkFreeCommandBuffers(ctx.device, ctx.commandPool, 1, &cmd);
}
