#include <vulkan/vulkan.h>
#include <GLFW/glfw3.h>

// Must come before the glm includes.
#define GLM_FORCE_RADIANS
#define GLM_FORCE_DEPTH_ZERO_TO_ONE   // Vulkan depth is 0..1, not -1..1
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

// Header-only. Exactly one translation unit must define the implementation
// macro before including it; everywhere else you'd include it plain.
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <optional>
#include <set>
#include <array>
#include <chrono>
#include <algorithm>
#include <limits>
#include <cstring>
#include <stdexcept>

// ---------------------------------------------------------------
// Config
// ---------------------------------------------------------------

#ifdef NDEBUG
const bool enableValidation = false;
#else
const bool enableValidation = true;
#endif

const uint32_t WIDTH = 800;
const uint32_t HEIGHT = 600;

// How many frames the CPU may run ahead of the GPU.
// Anything the CPU writes per frame must be duplicated this many times.
const int MAX_FRAMES_IN_FLIGHT = 2;

const std::vector<const char*> validationLayers = {
    "VK_LAYER_KHRONOS_validation"
};

const std::vector<const char*> deviceExtensions = {
    VK_KHR_SWAPCHAIN_EXTENSION_NAME
};

// ---------------------------------------------------------------
// Types
// ---------------------------------------------------------------

struct QueueFamilyIndices {
    std::optional<uint32_t> graphicsFamily;
    std::optional<uint32_t> presentFamily;

    bool isComplete() const {
        return graphicsFamily.has_value() && presentFamily.has_value();
    }
};

struct SwapChainSupportDetails {
    VkSurfaceCapabilitiesKHR        capabilities{};
    std::vector<VkSurfaceFormatKHR> formats;
    std::vector<VkPresentModeKHR>   presentModes;
};

struct Vertex {
    glm::vec3 pos;
    glm::vec3 color;
    glm::vec2 texCoord;   // NEW

    // One buffer, tightly packed, advancing once per vertex.
    static VkVertexInputBindingDescription getBindingDescription() {
        VkVertexInputBindingDescription binding{};
        binding.binding = 0;
        binding.stride = sizeof(Vertex);
        binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;  // INSTANCE for instancing
        return binding;
    }

    // location must match [[vk::location(N)]] in the HLSL.
    static std::array<VkVertexInputAttributeDescription, 3> getAttributeDescriptions() {
        std::array<VkVertexInputAttributeDescription, 3> attrs{};

        attrs[0].binding = 0;
        attrs[0].location = 0;
        attrs[0].format = VK_FORMAT_R32G32B32_SFLOAT;  // float3
        attrs[0].offset = offsetof(Vertex, pos);

        attrs[1].binding = 0;
        attrs[1].location = 1;
        attrs[1].format = VK_FORMAT_R32G32B32_SFLOAT;  // float3
        attrs[1].offset = offsetof(Vertex, color);

        // NEW. Two components, so R32G32. The format describes the vertex
        // attribute, not the image it eventually samples.
        attrs[2].binding = 0;
        attrs[2].location = 2;
        attrs[2].format = VK_FORMAT_R32G32_SFLOAT;     // float2
        attrs[2].offset = offsetof(Vertex, texCoord);

        return attrs;
    }
};

// std140 layout: vec3/vec4/mat4 all align to 16 bytes.
// Three mat4s happen to be safe, but alignas makes it explicit —
// the moment you add a vec3 here, C++ and shader layouts diverge silently.
struct UniformBufferObject {
    alignas(16) glm::mat4 model;
    alignas(16) glm::mat4 view;
    alignas(16) glm::mat4 proj;
};

// Two quads stacked along Z. Camera looks down from (2,2,2) with Z up,
// so the upper quad should occlude part of the lower one.
//
// UVs added. Vulkan's texture origin is TOP-LEFT and stb_image hands back
// rows top-to-bottom, so no V flip — unlike OpenGL/Unity.
const std::vector<Vertex> vertices = {
    // upper, z = 0.0
    {{-0.5f, -0.5f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f}},
    {{ 0.5f, -0.5f, 0.0f}, {0.0f, 1.0f, 0.0f}, {1.0f, 0.0f}},
    {{ 0.5f,  0.5f, 0.0f}, {0.0f, 0.0f, 1.0f}, {1.0f, 1.0f}},
    {{-0.5f,  0.5f, 0.0f}, {1.0f, 1.0f, 1.0f}, {0.0f, 1.0f}},

    // lower, z = -0.5, drawn SECOND — without depth testing it would
    // incorrectly paint over the upper quad.
    {{-0.5f, -0.5f, -0.5f}, {1.0f, 1.0f, 0.0f}, {0.0f, 0.0f}},
    {{ 0.5f, -0.5f, -0.5f}, {0.0f, 1.0f, 1.0f}, {1.0f, 0.0f}},
    {{ 0.5f,  0.5f, -0.5f}, {1.0f, 0.0f, 1.0f}, {1.0f, 1.0f}},
    {{-0.5f,  0.5f, -0.5f}, {0.2f, 0.2f, 0.2f}, {0.0f, 1.0f}}
};

const std::vector<uint16_t> indices = {
    0, 1, 2, 2, 3, 0,
    4, 5, 6, 6, 7, 4
};

// ---------------------------------------------------------------
// Globals
// ---------------------------------------------------------------

GLFWwindow* window = nullptr;
VkInstance               instance = VK_NULL_HANDLE;
VkDebugUtilsMessengerEXT debugMessenger = VK_NULL_HANDLE;
VkSurfaceKHR             surface = VK_NULL_HANDLE;
VkPhysicalDevice         physicalDevice = VK_NULL_HANDLE;   // freed with the instance
VkDevice                 device = VK_NULL_HANDLE;
VkQueue                  graphicsQueue = VK_NULL_HANDLE;   // owned by the device
VkQueue                  presentQueue = VK_NULL_HANDLE;

VkSwapchainKHR             swapChain = VK_NULL_HANDLE;
std::vector<VkImage>       swapChainImages;                  // owned by the swapchain
std::vector<VkImageView>   swapChainImageViews;
std::vector<VkFramebuffer> swapChainFramebuffers;
VkFormat                   swapChainImageFormat = VK_FORMAT_UNDEFINED;
VkExtent2D                 swapChainExtent{};

// Depth attachment — ours to create, unlike the swapchain images.
VkImage        depthImage = VK_NULL_HANDLE;
VkDeviceMemory depthImageMemory = VK_NULL_HANDLE;
VkImageView    depthImageView = VK_NULL_HANDLE;

// Texture — also ours. Same three objects as depth, plus a sampler.
// The sampler is a SEPARATE object from the image: it holds filtering and
// addressing rules only, and one sampler can serve any number of images.
VkImage        textureImage = VK_NULL_HANDLE;
VkDeviceMemory textureImageMemory = VK_NULL_HANDLE;
VkImageView    textureImageView = VK_NULL_HANDLE;
VkSampler      textureSampler = VK_NULL_HANDLE;

VkRenderPass          renderPass = VK_NULL_HANDLE;
VkDescriptorSetLayout descriptorSetLayout = VK_NULL_HANDLE;
VkPipelineLayout      pipelineLayout = VK_NULL_HANDLE;
VkPipeline            graphicsPipeline = VK_NULL_HANDLE;

VkCommandPool                commandPool = VK_NULL_HANDLE;
std::vector<VkCommandBuffer> commandBuffers;                 // freed with the pool

VkBuffer       vertexBuffer = VK_NULL_HANDLE;
VkDeviceMemory vertexBufferMemory = VK_NULL_HANDLE;
VkBuffer       indexBuffer = VK_NULL_HANDLE;
VkDeviceMemory indexBufferMemory = VK_NULL_HANDLE;

// One per frame in flight — the CPU writes these while the GPU reads the other.
std::vector<VkBuffer>       uniformBuffers;
std::vector<VkDeviceMemory> uniformBuffersMemory;
std::vector<void*>          uniformBuffersMapped;            // persistently mapped

VkDescriptorPool             descriptorPool = VK_NULL_HANDLE;
std::vector<VkDescriptorSet> descriptorSets;                 // freed with the pool

// Per frame-in-flight.
std::vector<VkSemaphore> imageAvailableSemaphores;
std::vector<VkFence>     inFlightFences;

// Per swapchain image — see notes on why this isn't per-frame.
std::vector<VkSemaphore> renderFinishedSemaphores;

uint32_t currentFrame = 0;

QueueFamilyIndices queueIndices;

// ---------------------------------------------------------------
// Validation callback
// ---------------------------------------------------------------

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

// ---------------------------------------------------------------
// Instance helpers
// ---------------------------------------------------------------

bool checkValidationLayerSupport() {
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

std::vector<const char*> getRequiredExtensions() {
    uint32_t glfwCount = 0;
    const char** glfwExts = glfwGetRequiredInstanceExtensions(&glfwCount);

    std::vector<const char*> extensions(glfwExts, glfwExts + glfwCount);

    if (enableValidation) {
        extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    }
    return extensions;
}

void populateDebugMessengerCreateInfo(VkDebugUtilsMessengerCreateInfoEXT& info) {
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

// Extension functions must be looked up manually.

VkResult CreateDebugUtilsMessengerEXT(
    VkInstance instance,
    const VkDebugUtilsMessengerCreateInfoEXT* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkDebugUtilsMessengerEXT* pMessenger)
{
    auto func = (PFN_vkCreateDebugUtilsMessengerEXT)
        vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT");
    return func ? func(instance, pCreateInfo, pAllocator, pMessenger)
        : VK_ERROR_EXTENSION_NOT_PRESENT;
}

void DestroyDebugUtilsMessengerEXT(
    VkInstance instance,
    VkDebugUtilsMessengerEXT messenger,
    const VkAllocationCallbacks* pAllocator)
{
    auto func = (PFN_vkDestroyDebugUtilsMessengerEXT)
        vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT");
    if (func) func(instance, messenger, pAllocator);
}

// ---------------------------------------------------------------
// Instance / surface
// ---------------------------------------------------------------

void createInstance() {
    if (enableValidation && !checkValidationLayerSupport()) {
        throw std::runtime_error("validation layers requested but not available");
    }

    VkApplicationInfo appInfo{};
    appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    appInfo.pApplicationName = "Vulkan Hello";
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

    if (vkCreateInstance(&createInfo, nullptr, &instance) != VK_SUCCESS) {
        throw std::runtime_error("failed to create instance");
    }
}

void setupDebugMessenger() {
    if (!enableValidation) return;

    VkDebugUtilsMessengerCreateInfoEXT info;
    populateDebugMessengerCreateInfo(info);

    if (CreateDebugUtilsMessengerEXT(instance, &info, nullptr, &debugMessenger) != VK_SUCCESS) {
        throw std::runtime_error("failed to set up debug messenger");
    }
}

void createSurface() {
    if (glfwCreateWindowSurface(instance, window, nullptr, &surface) != VK_SUCCESS) {
        throw std::runtime_error("failed to create window surface");
    }
}

// ---------------------------------------------------------------
// Physical device
// ---------------------------------------------------------------

QueueFamilyIndices findQueueFamilies(VkPhysicalDevice dev) {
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

bool checkDeviceExtensionSupport(VkPhysicalDevice dev) {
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

SwapChainSupportDetails querySwapChainSupport(VkPhysicalDevice dev) {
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

bool isDeviceSuitable(VkPhysicalDevice dev) {
    if (!findQueueFamilies(dev).isComplete())  return false;
    if (!checkDeviceExtensionSupport(dev))     return false;

    // Only safe to query after confirming the swapchain extension exists.
    SwapChainSupportDetails support = querySwapChainSupport(dev);
    if (support.formats.empty() || support.presentModes.empty()) return false;

    // NEW: anisotropic filtering is an OPTIONAL core feature. Practically
    // every desktop GPU has it, but the spec doesn't guarantee it, so a
    // device without it is unsuitable now that we ask for it.
    VkPhysicalDeviceFeatures supportedFeatures{};
    vkGetPhysicalDeviceFeatures(dev, &supportedFeatures);
    if (!supportedFeatures.samplerAnisotropy) return false;

    return true;
}

void pickPhysicalDevice() {
    uint32_t count = 0;
    vkEnumeratePhysicalDevices(instance, &count, nullptr);
    if (count == 0) {
        throw std::runtime_error("no GPUs with Vulkan support found");
    }

    std::vector<VkPhysicalDevice> devices(count);
    vkEnumeratePhysicalDevices(instance, &count, devices.data());

    std::cout << "Found " << count << " Vulkan device(s):\n";
    for (const auto& dev : devices) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(dev, &props);
        std::cout << "  - " << props.deviceName
            << (isDeviceSuitable(dev) ? "  [suitable]" : "  [not suitable]")
            << "\n";
    }

    // Prefer a discrete GPU, otherwise take the first suitable one.
    for (const auto& dev : devices) {
        if (!isDeviceSuitable(dev)) continue;

        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(dev, &props);
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            physicalDevice = dev;
            break;
        }
        if (physicalDevice == VK_NULL_HANDLE) {
            physicalDevice = dev;
        }
    }

    if (physicalDevice == VK_NULL_HANDLE) {
        throw std::runtime_error("no suitable GPU found");
    }

    queueIndices = findQueueFamilies(physicalDevice);

    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(physicalDevice, &props);

    std::cout << "\nChose: " << props.deviceName << "\n";
    std::cout << "  Vulkan " << VK_VERSION_MAJOR(props.apiVersion)
        << "." << VK_VERSION_MINOR(props.apiVersion)
        << "." << VK_VERSION_PATCH(props.apiVersion) << "\n";
    std::cout << "  min UBO alignment: "
        << props.limits.minUniformBufferOffsetAlignment << " bytes\n";
    std::cout << "  max sampler anisotropy: "
        << props.limits.maxSamplerAnisotropy << "x\n";
}

// ---------------------------------------------------------------
// Logical device
// ---------------------------------------------------------------

void createLogicalDevice() {
    // Dedupe: graphics and present are often the same family.
    std::set<uint32_t> uniqueFamilies = {
        queueIndices.graphicsFamily.value(),
        queueIndices.presentFamily.value()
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
    // supports them. Checking support in isDeviceSuitable is not enough —
    // using an unrequested feature is undefined behaviour, and validation
    // will say so.
    VkPhysicalDeviceFeatures deviceFeatures{};
    deviceFeatures.samplerAnisotropy = VK_TRUE;   // NEW

    VkDeviceCreateInfo createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    createInfo.queueCreateInfoCount = (uint32_t)queueCreateInfos.size();
    createInfo.pQueueCreateInfos = queueCreateInfos.data();
    createInfo.pEnabledFeatures = &deviceFeatures;
    createInfo.enabledExtensionCount = (uint32_t)deviceExtensions.size();
    createInfo.ppEnabledExtensionNames = deviceExtensions.data();

    // Device layers are deprecated; ignored by modern loaders.
    createInfo.enabledLayerCount = 0;

    if (vkCreateDevice(physicalDevice, &createInfo, nullptr, &device) != VK_SUCCESS) {
        throw std::runtime_error("failed to create logical device");
    }

    // Queues already exist — this just retrieves handles.
    vkGetDeviceQueue(device, queueIndices.graphicsFamily.value(), 0, &graphicsQueue);
    vkGetDeviceQueue(device, queueIndices.presentFamily.value(), 0, &presentQueue);

    std::cout << "\nLogical device created (samplerAnisotropy enabled).\n";
}

// ---------------------------------------------------------------
// Swapchain
// ---------------------------------------------------------------

const char* presentModeName(VkPresentModeKHR mode) {
    switch (mode) {
    case VK_PRESENT_MODE_IMMEDIATE_KHR:    return "IMMEDIATE (tears, lowest latency)";
    case VK_PRESENT_MODE_MAILBOX_KHR:      return "MAILBOX (triple buffered)";
    case VK_PRESENT_MODE_FIFO_KHR:         return "FIFO (v-sync)";
    case VK_PRESENT_MODE_FIFO_RELAXED_KHR: return "FIFO_RELAXED";
    default:                               return "other";
    }
}

VkSurfaceFormatKHR chooseSwapSurfaceFormat(const std::vector<VkSurfaceFormatKHR>& available) {
    for (const auto& f : available) {
        if (f.format == VK_FORMAT_B8G8R8A8_SRGB &&
            f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            return f;
        }
    }
    // Fallback: anything beats failing. May not be sRGB, which would mean
    // handling gamma yourself.
    return available[0];
}

VkPresentModeKHR chooseSwapPresentMode(const std::vector<VkPresentModeKHR>& available) {
    for (const auto& m : available) {
        if (m == VK_PRESENT_MODE_MAILBOX_KHR) return m;
    }
    return VK_PRESENT_MODE_FIFO_KHR;   // always supported
}

VkExtent2D chooseSwapExtent(const VkSurfaceCapabilitiesKHR& caps) {
    // A real size means the surface dictates it; UINT32_MAX means we choose.
    if (caps.currentExtent.width != std::numeric_limits<uint32_t>::max()) {
        return caps.currentExtent;
    }

    // Framebuffer size, not window size — these differ on high-DPI displays.
    int w = 0, h = 0;
    glfwGetFramebufferSize(window, &w, &h);

    VkExtent2D actual{ (uint32_t)w, (uint32_t)h };
    actual.width = std::clamp(actual.width,
        caps.minImageExtent.width,
        caps.maxImageExtent.width);
    actual.height = std::clamp(actual.height,
        caps.minImageExtent.height,
        caps.maxImageExtent.height);
    return actual;
}

void createSwapChain() {
    SwapChainSupportDetails support = querySwapChainSupport(physicalDevice);

    VkSurfaceFormatKHR surfaceFormat = chooseSwapSurfaceFormat(support.formats);
    VkPresentModeKHR   presentMode = chooseSwapPresentMode(support.presentModes);
    VkExtent2D         extent = chooseSwapExtent(support.capabilities);

    // One more than the minimum, so we're not waiting on the driver.
    uint32_t imageCount = support.capabilities.minImageCount + 1;

    // maxImageCount == 0 means "no limit" — don't clamp against it.
    if (support.capabilities.maxImageCount > 0 &&
        imageCount > support.capabilities.maxImageCount) {
        imageCount = support.capabilities.maxImageCount;
    }

    VkSwapchainCreateInfoKHR createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    createInfo.surface = surface;
    createInfo.minImageCount = imageCount;
    createInfo.imageFormat = surfaceFormat.format;
    createInfo.imageColorSpace = surfaceFormat.colorSpace;
    createInfo.imageExtent = extent;
    createInfo.imageArrayLayers = 1;   // >1 only for stereoscopic 3D
    createInfo.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;

    uint32_t families[] = {
        queueIndices.graphicsFamily.value(),
        queueIndices.presentFamily.value()
    };

    if (queueIndices.graphicsFamily != queueIndices.presentFamily) {
        // Shared between two families — simpler, slightly slower.
        createInfo.imageSharingMode = VK_SHARING_MODE_CONCURRENT;
        createInfo.queueFamilyIndexCount = 2;
        createInfo.pQueueFamilyIndices = families;
    }
    else {
        // Single owner — best performance.
        createInfo.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
        createInfo.queueFamilyIndexCount = 0;
        createInfo.pQueueFamilyIndices = nullptr;
    }

    createInfo.preTransform = support.capabilities.currentTransform;
    createInfo.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    createInfo.presentMode = presentMode;
    createInfo.clipped = VK_TRUE;
    createInfo.oldSwapchain = VK_NULL_HANDLE;

    if (vkCreateSwapchainKHR(device, &createInfo, nullptr, &swapChain) != VK_SUCCESS) {
        throw std::runtime_error("failed to create swap chain");
    }

    // The driver may give more images than requested — always query back.
    uint32_t actualCount = 0;
    vkGetSwapchainImagesKHR(device, swapChain, &actualCount, nullptr);
    swapChainImages.resize(actualCount);
    vkGetSwapchainImagesKHR(device, swapChain, &actualCount, swapChainImages.data());

    swapChainImageFormat = surfaceFormat.format;
    swapChainExtent = extent;

    std::cout << "\nSwapchain created.\n";
    std::cout << "  present mode: " << presentModeName(presentMode) << "\n";
    std::cout << "  extent: " << extent.width << " x " << extent.height << "\n";
    std::cout << "  images: " << actualCount << "\n";
}

void createImageViews() {
    swapChainImageViews.resize(swapChainImages.size());

    for (size_t i = 0; i < swapChainImages.size(); i++) {
        VkImageViewCreateInfo createInfo{};
        createInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        createInfo.image = swapChainImages[i];
        createInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
        createInfo.format = swapChainImageFormat;

        createInfo.components.r = VK_COMPONENT_SWIZZLE_IDENTITY;
        createInfo.components.g = VK_COMPONENT_SWIZZLE_IDENTITY;
        createInfo.components.b = VK_COMPONENT_SWIZZLE_IDENTITY;
        createInfo.components.a = VK_COMPONENT_SWIZZLE_IDENTITY;

        createInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        createInfo.subresourceRange.baseMipLevel = 0;
        createInfo.subresourceRange.levelCount = 1;
        createInfo.subresourceRange.baseArrayLayer = 0;
        createInfo.subresourceRange.layerCount = 1;

        if (vkCreateImageView(device, &createInfo, nullptr, &swapChainImageViews[i]) != VK_SUCCESS) {
            throw std::runtime_error("failed to create image view");
        }
    }
}

// ---------------------------------------------------------------
// Shaders
// ---------------------------------------------------------------

std::vector<char> readFile(const std::string& filename) {
    // ate = start at the end, so tellg gives the size immediately
    std::ifstream file(filename, std::ios::ate | std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("failed to open file: " + filename);
    }

    size_t fileSize = (size_t)file.tellg();
    std::vector<char> buffer(fileSize);

    file.seekg(0);
    file.read(buffer.data(), fileSize);
    file.close();

    return buffer;
}

VkShaderModule createShaderModule(const std::vector<char>& code) {
    VkShaderModuleCreateInfo createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    createInfo.codeSize = code.size();

    // SPIR-V is a stream of uint32_t. std::vector<char> gets max_align_t
    // alignment from the default allocator, so this cast is safe.
    createInfo.pCode = reinterpret_cast<const uint32_t*>(code.data());

    VkShaderModule module;
    if (vkCreateShaderModule(device, &createInfo, nullptr, &module) != VK_SUCCESS) {
        throw std::runtime_error("failed to create shader module");
    }
    return module;
}

// ---------------------------------------------------------------
// Depth format selection
// ---------------------------------------------------------------

VkFormat findSupportedFormat(const std::vector<VkFormat>& candidates,
    VkImageTiling tiling,
    VkFormatFeatureFlags features)
{
    for (VkFormat format : candidates) {
        VkFormatProperties props;
        vkGetPhysicalDeviceFormatProperties(physicalDevice, format, &props);

        VkFormatFeatureFlags available =
            (tiling == VK_IMAGE_TILING_LINEAR) ? props.linearTilingFeatures
            : props.optimalTilingFeatures;

        if ((available & features) == features) return format;
    }

    throw std::runtime_error("no supported format among candidates");
}

VkFormat findDepthFormat() {
    // Most precise first. D32_SFLOAT is also what reversed-Z needs later.
    return findSupportedFormat(
        { VK_FORMAT_D32_SFLOAT,
          VK_FORMAT_D32_SFLOAT_S8_UINT,
          VK_FORMAT_D24_UNORM_S8_UINT },
        VK_IMAGE_TILING_OPTIMAL,
        VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT);
}

const char* formatName(VkFormat f) {
    switch (f) {
    case VK_FORMAT_D32_SFLOAT:         return "D32_SFLOAT";
    case VK_FORMAT_D32_SFLOAT_S8_UINT: return "D32_SFLOAT_S8_UINT";
    case VK_FORMAT_D24_UNORM_S8_UINT:  return "D24_UNORM_S8_UINT";
    default:                           return "other";
    }
}

// ---------------------------------------------------------------
// Render pass
// ---------------------------------------------------------------

void createRenderPass() {
    VkAttachmentDescription colorAttachment{};
    colorAttachment.format = swapChainImageFormat;
    colorAttachment.samples = VK_SAMPLE_COUNT_1_BIT;
    colorAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    colorAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    colorAttachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    colorAttachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    colorAttachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    colorAttachment.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

    VkAttachmentDescription depthAttachment{};
    depthAttachment.format = findDepthFormat();
    depthAttachment.samples = VK_SAMPLE_COUNT_1_BIT;
    depthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;

    // Scratch space — nothing needs it after the frame. On tile-based GPUs
    // this means depth never touches main memory at all.
    depthAttachment.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;

    depthAttachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    depthAttachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    depthAttachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    depthAttachment.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

    VkAttachmentReference colorAttachmentRef{};
    colorAttachmentRef.attachment = 0;
    colorAttachmentRef.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

    VkAttachmentReference depthAttachmentRef{};
    depthAttachmentRef.attachment = 1;
    depthAttachmentRef.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &colorAttachmentRef;

    // At most one depth attachment per subpass, so this is a pointer not an array.
    subpass.pDepthStencilAttachment = &depthAttachmentRef;

    // Covers depth as well as colour: depth writes happen in the
    // fragment-test stages, and one depth image is shared across frames.
    VkSubpassDependency dependency{};
    dependency.srcSubpass = VK_SUBPASS_EXTERNAL;
    dependency.dstSubpass = 0;
    dependency.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
        VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    dependency.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    dependency.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
        VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    dependency.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

    // Array order defines the attachment indices used above.
    std::array<VkAttachmentDescription, 2> attachments = {
        colorAttachment, depthAttachment
    };

    VkRenderPassCreateInfo renderPassInfo{};
    renderPassInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    renderPassInfo.attachmentCount = (uint32_t)attachments.size();
    renderPassInfo.pAttachments = attachments.data();
    renderPassInfo.subpassCount = 1;
    renderPassInfo.pSubpasses = &subpass;
    renderPassInfo.dependencyCount = 1;
    renderPassInfo.pDependencies = &dependency;

    if (vkCreateRenderPass(device, &renderPassInfo, nullptr, &renderPass) != VK_SUCCESS) {
        throw std::runtime_error("failed to create render pass");
    }

    std::cout << "\nRender pass created (colour + depth).\n";
}

// ---------------------------------------------------------------
// Descriptor set layout
// ---------------------------------------------------------------

void createDescriptorSetLayout() {
    VkDescriptorSetLayoutBinding uboBinding{};
    uboBinding.binding = 0;   // matches [[vk::binding(0, 0)]]
    uboBinding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    uboBinding.descriptorCount = 1;   // >1 would be an array in the shader

    // Only the vertex stage reads this. Narrow visibility can let the
    // driver skip work on some hardware.
    uboBinding.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    uboBinding.pImmutableSamplers = nullptr;   // samplers only

    // NEW. COMBINED_IMAGE_SAMPLER packs an image view and a sampler into a
    // single descriptor. HLSL keeps Texture2D and SamplerState separate, so
    // the shader marks both with [[vk::combinedImageSampler]] at the SAME
    // binding number and dxc fuses them into this one descriptor.
    VkDescriptorSetLayoutBinding samplerBinding{};
    samplerBinding.binding = 1;   // matches [[vk::binding(1, 0)]]
    samplerBinding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    samplerBinding.descriptorCount = 1;
    samplerBinding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

    // pImmutableSamplers would bake a sampler into the LAYOUT itself, letting
    // the driver specialise the shader. Only worth it for samplers that truly
    // never change. Null keeps the sampler swappable per set.
    samplerBinding.pImmutableSamplers = nullptr;

    std::array<VkDescriptorSetLayoutBinding, 2> bindings = {
        uboBinding, samplerBinding
    };

    VkDescriptorSetLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.bindingCount = (uint32_t)bindings.size();
    layoutInfo.pBindings = bindings.data();

    if (vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr,
        &descriptorSetLayout) != VK_SUCCESS) {
        throw std::runtime_error("failed to create descriptor set layout");
    }

    std::cout << "Descriptor set layout created (UBO + combined image sampler).\n";
}

// ---------------------------------------------------------------
// Graphics pipeline
// ---------------------------------------------------------------

void createGraphicsPipeline() {
    auto vertCode = readFile(std::string(SHADER_DIR) + "/triangle.vert.spv");
    auto fragCode = readFile(std::string(SHADER_DIR) + "/triangle.frag.spv");

    VkShaderModule vertModule = createShaderModule(vertCode);
    VkShaderModule fragModule = createShaderModule(fragCode);

    VkPipelineShaderStageCreateInfo vertStage{};
    vertStage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    vertStage.stage = VK_SHADER_STAGE_VERTEX_BIT;
    vertStage.module = vertModule;
    vertStage.pName = "main";      // must match dxc's -E flag

    VkPipelineShaderStageCreateInfo fragStage{};
    fragStage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    fragStage.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    fragStage.module = fragModule;
    fragStage.pName = "main";

    VkPipelineShaderStageCreateInfo stages[] = { vertStage, fragStage };

    // Must stay alive until vkCreateGraphicsPipelines — the struct holds pointers.
    auto bindingDescription = Vertex::getBindingDescription();
    auto attributeDescriptions = Vertex::getAttributeDescriptions();

    VkPipelineVertexInputStateCreateInfo vertexInput{};
    vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vertexInput.vertexBindingDescriptionCount = 1;
    vertexInput.pVertexBindingDescriptions = &bindingDescription;
    vertexInput.vertexAttributeDescriptionCount = (uint32_t)attributeDescriptions.size();
    vertexInput.pVertexAttributeDescriptions = attributeDescriptions.data();

    VkPipelineInputAssemblyStateCreateInfo inputAssembly{};
    inputAssembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    inputAssembly.primitiveRestartEnable = VK_FALSE;

    // Dynamic: set per-frame in the command buffer.
    std::vector<VkDynamicState> dynamicStates = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR
    };

    VkPipelineDynamicStateCreateInfo dynamicState{};
    dynamicState.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamicState.dynamicStateCount = (uint32_t)dynamicStates.size();
    dynamicState.pDynamicStates = dynamicStates.data();

    // Counts still required even when the values are dynamic.
    VkPipelineViewportStateCreateInfo viewportState{};
    viewportState.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewportState.viewportCount = 1;
    viewportState.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rasterizer{};
    rasterizer.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rasterizer.depthClampEnable = VK_FALSE;
    rasterizer.rasterizerDiscardEnable = VK_FALSE;
    rasterizer.polygonMode = VK_POLYGON_MODE_FILL;
    rasterizer.lineWidth = 1.0f;
    rasterizer.cullMode = VK_CULL_MODE_NONE;   // quads must stay visible when they spin
    rasterizer.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rasterizer.depthBiasEnable = VK_FALSE;

    VkPipelineMultisampleStateCreateInfo multisampling{};
    multisampling.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisampling.sampleShadingEnable = VK_FALSE;
    multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo depthStencil{};
    depthStencil.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    depthStencil.depthTestEnable = VK_TRUE;
    depthStencil.depthWriteEnable = VK_TRUE;   // FALSE for transparent passes

    // Vulkan depth: 0 = near, 1 = far. Nearer wins.
    depthStencil.depthCompareOp = VK_COMPARE_OP_LESS;

    depthStencil.depthBoundsTestEnable = VK_FALSE;
    depthStencil.stencilTestEnable = VK_FALSE;

    // blendEnable = FALSE means overwrite.
    VkPipelineColorBlendAttachmentState colorBlendAttachment{};
    colorBlendAttachment.colorWriteMask =
        VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
        VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    colorBlendAttachment.blendEnable = VK_FALSE;

    VkPipelineColorBlendStateCreateInfo colorBlending{};
    colorBlending.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    colorBlending.logicOpEnable = VK_FALSE;
    colorBlending.attachmentCount = 1;
    colorBlending.pAttachments = &colorBlendAttachment;

    // The pipeline bakes in which descriptor sets its shaders may access.
    VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutInfo.setLayoutCount = 1;
    layoutInfo.pSetLayouts = &descriptorSetLayout;
    layoutInfo.pushConstantRangeCount = 0;

    if (vkCreatePipelineLayout(device, &layoutInfo, nullptr, &pipelineLayout) != VK_SUCCESS) {
        throw std::runtime_error("failed to create pipeline layout");
    }

    VkGraphicsPipelineCreateInfo pipelineInfo{};
    pipelineInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    pipelineInfo.stageCount = 2;
    pipelineInfo.pStages = stages;
    pipelineInfo.pVertexInputState = &vertexInput;
    pipelineInfo.pInputAssemblyState = &inputAssembly;
    pipelineInfo.pViewportState = &viewportState;
    pipelineInfo.pRasterizationState = &rasterizer;
    pipelineInfo.pMultisampleState = &multisampling;
    pipelineInfo.pDepthStencilState = &depthStencil;
    pipelineInfo.pColorBlendState = &colorBlending;
    pipelineInfo.pDynamicState = &dynamicState;
    pipelineInfo.layout = pipelineLayout;
    pipelineInfo.renderPass = renderPass;
    pipelineInfo.subpass = 0;
    pipelineInfo.basePipelineHandle = VK_NULL_HANDLE;

    // VK_NULL_HANDLE here is a pipeline cache — worth adding later.
    if (vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1,
        &pipelineInfo, nullptr, &graphicsPipeline) != VK_SUCCESS) {
        throw std::runtime_error("failed to create graphics pipeline");
    }

    // The pipeline has taken what it needs from the modules.
    vkDestroyShaderModule(device, fragModule, nullptr);
    vkDestroyShaderModule(device, vertModule, nullptr);

    std::cout << "Graphics pipeline created (depth test on).\n";
}

// ---------------------------------------------------------------
// Memory, buffers, images
// ---------------------------------------------------------------

uint32_t findMemoryType(uint32_t typeFilter, VkMemoryPropertyFlags properties) {
    VkPhysicalDeviceMemoryProperties memProps;
    vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memProps);

    for (uint32_t i = 0; i < memProps.memoryTypeCount; i++) {
        // typeFilter is a bitmask: bit i set means type i is allowed here.
        bool typeAllowed = (typeFilter & (1u << i)) != 0;

        // Must have ALL requested properties, may have more.
        bool hasProps = (memProps.memoryTypes[i].propertyFlags & properties) == properties;

        if (typeAllowed && hasProps) return i;
    }

    throw std::runtime_error("failed to find suitable memory type");
}

void createBuffer(VkDeviceSize size,
    VkBufferUsageFlags usage,
    VkMemoryPropertyFlags properties,
    VkBuffer& buffer,
    VkDeviceMemory& bufferMemory)
{
    VkBufferCreateInfo bufferInfo{};
    bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferInfo.size = size;
    bufferInfo.usage = usage;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;   // one queue family

    if (vkCreateBuffer(device, &bufferInfo, nullptr, &buffer) != VK_SUCCESS) {
        throw std::runtime_error("failed to create buffer");
    }

    // The buffer exists but has no memory yet.
    VkMemoryRequirements memReq;
    vkGetBufferMemoryRequirements(device, buffer, &memReq);

    VkMemoryAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocInfo.allocationSize = memReq.size;   // may exceed `size` due to alignment
    allocInfo.memoryTypeIndex = findMemoryType(memReq.memoryTypeBits, properties);

    // In real code this is where VMA takes over — one allocation per buffer
    // hits Vulkan's ~4096 allocation limit quickly.
    if (vkAllocateMemory(device, &allocInfo, nullptr, &bufferMemory) != VK_SUCCESS) {
        throw std::runtime_error("failed to allocate buffer memory");
    }

    vkBindBufferMemory(device, buffer, bufferMemory, 0);
}

void createImage(uint32_t width, uint32_t height,
    VkFormat format,
    VkImageTiling tiling,
    VkImageUsageFlags usage,
    VkMemoryPropertyFlags properties,
    VkImage& image,
    VkDeviceMemory& imageMemory)
{
    VkImageCreateInfo imageInfo{};
    imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.extent.width = width;
    imageInfo.extent.height = height;
    imageInfo.extent.depth = 1;     // 1 for a 2D image, not 0
    imageInfo.mipLevels = 1;
    imageInfo.arrayLayers = 1;
    imageInfo.format = format;

    // OPTIMAL = driver-defined swizzled layout. Faster, CPU-opaque.
    imageInfo.tiling = tiling;

    // Nothing to preserve — depth is cleared every frame, and the texture
    // gets its contents from a copy, not from whatever was here before.
    imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    imageInfo.usage = usage;
    imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (vkCreateImage(device, &imageInfo, nullptr, &image) != VK_SUCCESS) {
        throw std::runtime_error("failed to create image");
    }

    // Same two-step as buffers: the image has no memory until we bind some.
    VkMemoryRequirements memReq;
    vkGetImageMemoryRequirements(device, image, &memReq);

    VkMemoryAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocInfo.allocationSize = memReq.size;
    allocInfo.memoryTypeIndex = findMemoryType(memReq.memoryTypeBits, properties);

    if (vkAllocateMemory(device, &allocInfo, nullptr, &imageMemory) != VK_SUCCESS) {
        throw std::runtime_error("failed to allocate image memory");
    }

    vkBindImageMemory(device, image, imageMemory, 0);
}

// ---------------------------------------------------------------
// One-shot command buffers
//
// Factored out of copyBuffer — textures need the same
// allocate / record / submit / wait / free dance three more times.
// ---------------------------------------------------------------

VkCommandBuffer beginSingleTimeCommands() {
    VkCommandBufferAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandPool = commandPool;
    allocInfo.commandBufferCount = 1;

    VkCommandBuffer cmd;
    vkAllocateCommandBuffers(device, &allocInfo, &cmd);

    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;   // hint: used once
    vkBeginCommandBuffer(cmd, &beginInfo);

    return cmd;
}

void endSingleTimeCommands(VkCommandBuffer cmd) {
    vkEndCommandBuffer(cmd);

    VkSubmitInfo submitInfo{};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &cmd;

    vkQueueSubmit(graphicsQueue, 1, &submitInfo, VK_NULL_HANDLE);

    // Blunt: stalls the whole queue. Fine for one-off load-time work,
    // wrong for anything per-frame — use a fence there instead.
    vkQueueWaitIdle(graphicsQueue);

    vkFreeCommandBuffers(device, commandPool, 1, &cmd);
}

void copyBuffer(VkBuffer src, VkBuffer dst, VkDeviceSize size) {
    VkCommandBuffer cmd = beginSingleTimeCommands();

    VkBufferCopy copyRegion{};
    copyRegion.srcOffset = 0;
    copyRegion.dstOffset = 0;
    copyRegion.size = size;
    vkCmdCopyBuffer(cmd, src, dst, 1, &copyRegion);

    endSingleTimeCommands(cmd);
}

// ---------------------------------------------------------------
// Pipeline barriers and image layout transitions
// ---------------------------------------------------------------

// A VkImage is always in some LAYOUT — a declared statement of "this memory
// is currently arranged for purpose X". The render pass handles layouts for
// its own attachments (UNDEFINED -> COLOR_ATTACHMENT -> PRESENT_SRC). A
// texture never goes through a render pass, so we do it by hand.
//
// vkCmdPipelineBarrier does three things at once:
//   1. execution dependency — srcStage finishes before dstStage begins
//   2. memory dependency    — srcAccessMask writes become VISIBLE to
//                             dstAccessMask reads (cache flush / invalidate)
//   3. layout transition    — oldLayout -> newLayout
//
// src* describes the PAST (what already happened, that we wait on).
// dst* describes the FUTURE (what's coming, that must see it).
void transitionImageLayout(VkImage image,
    VkFormat format,
    VkImageLayout oldLayout,
    VkImageLayout newLayout)
{
    VkCommandBuffer cmd = beginSingleTimeCommands();

    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.oldLayout = oldLayout;
    barrier.newLayout = newLayout;

    // Not transferring ownership between queue families. IGNORED, not 0 —
    // 0 is a real family index and would mean an actual ownership transfer.
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;

    barrier.image = image;
    barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    barrier.subresourceRange.baseMipLevel = 0;
    barrier.subresourceRange.levelCount = 1;
    barrier.subresourceRange.baseArrayLayer = 0;
    barrier.subresourceRange.layerCount = 1;

    VkPipelineStageFlags srcStage;
    VkPipelineStageFlags dstStage;

    if (oldLayout == VK_IMAGE_LAYOUT_UNDEFINED &&
        newLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
    {
        // Nothing has ever touched this image, so there is nothing to wait
        // on and nothing to make visible. srcAccessMask = 0 is correct here,
        // not lazy.
        barrier.srcAccessMask = 0;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;

        srcStage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;   // earliest possible point
        dstStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    }
    else if (oldLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL &&
        newLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
    {
        // The copy wrote through the transfer stage; the fragment shader is
        // about to read it. Finishing the write is not enough — it may sit in
        // a cache the sampler doesn't read from, hence the memory dependency.
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

        srcStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        dstStage = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    }
    else {
        throw std::invalid_argument("unsupported layout transition");
    }

    vkCmdPipelineBarrier(cmd,
        srcStage, dstStage,
        0,             // dependency flags (BY_REGION becomes useful later)
        0, nullptr,    // global memory barriers
        0, nullptr,    // buffer memory barriers
        1, &barrier);  // image memory barriers

    endSingleTimeCommands(cmd);
}

// You cannot memcpy into a VkImage. OPTIMAL tiling means the driver stores
// texels in a vendor-specific swizzled order so that a 2D neighbourhood sits
// close together in memory — which is what makes sampling fast. Only the GPU
// knows that order, so the CPU writes a flat buffer and the GPU does the
// swizzling as part of this copy.
void copyBufferToImage(VkBuffer buffer, VkImage image,
    uint32_t width, uint32_t height)
{
    VkCommandBuffer cmd = beginSingleTimeCommands();

    VkBufferImageCopy region{};
    region.bufferOffset = 0;

    // 0 means "tightly packed": rows are exactly `width` texels with no
    // padding. Non-zero would describe a source that has row padding.
    region.bufferRowLength = 0;
    region.bufferImageHeight = 0;

    region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    region.imageSubresource.mipLevel = 0;
    region.imageSubresource.baseArrayLayer = 0;
    region.imageSubresource.layerCount = 1;

    region.imageOffset = { 0, 0, 0 };
    region.imageExtent = { width, height, 1 };

    // The layout argument is a promise about the image's CURRENT layout.
    // Lie here and validation catches it immediately.
    vkCmdCopyBufferToImage(cmd, buffer, image,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        1, &region);

    endSingleTimeCommands(cmd);
}

// ---------------------------------------------------------------
// Texture
// ---------------------------------------------------------------

// Fallback so a missing PNG doesn't block the build.
std::vector<uint8_t> generateCheckerboard(int size, int cell) {
    std::vector<uint8_t> pixels((size_t)size * size * 4);

    for (int y = 0; y < size; y++) {
        for (int x = 0; x < size; x++) {
            bool light = ((x / cell) + (y / cell)) % 2 == 0;
            size_t i = ((size_t)y * size + x) * 4;

            uint8_t v = light ? 230 : 35;

            // Horizontal gradient, so linear filtering and anisotropy have
            // something visible to work on.
            uint8_t g = (uint8_t)(v * (0.55f + 0.45f * (float)x / size));

            pixels[i + 0] = v;
            pixels[i + 1] = g;
            pixels[i + 2] = (uint8_t)(255 - v);
            pixels[i + 3] = 255;
        }
    }
    return pixels;
}

void createTextureImage() {
    int texWidth = 0, texHeight = 0, texChannels = 0;
    std::string path = std::string(ASSET_DIR) + "/texture.png";

    // STBI_rgb_alpha forces 4 channels out regardless of what's in the file,
    // so the Vulkan format stays fixed at R8G8B8A8. Three-channel formats
    // are poorly supported by GPUs anyway.
    stbi_uc* pixels = stbi_load(path.c_str(), &texWidth, &texHeight,
        &texChannels, STBI_rgb_alpha);

    std::vector<uint8_t> fallback;
    const uint8_t* srcPixels = nullptr;

    if (pixels) {
        std::cout << "\nTexture: " << path << " ("
            << texWidth << "x" << texHeight
            << ", " << texChannels << " channels in file)\n";
        srcPixels = pixels;
    }
    else {
        std::cout << "\nTexture: no file at " << path
            << " — using generated checkerboard\n";
        texWidth = 256;
        texHeight = 256;
        fallback = generateCheckerboard(256, 32);
        srcPixels = fallback.data();
    }

    VkDeviceSize imageSize = (VkDeviceSize)texWidth * texHeight * 4;

    // 1. Staging buffer — CPU-writable, linear.
    VkBuffer       stagingBuffer;
    VkDeviceMemory stagingMemory;
    createBuffer(imageSize,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        stagingBuffer, stagingMemory);

    void* mapped = nullptr;
    vkMapMemory(device, stagingMemory, 0, imageSize, 0, &mapped);
    memcpy(mapped, srcPixels, (size_t)imageSize);
    vkUnmapMemory(device, stagingMemory);

    if (pixels) stbi_image_free(pixels);

    // 2. The real image — VRAM, optimal tiling.
    //
    //    R8G8B8A8_SRGB rather than _UNORM: the sampler hardware converts
    //    sRGB -> linear on every read, for free, and the sRGB swapchain
    //    converts back on write. This is Unity's "sRGB (Color Texture)"
    //    checkbox, expressed as a format instead of a setting.
    //
    //    usage says what we'll do with it: receive a copy, and be sampled.
    //    Omit SAMPLED_BIT and the descriptor write fails validation.
    createImage((uint32_t)texWidth, (uint32_t)texHeight,
        VK_FORMAT_R8G8B8A8_SRGB,
        VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        textureImage, textureImageMemory);

    // 3. UNDEFINED -> TRANSFER_DST, copy, TRANSFER_DST -> SHADER_READ_ONLY.
    //    Three separate submits, each with its own queue wait. Wasteful —
    //    batching all three into one command buffer is an easy win later.
    transitionImageLayout(textureImage, VK_FORMAT_R8G8B8A8_SRGB,
        VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

    copyBufferToImage(stagingBuffer, textureImage,
        (uint32_t)texWidth, (uint32_t)texHeight);

    transitionImageLayout(textureImage, VK_FORMAT_R8G8B8A8_SRGB,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

    vkDestroyBuffer(device, stagingBuffer, nullptr);
    vkFreeMemory(device, stagingMemory, nullptr);

    std::cout << "  uploaded " << imageSize << " bytes via staging buffer\n";
}

void createTextureImageView() {
    // Same shape as the depth view — different aspect and format.
    // Third near-identical copy of this block now; worth factoring into
    // createImageView(image, format, aspect) at refactor time.
    VkImageViewCreateInfo viewInfo{};
    viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image = textureImage;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = VK_FORMAT_R8G8B8A8_SRGB;

    viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    viewInfo.subresourceRange.baseMipLevel = 0;
    viewInfo.subresourceRange.levelCount = 1;
    viewInfo.subresourceRange.baseArrayLayer = 0;
    viewInfo.subresourceRange.layerCount = 1;

    if (vkCreateImageView(device, &viewInfo, nullptr, &textureImageView) != VK_SUCCESS) {
        throw std::runtime_error("failed to create texture image view");
    }
}

void createTextureSampler() {
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(physicalDevice, &props);

    // Note what is NOT in here: any reference to an image. A sampler is pure
    // filtering rules, and one sampler can serve thousands of textures. This
    // separation is what makes bindless rendering possible later.
    VkSamplerCreateInfo samplerInfo{};
    samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;

    samplerInfo.magFilter = VK_FILTER_LINEAR;   // one texel covers many pixels
    samplerInfo.minFilter = VK_FILTER_LINEAR;   // one pixel covers many texels

    // What happens outside [0,1]. REPEAT tiles; CLAMP_TO_EDGE stretches the
    // border texel; CLAMP_TO_BORDER uses borderColor below.
    samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;

    // Requires the device feature enabled in createLogicalDevice.
    samplerInfo.anisotropyEnable = VK_TRUE;
    samplerInfo.maxAnisotropy = props.limits.maxSamplerAnisotropy;

    samplerInfo.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK;

    // FALSE = UVs are 0..1. TRUE would mean 0..width, 0..height, which is
    // occasionally handy but disables mips and anisotropy.
    samplerInfo.unnormalizedCoordinates = VK_FALSE;

    // Only for shadow-map comparison samplers (percentage-closer filtering).
    samplerInfo.compareEnable = VK_FALSE;
    samplerInfo.compareOp = VK_COMPARE_OP_ALWAYS;

    samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    samplerInfo.mipLodBias = 0.0f;
    samplerInfo.minLod = 0.0f;
    samplerInfo.maxLod = 0.0f;   // one mip level so far

    if (vkCreateSampler(device, &samplerInfo, nullptr, &textureSampler) != VK_SUCCESS) {
        throw std::runtime_error("failed to create texture sampler");
    }

    std::cout << "  sampler: linear, repeat, "
        << props.limits.maxSamplerAnisotropy << "x anisotropic\n";
}

// Shared staging upload: vertex and index buffers differ only in usage flags.
void createDeviceLocalBuffer(const void* srcData,
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    VkBuffer& buffer,
    VkDeviceMemory& bufferMemory)
{
    // 1. Staging buffer: CPU-writable, slow for the GPU.
    VkBuffer       stagingBuffer;
    VkDeviceMemory stagingMemory;
    createBuffer(size,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        stagingBuffer, stagingMemory);

    // 2. Copy the data in.
    void* mapped = nullptr;
    vkMapMemory(device, stagingMemory, 0, size, 0, &mapped);
    memcpy(mapped, srcData, (size_t)size);
    vkUnmapMemory(device, stagingMemory);

    // 3. Real buffer: VRAM, fast for the GPU, unreachable from the CPU.
    createBuffer(size,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | usage,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        buffer, bufferMemory);

    // 4. GPU-side transfer, then drop the staging buffer.
    copyBuffer(stagingBuffer, buffer, size);

    vkDestroyBuffer(device, stagingBuffer, nullptr);
    vkFreeMemory(device, stagingMemory, nullptr);
}

// ---------------------------------------------------------------
// Depth resources
// ---------------------------------------------------------------

void createDepthResources() {
    VkFormat depthFormat = findDepthFormat();

    createImage(swapChainExtent.width, swapChainExtent.height,
        depthFormat,
        VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        depthImage, depthImageMemory);

    VkImageViewCreateInfo viewInfo{};
    viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image = depthImage;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = depthFormat;

    // DEPTH, not COLOR — this is what makes it a depth view.
    viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    viewInfo.subresourceRange.baseMipLevel = 0;
    viewInfo.subresourceRange.levelCount = 1;
    viewInfo.subresourceRange.baseArrayLayer = 0;
    viewInfo.subresourceRange.layerCount = 1;

    if (vkCreateImageView(device, &viewInfo, nullptr, &depthImageView) != VK_SUCCESS) {
        throw std::runtime_error("failed to create depth image view");
    }

    // The render pass transitions UNDEFINED -> DEPTH_STENCIL_ATTACHMENT_OPTIMAL
    // for us, so no manual barrier is needed here.
    std::cout << "Depth buffer: " << formatName(depthFormat) << " "
        << swapChainExtent.width << "x" << swapChainExtent.height << "\n";
}

// ---------------------------------------------------------------
// Framebuffers
// ---------------------------------------------------------------

void createFramebuffers() {
    swapChainFramebuffers.resize(swapChainImageViews.size());

    for (size_t i = 0; i < swapChainImageViews.size(); i++) {
        // Order must match the render pass attachment array.
        // One depth view shared by all framebuffers — only one frame
        // writes depth at a time, enforced by the subpass dependency.
        std::array<VkImageView, 2> attachments = {
            swapChainImageViews[i],
            depthImageView
        };

        VkFramebufferCreateInfo framebufferInfo{};
        framebufferInfo.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        framebufferInfo.renderPass = renderPass;   // must be compatible
        framebufferInfo.attachmentCount = (uint32_t)attachments.size();
        framebufferInfo.pAttachments = attachments.data();
        framebufferInfo.width = swapChainExtent.width;
        framebufferInfo.height = swapChainExtent.height;
        framebufferInfo.layers = 1;

        if (vkCreateFramebuffer(device, &framebufferInfo, nullptr,
            &swapChainFramebuffers[i]) != VK_SUCCESS) {
            throw std::runtime_error("failed to create framebuffer");
        }
    }

    std::cout << "Framebuffers created: " << swapChainFramebuffers.size() << "\n";
}

// ---------------------------------------------------------------
// Command pool
// ---------------------------------------------------------------

void createCommandPool() {
    VkCommandPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;

    // Lets us reset individual buffers instead of the whole pool.
    poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    poolInfo.queueFamilyIndex = queueIndices.graphicsFamily.value();

    if (vkCreateCommandPool(device, &poolInfo, nullptr, &commandPool) != VK_SUCCESS) {
        throw std::runtime_error("failed to create command pool");
    }
}

// ---------------------------------------------------------------
// Geometry buffers
// ---------------------------------------------------------------

void createVertexBuffer() {
    VkDeviceSize size = sizeof(vertices[0]) * vertices.size();
    createDeviceLocalBuffer(vertices.data(), size,
        VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
        vertexBuffer, vertexBufferMemory);

    std::cout << "\nVertex buffer: " << size << " bytes ("
        << vertices.size() << " vertices, "
        << sizeof(Vertex) << " bytes each)\n";
}

void createIndexBuffer() {
    VkDeviceSize size = sizeof(indices[0]) * indices.size();
    createDeviceLocalBuffer(indices.data(), size,
        VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
        indexBuffer, indexBufferMemory);

    std::cout << "Index buffer:  " << size << " bytes ("
        << indices.size() << " indices)\n";
}

// ---------------------------------------------------------------
// Uniform buffers and descriptors
// ---------------------------------------------------------------

void createUniformBuffers() {
    VkDeviceSize bufferSize = sizeof(UniformBufferObject);

    uniformBuffers.resize(MAX_FRAMES_IN_FLIGHT);
    uniformBuffersMemory.resize(MAX_FRAMES_IN_FLIGHT);
    uniformBuffersMapped.resize(MAX_FRAMES_IN_FLIGHT);

    for (int i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
        // Host-visible, not device-local + staging: this changes every frame,
        // so a staged copy would cost far more than the slower reads save.
        createBuffer(bufferSize,
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            uniformBuffers[i], uniformBuffersMemory[i]);

        // Persistent mapping: map once, keep the pointer for the app's lifetime.
        vkMapMemory(device, uniformBuffersMemory[i], 0, bufferSize, 0,
            &uniformBuffersMapped[i]);
    }

    std::cout << "Uniform buffers: " << MAX_FRAMES_IN_FLIGHT
        << " x " << bufferSize << " bytes (persistently mapped)\n";
}

void createDescriptorPool() {
    // Declare up front how many descriptors of each type will be handed out.
    // The texture is shared across frames, but each SET still needs its own
    // image-sampler descriptor, so this is per frame in flight too.
    std::array<VkDescriptorPoolSize, 2> poolSizes{};

    poolSizes[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    poolSizes[0].descriptorCount = MAX_FRAMES_IN_FLIGHT;

    poolSizes[1].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;   // NEW
    poolSizes[1].descriptorCount = MAX_FRAMES_IN_FLIGHT;

    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.poolSizeCount = (uint32_t)poolSizes.size();
    poolInfo.pPoolSizes = poolSizes.data();
    poolInfo.maxSets = MAX_FRAMES_IN_FLIGHT;

    if (vkCreateDescriptorPool(device, &poolInfo, nullptr, &descriptorPool) != VK_SUCCESS) {
        throw std::runtime_error("failed to create descriptor pool");
    }
}

void createDescriptorSets() {
    // Same layout for every set; the allocator wants one entry each.
    std::vector<VkDescriptorSetLayout> layouts(MAX_FRAMES_IN_FLIGHT, descriptorSetLayout);

    VkDescriptorSetAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocInfo.descriptorPool = descriptorPool;
    allocInfo.descriptorSetCount = MAX_FRAMES_IN_FLIGHT;
    allocInfo.pSetLayouts = layouts.data();

    descriptorSets.resize(MAX_FRAMES_IN_FLIGHT);
    if (vkAllocateDescriptorSets(device, &allocInfo, descriptorSets.data()) != VK_SUCCESS) {
        throw std::runtime_error("failed to allocate descriptor sets");
    }

    // The sets exist but point at nothing yet — writing is a separate step.
    for (int i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
        VkDescriptorBufferInfo bufferInfo{};
        bufferInfo.buffer = uniformBuffers[i];
        bufferInfo.offset = 0;
        bufferInfo.range = sizeof(UniformBufferObject);

        // NEW. imageLayout here is a PROMISE about what layout the image will
        // be in when a shader reads through this descriptor. We put it into
        // SHADER_READ_ONLY_OPTIMAL at load time and never move it again, so
        // the promise holds. Break it and validation complains at DRAW time,
        // not here — the descriptor write itself looks fine.
        VkDescriptorImageInfo imageInfo{};
        imageInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        imageInfo.imageView = textureImageView;
        imageInfo.sampler = textureSampler;

        std::array<VkWriteDescriptorSet, 2> writes{};

        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].dstSet = descriptorSets[i];
        writes[0].dstBinding = 0;
        writes[0].dstArrayElement = 0;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        writes[0].descriptorCount = 1;
        writes[0].pBufferInfo = &bufferInfo;

        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[1].dstSet = descriptorSets[i];
        writes[1].dstBinding = 1;
        writes[1].dstArrayElement = 0;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[1].descriptorCount = 1;
        writes[1].pImageInfo = &imageInfo;   // pImageInfo, not pBufferInfo

        vkUpdateDescriptorSets(device, (uint32_t)writes.size(), writes.data(), 0, nullptr);
    }

    std::cout << "Descriptor sets: " << MAX_FRAMES_IN_FLIGHT << " (UBO + texture)\n";
}

void updateUniformBuffer(uint32_t frameIndex) {
    static auto startTime = std::chrono::high_resolution_clock::now();
    auto now = std::chrono::high_resolution_clock::now();
    float time = std::chrono::duration<float>(now - startTime).count();

    UniformBufferObject ubo{};

    // Spin 90 degrees per second about the Z axis.
    ubo.model = glm::rotate(glm::mat4(1.0f),
        time * glm::radians(90.0f),
        glm::vec3(0.0f, 0.0f, 1.0f));

    // Camera at (2,2,2) looking at the origin, Z is up.
    ubo.view = glm::lookAt(glm::vec3(2.0f, 2.0f, 2.0f),
        glm::vec3(0.0f, 0.0f, 0.0f),
        glm::vec3(0.0f, 0.0f, 1.0f));

    // Aspect from the swapchain, not the window constants.
    ubo.proj = glm::perspective(glm::radians(45.0f),
        swapChainExtent.width / (float)swapChainExtent.height,
        0.1f, 10.0f);

    // glm builds OpenGL projections, where NDC Y points up. Vulkan's points
    // down. One sign flip fixes the whole pipeline.
    ubo.proj[1][1] *= -1;

    // No flush needed: the memory is HOST_COHERENT.
    memcpy(uniformBuffersMapped[frameIndex], &ubo, sizeof(ubo));
}

// ---------------------------------------------------------------
// Command buffers
// ---------------------------------------------------------------

void createCommandBuffers() {
    commandBuffers.resize(MAX_FRAMES_IN_FLIGHT);

    VkCommandBufferAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocInfo.commandPool = commandPool;

    // PRIMARY can be submitted to a queue; SECONDARY can only be
    // called from a primary buffer.
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = (uint32_t)commandBuffers.size();

    if (vkAllocateCommandBuffers(device, &allocInfo, commandBuffers.data()) != VK_SUCCESS) {
        throw std::runtime_error("failed to allocate command buffers");
    }
}

void recordCommandBuffer(VkCommandBuffer cmd, uint32_t imageIndex) {
    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;

    if (vkBeginCommandBuffer(cmd, &beginInfo) != VK_SUCCESS) {
        throw std::runtime_error("failed to begin recording command buffer");
    }

    // One clear value per attachment, same order as the render pass.
    // Colour is given in linear space; the sRGB format converts on write.
    std::array<VkClearValue, 2> clearValues{};
    clearValues[0].color = { { 0.02f, 0.02f, 0.05f, 1.0f } };
    clearValues[1].depthStencil = { 1.0f, 0 };   // 1.0 = far plane

    VkRenderPassBeginInfo rpInfo{};
    rpInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rpInfo.renderPass = renderPass;
    rpInfo.framebuffer = swapChainFramebuffers[imageIndex];
    rpInfo.renderArea.offset = { 0, 0 };
    rpInfo.renderArea.extent = swapChainExtent;
    rpInfo.clearValueCount = (uint32_t)clearValues.size();
    rpInfo.pClearValues = clearValues.data();

    // INLINE = commands recorded here, not in secondary buffers.
    vkCmdBeginRenderPass(cmd, &rpInfo, VK_SUBPASS_CONTENTS_INLINE);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, graphicsPipeline);

    // Required because we declared these dynamic.
    VkViewport viewport{};
    viewport.x = 0.0f;
    viewport.y = 0.0f;
    viewport.width = (float)swapChainExtent.width;
    viewport.height = (float)swapChainExtent.height;
    viewport.minDepth = 0.0f;
    viewport.maxDepth = 1.0f;
    vkCmdSetViewport(cmd, 0, 1, &viewport);

    VkRect2D scissor{};
    scissor.offset = { 0, 0 };
    scissor.extent = swapChainExtent;
    vkCmdSetScissor(cmd, 0, 1, &scissor);

    // Bind at binding point 0, matching the binding description.
    VkBuffer     vertexBuffers[] = { vertexBuffer };
    VkDeviceSize offsets[] = { 0 };
    vkCmdBindVertexBuffers(cmd, 0, 1, vertexBuffers, offsets);

    // UINT16 matches std::vector<uint16_t>. Use UINT32 above 65535 vertices.
    vkCmdBindIndexBuffer(cmd, indexBuffer, 0, VK_INDEX_TYPE_UINT16);

    // Bind this frame's descriptor set at set 0. The '0' is firstSet —
    // the set number the shader sees in [[vk::binding(binding, set)]].
    // The texture rides inside this same set, so no extra bind call.
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
        pipelineLayout, 0, 1,
        &descriptorSets[currentFrame], 0, nullptr);

    // indexCount, instanceCount, firstIndex, vertexOffset, firstInstance
    vkCmdDrawIndexed(cmd, (uint32_t)indices.size(), 1, 0, 0, 0);

    vkCmdEndRenderPass(cmd);

    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) {
        throw std::runtime_error("failed to record command buffer");
    }
}

// ---------------------------------------------------------------
// Synchronization
// ---------------------------------------------------------------

void createSyncObjects() {
    imageAvailableSemaphores.resize(MAX_FRAMES_IN_FLIGHT);
    inFlightFences.resize(MAX_FRAMES_IN_FLIGHT);

    // Per image, not per frame: present waits on this, and acquire order
    // is not guaranteed to follow the frame counter.
    renderFinishedSemaphores.resize(swapChainImages.size());

    VkSemaphoreCreateInfo semaphoreInfo{};
    semaphoreInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;

    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;

    // Start signalled, or the first vkWaitForFences blocks forever.
    fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;

    for (int i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
        if (vkCreateSemaphore(device, &semaphoreInfo, nullptr, &imageAvailableSemaphores[i]) != VK_SUCCESS ||
            vkCreateFence(device, &fenceInfo, nullptr, &inFlightFences[i]) != VK_SUCCESS) {
            throw std::runtime_error("failed to create per-frame sync objects");
        }
    }

    for (size_t i = 0; i < renderFinishedSemaphores.size(); i++) {
        if (vkCreateSemaphore(device, &semaphoreInfo, nullptr, &renderFinishedSemaphores[i]) != VK_SUCCESS) {
            throw std::runtime_error("failed to create per-image semaphore");
        }
    }

    std::cout << "Sync objects created.\n";
}

// ---------------------------------------------------------------
// Draw
// ---------------------------------------------------------------

void drawFrame() {
    // 1. Wait until this frame slot's previous work is done.
    vkWaitForFences(device, 1, &inFlightFences[currentFrame], VK_TRUE, UINT64_MAX);

    // 2. Get an image. Returns immediately; the semaphore signals when ready.
    uint32_t imageIndex = 0;
    VkResult acquire = vkAcquireNextImageKHR(
        device, swapChain, UINT64_MAX,
        imageAvailableSemaphores[currentFrame],
        VK_NULL_HANDLE, &imageIndex);

    if (acquire == VK_ERROR_OUT_OF_DATE_KHR) {
        // Swapchain no longer matches the surface (minimize, resize).
        // Proper fix is recreation; skipping the frame for now.
        return;
    }
    if (acquire != VK_SUCCESS && acquire != VK_SUBOPTIMAL_KHR) {
        throw std::runtime_error("failed to acquire swap chain image");
    }

    // 3. Safe to write this slot's uniforms — the fence above proved the
    //    GPU is done reading them.
    updateUniformBuffer(currentFrame);

    // 4. Reset AFTER the early-return above, or we deadlock next frame.
    vkResetFences(device, 1, &inFlightFences[currentFrame]);

    // 5. Record.
    vkResetCommandBuffer(commandBuffers[currentFrame], 0);
    recordCommandBuffer(commandBuffers[currentFrame], imageIndex);

    // 6. Submit.
    VkSemaphore          waitSemaphores[] = { imageAvailableSemaphores[currentFrame] };
    VkPipelineStageFlags waitStages[] = { VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT };
    VkSemaphore          signalSemaphores[] = { renderFinishedSemaphores[imageIndex] };

    VkSubmitInfo submitInfo{};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;

    // Only the colour-output stage waits. Vertex work can start immediately.
    submitInfo.waitSemaphoreCount = 1;
    submitInfo.pWaitSemaphores = waitSemaphores;
    submitInfo.pWaitDstStageMask = waitStages;

    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &commandBuffers[currentFrame];

    submitInfo.signalSemaphoreCount = 1;
    submitInfo.pSignalSemaphores = signalSemaphores;

    if (vkQueueSubmit(graphicsQueue, 1, &submitInfo, inFlightFences[currentFrame]) != VK_SUCCESS) {
        throw std::runtime_error("failed to submit draw command buffer");
    }

    // 7. Present.
    VkPresentInfoKHR presentInfo{};
    presentInfo.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    presentInfo.waitSemaphoreCount = 1;
    presentInfo.pWaitSemaphores = signalSemaphores;
    presentInfo.swapchainCount = 1;
    presentInfo.pSwapchains = &swapChain;
    presentInfo.pImageIndices = &imageIndex;

    VkResult present = vkQueuePresentKHR(presentQueue, &presentInfo);
    if (present != VK_SUCCESS &&
        present != VK_SUBOPTIMAL_KHR &&
        present != VK_ERROR_OUT_OF_DATE_KHR) {
        throw std::runtime_error("failed to present swap chain image");
    }

    // 8. Next frame slot.
    currentFrame = (currentFrame + 1) % MAX_FRAMES_IN_FLIGHT;
}

// ---------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------

int main() {
    glfwInit();
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);   // no OpenGL context
    glfwWindowHint(GLFW_RESIZABLE, GLFW_FALSE);     // no swapchain recreation yet

    window = glfwCreateWindow(WIDTH, HEIGHT, "Vulkan", nullptr, nullptr);
    if (!window) {
        std::cerr << "failed to create window\n";
        glfwTerminate();
        return 1;
    }

    try {
        createInstance();
        setupDebugMessenger();
        createSurface();
        pickPhysicalDevice();
        createLogicalDevice();
        createSwapChain();
        createImageViews();
        createRenderPass();
        createDescriptorSetLayout();   // before the pipeline — its layout needs this
        createGraphicsPipeline();
        createCommandPool();           // before depth: createImage is independent,
        // but buffers below need the pool
        createDepthResources();        // framebuffers need the depth view
        createFramebuffers();
        createTextureImage();          // needs the command pool: staging copy + barriers
        createTextureImageView();
        createTextureSampler();
        createVertexBuffer();
        createIndexBuffer();
        createUniformBuffers();
        createDescriptorPool();
        createDescriptorSets();        // needs the pool, the uniform buffers,
        // AND the texture view + sampler
        createCommandBuffers();
        createSyncObjects();
    }
    catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        glfwDestroyWindow(window);
        glfwTerminate();
        return 1;
    }

    std::cout << "\nRendering. Close the window to exit.\n";

    double lastReport = glfwGetTime();
    int frames = 0;

    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();

        try {
            drawFrame();
        }
        catch (const std::exception& e) {
            std::cerr << e.what() << "\n";
            break;
        }

        frames++;
        double now = glfwGetTime();
        if (now - lastReport >= 1.0) {
            std::cout << "  " << frames << " fps\n";
            frames = 0;
            lastReport = now;
        }
    }

    // The GPU is probably still working. Never destroy in-use objects.
    vkDeviceWaitIdle(device);

    // Teardown in reverse order of creation.
    for (auto sem : renderFinishedSemaphores) {
        vkDestroySemaphore(device, sem, nullptr);
    }
    for (int i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
        vkDestroySemaphore(device, imageAvailableSemaphores[i], nullptr);
        vkDestroyFence(device, inFlightFences[i], nullptr);
    }

    // Destroying the pool frees its descriptor sets too.
    vkDestroyDescriptorPool(device, descriptorPool, nullptr);
    vkDestroyDescriptorSetLayout(device, descriptorSetLayout, nullptr);

    // vkFreeMemory implicitly unmaps.
    for (int i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
        vkDestroyBuffer(device, uniformBuffers[i], nullptr);
        vkFreeMemory(device, uniformBuffersMemory[i], nullptr);
    }

    // Buffer and its memory are separate objects — buffer first.
    vkDestroyBuffer(device, indexBuffer, nullptr);
    vkFreeMemory(device, indexBufferMemory, nullptr);
    vkDestroyBuffer(device, vertexBuffer, nullptr);
    vkFreeMemory(device, vertexBufferMemory, nullptr);

    // Sampler, view, image, memory. The sampler doesn't actually reference
    // the image, but it was created last so it goes first.
    vkDestroySampler(device, textureSampler, nullptr);
    vkDestroyImageView(device, textureImageView, nullptr);
    vkDestroyImage(device, textureImage, nullptr);
    vkFreeMemory(device, textureImageMemory, nullptr);

    for (auto fb : swapChainFramebuffers) {
        vkDestroyFramebuffer(device, fb, nullptr);
    }

    // View, image, memory — three objects, reverse order.
    vkDestroyImageView(device, depthImageView, nullptr);
    vkDestroyImage(device, depthImage, nullptr);
    vkFreeMemory(device, depthImageMemory, nullptr);

    // Destroying the pool frees its command buffers too.
    vkDestroyCommandPool(device, commandPool, nullptr);

    vkDestroyPipeline(device, graphicsPipeline, nullptr);
    vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
    vkDestroyRenderPass(device, renderPass, nullptr);

    for (auto view : swapChainImageViews) {
        vkDestroyImageView(device, view, nullptr);
    }
    // Swapchain images are NOT destroyed — the swapchain owns them.
    vkDestroySwapchainKHR(device, swapChain, nullptr);

    vkDestroyDevice(device, nullptr);
    vkDestroySurfaceKHR(instance, surface, nullptr);
    if (enableValidation) {
        DestroyDebugUtilsMessengerEXT(instance, debugMessenger, nullptr);
    }
    vkDestroyInstance(instance, nullptr);

    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}