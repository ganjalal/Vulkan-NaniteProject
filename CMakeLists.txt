# 3.21 minimum: that's the release where FindVulkan started providing the
# Vulkan::Headers target, which is what we link instead of Vulkan::Vulkan now
# that volk owns the entry points.
cmake_minimum_required(VERSION 3.21)
project(VulkanNaniteProject)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Vulkan REQUIRED)
find_package(glfw3 CONFIG REQUIRED)
find_package(glm CONFIG REQUIRED)

# Header-only ports. Stb ships a config file (note the capital S —
# StbConfig.cmake); cgltf ships nothing but the header, so it has to be
# located by filename instead. find_path searches CMAKE_PREFIX_PATH, which
# the vcpkg toolchain has already pointed at the installed tree.
find_package(Stb REQUIRED)
find_path(CGLTF_INCLUDE_DIRS "cgltf.h" REQUIRED)

# volk: the meta-loader. volk::volk brings the loader with it; the
# volk::volk_headers variant is for when you load Vulkan yourself.
find_package(volk CONFIG REQUIRED)

# VMA is header-only too, but ships a proper CMake target.
find_package(VulkanMemoryAllocator CONFIG REQUIRED)

# ---------------------------------------------------------------
# Shader compilation: HLSL -> SPIR-V via dxc
# ---------------------------------------------------------------

find_program(DXC_EXECUTABLE
    NAMES dxc
    HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin"
    REQUIRED
)
message(STATUS "Using dxc: ${DXC_EXECUTABLE}")

set(SHADER_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/shaders)
set(SHADER_BINARY_DIR ${CMAKE_CURRENT_BINARY_DIR}/shaders)
file(MAKE_DIRECTORY ${SHADER_BINARY_DIR})

set(SPV_FILES "")

# compile_hlsl(<file in shaders/> <dxc profile>)
function(compile_hlsl SRC PROFILE)
    get_filename_component(BASE ${SRC} NAME_WLE)          # mesh.vert.hlsl -> mesh.vert
    set(OUT ${SHADER_BINARY_DIR}/${BASE}.spv)

    add_custom_command(
        OUTPUT  ${OUT}
        COMMAND ${DXC_EXECUTABLE}
                -spirv
                -T ${PROFILE}
                -E main
                -fspv-target-env=vulkan1.3
                ${SHADER_SOURCE_DIR}/${SRC}
                -Fo ${OUT}
        DEPENDS ${SHADER_SOURCE_DIR}/${SRC}
        COMMENT "dxc: ${SRC} -> ${BASE}.spv"
        VERBATIM
    )

    set(SPV_FILES ${SPV_FILES} ${OUT} PARENT_SCOPE)
endfunction()

compile_hlsl(mesh.vert.hlsl vs_6_0)
compile_hlsl(mesh.frag.hlsl ps_6_0)

add_custom_target(Shaders ALL DEPENDS ${SPV_FILES})

# ---------------------------------------------------------------
# Application
# ---------------------------------------------------------------

# Listed explicitly rather than globbed: CMake can't detect a new file
# appearing under a GLOB without a reconfigure, which produces confusing
# "undefined symbol" errors. Add new files here by hand.
set(SOURCES
    src/main.cpp
    src/camera.cpp
    src/model.cpp
    src/renderer.cpp
    src/vk_context.cpp
    src/vk_pipeline.cpp
    src/vk_resources.cpp
    src/vk_swapchain.cpp
    src/vma_impl.cpp
)

set(HEADERS
    src/camera.h
    src/model.h
    src/renderer.h
    src/vk_common.h
    src/vk_context.h
    src/vk_pipeline.h
    src/vk_resources.h
    src/vk_swapchain.h
)

add_executable(VulkanHello ${SOURCES} ${HEADERS})
add_dependencies(VulkanHello Shaders)

# Absolute paths so the exe finds its data regardless of working directory.
# Fine for development; a shipped build would use relative paths.
target_compile_definitions(VulkanHello PRIVATE
    SHADER_DIR="${SHADER_BINARY_DIR}"
    ASSET_DIR="${CMAKE_CURRENT_SOURCE_DIR}/assets"
)

target_include_directories(VulkanHello PRIVATE
    src
    ${Stb_INCLUDE_DIR}
    ${CGLTF_INCLUDE_DIRS}
)

# NOTE: Vulkan::Vulkan is gone. volk loads every entry point at runtime, so
# linking the static import library would give you two competing definitions
# of every vkFoo symbol. Vulkan::Headers provides the headers without them.
#
# stb and cgltf are absent here on purpose — header-only libraries have no
# library to link, only an include path.
target_link_libraries(VulkanHello PRIVATE
    Vulkan::Headers
    volk::volk
    GPUOpen::VulkanMemoryAllocator
    glfw
    glm::glm
)

# Groups the files in the Visual Studio solution explorer to match the folder
# layout instead of dumping everything into one flat list.
source_group(TREE ${CMAKE_CURRENT_SOURCE_DIR}/src FILES ${SOURCES} ${HEADERS})