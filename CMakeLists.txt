cmake_minimum_required(VERSION 3.20)
project(VulkanHello)

set(CMAKE_CXX_STANDARD 20)

find_package(Vulkan REQUIRED)
find_package(glfw3 CONFIG REQUIRED)
find_package(glm CONFIG REQUIRED)

# stb is header-only, so vcpkg's port exposes an include dir rather than
# a link target. Note the capital S — the config file is StbConfig.cmake.
find_package(Stb REQUIRED)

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
    get_filename_component(BASE ${SRC} NAME_WLE)          # triangle.vert.hlsl -> triangle.vert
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

compile_hlsl(triangle.vert.hlsl vs_6_0)
compile_hlsl(triangle.frag.hlsl ps_6_0)

add_custom_target(Shaders ALL DEPENDS ${SPV_FILES})

# ---------------------------------------------------------------
# Application
# ---------------------------------------------------------------

add_executable(VulkanHello main.cpp)
add_dependencies(VulkanHello Shaders)

# Absolute paths so the exe finds its data regardless of working directory.
# Fine for development; a shipped build would use relative paths.
target_compile_definitions(VulkanHello PRIVATE
    SHADER_DIR="${SHADER_BINARY_DIR}"
    ASSET_DIR="${CMAKE_CURRENT_SOURCE_DIR}/assets"
)

target_include_directories(VulkanHello PRIVATE
    ${Stb_INCLUDE_DIR}
)

target_link_libraries(VulkanHello PRIVATE
    Vulkan::Vulkan
    glfw
    glm::glm
)