// ---------------------------------------------------------------
// vma_impl.cpp
//
// VMA is header-only: exactly one translation unit must define
// VMA_IMPLEMENTATION before including it, and this is that unit.
//
// It deliberately does NOT include vk_common.h. The macros below must be set
// before vk_mem_alloc.h is first seen, and pulling in a header that already
// included it would silence them via the include guard — producing a build
// that links but calls into null function pointers at runtime.
//
// Keeping the file this small also keeps VMA's ~20k lines out of every
// incremental rebuild.
// ---------------------------------------------------------------

#include <volk.h>

#define VMA_STATIC_VULKAN_FUNCTIONS 0
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 1
#define VMA_IMPLEMENTATION
#include <vk_mem_alloc.h>
