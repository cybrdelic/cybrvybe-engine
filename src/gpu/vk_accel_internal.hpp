#pragma once

#include "gpu/vk_accel.hpp"

namespace aether {
namespace accel_detail {
void releaseMesh(const VkContext& ctx, GpuMeshBLAS& m);
} // namespace accel_detail
} // namespace aether
