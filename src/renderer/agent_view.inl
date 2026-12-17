// Included in renderer_capture.cpp. This pass never enters the presenter,
// runs simulation, or writes to a live descriptor, history or scene buffer.
// Immediate submissions fence each strip. Only a background pipeline
// compilation may still be running here. Never wait for it on a UI frame.
bool Renderer::drainAgentView() {
    if (m_agent.build.valid() &&
        m_agent.build.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return false;
    releaseAgentView();
    if (m_agentPipe) vkDestroyPipeline(m_ctx.device(), m_agentPipe, nullptr);
    m_agentPipe = VK_NULL_HANDLE;
    return true;
}

void Renderer::releaseAgentView() {
    auto& v = m_agent;
    if (v.build.valid()) {
        try {
            if (auto pending = v.build.get()) vkDestroyPipeline(m_ctx.device(), pending, nullptr);
        } catch (...) { AETHER_INFO("Agent", "Discarded failed pipeline build"); }
    }
    if (v.pool) vkDestroyDescriptorPool(m_ctx.device(), v.pool, nullptr);
    destroyBuffer(m_ctx, v.camera);
    destroyBuffer(m_ctx, v.settings);
    destroyBuffer(m_ctx, v.lights);
    destroyImage(m_ctx, v.average);
    destroyImage(m_ctx, v.display);
    v = {};
}

Renderer::ViewResult Renderer::sampleAgentView(PhysicalCamera& camera, u32 sample, u32 strip, u32 strips,
                                                const std::string& finalPng) {
    constexpr u32 w = 768, h = 576;
    auto& v = m_agent;
    const auto device = m_ctx.device();
    const auto& scene = m_boundScene[0];
    if (!sample || strip >= strips || (h/8)%strips || !scene.tlas || scene.tlas != m_accel.tlas() ||
        scene.generation != m_accel.tlasGeneration()) return ViewResult::Failed;
    if (!ensurePathtraceRefPipeline(true))
        return v.build.valid() ? ViewResult::Compiling : ViewResult::Failed;
    if (!v.pool) {
        VkDescriptorPoolSize sizes[] = {
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16},
            {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1},
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, m_maxBindlessTextures + 48},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 47}
        };
        VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pi.maxSets = 2;
        pi.poolSizeCount = u32(std::size(sizes));
        pi.pPoolSizes = sizes;
        if (vkCreateDescriptorPool(device, &pi, nullptr, &v.pool) != VK_SUCCESS) return ViewResult::Failed;
        VkDescriptorSetLayout layouts[] = {m_set0Layout, m_set1Layout};
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = v.pool;
        ai.descriptorSetCount = 2;
        ai.pSetLayouts = layouts;
        if (vkAllocateDescriptorSets(device, &ai, v.sets) != VK_SUCCESS) {
            releaseAgentView();
            return ViewResult::Failed;
        }
        v.camera = createBuffer(m_ctx, sizeof(CameraUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO, true);
        v.lights = createBuffer(m_ctx, MAX_DYNAMIC_LIGHTS*sizeof(DynamicLightGPU), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO, true);
        v.settings = createBuffer(m_ctx, sizeof(RenderSettingsUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO, true);
        v.average = createImage2D(m_ctx, w, h, VK_FORMAT_R32G32B32A32_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT);
        v.display = createImage2D(m_ctx, w, h, VK_FORMAT_R16G16B16A16_SFLOAT,
                                  VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        VkDescriptorBufferInfo cam{v.camera.buffer, 0, sizeof(CameraUBO)}, settings{v.settings.buffer, 0, sizeof(RenderSettingsUBO)};
        VkDescriptorImageInfo avg{VK_NULL_HANDLE, v.average.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo out{VK_NULL_HANDLE, v.display.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorBufferInfo lights{v.lights.buffer,0,MAX_DYNAMIC_LIGHTS*sizeof(DynamicLightGPU)};
        VkWriteDescriptorSet writes[] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, v.sets[0], 14, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &lights},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, v.sets[0], 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &cam},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, v.sets[0], 1, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &settings},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, v.sets[1], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &avg},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, v.sets[1], 9, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &out}
        };
        vkUpdateDescriptorSets(device, u32(std::size(writes)), writes, 0, nullptr);
    }

    // Copy descriptor references only. Refresh them after each live frame
    // in case a TLAS, animated instance buffer or texture changed.
    VkCopyDescriptorSet refs[18]{};
    u32 n = 0;
    for (u32 i = 2; i < 20; ++i) {
        if(i==14)continue; // Camera-local lights use a private buffer.
        const u32 count = i == 6 ? u32(m_boundTextures.size()) : 1u;
        if (count) refs[n++] = {VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET, nullptr, scene.set, i, 0, v.sets[0], i, 0, count};
    }
    vkUpdateDescriptorSets(device, 0, nullptr, n, refs);
    if (sample == 1 && strip == 0) {
        camera.updateBasis(w, h);
        CameraUBO cam{};
        camera.fillUBO(cam);
        std::memcpy(v.camera.mapped, &cam, sizeof(cam));
        vmaFlushAllocation(m_ctx.allocator(), v.camera.allocation, 0, sizeof(cam));
        std::memcpy(&v.lighting, m_settingsUBO[m_lastCompletedSlot & 1u].mapped, sizeof(v.lighting));
        auto lights=m_viewLights[m_lastCompletedSlot & 1u].select(camera.position);
        v.lighting.dynamicLightCount=u32(lights.size());
        if(!lights.empty()){
            auto bytes=lights.size()*sizeof(DynamicLightGPU);
            std::memcpy(v.lights.mapped, lights.data(), bytes);
            vmaFlushAllocation(m_ctx.allocator(),v.lights.allocation,0,bytes);
        }
        v.lighting.width = w;
        v.lighting.height = h;
        v.lighting.spp = 1;
        // Native pixels and reference jitter, even if Play is upscaling.
        v.lighting.renderScale = 1.f;
        v.lighting.flags &= ~(RF_RESTIR_DI | RF_DLSS_ACTIVE | RF_DENOISER | RF_AUTO_EXPOSURE);
        v.lighting.flags |= RF_OFFLINE_REFERENCE;
        v.lighting.exposureEV100 = camera.computeManualEV100();
        AETHER_INFO("Agent", "Resident TLAS generation %llu, textures %u, view targets %u bytes",
                    (unsigned long long)scene.generation, u32(m_boundTextures.size()), w*h*24);
    }
    v.lighting.frameIndex = sample - 1;
    v.lighting.accumFrameCount = sample;
    std::memcpy(v.settings.mapped, &v.lighting, sizeof(v.lighting));
    vmaFlushAllocation(m_ctx.allocator(), v.settings.allocation, 0, sizeof(v.lighting));
    m_ctx.immediateSubmit([&](VkCommandBuffer c) {
        // Order scene writes (including acceleration builds) and the last
        // sample before this read on the renderer's graphics queue.
        VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &barrier, 0, nullptr, 0, nullptr);
        for (auto* img : {&v.average, &v.display}) {
            if (img->currentLayout != VK_IMAGE_LAYOUT_UNDEFINED) continue;
            transitionImageLayout(c, img->image, img->currentLayout, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            img->currentLayout = VK_IMAGE_LAYOUT_GENERAL;
        }
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_agentPipe);
        vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_mainPipeLayout, 0, 2, v.sets, 0, nullptr);
        const u32 rows = (h/8)/strips;
        vkCmdDispatchBase(c, 0, strip*rows, 0, w/8, rows, 1);
    });
    return finalPng.empty() || saveImageToPNG(m_ctx, v.display, finalPng) ? ViewResult::Rendered : ViewResult::Failed;
}
