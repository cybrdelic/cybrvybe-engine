// Immutable shading streams migrate after the BLAS build. The old buffers
// remain alive through the submission fence, including prior ray dispatches.
void VkAccelManager::streamGeometry(const VkContext& ctx,VkCommandBuffer cmd,glm::vec3 eye,u32 slot,bool pressure){
    m_streamEye = eye;
    m_hasStreamEye = true;
    auto& retired=m_retiredPages[slot&1];
    for(auto& old:retired) destroyBuffer(ctx,old);
    retired.clear();
    auto& batch=m_interactiveBatch;
    if(!batch.valid || m_pages.empty() || street_perf::baseline) return;
    struct Move { VkDeviceAddress old,vb,ib; };
    std::array<Move,4> changes{};
    unsigned count=0;
    VkDeviceSize bytes=0;
    const auto allocate=[&](const GpuBuffer& src,GpuBuffer& dst,bool remote){
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size=src.size;
        info.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT|
            VK_BUFFER_USAGE_TRANSFER_DST_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT|
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
        VmaAllocationCreateInfo options{};
        options.usage=remote ? VMA_MEMORY_USAGE_AUTO_PREFER_HOST : VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        options.flags=VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
        if(remote){
            options.flags|=VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
            options.requiredFlags=VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
        }else options.requiredFlags=VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        if(vmaCreateBufferWithAlignment(ctx.allocator(),&info,&options,16,&dst.buffer,&dst.allocation,nullptr)!=VK_SUCCESS){
            dst={};return false;
        }
        VkMemoryPropertyFlags flags{};
        vmaGetAllocationMemoryProperties(ctx.allocator(),dst.allocation,&flags);
        if(remote && (flags&VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)){
            destroyBuffer(ctx,dst);return false;
        }
        VkBufferDeviceAddressInfo addr{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        addr.buffer=dst.buffer;
        dst.size=src.size;
        dst.address=vkGetBufferDeviceAddress(ctx.device(),&addr);
        return true;
    };
    static const bool eager=aether::envCStr("IV_EAGER_GEOMETRY")!=nullptr;
    // Baked coastal cells also migrate during normal overlap frames.
    const float farLimit=pressure?96.f:148.f;
    for(size_t i=0;i<m_pages.size() && count<changes.size() && bytes<2097152;++i){
        auto& p=m_pages[m_pageCursor++%m_pages.size()];
        const auto offset=p.center-eye;
        const float boundary=(p.remote?farLimit-32.f:farLimit)+p.radius;
        const bool remote=glm::dot(offset,offset)>boundary*boundary;
        if(remote==p.remote || (remote && !pressure && !eager))continue;
        auto& root=m_meshes[p.mesh];
        auto& gm=p.part?root.parts[p.part-1]:root;
        auto& v=gm.vertexBuffer;auto& ib=gm.indexBuffer;
        if(!v.size || !ib.size || v.size+ib.size>4194304 || gm.dynamic)continue;
        if(remote && m_remoteBytes+v.size+ib.size>256ull*1024*1024)continue;
        GpuBuffer nextV{},nextI{};
        if(!allocate(v,nextV,remote))break;
        if(!allocate(ib,nextI,remote)){destroyBuffer(ctx,nextV);break;}
        changes[count++]={v.address,nextV.address,nextI.address};
        auto copy=[&](GpuBuffer& old,GpuBuffer next){
            VkBufferCopy region{0,0,old.size};
            vkCmdCopyBuffer(cmd,old.buffer,next.buffer,1,&region);
            retired.push_back(old);old=next;
        };
        copy(v,nextV);copy(ib,nextI);
        bytes+=v.size+ib.size;
        if(remote)m_remoteBytes+=v.size+ib.size;
        else m_remoteBytes-=v.size+ib.size;
        p.remote=remote;
    }
    if(street_perf::enabled){
        street_perf::append("remoteBytes",double(m_remoteBytes));
        street_perf::append("pageCopy",double(bytes));
    }
    if(!count)return;
    VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    barrier.srcStageMask=VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    barrier.srcAccessMask=VK_ACCESS_2_TRANSFER_WRITE_BIT;
    barrier.dstStageMask=VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    barrier.dstAccessMask=VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount=1;dep.pMemoryBarriers=&barrier;
    vkCmdPipelineBarrier2(cmd,&dep);
    for(size_t k=0;k<batch.metadata.size();++k){
        auto& m=batch.metadata[k];
        for(unsigned i=0;i<count;++i) if(m.vertexAddress==changes[i].old){
            m.vertexAddress=changes[i].vb;m.indexAddress=changes[i].ib;
            if(k<batch.changed.size()) batch.changed[k]|=0x02u; // Metadata BDA only; TLAS unchanged
            break;
        }
    }
    batch.allStaticUnchanged=false;
}
