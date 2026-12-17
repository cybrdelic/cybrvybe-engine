#pragma once

#include "gpu/vk_accel.hpp"
#include "gpu/shader_compiler.hpp"
#include "core/log.hpp"
#include "core/street_perf.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace aether::deformation {
struct Push {
    VkDeviceAddress dst, fixedAddr, frameAddr;
    u32 count, kind;
};
static_assert(sizeof(Push)==32);

inline void create(const VkContext& ctx,VkPipelineLayout& layout,VkPipeline& pipeline,VkPipelineCache cache=VK_NULL_HANDLE) {
    ShaderCompiler compiler;
    auto module=compiler.createComputeShaderModule(ctx.device(),"deform.comp");
    if (!module) return;
    VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(Push)};
    VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    li.pushConstantRangeCount=1;
    li.pPushConstantRanges=&range;
    if(vkCreatePipelineLayout(ctx.device(),&li,nullptr,&layout)==VK_SUCCESS){
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.layout=layout;
        ci.stage={VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module=module;
        ci.stage.pName="main";
        if(vkCreateComputePipelines(ctx.device(),cache,1,&ci,nullptr,&pipeline)!=VK_SUCCESS)
            pipeline=VK_NULL_HANDLE;
    }
    vkDestroyShaderModule(ctx.device(),module,nullptr);
    AETHER_INFO("Deform","Street vertex deformation: %s",pipeline?"compute":"CPU fallback");
}

inline void release(const VkContext& ctx,GpuMeshBLAS& gm){
    destroyBuffer(ctx,gm.deformFrame[0]);
    destroyBuffer(ctx,gm.deformFrame[1]);
    destroyBuffer(ctx,gm.deformFixed);
}

// Called only after the fence protecting both the previous dispatch and
// its BLAS reads. Fixed bindings are uploaded once per rig revision.
inline void write(const VkContext& ctx,GpuBuffer& buf,const std::vector<u8>& bytes) {
    if(!buf.buffer || buf.size<bytes.size()){
        destroyBuffer(ctx,buf);
        buf=createBuffer(ctx,bytes.size(),VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                         VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,true,16);
    }
    std::memcpy(buf.mapped,bytes.data(),bytes.size());
    AETHER_CHECK_VK(vmaFlushAllocation(ctx.allocator(),buf.allocation,0,bytes.size()));
}

inline void dispatch(const VkContext& ctx,VkCommandBuffer cmd,VkPipelineLayout layout,
                     GpuMeshBLAS& gm,MeshData& mesh,u32 frameSlot=0u) {
    auto& in=mesh.deform;
    if(in.kind!=1 && (!gm.deformFixed.buffer || gm.deformRevision!=in.revision || gm.deformKind!=in.kind)) {
        if(gm.deformFixed.buffer) vkDeviceWaitIdle(ctx.device());
        write(ctx,gm.deformFixed,in.fixed);
        gm.deformRevision=in.revision;
        gm.deformKind=in.kind;
    }
    auto& frameBuf=gm.deformFrame[frameSlot & 1u];
    write(ctx,frameBuf,in.frame);
    Push p{gm.currVB().address,gm.deformFixed.address,frameBuf.address,gm.vertexCount,in.kind};
    const u32 threads=in.kind==1 ? (gm.vertexCount/85)*16 : gm.vertexCount;
    auto submit=[&]{
        vkCmdPushConstants(cmd,layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
        vkCmdDispatch(cmd,(threads+127)/128,1,1);
    };
    submit();
    if(mesh.resetPrevVb){
        p.dst=gm.prevVB().address;
        submit();
        mesh.resetPrevVb=false;
    }
    in.pending=false;
}

inline void barrier(const VkContext& ctx,VkCommandBuffer cmd,bool validate){
    VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    b.srcStageMask=VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    b.srcAccessMask=VK_ACCESS_2_SHADER_WRITE_BIT;
    b.dstStageMask=VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                   (ctx.supportsRayTracingPipeline()?VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR:0ull) |
                   (validate?VK_PIPELINE_STAGE_2_HOST_BIT:0ull);
    b.dstAccessMask=VK_ACCESS_2_SHADER_READ_BIT | (validate?VK_ACCESS_2_HOST_READ_BIT:0ull);
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount=1;
    dep.pMemoryBarriers=&b;
    vkCmdPipelineBarrier2(cmd,&dep);
}

// Optional private numerical check. Sample each active stream across its
// entire length, then compare the GPU result only after its fence signals.
struct Check {
    size_t mesh;
    u32 vertex, kind;
    VertexGPU cpu;
};
inline thread_local std::vector<Check> checks;
inline void capture(size_t index,const MeshData& mesh) {
    static thread_local u32 offset=0;
    const auto stride=std::max<size_t>(1,mesh.vertices.size()/64);
    for(size_t i=(offset++ % stride);i<mesh.vertices.size();i+=stride)
        checks.push_back({index,static_cast<u32>(i),mesh.deform.kind,mesh.vertices[i]});
}
inline void verify(const VkContext& ctx,const std::vector<GpuMeshBLAS>& meshes){
    if(checks.empty())return;
    size_t last=~size_t(0);
    u32 n[7]{};
    float worst[7]{};
    for(const auto& check:checks){
        if(check.kind>=7u) continue;
        const auto& vb=meshes.at(check.mesh).currVB();
        if(check.mesh!=last) {
            AETHER_CHECK_VK(vmaInvalidateAllocation(ctx.allocator(),vb.allocation,0,vb.size));
            last=check.mesh;
        }
        VertexGPU gpu;
        std::memcpy(&gpu,static_cast<const u8*>(vb.mapped)+sizeof(gpu)*check.vertex,sizeof(gpu));
        float a[16],b[16];
        std::memcpy(a,&gpu,sizeof(a));
        std::memcpy(b,&check.cpu,sizeof(b));
        ++n[check.kind];
        for(int i=0;i<16;++i){
            const float delta=std::abs(a[i]-b[i]);
            worst[check.kind]=std::max(worst[check.kind],std::isfinite(delta)?delta:1e10f);
        }
    }
    AETHER_INFO("DeformCheck","palm %u %.9g hair %u %.9g skin %u %.9g",
        n[1],worst[1],n[2],worst[2],n[3],worst[3]);
    if(n[5]) AETHER_INFO("PanelCheck","vertices %u max %.9g",n[5],worst[5]);
    if(n[6]) AETHER_INFO("RodCageCheck","vertices %u max %.9g",n[6],worst[6]);
    checks.clear();
}
} // namespace aether::deformation
