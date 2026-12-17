#include "core/street_perf.hpp"
#include "core/engine_config.hpp"
#include "core/spike_watchdog.hpp"
#include "renderer/frame_work.hpp"
#include "gpu/vk_accel.hpp"
#include "gpu/vk_deform.hpp"
#include "gpu/mesh_clusters.hpp"
#include "scene/wind_breeze.hpp"
#include "core/log.hpp"

#include <algorithm>
#include <array>
#include <execution>
#include <atomic>
#include <cmath>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <thread>

#include "gpu/vk_accel_internal.hpp"

namespace aether {

using accel_detail::releaseMesh;

#include "gpu/geometry_residency.inl"

void VkAccelManager::collectInstances(const Scene& scene, InstanceBatch& batch) const {
    const bool cacheSlots=!referenceFrameWork && &batch==&m_interactiveBatch;
    const bool retain=cacheSlots && batch.valid && batch.clearVersion==scene.clearVersion() &&
        batch.topology==scene.topologyVersion() && batch.staticInputs.size()==batch.vk.size() &&
        batch.staticInputs.size()==batch.metadata.size();
    batch.layoutTopology=0;
    if(!retain) batch.staticInputs.clear();
    batch.changed.clear();
    batch.allStaticUnchanged=false;
    batch.valid=false;
    if(m_syncedClearVersion!=scene.clearVersion() || m_syncedTopologyVersion!=scene.topologyVersion())return;
    batch.dynamicSlots.clear();
    batch.motion=false;
    const auto& reg=scene.registry();
    const auto& mrView=reg.view<MeshRenderer>();
    auto& vkInstances=batch.vk;
    auto& outInstances=batch.metadata;
    vkInstances.reserve(mrView.size());
    outInstances.reserve(mrView.size());
    batch.dynamic = scene.hasActiveStormRain();
    const u32 stormMat=batch.dynamic && !referenceFrameWork ? scene.stormMaterialId() : ~0u;
    const auto* renderers=reg.components<MeshRenderer>();
    const auto* transforms=reg.components<Transform>();
    const auto* previous=reg.components<PrevTransform>();
    const auto* winds=reg.components<aether::wind::Breeze>();
    const auto* rigid=reg.components<RigidBody>();
    const auto* cloth=reg.components<ClothBody>();
    const auto* skin=reg.components<SkinnedMesh>();
    const auto* nodes=reg.components<AnimatedNode>();
    const auto* dynTf=reg.components<DynamicTransform>();
    const auto* vfx=reg.components<VisualEffect>();
    // Retain storm raindrops and pooled VisualEffect destruction/VFX slots with mask=0 when hidden
    // so toggling mr.visible keeps TLAS count & topoHash invariant (MODE_UPDATE_KHR refit, zero full rebuilds!).
    auto retained=[stormMat, vfx](Entity e, const MeshRenderer& mr){
        return mr.visible || (stormMat!=~0u && mr.materialId==stormMat) || (vfx && vfx->has(e));
    };
    // Preserve dense ECS order and therefore shader instance indices. The prefix
    // scan reserves a contiguous output range per worker, including after hides,
    // sparse removals or glass-mask changes. No worker touches a mapped buffer.
    auto maskFor=[&](const MeshRenderer& mr) -> u8 {
        if(!mr.visible) return 0;
        const bool glass=mr.materialId<scene.materials().size() &&
                         scene.materials()[mr.materialId].gpu.transmission>.70f;
        return (mr.primaryVisible ? 0x08u : 0u)
             | (mr.secondaryVisible ? (glass ? 0x01u : 0xF5u) : 0u)
             | (mr.castShadows && !glass ? 0x02u : 0u);
    };
    struct Range {
        size_t begin=0, end=0;
        u32 first=0;
        bool dynamic=false, motion=false, changed=false;
    };
    bool knownStatic=false;
    auto fill=[&]<bool partitioned>(Range& range) {
        u32 idx=range.first;
        for (size_t i=range.begin;i<range.end;++i) {
            const Entity e=mrView[i];
            const auto& mr=street_perf::baseline ? reg.get<MeshRenderer>(e) : renderers->get(e);
            if (!retained(e, mr) || mr.meshId>=m_meshes.size()) continue;
            if constexpr(partitioned) {
                if(knownStatic && batch.masks[i]) {
                    // A valid key is written only for stationary objects.
                    // Keep checking their live transforms even if a writer
                    // edited the component without bumping a scene version.
                    const auto& key=batch.staticInputs[idx];
                    if(key.meshId==mr.meshId && transforms && transforms->has(e)) {
                        // Fast-path settled/stationary Breeze instances (skips 4,400+ mat4 multiplies & memcmps every frame!)
                        if (key.breezeVersion != 0u) {
                            const auto* w = (winds && winds->has(e)) ? &winds->get(e) : nullptr;
                            if (w && w->settled && w->version == key.breezeVersion) {
                                range.dynamic = true;
                                idx += 1u + static_cast<u32>(m_meshes[mr.meshId].parts.size());
                                continue;
                            }
                        } else {
                            const f32 maxD = mr.meshId < m_meshMaxDist.size() ? m_meshMaxDist[mr.meshId] : 0.f;
                            if (maxD > 0.f) {
                                u8 desiredMask = batch.masks[i];
                                if (m_hasStreamEye) {
                                    const glm::vec3 d = key.transform.position - m_streamEye;
                                    if (glm::dot(d, d) > maxD * maxD) desiredMask = 0u;
                                }
                                if (vkInstances[idx].mask != desiredMask) {
                                    vkInstances[idx].mask = desiredMask;
                                    if (!batch.changed.empty()) batch.changed[idx] |= 0x01u; // TLAS mask only; skip 176B metadata copy!
                                    range.changed = true;
                                }
                                idx+=1u+static_cast<u32>(m_meshes[mr.meshId].parts.size());
                                continue;
                            }
                            if(!std::memcmp(&key.transform,&transforms->get(e),sizeof(Transform)) &&
                               (!previous || !previous->has(e) ||
                                !std::memcmp(&outInstances[idx].model,&previous->get(e).matrix,sizeof(glm::mat4)))) {
                                idx+=1u+static_cast<u32>(m_meshes[mr.meshId].parts.size());
                                continue;
                            }
                        }
                    }
                }
            }
            const bool dynamic=street_perf::baseline ?
                (reg.has<RigidBody>(e) || reg.has<SkinnedMesh>(e) || reg.has<AnimatedNode>(e)) :
                ((rigid && rigid->has(e)) || (skin && skin->has(e)) || (nodes && nodes->has(e)));
            const bool hasCloth=cloth && cloth->has(e);
            range.dynamic |= dynamic || hasCloth;
            const auto& gm=m_meshes[mr.meshId];
            u8 mask=partitioned ? batch.masks[i] : maskFor(mr);
            const Transform* tf=nullptr;
            const PrevTransform* prev=nullptr;
            const aether::wind::Breeze* wind=nullptr;
            if(street_perf::baseline){
                if(reg.has<Transform>(e)) tf=&reg.get<Transform>(e);
                if(reg.has<PrevTransform>(e)) prev=&reg.get<PrevTransform>(e);
                if(reg.has<aether::wind::Breeze>(e)) wind=&reg.get<aether::wind::Breeze>(e);
            }else{
                if(transforms && transforms->has(e)) tf=&transforms->get(e);
                if(previous && previous->has(e)) prev=&previous->get(e);
                if(winds && winds->has(e)) wind=&winds->get(e);
            }
            const f32 maxD = mr.meshId < m_meshMaxDist.size() ? m_meshMaxDist[mr.meshId] : 0.f;
            if (maxD > 0.f && mask && m_hasStreamEye && tf) {
                const glm::vec3 d = tf->position - m_streamEye;
                if (glm::dot(d, d) > maxD * maxD) mask = 0u;
            }

            // Wind changes scene.transformVersion() even for a stationary building.
            // Reuse only this slot's exact current and previous data. A visibility
            // change can move an entity into a different shader instance index.
            const u32 staticFlags = (mr.castShadows ? 1u : 0u) | (gm.packedVertices ? 8u : 0u);
            InstanceBatch::StaticInput* key=nullptr;
            if constexpr (partitioned) {
                if(cacheSlots && (mask || !mr.visible || maxD > 0.f)) {
                    auto& cached=batch.staticInputs[idx];
                    if(tf && !dynamic && !gm.dynamic && !wind && !hasCloth) {
                        key=&cached;
                        const auto& old=outInstances[idx];
                        const auto& vk=vkInstances[idx];
                        if(cached.meshId==mr.meshId && cached.breezeVersion==0u && old.entityId==e+1 &&
                           old.materialId==mr.materialId && old.flags==staticFlags &&
                           vk.mask==mask && vk.accelerationStructureReference==gm.blasAddress &&
                           old.vertexAddress==gm.currVB().address && old.indexAddress==gm.indexBuffer.address &&
                           std::memcmp(&cached.transform,tf,sizeof(Transform))==0 &&
                           std::memcmp(&old.prevModel,prev ? &prev->matrix : &old.model,sizeof(glm::mat4))==0) {
                            idx+=1u+static_cast<u32>(gm.parts.size());
                            continue;
                        }
                    } else if (tf && wind && wind->settled && !dynamic && !gm.dynamic && !hasCloth) {
                        key = &cached;
                    }
                    const bool trackUnchangedWind = wind && !dynamic && !gm.dynamic && !hasCloth && !batch.changed.empty();
                    if(!trackUnchangedWind && !batch.changed.empty()) batch.changed[idx] |= 0x03u;
                    cached.meshId=INVALID_ENTITY;
                    cached.breezeVersion=0u;
                    if (!trackUnchangedWind) range.changed=true;
                }
            }
            glm::mat4 model=tf ? tf->matrix() : glm::mat4(1.f);
            glm::mat4 prevModel=prev ? prev->matrix : model;
            if(wind){
                // Breeze moves the instance even if the mesh and ECS transform stay static.
                range.dynamic = true;
                model=wind->current*model;
                prevModel=wind->previous*prevModel;
            }
            // Masked slots require an invertible transform and valid BLAS.
            if(!mr.visible) {
                // Keep retired drops near their last leaves. Moving every
                // inactive drop to the world origin stretches refitted bounds.
                const glm::vec4 anchor=model[3];
                model=glm::mat4(1.f);
                model[3]=anchor;
                prevModel=model;
            }
            const bool moved=prevModel!=model;
            range.motion |= moved;
            if(partitioned ? (!batch.masks[i] && mr.visible) : (!mask && mr.visible && maxD == 0.f)) continue;
            if(key && !moved) {
                key->transform=*tf;
                key->meshId=mr.meshId;
                key->breezeVersion = (wind && wind->settled) ? wind->version : 0u;
            }
            if constexpr (!partitioned) {
                vkInstances.emplace_back();
                outInstances.emplace_back();
                if(gm.dynamic) batch.dynamicSlots.emplace_back(idx,mr.meshId);
            }
            InstanceGPU newInst{};
            newInst.model=model;
            newInst.prevModel=prevModel;
            newInst.vertexAddress=gm.currVB().address;
            newInst.indexAddress=gm.indexBuffer.address;
            newInst.materialId=mr.materialId;
            newInst.entityId=e+1;
            const bool actorDynamic = dynamic || hasCloth || (gm.dynamic && !wind) || (!wind && moved);
            newInst.flags = staticFlags | (actorDynamic ? 2u : 0u) | (wind ? 4u : 0u);
            newInst.prevVertexAddress=(gm.dynamic && gm.hasPrevVb && gm.refitThisFrame) ? gm.prevVB().address : 0ull;
            VkAccelerationStructureInstanceKHR newVk{};
            for(int r=0;r<3;++r)
                for(int c=0;c<4;++c) newVk.transform.matrix[r][c]=model[c][r];
            newVk.instanceCustomIndex=idx;
            newVk.mask=mask;
            newVk.instanceShaderBindingTableRecordOffset=0;
            newVk.flags=VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
            newVk.accelerationStructureReference=gm.blasAddress;
            if constexpr (partitioned) {
                if (wind && !dynamic && !gm.dynamic && !hasCloth && !batch.changed.empty()) {
                    const bool sameSlot = (std::memcmp(&outInstances[idx], &newInst, sizeof(InstanceGPU)) == 0)
                                       && (std::memcmp(&vkInstances[idx], &newVk, sizeof(VkAccelerationStructureInstanceKHR)) == 0);
                    if (!sameSlot) {
                        batch.changed[idx] |= 0x03u;
                        range.changed = true;
                    }
                }
            }
            auto& inst=outInstances[idx];
            inst=newInst;
            auto& vk=vkInstances[idx];
            vk=newVk;
            ++idx;
            if(!gm.parts.empty()) {
                // Save by value because the serial append can reallocate either vector.
                const auto parent=inst;
                const auto parentVk=vk;
                for(const auto& piece:gm.parts) {
                    if constexpr(!partitioned) {
                        vkInstances.emplace_back();
                        outInstances.emplace_back();
                    } else if(cacheSlots) {
                        batch.staticInputs[idx].meshId=INVALID_ENTITY;
                        if(!batch.changed.empty()) batch.changed[idx] |= 0x03u;
                    }
                    auto& child=outInstances[idx];
                    child=parent;
                    child.vertexAddress=piece.vertexBuffer.address;
                    child.indexAddress=piece.indexBuffer.address;
                    child.flags=(parent.flags & ~8u) | (piece.packedVertices ? 8u : 0u);
                    auto& childVk=vkInstances[idx];
                    childVk=parentVk;
                    childVk.instanceCustomIndex=idx++;
                    childVk.accelerationStructureReference=piece.blasAddress;
                }
            }
        }
    };
    if (street_perf::baseline || mrView.size()<4096) {
        vkInstances.clear();
        outInstances.clear();
        batch.staticInputs.clear();
        batch.layout.clear();
        Range range{0,mrView.size()};
        fill.template operator()<false>(range);
        batch.dynamic |= range.dynamic;
        batch.motion = range.motion;
    } else {
        std::array<Range,16> ranges{};
        batch.masks.resize(mrView.size());
        // The dense renderer stream has the same order as mrView. A
        // transform-only change cannot alter counts, masks or AS membership.
        bool reuse=retain && batch.layout.size()==mrView.size() &&
                   batch.stormKey==stormMat && batch.glass.size()==scene.materials().size();
        batch.glass.resize(scene.materials().size());
        for(size_t k=0;k<batch.glass.size();++k){
            const u8 glass=scene.materials()[k].gpu.transmission>.70f;
            reuse &= batch.glass[k]==glass;
            batch.glass[k]=glass;
        }
        batch.stormKey=stormMat;
        const std::array<u64, 8> curPoolVers{
            renderers ? renderers->structureVersion() : 0ull,
            rigid ? rigid->structureVersion() : 0ull,
            skin ? skin->structureVersion() : 0ull,
            nodes ? nodes->structureVersion() : 0ull,
            cloth ? cloth->structureVersion() : 0ull,
            winds ? winds->structureVersion() : 0ull,
            dynTf ? dynTf->structureVersion() : 0ull,
            vfx ? vfx->structureVersion() : 0ull
        };
        const bool poolsUnchanged = (curPoolVers == batch.poolVersions);
        const auto* dense = &renderers->get(mrView.front());

        // Ultra-fast active-slot path: when topology, static colliders, and pool membership are unchanged,
        // skip scanning ~36k stationary buildings/trees/props and update ONLY the compact activeSlots list!
        bool canUseActiveFastPath = reuse && poolsUnchanged && !batch.activeSlots.empty() &&
            batch.colliderVersion == scene.colliderVersion() &&
            batch.dirtyColliderRev == scene.dirtyStaticColliderRevision &&
            !scene.materialsDirty() && batch.topoHash != 0ull &&
            batch.staticInputs.size() == vkInstances.size();
        if (canUseActiveFastPath) {
            for (const auto& as : batch.activeSlots) {
                const auto& prevMr = batch.layout[as.mrIdx];
                const auto& curMr  = dense[as.mrIdx];
                if (std::memcmp(&prevMr, &curMr, sizeof(MeshRenderer)) != 0) {
                    const Entity ce = mrView[as.mrIdx];
                    // Pooled VisualEffect entities retain their TLAS slot even when hidden; update layout & mask in-place!
                    if (vfx && vfx->has(ce) && prevMr.meshId == curMr.meshId) {
                        batch.layout[as.mrIdx] = curMr;
                        batch.masks[as.mrIdx]  = maskFor(curMr);
                    } else {
                        canUseActiveFastPath = false;
                        break;
                    }
                }
            }
        }

        if (canUseActiveFastPath) {
            const u32 total = static_cast<u32>(vkInstances.size());
            batch.layoutTopology = batch.topoHash;
            batch.allStaticUnchanged = true;
            batch.changed.assign(total, 0u);
            const size_t activeCount = batch.activeSlots.size();
            constexpr size_t kSlices = 16u;
            std::array<Range, kSlices> actRanges{};
            for (size_t s = 0; s < kSlices; ++s) {
                actRanges[s].begin = activeCount * s / kSlices;
                actRanges[s].end   = activeCount * (s + 1u) / kSlices;
            }
            auto runActive = [&](Range& r) {
                for (size_t ai = r.begin; ai < r.end; ++ai) {
                    const u32 i = batch.activeSlots[ai].mrIdx;
                    u32 idx = batch.activeSlots[ai].outIdx;
                    const Entity e = mrView[i];
                    const auto& mr = dense[i];
                    if (mr.meshId >= m_meshes.size()) continue;
                    const auto& gm = m_meshes[mr.meshId];
                    const auto& key = batch.staticInputs[idx];
                    // Fast path 1: settled/unchanged Breeze grass/canopy
                    if (key.meshId == mr.meshId && key.breezeVersion != 0u) {
                        const auto* w = (winds && winds->has(e)) ? &winds->get(e) : nullptr;
                        if (w && w->settled && w->version == key.breezeVersion) {
                            r.dynamic = true;
                            continue;
                        }
                    }
                    // Fast path 2: distance-culled static micro-prop (only TLAS mask can flip!)
                    const f32 maxD = mr.meshId < m_meshMaxDist.size() ? m_meshMaxDist[mr.meshId] : 0.f;
                    if (maxD > 0.f && key.meshId == mr.meshId && key.breezeVersion == 0u && !gm.dynamic &&
                        !(rigid && rigid->has(e)) && !(skin && skin->has(e)) && !(nodes && nodes->has(e)) &&
                        !(cloth && cloth->has(e)) && !(winds && winds->has(e)) && !(dynTf && dynTf->has(e))) {
                        u8 desiredMask = batch.masks[i];
                        if (m_hasStreamEye) {
                            const glm::vec3 d = key.transform.position - m_streamEye;
                            if (glm::dot(d, d) > maxD * maxD) desiredMask = 0u;
                        }
                        if (vkInstances[idx].mask != desiredMask) {
                            vkInstances[idx].mask = desiredMask;
                            batch.changed[idx] |= 0x01u;
                            r.changed = true;
                        }
                        continue;
                    }
                    const bool dynamic = (rigid && rigid->has(e)) || (skin && skin->has(e)) || (nodes && nodes->has(e));
                    const bool hasCloth = cloth && cloth->has(e);
                    r.dynamic |= dynamic || hasCloth;
                    const Transform* tf = (transforms && transforms->has(e)) ? &transforms->get(e) : nullptr;
                    const PrevTransform* prev = (previous && previous->has(e)) ? &previous->get(e) : nullptr;
                    const aether::wind::Breeze* wind = (winds && winds->has(e)) ? &winds->get(e) : nullptr;
                    u8 mask = batch.masks[i];
                    if (maxD > 0.f && mask && m_hasStreamEye && tf) {
                        const glm::vec3 d = tf->position - m_streamEye;
                        if (glm::dot(d, d) > maxD * maxD) mask = 0u;
                    }
                    const u32 staticFlags = (mr.castShadows ? 1u : 0u) | (gm.packedVertices ? 8u : 0u);
                    glm::mat4 model = tf ? tf->matrix() : glm::mat4(1.f);
                    glm::mat4 prevModel = prev ? prev->matrix : model;
                    if (wind) {
                        r.dynamic = true;
                        model = wind->current * model;
                        prevModel = wind->previous * prevModel;
                    }
                    if (!mr.visible) {
                        const glm::vec4 anchor = model[3];
                        model = glm::mat4(1.f);
                        model[3] = anchor;
                        prevModel = model;
                    }
                    const bool moved = (prevModel != model);
                    r.motion |= moved;
                    if (!batch.masks[i] && mr.visible) continue;
                    if (tf && wind && wind->settled && !dynamic && !gm.dynamic && !hasCloth && !moved) {
                        batch.staticInputs[idx].transform = *tf;
                        batch.staticInputs[idx].meshId = mr.meshId;
                        batch.staticInputs[idx].breezeVersion = wind->version;
                    } else {
                        batch.staticInputs[idx].meshId = INVALID_ENTITY;
                        batch.staticInputs[idx].breezeVersion = 0u;
                    }
                    InstanceGPU newInst{};
                    newInst.model = model;
                    newInst.prevModel = prevModel;
                    newInst.vertexAddress = gm.currVB().address;
                    newInst.indexAddress = gm.indexBuffer.address;
                    newInst.materialId = mr.materialId;
                    newInst.entityId = e + 1;
                    const bool isStaticCutWall = (mr.meshId < scene.meshes().size() && scene.meshes()[mr.meshId].cutRevision > 0u) && !moved;
                    const bool actorDynamic = dynamic || hasCloth || (gm.dynamic && !wind && !isStaticCutWall) || (!wind && moved);
                    newInst.flags = staticFlags | (actorDynamic ? 2u : 0u) | (wind ? 4u : 0u);
                    newInst.prevVertexAddress = (gm.dynamic && gm.hasPrevVb && gm.refitThisFrame) ? gm.prevVB().address : 0ull;
                    VkAccelerationStructureInstanceKHR newVk{};
                    for (int row = 0; row < 3; ++row)
                        for (int col = 0; col < 4; ++col) newVk.transform.matrix[row][col] = model[col][row];
                    newVk.instanceCustomIndex = idx;
                    newVk.mask = mask;
                    newVk.instanceShaderBindingTableRecordOffset = 0;
                    newVk.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
                    newVk.accelerationStructureReference = gm.blasAddress;
                    // Only force TLAS dirtying for a dynamic mesh when its BLAS actually refitted this frame!
                    // (Prevents 303 parked car meshes & idle dynamic pools from triggering 42k TLAS refits every frame!)
                    const bool liveDynamic = gm.dynamic && mr.visible && gm.refitThisFrame;
                    const bool sameMeta = (std::memcmp(&outInstances[idx], &newInst, sizeof(InstanceGPU)) == 0);
                    const bool sameVk   = (std::memcmp(&vkInstances[idx], &newVk, sizeof(VkAccelerationStructureInstanceKHR)) == 0);
                    if (!sameMeta || !sameVk || liveDynamic) {
                        u8 dirtyBits = (sameVk ? 0u : 0x01u) | ((sameMeta && !liveDynamic) ? 0u : 0x02u);
                        if (liveDynamic) dirtyBits |= 0x03u;
                        batch.changed[idx] |= dirtyBits;
                        r.changed = true;
                        outInstances[idx] = newInst;
                        vkInstances[idx] = newVk;
                        if (!gm.parts.empty()) {
                            for (const auto& piece : gm.parts) {
                                ++idx;
                                batch.changed[idx] |= dirtyBits;
                                auto& child = outInstances[idx];
                                child = newInst;
                                child.vertexAddress = piece.vertexBuffer.address;
                                child.indexAddress = piece.indexBuffer.address;
                                child.flags = (newInst.flags & ~8u) | (piece.packedVertices ? 8u : 0u);
                                auto& childVk = vkInstances[idx];
                                childVk = newVk;
                                childVk.instanceCustomIndex = idx;
                                childVk.accelerationStructureReference = piece.blasAddress;
                            }
                        }
                    }
                }
            };
#ifdef _MSC_VER
            if (activeCount >= 256u) std::for_each(std::execution::par, actRanges.begin(), actRanges.end(), runActive);
            else
#endif
            for (auto& r : actRanges) runActive(r);
            for (const auto& r : actRanges) {
                batch.dynamic |= r.dynamic;
                batch.motion |= r.motion;
                batch.allStaticUnchanged &= !r.changed;
            }
            for (size_t j = 0; j < batch.localDynamic.size(); ++j) {
                u32 base = 0;
                for (size_t b = 0; b < j; ++b) base += batch.counts[b];
                for (auto [offset, mesh] : batch.localDynamic[j]) batch.dynamicSlots.emplace_back(base + offset, mesh);
            }
        } else {
            batch.layout.resize(mrView.size());
            std::array<bool,16> reused{};
            // Count in parallel, then prefix-sum only the partitions. The order
            // within each range is ECS order, including split BLAS children.
            auto countRange=[&](Range& range){
                size_t j=&range-ranges.data();
                auto& slots=batch.localDynamic[j];
                range={mrView.size()*j/ranges.size(),mrView.size()*(j+1)/ranges.size(),0};
                const auto bytes=(range.end-range.begin)*sizeof(MeshRenderer);
                auto* saved=batch.layout.data()+range.begin;
                if(reuse && !std::memcmp(saved,dense+range.begin,bytes)) {
                    range.first=batch.counts[j];
                    reused[j]=true;
                    return;
                }
                std::memcpy(saved,dense+range.begin,bytes);
                slots.clear();
                for(size_t cursor=range.begin;cursor<range.end;++cursor) {
                    const Entity ce = mrView[cursor];
                    const auto& mr=renderers->get(ce);
                    if (!retained(ce, mr) || mr.meshId>=m_meshes.size()) continue;
                    batch.masks[cursor]=maskFor(mr);
                    if (!batch.masks[cursor] && mr.visible) continue;
                    const auto& gm=m_meshes[mr.meshId];
                    if(gm.dynamic) slots.emplace_back(range.first,mr.meshId);
                    range.first+=1u+static_cast<u32>(gm.parts.size());
                }
            };
#ifdef _MSC_VER
            std::for_each(std::execution::par,ranges.begin(),ranges.end(),countRange);
#else
            for(auto& range:ranges) countRange(range);
#endif
            u32 total=0;
            for(size_t j=0;j<ranges.size();++j){
                for(auto [offset,mesh]:batch.localDynamic[j]) batch.dynamicSlots.emplace_back(total+offset,mesh);
                const auto size=ranges[j].first;
                batch.counts[j]=size;
                ranges[j].first=total;
                total+=size;
            }
            if(std::all_of(reused.begin(),reused.end(),[](bool x){return x;}))
                batch.layoutTopology=batch.topoHash;
            knownStatic=retain && batch.layoutTopology && batch.staticInputs.size()==total && poolsUnchanged;
            batch.poolVersions = curPoolVers;
            batch.colliderVersion = scene.colliderVersion();
            batch.dirtyColliderRev = scene.dirtyStaticColliderRevision;
            batch.allStaticUnchanged=retain && batch.staticInputs.size()==total;
            if(batch.allStaticUnchanged) batch.changed.resize(total,0);
            if(cacheSlots) batch.staticInputs.resize(total);
            vkInstances.resize(total);
            outInstances.resize(total);
            auto work=[&](Range& range){ fill.template operator()<true>(range); };
#ifdef _MSC_VER
            std::for_each(std::execution::par,ranges.begin(),ranges.end(),work);
#else
            for(auto& range:ranges) work(range);
#endif
            for(const auto& range:ranges) {
                batch.dynamic |= range.dynamic;
                batch.motion |= range.motion;
                batch.allStaticUnchanged &= !range.changed;
            }
            // Build compact activeSlots list for O(active) subsequent frames
            batch.activeSlots.clear();
            u32 outCursor = 0;
            for (size_t i = 0; i < mrView.size(); ++i) {
                const Entity e = mrView[i];
                const auto& mr = dense[i];
                if (!retained(e, mr) || mr.meshId >= m_meshes.size()) continue;
                const auto& gm = m_meshes[mr.meshId];
                const f32 maxD = mr.meshId < m_meshMaxDist.size() ? m_meshMaxDist[mr.meshId] : 0.f;
                if (!batch.masks[i] && mr.visible) continue;
                const bool settlingMotion = (outCursor < outInstances.size()) && (outInstances[outCursor].prevModel != outInstances[outCursor].model);
                const bool isActive = gm.dynamic || maxD > 0.f || settlingMotion ||
                    (rigid && rigid->has(e)) || (skin && skin->has(e)) || (nodes && nodes->has(e)) ||
                    (cloth && cloth->has(e)) || (winds && winds->has(e)) ||
                    (dynTf && dynTf->has(e)) || (vfx && vfx->has(e));
                if (isActive) {
                    batch.activeSlots.push_back({static_cast<u32>(i), outCursor});
                }
                outCursor += 1u + static_cast<u32>(gm.parts.size());
            }
        }
    }

    u64 th = 14695981039346656037ull;
    if(batch.layoutTopology) th=batch.layoutTopology;
    else if(batch.allStaticUnchanged) th=batch.topoHash;
    else for (const auto& vki : vkInstances) {
        th ^= vki.accelerationStructureReference;
        th *= 1099511628211ull;
        // Ray masks are mutable. All slots retain a nonzero BLAS address.
    }
    batch.topoHash = th;
    batch.clearVersion=scene.clearVersion();
    batch.topology=scene.topologyVersion();
    batch.transforms=scene.transformVersion();
    batch.valid=true;
}

void VkAccelManager::updateDynamicMeshesAndBuildTLAS(const VkContext& ctx, VkCommandBuffer cmd, Scene& scene,
                                                     std::vector<InstanceGPU>& outInstances, InstanceBatch* prepared,
                                                     u32 frameSlot, bool dualSlot) {
    const u32 slot = frameSlot & 1u;
    // Capture and offline submissions can replace both resident arrays.
    if(prepared!=&m_interactiveBatch) {
        m_interactiveBatch.valid=false;
        m_tlasSlotSynced={false, false};
    }
    if(!deformation::checks.empty()) deformation::verify(ctx,m_meshes);
    syncSceneMeshes(ctx, scene);

    // 1. Refit any dirty dynamic BLAS (skinned characters & XPBD cloth) with 3-slot VB ring (2-in-flight safe)
    auto& sceneMeshes = scene.meshes();
    bool anyRefit = false;
    // A dynamic mesh owns its own storage and scratch allocation. Submit disjoint
    // refits together, with one barrier before the dependent TLAS build.
    constexpr size_t maxRefits=64;
    std::array<VkAccelerationStructureGeometryKHR,maxRefits> geometries;
    std::array<VkAccelerationStructureBuildGeometryInfoKHR,maxRefits> builds;
    std::array<VkAccelerationStructureBuildRangeInfoKHR,maxRefits> ranges;
    std::array<const VkAccelerationStructureBuildRangeInfoKHR*,maxRefits> pointers;
    u32 pending=0;
    bool computePending=false, bound=false, validating=false;
    u64 frameBytes=0, replacedBytes=0;
    auto flushRefits=[&] {
        if(computePending){
            deformation::barrier(ctx,cmd,validating);
            computePending=false;
        }
        if (pending) vkCmdBuildAccelerationStructuresKHR(cmd,pending,builds.data(),pointers.data());
        pending=0;
    };
    for (u32 dynIdx : m_dynamicMeshIndices) {
        if (dynIdx < m_meshes.size()) m_meshes[dynIdx].refitThisFrame = false;
    }
    for (u32 i : m_dynamicMeshIndices) {
        if (i >= sceneMeshes.size() || !sceneMeshes[i].dynamic || !sceneMeshes[i].gpuDirty) continue;
        auto& gm = m_meshes[i];
        auto& in = sceneMeshes[i].deform;
        const bool gpuDeform = in.ready && in.pending;
        // A static BLAS has no mapped refit stream. Pure GPU-deformed meshes stay device-local (unmapped).
        const bool missingMapped = !gpuDeform && (!gm.vertexBuffer.mapped || !gm.prevVertexBuffer.mapped || !gm.thirdVertexBuffer.mapped);
        if (!gm.dynamic || missingMapped || gm.vertexCount != sceneMeshes[i].vertices.size()) {
            AETHER_WARN("Accel", "Skipping invalid dynamic refit for %u (%s), needs topology rebuild",
                        i, sceneMeshes[i].name.c_str());
            sceneMeshes[i].gpuDirty = false;
            continue;
        }
        gm.currVbIdx = (gm.currVbIdx + 1u) % gm.ringSize();
        gm.refitThisFrame = true;
        // The shader uses current local positions for a zero previous address.
        // A recycled slot must not read the previous occupant or overwrite a
        // buffer that another submitted frame can still be reading.
        gm.hasPrevVb=!sceneMeshes[i].resetPrevVb;
        GpuBuffer& dstVB = gm.currVB();
        if(gpuDeform){
            if(!bound) {
                vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,m_deformPipeline);
                bound=true;
            }
            deformation::dispatch(ctx,cmd,m_deformLayout,gm,sceneMeshes[i],slot);
            computePending=true;
            frameBytes+=in.frame.size();
            replacedBytes+=gm.vertexCount*sizeof(VertexGPU);
            if(in.validate){
                validating=true;
                deformation::capture(i,sceneMeshes[i]);
            }
        } else {
            // A shorter reuse must clear this ring slot's old tail, even if
            // the immediately preceding frame used a different, shorter slot.
            auto& previous=gm.uploadedPrefix[gm.currVbIdx];
            const u32 live=std::min(sceneMeshes[i].livePrefix,gm.vertexCount);
            const VkDeviceSize vbSize=std::max(live,previous)*sizeof(VertexGPU);
            if(vbSize){
                std::memcpy(dstVB.mapped,sceneMeshes[i].vertices.data(),size_t(vbSize));
                vmaFlushAllocation(ctx.allocator(),dstVB.allocation,0,vbSize);
            }
            previous=live;
        }
        // Re-build BLAS cleanly (MODE_BUILD_KHR) whenever resetPrevVb is set (e.g., first fill or topology cut on Destr_Structure/Rim),
        // preventing catastrophic BVH collapse from refitting an all-zero-origin tree onto a carved 15m wall!
        const bool forceFullBlasBuild = sceneMeshes[i].resetPrevVb && !gpuDeform;
        sceneMeshes[i].resetPrevVb=false;
        VkAccelerationStructureGeometryTrianglesDataKHR triData{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR};
        triData.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
        triData.vertexData.deviceAddress = dstVB.address;
        triData.vertexStride = sizeof(VertexGPU);
        triData.maxVertex = gm.vertexCount - 1;
        triData.indexType = VK_INDEX_TYPE_UINT32;
        triData.indexData.deviceAddress = gm.indexBuffer.address;

        VkAccelerationStructureGeometryKHR geom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
        geom.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
        geom.flags = sceneMeshes[i].alphaTested ? 0u : VK_GEOMETRY_OPAQUE_BIT_KHR;
        geom.geometry.triangles = triData;

        VkAccelerationStructureBuildGeometryInfoKHR buildInfo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        buildInfo.flags = VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR | VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        buildInfo.mode = forceFullBlasBuild
            ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR
            : VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
        buildInfo.srcAccelerationStructure = forceFullBlasBuild ? VK_NULL_HANDLE : gm.blas;
        buildInfo.dstAccelerationStructure = gm.blas;
        buildInfo.geometryCount = 1;
        buildInfo.pGeometries = &geom;
        buildInfo.scratchData.deviceAddress = gm.scratchBuffer.address;

        VkAccelerationStructureBuildRangeInfoKHR range{};
        const u32 liveVerts = std::min(sceneMeshes[i].livePrefix, gm.vertexCount);
        const u32 activePrims = (forceFullBlasBuild && sceneMeshes[i].livePrefix != ~0u && liveVerts >= 3u)
            ? std::min(gm.indexCount / 3u, liveVerts / 3u)
            : (gm.indexCount / 3u);
        range.primitiveCount = std::max(1u, activePrims);
        geometries[pending]=geom;
        builds[pending]=buildInfo;
        builds[pending].pGeometries=&geometries[pending];
        ranges[pending]=range;
        pointers[pending]=&ranges[pending];
        ++pending;
        if (pending==maxRefits || street_perf::baseline) flushRefits();

        sceneMeshes[i].gpuDirty = false;
        anyRefit = true;
        ++m_blasRefitTotal;
        switch (gm.blasCategory) {
            case 1: ++m_blasRefitOcean; break;
            case 2: ++m_blasRefitResident; break;
            case 3: ++m_blasRefitFoliage; break;
            case 4: ++m_blasRefitVehicle; break;
            case 5: ++m_blasRefitPlayer; break;
            default: ++m_blasRefitOther; break;
        }
    }

    flushRefits();
    if(street_perf::enabled) {
        street_perf::append("deformInput",double(frameBytes));
        street_perf::append("vertexBytesAvoided",double(replacedBytes));
    }
    if (anyRefit) {
        VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        mb.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
        mb.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
        mb.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers = &mb;
        vkCmdPipelineBarrier2(cmd, &dep);
    }

    // 2. Collect TLAS instances & InstanceGPU metadata (0.00 ms fast-path when static scene is already built)
    // Interactive staging already owns this same vector. Keep its initialized storage.
    if (!prepared || &outInstances!=&prepared->metadata) {
        if (&outInstances==&m_interactiveBatch.metadata) m_interactiveBatch.valid=false;
        outInstances.clear();
    }
    const auto& reg = scene.registry();
    const auto& mrView = reg.view<MeshRenderer>();
    const bool currentBatch = prepared && prepared->valid &&
        prepared->clearVersion == scene.clearVersion() && prepared->topology == scene.topologyVersion() &&
        prepared->transforms == scene.transformVersion();
    if (m_tlas != VK_NULL_HANDLE && !anyRefit && !m_tlasHasDynamic && !m_hadMotionLastFrame &&
        (!prepared || (currentBatch && prepared->allStaticUnchanged)) &&
        !scene.materialsDirty() && m_lastTransformVersion == scene.transformVersion() &&
        scene.heroDroplets().empty() && !scene.hasActiveStormRain() && mrView.size() == m_lastMeshRendererCount) {
        // The interactive vector is also the retained CPU cache. Its matching
        // SSBO is already resident. Other output vectors were cleared above.
        ++m_tlasSkipTotal;
        return;
    }
    scene.clearMaterialsDirty();
    street_perf::split("refit");

    InstanceBatch fallback;
    if (!currentBatch) {
        collectInstances(scene,fallback);
        prepared=&fallback;
        street_perf::split("collect");
    }
    auto& vkInstances=prepared->vk;
    if (&outInstances!=&prepared->metadata) {
        // A topology fallback can replace the interactive metadata with another batch.
        prepared->valid=false;
        if (&outInstances==&m_interactiveBatch.metadata) m_interactiveBatch.valid=false;
        outInstances.swap(prepared->metadata);
    }
    const bool hasDynamicObjects=anyRefit || prepared->dynamic || !scene.heroDroplets().empty();
    const bool anyMotionThisFrame=prepared->motion;
    // Dynamic mesh refits can swap the current and previous buffer after staging.
    for (const auto& [index,mesh]:prepared->dynamicSlots) {
        const auto& gm=m_meshes[mesh];
        auto& inst=outInstances[index];
        const VkDeviceAddress nextVb = gm.currVB().address;
        const VkDeviceAddress nextPrev = (gm.hasPrevVb && gm.refitThisFrame) ? gm.prevVB().address : 0ull;
        if (inst.vertexAddress != nextVb || inst.prevVertexAddress != nextPrev) {
            inst.vertexAddress = nextVb;
            inst.prevVertexAddress = nextPrev;
            if (index < prepared->changed.size()) prepared->changed[index] |= 0x02u;
        }
    }

    u32 count = static_cast<u32>(vkInstances.size());
    if (count == 0) return;

    // Skip 2.7 MB FNV-1a hash whenever we already know instances changed or BLASes refitted!
    u64 instHash = 14695981039346656037ull;
    const bool needInstHash = street_perf::baseline || (!anyRefit && (!currentBatch || prepared->allStaticUnchanged));
    if (needInstHash) {
        const auto* hBytes = reinterpret_cast<const u8*>(vkInstances.data());
        const std::size_t hLen = static_cast<std::size_t>(count) * sizeof(VkAccelerationStructureInstanceKHR);
        for (std::size_t bi = 0; bi < hLen; bi += 4u) {
            u32 word = 0;
            std::memcpy(&word, hBytes + bi, sizeof(u32));
            instHash ^= static_cast<u64>(word);
            instHash *= 1099511628211ull;
        }
    }

    if (needInstHash && m_tlas != VK_NULL_HANDLE && !anyRefit && count == m_tlasBuiltCount && instHash == m_lastTlasHash) {
        m_tlasHasDynamic = hasDynamicObjects;
        m_hadMotionLastFrame = anyMotionThisFrame;
        m_lastMeshRendererCount = mrView.size();
        m_lastTransformVersion = scene.transformVersion();
        ++m_tlasSkipTotal;
        return;
    }
    m_hadMotionLastFrame = anyMotionThisFrame;
    m_lastTransformVersion = scene.transformVersion();

    auto& slotInstBuf = m_instanceBuffer[slot];
    auto& slotCap     = m_tlasCapacity[slot];
    const bool growInstances = count > slotCap;
    if (growInstances) {
        slotCap = std::max(count + 512u, std::max(count + count / 6u, 64u));
        destroyBuffer(ctx, slotInstBuf);
        // VUID-vkCmdBuildAccelerationStructuresKHR-pInfos-03715: instance buffer BDA must be 16-byte aligned
        slotInstBuf = createBuffer(ctx, slotCap * sizeof(VkAccelerationStructureInstanceKHR),
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, true, 16u);
    }

    const bool forceFullTlas = growInstances || !m_tlasSlotSynced[slot];
    VkDeviceSize tlasMinOff = 0, tlasMaxEnd = 0;
    const auto written = prepared->upload(slotInstBuf.mapped, vkInstances, forceFullTlas, dualSlot, 0x01u, &tlasMinOff, &tlasMaxEnd);
    m_tlasSlotSynced[slot] = (prepared == &m_interactiveBatch && prepared->valid);
    if(street_perf::enabled)street_perf::append("tlasBytes",double(written));
    if (tlasMaxEnd > tlasMinOff) {
        vmaFlushAllocation(ctx.allocator(), slotInstBuf.allocation, tlasMinOff, tlasMaxEnd - tlasMinOff);
    }

    VkAccelerationStructureGeometryInstancesDataKHR instData{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR};
    instData.arrayOfPointers = VK_FALSE;
    instData.data.deviceAddress = slotInstBuf.address;

    VkAccelerationStructureGeometryKHR geom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    geom.geometry.instances = instData;

    u64 topoHash = prepared->topoHash;
    if (topoHash == 0ull) {
        topoHash = 14695981039346656037ull;
        for (u32 ii = 0; ii < count; ++ii) {
            topoHash ^= vkInstances[ii].accelerationStructureReference;
            topoHash *= 1099511628211ull;

        }
    }

    // Rain respawns replace nearby leaves; amortize full TLAS rebuilds over 32 frames (~0.5s) instead of every 6th frame!
    const u32 stormRefits = (engineConfig().session.agentSession && envFlagSet("IV_STORM_REFITS"))
        ? engineConfig().gpu.stormRefits
        : 32u;
    // With stable street topology amortize periodic rebuilds over ~4s at 60 Hz.
    // Count, layout and BLAS identity changes always force a rebuild.
    const bool shortRefits = engineConfig().gpu.shortRefits;
    const u32 dryRefits = shortRefits ? 128u : scene.worldProfile().dryRefitBudget;
    const bool canRefit = (m_tlas != VK_NULL_HANDLE)
                       && m_tlasAllowsUpdate
                       && (count == m_tlasBuiltCount)
                       && (topoHash == m_lastTlasTopoHash)
                       && (m_tlasRefitsSinceBuild < (scene.hasActiveStormRain() ? stormRefits : dryRefits));
    const char* rebuildReason = nullptr;
    if (!canRefit) {
        if (m_tlas == VK_NULL_HANDLE) rebuildReason = "init";
        else if (!m_tlasAllowsUpdate) rebuildReason = "nonUpdatable";
        else if (count != m_tlasBuiltCount) rebuildReason = "count";
        else if (topoHash != m_lastTlasTopoHash) rebuildReason = "topoHash";
        else rebuildReason = scene.hasActiveStormRain() ? "stormPeriodic" : "periodic256";
    }
    const bool wantUpdatable = hasDynamicObjects || canRefit;

    VkAccelerationStructureBuildGeometryInfoKHR buildInfo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    buildInfo.flags = wantUpdatable
        ? (VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR | VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR)
        : VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    buildInfo.mode = canRefit ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR
                              : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    buildInfo.srcAccelerationStructure = canRefit ? m_tlas : VK_NULL_HANDLE;
    buildInfo.geometryCount = 1;
    buildInfo.pGeometries = &geom;

    if (m_cachedTlasSizeCount != count || m_cachedTlasSizeFlags != buildInfo.flags || m_cachedTlasSizeMode != buildInfo.mode) {
        m_cachedTlasSizeInfo = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        vkGetAccelerationStructureBuildSizesKHR(ctx.device(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                                &buildInfo, &count, &m_cachedTlasSizeInfo);
        m_cachedTlasSizeCount = count;
        m_cachedTlasSizeFlags = buildInfo.flags;
        m_cachedTlasSizeMode = buildInfo.mode;
    }
    const VkAccelerationStructureBuildSizesInfoKHR& sizeInfo = m_cachedTlasSizeInfo;

    if (m_tlasBuffer.size < sizeInfo.accelerationStructureSize) {
        if (m_tlas || m_tlasBuffer.buffer) {
            SpikeWatchdog::instance().noteDeviceWaitIdle("tlasBufferGrow");
            vkDeviceWaitIdle(ctx.device());
        }
        if (m_tlas) {
            vkDestroyAccelerationStructureKHR(ctx.device(), m_tlas, nullptr);
            m_tlas = VK_NULL_HANDLE;
        }
        destroyBuffer(ctx, m_tlasBuffer);
        m_tlasBuffer = createBuffer(ctx, sizeInfo.accelerationStructureSize + sizeInfo.accelerationStructureSize / 6u + 65536u,
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

        VkAccelerationStructureCreateInfoKHR asci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
        asci.buffer = m_tlasBuffer.buffer;
        asci.size = m_tlasBuffer.size;
        asci.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        AETHER_CHECK_VK(vkCreateAccelerationStructureKHR(ctx.device(), &asci, nullptr, &m_tlas));
        ++m_tlasGeneration; // A replacement can reuse the previous handle.
        buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        buildInfo.srcAccelerationStructure = VK_NULL_HANDLE;
    }

    VkDeviceSize needScratch = std::max(sizeInfo.buildScratchSize, sizeInfo.updateScratchSize);
    if (m_tlasScratch.size < needScratch) {
        if (m_tlasScratch.buffer) {
            SpikeWatchdog::instance().noteDeviceWaitIdle("tlasScratchGrow");
            vkDeviceWaitIdle(ctx.device());
        }
        destroyBuffer(ctx, m_tlasScratch);
        m_tlasScratch = createBuffer(ctx, needScratch + needScratch / 6u + 65536u,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, false, ctx.minScratchAlignment());
    }

    buildInfo.dstAccelerationStructure = m_tlas;
    buildInfo.scratchData.deviceAddress = m_tlasScratch.address;

    VkAccelerationStructureBuildRangeInfoKHR range{};
    range.primitiveCount = count;
    const VkAccelerationStructureBuildRangeInfoKHR* pRange = &range;
    vkCmdBuildAccelerationStructuresKHR(cmd, 1, &buildInfo, &pRange);

    if (buildInfo.mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR) {
        ++m_tlasRefitsSinceBuild;
        ++m_tlasRefitTotal;
    } else {
        m_tlasBuiltCount = count;
        m_tlasRefitsSinceBuild = 0;
        m_tlasAllowsUpdate = wantUpdatable;
        ++m_tlasRebuildTotal;
        SpikeWatchdog::instance().noteTlasFullBuild(rebuildReason ? rebuildReason : "bufferGrow");
    }
    m_tlasHasDynamic = hasDynamicObjects;
    m_lastMeshRendererCount = mrView.size();
    m_lastTlasHash = (!needInstHash || (anyRefit && !street_perf::baseline)) ? 0 : instHash;
    m_lastTlasTopoHash = topoHash;

    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    mb.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
                    | (ctx.supportsRayTracingPipeline() ? VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR : 0ull);
    mb.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cmd, &dep);
}

} // namespace aether
