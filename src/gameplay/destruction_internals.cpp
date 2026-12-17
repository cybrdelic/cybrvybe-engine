#include "gameplay/destruction_internal.hpp"

namespace aether {
using namespace destr_detail;

void DestructionSystem::placeInternalTransform(Scene& scene, Entity e, glm::vec3 a, glm::vec3 b,
                                               glm::vec3 wallNormal, f32 widthM, f32 depthM,
                                               InternalKind kind, u8 poolArch, bool snappedHalf) {
    if (e == INVALID_ENTITY || !scene.registry().has<Transform>(e)) return;
    const glm::vec3 span = b - a;
    const f32 len = std::max(0.05f, glm::length(span));
    const glm::vec3 axis = span / len;
    const glm::vec3 mid = 0.5f * (a + b);

    glm::vec3 n = (glm::dot(wallNormal, wallNormal) > 1e-6f) ? glm::normalize(wallNormal) : glm::vec3(0.0f, 0.0f, 1.0f);
    glm::vec3 nProj = n - axis * glm::dot(n, axis);
    if (glm::dot(nProj, nProj) < 1e-5f) {
        const glm::vec3 fallback = (std::abs(axis.y) < 0.9f) ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(0.0f, 0.0f, 1.0f);
        nProj = fallback - axis * glm::dot(fallback, axis);
    }
    const glm::vec3 eZ = glm::normalize(nProj);
    const glm::vec3 eX = glm::normalize(glm::cross(axis, eZ));

    Transform tf{};
    tf.position = mid;
    const auto arch = static_cast<InternalPoolArch>(poolArch);

    if (arch == InternalPoolArch::PlateHeader) {
        const glm::vec3 eY = glm::normalize(glm::cross(eZ, axis));
        tf.rotation = glm::normalize(glm::quat_cast(glm::mat3(axis, eY, eZ)));
        tf.scale = glm::vec3(len, std::max(0.03f, widthM) / 0.089f, std::max(0.04f, depthM) / 0.140f);
    } else if (arch == InternalPoolArch::FloorJoist) {
        const glm::vec3 joistY = glm::normalize(nProj);
        const glm::vec3 joistX = glm::normalize(glm::cross(joistY, axis));
        tf.rotation = glm::normalize(glm::quat_cast(glm::mat3(joistX, joistY, axis)));
        tf.scale = glm::vec3(std::max(0.03f, widthM) / 0.038f, std::max(0.06f, depthM) / 0.235f, len);
    } else if (arch == InternalPoolArch::Stud2x6 || arch == InternalPoolArch::Snap2x6) {
        tf.rotation = glm::normalize(glm::quat_cast(glm::mat3(eX, axis, eZ)));
        tf.scale = glm::vec3(std::max(0.025f, widthM) / 0.038f, len, std::max(0.05f, depthM) / 0.140f);
    } else if (arch == InternalPoolArch::Stud2x4 || arch == InternalPoolArch::Snap2x4Bot || arch == InternalPoolArch::Snap2x4Top) {
        tf.rotation = glm::normalize(glm::quat_cast(glm::mat3(eX, axis, eZ)));
        tf.scale = glm::vec3(std::max(0.025f, widthM) / 0.038f, len, std::max(0.05f, depthM) / 0.089f);
    } else if (arch == InternalPoolArch::FiberglassBatt) {
        tf.rotation = glm::normalize(glm::quat_cast(glm::mat3(eX, axis, eZ)));
        tf.scale = glm::vec3(std::max(0.04f, widthM) / 0.35f, len / 0.92f, std::max(0.04f, depthM) / 0.084f);
    } else if (arch == InternalPoolArch::WireLath) {
        tf.rotation = glm::normalize(glm::quat_cast(glm::mat3(eX, axis, eZ)));
        tf.scale = glm::vec3(std::max(0.04f, widthM) / 0.44f, std::min(len, 0.88f) / 0.44f, 1.0f);
    } else if (arch == InternalPoolArch::RebarStirrup) {
        tf.rotation = glm::normalize(glm::quat_cast(glm::mat3(eX, axis, eZ)));
        tf.scale = glm::vec3(std::max(0.06f, widthM) / 0.15f, 1.0f, std::max(0.06f, depthM) / 0.15f);
    } else {
        tf.rotation = glm::normalize(glm::quat_cast(glm::mat3(eX, axis, eZ)));
        tf.scale = glm::vec3(1.0f, len, 1.0f);
    }
    (void)kind;
    (void)snappedHalf;

    scene.registry().get<Transform>(e) = tf;
    if (scene.registry().has<PrevTransform>(e)) {
        scene.registry().get<PrevTransform>(e).matrix = tf.matrix();
    }
    if (scene.registry().has<MeshRenderer>(e)) {
        auto& mr = scene.registry().get<MeshRenderer>(e);
        mr.visible = true;
        mr.primaryVisible = true;
        mr.secondaryVisible = true;
        mr.castShadows = true;
    }
    scene.markStaticColliderDirty(e);
}

bool DestructionSystem::applyPlasticBendToSlot(Scene& scene, u32 internalSlotIdx, glm::vec3 worldHitPos,
                                               glm::vec3 impulseDir, f32 energy, WeaponAudioEngine* audio) {
    if (internalSlotIdx >= kInternalPool || !m_internals[internalSlotIdx].inUse) return false;
    auto& slot = m_internals[internalSlotIdx];
    const bool ductileKind = (slot.kind == InternalKind::RebarLongitudinal ||
                              slot.kind == InternalKind::CopperPipe ||
                              slot.kind == InternalKind::EMTConduit);
    if (!ductileKind) return false;

    u32 cageIdx = slot.ductileCageSlot;
    if (cageIdx >= kDuctilePool || m_ductileCages[cageIdx].linkedInternalSlot != internalSlotIdx) {
        cageIdx = UINT32_MAX;
        for (u32 i = 0; i < kDuctilePool; ++i) {
            if (!m_ductileCages[i].inUse) { cageIdx = i; break; }
        }
        if (cageIdx == UINT32_MAX) {
            // Recycle farthest ductile cage from player focus
            f32 farthestD2 = -1.0f;
            for (u32 i = 0; i < kDuctilePool; ++i) {
                const glm::vec3 pos = scene.registry().get<Transform>(m_ductileCages[i].entity).position;
                const glm::vec3 diff = pos - m_focus;
                const f32 d2 = glm::dot(diff, diff);
                if (d2 > farthestD2) { farthestD2 = d2; cageIdx = i; }
            }
            if (cageIdx != UINT32_MAX && m_ductileCages[cageIdx].linkedInternalSlot < kInternalPool) {
                auto& oldSlot = m_internals[m_ductileCages[cageIdx].linkedInternalSlot];
                oldSlot.ductileCageSlot = UINT32_MAX;
                if (oldSlot.inUse && !oldSlot.broken && scene.registry().has<MeshRenderer>(oldSlot.entity)) {
                    scene.registry().get<MeshRenderer>(oldSlot.entity).visible = true;
                    scene.markStaticColliderDirty(oldSlot.entity);
                }
            }
        }
        if (cageIdx == UINT32_MAX) return false;

        auto& cage = m_ductileCages[cageIdx];
        cage.inUse = true;
        cage.linkedInternalSlot = internalSlotIdx;
        cage.frame = RodCageFrameGPU{};
        if (cage.meshId < scene.meshes().size()) {
            scene.meshes()[cage.meshId].resetPrevVb = true;
        }
        slot.ductileCageSlot = cageIdx;

        // Copy exact transform & material from rigid static rod to the GPU-deformable ductile cage, and hide static rod
        const Transform rodTf = scene.registry().get<Transform>(slot.entity);
        scene.registry().get<Transform>(cage.entity) = rodTf;
        if (scene.registry().has<PrevTransform>(cage.entity)) {
            scene.registry().get<PrevTransform>(cage.entity).matrix = rodTf.matrix();
        }
        auto& cageMr = scene.registry().get<MeshRenderer>(cage.entity);
        cageMr.materialId = (slot.kind == InternalKind::CopperPipe) ? m_bank.mats.copperPipe
                          : (slot.kind == InternalKind::EMTConduit ? m_bank.mats.emtConduit : m_bank.mats.steelRebar);
        cageMr.visible = true;
        cageMr.primaryVisible = true;
        cageMr.secondaryVisible = true;
        cageMr.castShadows = true;
        scene.registry().get<MeshRenderer>(slot.entity).visible = false;
        scene.markStaticColliderDirty(slot.entity);
    }

    auto& cage = m_ductileCages[cageIdx];
    const glm::mat4 worldM = scene.registry().get<Transform>(cage.entity).matrix();
    const glm::mat4 invM = glm::inverse(worldM);
    const glm::vec3 localHit = glm::clamp(glm::vec3(invM * glm::vec4(worldHitPos, 1.0f)),
                                          glm::vec3(-0.08f, -0.46f, -0.08f), glm::vec3(0.08f, 0.46f, 0.08f));

    // Bend displacement perpendicular to rod axis (+Y in local space) in direction of impact
    const glm::vec3 dirW = (glm::dot(impulseDir, impulseDir) > 1e-6f) ? glm::normalize(impulseDir) : slot.wallNormal;
    glm::vec3 localDir = glm::mat3(invM) * dirW;
    localDir.y *= 0.20f;
    const f32 ldLen = glm::length(localDir);
    if (ldLen < 1e-4f) localDir = glm::vec3(0.0f, 0.0f, 1.0f);
    else localDir /= ldLen;

    const f32 bendMag = std::clamp(0.055f + 0.075f * energy, 0.045f, 0.20f);
    const glm::vec3 localDisp = localDir * bendMag;
    const f32 yieldAmt = std::clamp(0.45f + 0.40f * energy, 0.35f, 1.0f);

    const u32 idx = (cage.frame.activeCount < 8u) ? cage.frame.activeCount++ : 7u;
    cage.frame.nodes[idx].anchorRadius = glm::vec4(localHit, 0.28f);
    cage.frame.nodes[idx].dispPlastic  = glm::vec4(localDisp, yieldAmt);
    cage.dirtyPending = true;

    if (audio) {
        const f32 dist = glm::distance(worldHitPos, m_focus);
        audio->playRebarClang(std::clamp(energy * 0.75f, 0.25f, 1.0f), dist);
    }
    scene.bumpVisualVersion();
    return true;
}

void DestructionSystem::flushDuctileRefits(Scene& scene, u32 maxRefitsPerFrame) {
    u32 done = 0u;
    for (u32 i = 0; i < kDuctilePool && done < maxRefitsPerFrame; ++i) {
        auto& cage = m_ductileCages[i];
        if (!cage.inUse || !cage.dirtyPending || cage.meshId >= scene.meshes().size()) continue;
        auto& mesh = scene.meshes()[cage.meshId];
        deformRodCageCpu(cage.restVertices, cage.frame, mesh.vertices);
        computeBounds(mesh);
        mesh.cutTriangles = static_cast<u32>(mesh.indices.size() / 3u);
        ++mesh.cutRevision;
        mesh.deform.kind = 6u;
        mesh.deform.frame.resize(sizeof(RodCageFrameGPU));
        std::memcpy(mesh.deform.frame.data(), &cage.frame, sizeof(RodCageFrameGPU));
        mesh.deform.pending = true;
        mesh.gpuDirty = true;
        scene.markStaticColliderDirty(cage.entity);
        cage.dirtyPending = false;
        ++done;
    }
}

bool DestructionSystem::bendExposedRebarAt(Scene& scene, glm::vec3 worldPos, glm::vec3 impulseDir,
                                           f32 energy, WeaponAudioEngine* audio) {
    if (!m_ready) return false;
    bool bentAny = false;
    u32 count = 0u;
    for (u32 i = 0; i < kInternalPool && count < 4u; ++i) {
        const auto& slot = m_internals[i];
        if (!slot.inUse || slot.broken) continue;
        if (slot.kind != InternalKind::RebarLongitudinal &&
            slot.kind != InternalKind::CopperPipe &&
            slot.kind != InternalKind::EMTConduit) continue;
        if (distPointToSegmentSq(worldPos, slot.worldA, slot.worldB) <= 0.65f * 0.65f) {
            if (applyPlasticBendToSlot(scene, i, worldPos, impulseDir, energy, audio)) {
                bentAny = true;
                ++count;
            }
        }
    }
    if (bentAny) {
        flushDuctileRefits(scene, kMaxDuctileRefitsPerFrame);
    }
    return bentAny;
}

void DestructionSystem::revealBayInternalsAround(Scene& scene, StructuralBay& bay, glm::vec3 holeCenter,
                                                 f32 holeRadiusM, glm::vec3 wallNormal, f32 skinThickM) {
    // NEVER spawn internal framing or rebar on tiny bullet holes (< 8.5 cm radius) or shallow ground shots!
    if (holeRadiusM < 0.085f) return;
    if (bay.archetype == WallArchetype::ConcreteFootingSlab && holeRadiusM < 0.24f) return;

    BlueprintRegistry::populateBayInternals(bay);
    bay.promoted = true;

    const u32 bldIdx = bay.buildingIdx;
    if (bldIdx >= m_blueprints.buildings().size()) return;
    const auto& bldBays = m_blueprints.buildings()[bldIdx].bays;
    if (&bay < bldBays.data() || &bay >= bldBays.data() + bldBays.size()) return;
    const u32 bayIdx = static_cast<u32>(&bay - bldBays.data());

    const glm::vec3 hitN = (glm::dot(wallNormal, wallNormal) > 1e-6f) ? glm::normalize(wallNormal) : bay.outNormal;
    const f32 clipRadius = holeRadiusM + 0.022f; // Tuck ends cleanly 2.2 cm behind torn skin lip — ZERO protruding rods!

    auto desiredArchFor = [](InternalKind k) -> InternalPoolArch {
        switch (k) {
        case InternalKind::Stud2x6:
        case InternalKind::KingStud:
        case InternalKind::JackStud:
            return InternalPoolArch::Stud2x6;
        case InternalKind::Stud2x4:
        case InternalKind::CrippleStud:
            return InternalPoolArch::Stud2x4;
        case InternalKind::SillPlate:
        case InternalKind::TopPlate:
        case InternalKind::HeaderBeam:
            return InternalPoolArch::PlateHeader;
        case InternalKind::FloorJoist:
            return InternalPoolArch::FloorJoist;
        case InternalKind::FiberglassBatt:
            return InternalPoolArch::FiberglassBatt;
        case InternalKind::WireLath:
            return InternalPoolArch::WireLath;
        case InternalKind::RebarLongitudinal:
            return InternalPoolArch::Rebar5;
        case InternalKind::RebarStirrup:
            return InternalPoolArch::RebarStirrup;
        case InternalKind::CopperPipe:
            return InternalPoolArch::CopperPipe;
        case InternalKind::PVCPipe:
            return InternalPoolArch::PVCPipe;
        case InternalKind::EMTConduit:
            return InternalPoolArch::EMTConduit;
        default:
            return InternalPoolArch::Stud2x4;
        }
    };

    auto allocInternalSlot = [&](InternalPoolArch wantArch) -> u32 {
        u32 recycleIdx = UINT32_MAX;
        f32 farthestD2 = -1.0f;
        for (u32 i = 0; i < kInternalPool; ++i) {
            if (m_internals[i].poolArch != wantArch) continue;
            if (!m_internals[i].inUse) return i;
            const glm::vec3 mid = 0.5f * (m_internals[i].worldA + m_internals[i].worldB);
            const glm::vec3 diff = mid - m_focus;
            const f32 d2 = glm::dot(diff, diff);
            if (d2 > 22.0f * 22.0f && d2 > farthestD2) {
                farthestD2 = d2;
                recycleIdx = i;
            }
        }
        if (recycleIdx != UINT32_MAX) {
            auto& old = m_internals[recycleIdx];
            if (old.ownerBuildingIdx < m_blueprints.buildings().size()) {
                auto& ob = m_blueprints.buildings()[old.ownerBuildingIdx];
                if (old.ownerBayIdx < ob.bays.size() && old.ownerMemberIdx < ob.bays[old.ownerBayIdx].members.size()) {
                    auto& om = ob.bays[old.ownerBayIdx].members[old.ownerMemberIdx];
                    om.revealed = false;
                    om.poolEntity = INVALID_ENTITY;
                }
            }
            if (old.ductileCageSlot < kDuctilePool) {
                auto& dc = m_ductileCages[old.ductileCageSlot];
                dc.inUse = false;
                dc.dirtyPending = false;
                dc.linkedInternalSlot = UINT32_MAX;
                if (scene.registry().has<MeshRenderer>(dc.entity)) {
                    scene.registry().get<MeshRenderer>(dc.entity).visible = false;
                }
            }
            old.inUse = false;
            old.leakTimer = 0.0f;
            old.ductileCageSlot = UINT32_MAX;
        }
        return recycleIdx;
    };

    bool anyRevealed = false;
    for (u32 mi = 0; mi < static_cast<u32>(bay.members.size()); ++mi) {
        auto& mem = bay.members[mi];
        if (mem.broken) continue;
        // Never spawn bulky steel stirrup cages inside small holes
        if (mem.kind == InternalKind::RebarStirrup && holeRadiusM < 0.24f) continue;
        // Exterior stucco wire lath belongs STRICTLY on exterior faces (NEVER behind interior drywall!)
        if (mem.kind == InternalKind::WireLath && glm::dot(hitN, bay.outNormal) < 0.25f) continue;

        // Authentic per-layer recess depths behind the hit skin plane (wire lath outside studs, offset rebar mats -> ZERO Z-fighting!)
        const f32 baseSkin = std::max(0.016f, skinThickM);
        f32 recessDepth = baseSkin + 0.045f;
        if (mem.kind == InternalKind::WireLath) {
            recessDepth = baseSkin + 0.005f;
        } else if (mem.kind == InternalKind::FiberglassBatt) {
            recessDepth = baseSkin + 0.068f;
        } else if (mem.kind == InternalKind::RebarLongitudinal) {
            const bool isHoriz = (std::abs(mem.b.y - mem.a.y) < 0.15f * std::max(0.01f, glm::length(mem.b - mem.a)));
            const f32 bayDepthOff = std::abs(glm::dot(mem.a - bay.origin, bay.outNormal));
            const bool innerMat = (bayDepthOff > bay.outerSkinThickM + bay.cavityDepthM * 0.5f);
            recessDepth = baseSkin + (innerMat ? 0.088f : 0.022f) + (isHoriz ? 0.018f : 0.0f);
        } else if (mem.kind == InternalKind::CopperPipe || mem.kind == InternalKind::PVCPipe || mem.kind == InternalKind::EMTConduit) {
            recessDepth = baseSkin + 0.072f;
        } else {
            const f32 halfD = 0.5f * std::min(mem.depthM, 0.14f);
            recessDepth = baseSkin + 0.016f + halfD;
        }
        const glm::vec3 recessedCtr = holeCenter - hitN * recessDepth;

        // Project member segment onto its authentic recessed layer plane
        glm::vec3 pa = mem.a - hitN * glm::dot(mem.a - recessedCtr, hitN);
        glm::vec3 pb = mem.b - hitN * glm::dot(mem.b - recessedCtr, hitN);
        const glm::vec3 ab = pb - pa;
        const f32 segLen = glm::length(ab);
        if (segLen < 0.04f) continue;
        const glm::vec3 axis = ab / segLen;

        // Strict chord intersection with circular breach aperture: ONLY materialize the visible span inside the hole!
        const f32 tProj = std::clamp(glm::dot(recessedCtr - pa, axis), 0.0f, segLen);
        const glm::vec3 closest = pa + axis * tProj;
        const f32 dPerp = glm::length(recessedCtr - closest);
        const f32 maxPerp = (mem.kind == InternalKind::FiberglassBatt || mem.kind == InternalKind::WireLath)
            ? (holeRadiusM * 0.80f)
            : (holeRadiusM * 0.90f);
        if (dPerp >= maxPerp) continue;

        const f32 halfChord = std::sqrt(std::max(0.0f, clipRadius * clipRadius - dPerp * dPerp));
        const f32 t0 = std::max(0.0f, tProj - halfChord);
        const f32 t1 = std::min(segLen, tProj + halfChord);
        if (t1 - t0 < 0.045f) continue;

        const glm::vec3 clipA = pa + axis * t0;
        const glm::vec3 clipB = pa + axis * t1;

        // Clamp fiberglass batt & wire lath width strictly inside the hole circle considering dPerp (ZERO side poke-out!)
        const f32 availHalfW = std::max(0.02f, clipRadius - dPerp - 0.008f);
        const f32 effW = (mem.kind == InternalKind::FiberglassBatt || mem.kind == InternalKind::WireLath)
            ? std::min(mem.widthM, availHalfW * 1.95f)
            : mem.widthM;

        // If already revealed by a smaller earlier hole, EXPAND its exposed span instead of freezing tiny 20cm stubs!
        if (mem.revealed) {
            for (u32 si = 0; si < kInternalPool; ++si) {
                auto& ex = m_internals[si];
                if (!ex.inUse || ex.broken || ex.ownerBuildingIdx != bldIdx || ex.ownerBayIdx != bayIdx || ex.ownerMemberIdx != mi) continue;
                const f32 curT0 = glm::dot(ex.worldA - pa, axis);
                const f32 curT1 = glm::dot(ex.worldB - pa, axis);
                const f32 newT0 = std::min(curT0, t0);
                const f32 newT1 = std::max(curT1, t1);
                if (newT0 < curT0 - 0.01f || newT1 > curT1 + 0.01f || effW > ex.widthM + 0.01f) {
                    ex.worldA = pa + axis * newT0;
                    ex.worldB = pa + axis * newT1;
                    ex.widthM = std::max(ex.widthM, effW);
                    placeInternalTransform(scene, ex.entity, ex.worldA, ex.worldB, hitN, ex.widthM, ex.depthM, ex.kind, static_cast<u8>(ex.poolArch));
                    anyRevealed = true;
                }
                break;
            }
            continue;
        }

        InternalPoolArch arch = desiredArchFor(mem.kind);
        if (arch == InternalPoolArch::Stud2x6 && mem.depthM < 0.11f) {
            arch = InternalPoolArch::Stud2x4;
        }
        const u32 slotIdx = allocInternalSlot(arch);
        if (slotIdx == UINT32_MAX) continue;

        auto& slot = m_internals[slotIdx];
        slot.inUse = true;
        slot.broken = false;
        slot.isWaterPipe = mem.isPressurizedWater;
        slot.isElectric = mem.isEnergizedElectric;
        slot.hp = mem.hp;
        slot.leakTimer = 0.0f;
        slot.leakCooldown = 0.0f;
        slot.worldA = clipA;
        slot.worldB = clipB;
        slot.wallNormal = hitN;
        slot.widthM = effW;
        slot.depthM = mem.depthM;
        slot.kind = mem.kind;
        slot.ownerBuildingIdx = bldIdx;
        slot.ownerBayIdx = bayIdx;
        slot.ownerMemberIdx = mi;
        slot.ductileCageSlot = UINT32_MAX;

        mem.revealed = true;
        mem.poolEntity = slot.entity;
        placeInternalTransform(scene, slot.entity, clipA, clipB, hitN, effW, mem.depthM, mem.kind, static_cast<u8>(arch));
        anyRevealed = true;
    }
    if (anyRevealed) {
        scene.bumpVisualVersion();
    }
}

bool DestructionSystem::tryDamageInternalSlot(Scene& scene, u32 slotIdx, glm::vec3 hitPos, glm::vec3 hitNormal,
                                              glm::vec3 rayDir, f32 energy, WeaponAudioEngine* audio) {
    if (slotIdx >= kInternalPool || !m_internals[slotIdx].inUse) return false;
    auto& slot = m_internals[slotIdx];

    // #5 Steel Rebar & #3 Stirrups: GPU plastic bend via deform.comp kind=6 + incandescent sparks + rebar clang!
    if (slot.kind == InternalKind::RebarLongitudinal || slot.kind == InternalKind::RebarStirrup) {
        scene.tireTraces.emitSparkBurst(hitPos, hitNormal, -rayDir * 2.5f, std::clamp(energy * 0.9f, 0.35f, 1.0f));
        if (slot.kind == InternalKind::RebarLongitudinal) {
            applyPlasticBendToSlot(scene, slotIdx, hitPos, rayDir, energy, audio);
        } else if (audio) {
            audio->playRebarClang(std::clamp(energy * 0.7f, 0.25f, 1.0f), glm::distance(hitPos, m_focus));
        }
        return true;
    }

    // Energized EMT Electrical Conduit: sparks + plastic dent/sever
    if (slot.isElectric || slot.kind == InternalKind::EMTConduit) {
        slot.hp -= 65.0f * std::max(0.5f, energy);
        scene.tireTraces.emitSparkBurst(hitPos, hitNormal, -rayDir * 3.0f, 0.95f);
        applyPlasticBendToSlot(scene, slotIdx, hitPos, rayDir, energy * 0.8f, audio);
        if (slot.hp <= 0.0f && !slot.broken) {
            slot.broken = true;
            slot.isElectric = false;
            if (slot.ductileCageSlot < kDuctilePool) {
                scene.registry().get<MeshRenderer>(m_ductileCages[slot.ductileCageSlot].entity).visible = false;
            }
            if (scene.registry().has<MeshRenderer>(slot.entity)) {
                scene.registry().get<MeshRenderer>(slot.entity).visible = false;
                scene.markStaticColliderDirty(slot.entity);
            }
            if (slot.ownerBuildingIdx < m_blueprints.buildings().size()) {
                auto& ob = m_blueprints.buildings()[slot.ownerBuildingIdx];
                if (slot.ownerBayIdx < ob.bays.size() && slot.ownerMemberIdx < ob.bays[slot.ownerBayIdx].members.size()) {
                    ob.bays[slot.ownerBayIdx].members[slot.ownerMemberIdx].broken = true;
                }
            }
        }
        return true;
    }

    // Pressurized Kitchen/Bath Water Pipes (Copper & PVC): GPU kink + sustained water mist + puddle ripples + pipe hiss!
    if (slot.isWaterPipe || slot.kind == InternalKind::CopperPipe || slot.kind == InternalKind::PVCPipe) {
        slot.hp -= 55.0f * std::max(0.5f, energy);
        slot.leakPos = hitPos;
        slot.leakNormal = (glm::length(hitNormal) > 0.1f) ? glm::normalize(hitNormal) : -rayDir;
        slot.leakTimer = std::max(slot.leakTimer, 14.0f);
        slot.leakCooldown = 0.0f;
        if (slot.kind == InternalKind::CopperPipe) {
            applyPlasticBendToSlot(scene, slotIdx, hitPos, rayDir, energy * 0.7f, nullptr);
        }
        scene.tireTraces.emitWaterMistJet(slot.leakPos, slot.leakNormal, 0.85f);
        scene.addWaterImpulse({hitPos.x, hitPos.z}, 0.65f, 0.42f);
        if (audio) audio->playPipeHiss(0.85f, glm::distance(hitPos, m_focus));
        if (slot.hp <= 0.0f) slot.broken = true;
        return true;
    }

    // R-19 Fiberglass Batt Insulation / Wire Lath
    if (slot.kind == InternalKind::FiberglassBatt || slot.kind == InternalKind::WireLath) {
        slot.hp -= 45.0f * std::max(0.5f, energy);
        scene.tireTraces.emitPlasterDustBurst(hitPos, hitNormal, 0.45f);
        if (slot.hp <= 0.0f && !slot.broken) {
            slot.broken = true;
            if (scene.registry().has<MeshRenderer>(slot.entity)) {
                scene.registry().get<MeshRenderer>(slot.entity).visible = false;
                scene.markStaticColliderDirty(slot.entity);
            }
            if (slot.ownerBuildingIdx < m_blueprints.buildings().size()) {
                auto& ob = m_blueprints.buildings()[slot.ownerBuildingIdx];
                if (slot.ownerBayIdx < ob.bays.size() && slot.ownerMemberIdx < ob.bays[slot.ownerBayIdx].members.size()) {
                    ob.bays[slot.ownerBayIdx].members[slot.ownerMemberIdx].broken = true;
                }
            }
        }
        return true;
    }

    // Timber Studs, Plates, Headers, Joists: splintered wood chips -> snaps into jagged splintered stubs + timber groan!
    slot.hp -= 62.0f * std::max(0.5f, energy);
    spawnStaticShardBurst(scene, hitPos, glm::vec3(0.08f), 3u, 4u, hitPos, rayDir * (2.6f * std::max(0.6f, energy)));
    scene.tireTraces.emitPlasterDustBurst(hitPos, hitNormal, 0.40f);
    if (audio) audio->playMaterialImpact(3u, glm::distance(hitPos, m_focus));

    if (slot.hp <= 0.0f && !slot.broken) {
        slot.broken = true;
        if (audio) audio->playTimberGroan(0.75f, glm::distance(hitPos, m_focus));
        if (scene.registry().has<MeshRenderer>(slot.entity)) {
            scene.registry().get<MeshRenderer>(slot.entity).visible = false;
            scene.markStaticColliderDirty(slot.entity);
        }
        if (slot.ownerBuildingIdx < m_blueprints.buildings().size()) {
            auto& ob = m_blueprints.buildings()[slot.ownerBuildingIdx];
            if (slot.ownerBayIdx < ob.bays.size() && slot.ownerMemberIdx < ob.bays[slot.ownerBayIdx].members.size()) {
                ob.bays[slot.ownerBayIdx].members[slot.ownerMemberIdx].broken = true;
            }
            // Phase 4: Severed load-bearing timber stud/header/joist triggers async DSM load redistribution!
            const bool isBearing = (slot.kind == InternalKind::Stud2x6 || slot.kind == InternalKind::Stud2x4 ||
                                    slot.kind == InternalKind::KingStud || slot.kind == InternalKind::JackStud ||
                                    slot.kind == InternalKind::HeaderBeam || slot.kind == InternalKind::FloorJoist);
            if (isBearing) {
                m_collapse.reportBayDamage(m_blueprints, slot.ownerBuildingIdx, slot.ownerBayIdx,
                                           0.32f, false, hitPos, rayDir);
            }
        }
        f32 splitT = 0.5f;
        distPointToSegmentSq(hitPos, slot.worldA, slot.worldB, &splitT);
        splitT = std::clamp(splitT, 0.25f, 0.75f);
        const f32 totalSpan = glm::length(slot.worldB - slot.worldA);
        const glm::vec3 splitPt = glm::mix(slot.worldA, slot.worldB, splitT);
        const glm::vec3 axis = (totalSpan > 1e-4f) ? ((slot.worldB - slot.worldA) / totalSpan) : glm::vec3(0.0f, 1.0f, 0.0f);
        const f32 gap = std::min(0.055f, totalSpan * 0.20f);

        auto spawnStub = [&](InternalPoolArch wantArch, glm::vec3 sa, glm::vec3 sb) {
            if (glm::dot(sb - sa, axis) < 0.04f) return;
            for (u32 i = 0; i < kInternalPool; ++i) {
                if (m_internals[i].poolArch == wantArch && !m_internals[i].inUse) {
                    auto& st = m_internals[i];
                    st.inUse = true;
                    st.broken = true;
                    st.hp = 40.0f;
                    st.worldA = sa;
                    st.worldB = sb;
                    st.wallNormal = slot.wallNormal;
                    st.widthM = slot.widthM;
                    st.depthM = slot.depthM;
                    st.kind = slot.kind;
                    st.ownerBuildingIdx = UINT32_MAX;
                    st.ductileCageSlot = UINT32_MAX;
                    placeInternalTransform(scene, st.entity, sa, sb, slot.wallNormal, slot.widthM, slot.depthM, slot.kind, static_cast<u8>(wantArch), true);
                    break;
                }
            }
        };

        const bool is2x6 = (slot.depthM >= 0.11f);
        spawnStub(is2x6 ? InternalPoolArch::Snap2x6 : InternalPoolArch::Snap2x4Bot, slot.worldA, splitPt - axis * gap);
        spawnStub(InternalPoolArch::Snap2x4Top, splitPt + axis * gap, slot.worldB);
        spawnStaticShardBurst(scene, splitPt, glm::vec3(0.12f), 3u, 6u, splitPt, rayDir * 3.8f);
    }
    return true;
}

bool DestructionSystem::hitTestCavityMembers(Scene& scene, StructuralBay& bay, glm::vec3 segStart, glm::vec3 segEnd,
                                             glm::vec3 rayDir, f32 energy, WeaponAudioEngine* audio, bool& outStoppedBySteel) {
    outStoppedBySteel = false;
    bool hitAny = false;
    // 1. Test already-revealed cavity internal slots first
    for (u32 i = 0; i < kInternalPool; ++i) {
        auto& slot = m_internals[i];
        if (!slot.inUse || slot.broken) continue;
        glm::vec3 closestPt{};
        const f32 hitR = std::max(0.035f, slot.widthM * 0.65f);
        if (distSegToSegSq(segStart, segEnd, slot.worldA, slot.worldB, &closestPt) <= hitR * hitR) {
            hitAny = true;
            if (slot.kind == InternalKind::RebarLongitudinal || slot.kind == InternalKind::RebarStirrup) {
                outStoppedBySteel = true;
            }
            tryDamageInternalSlot(scene, i, closestPt, -rayDir, rayDir, energy, audio);
            if (outStoppedBySteel) return true;
        }
    }
    // 2. Also test unrevealed blueprint cavity members right on breaching Shot #1 (immediate pipe mist / sparks / rebar clang!)
    BlueprintRegistry::populateBayInternals(bay);
    for (auto& mem : bay.members) {
        if (mem.broken || mem.revealed) continue;
        if (mem.kind == InternalKind::FiberglassBatt || mem.kind == InternalKind::WireLath) continue;
        glm::vec3 closestPt{};
        const f32 hitR = std::max(0.032f, mem.widthM * 0.65f);
        if (distSegToSegSq(segStart, segEnd, mem.a, mem.b, &closestPt) <= hitR * hitR) {
            hitAny = true;
            if (mem.kind == InternalKind::RebarLongitudinal || mem.kind == InternalKind::RebarStirrup) {
                outStoppedBySteel = true;
                scene.tireTraces.emitSparkBurst(closestPt, -rayDir, -rayDir * 2.4f, std::clamp(energy * 0.85f, 0.35f, 1.0f));
                if (audio) audio->playRebarClang(std::clamp(energy * 0.7f, 0.3f, 1.0f), glm::distance(closestPt, m_focus));
                break;
            } else if (mem.isPressurizedWater || mem.kind == InternalKind::CopperPipe || mem.kind == InternalKind::PVCPipe) {
                scene.tireTraces.emitWaterMistJet(closestPt, -rayDir, 0.85f);
                scene.addWaterImpulse({closestPt.x, closestPt.z}, 0.60f, 0.35f);
                if (audio) audio->playPipeHiss(0.85f, glm::distance(closestPt, m_focus));
            } else if (mem.isEnergizedElectric || mem.kind == InternalKind::EMTConduit) {
                scene.tireTraces.emitSparkBurst(closestPt, -rayDir, -rayDir * 2.8f, 0.90f);
                if (audio) audio->playMaterialImpact(2u, glm::distance(closestPt, m_focus));
            } else {
                mem.hp -= 50.0f * std::max(0.5f, energy);
                spawnStaticShardBurst(scene, closestPt - rayDir * 0.04f, glm::vec3(0.06f), 3u, 3u, closestPt, -rayDir * 2.6f);
            }
        }
    }
    return hitAny;
}

} // namespace aether
