#include "gameplay/destruction_internal.hpp"

namespace aether {
using namespace destr_detail;

bool DestructionSystem::damageSurface(Scene& scene, Entity e, glm::vec3 point, glm::vec3 normal, glm::vec3 impulse, float energy) {
    auto& r = scene.registry();
    if (!m_structure || m_structure->queue.size() >= 64 || e == INVALID_ENTITY ||
        !r.has<MeshRenderer>(e) || !r.has<Transform>(e) || r.has<VisualEffect>(e) || r.has<RigidBody>(e) || r.has<ClothBody>(e) || r.has<SkinnedMesh>(e) ||
        scene.isInteractiveDoorEntity(e) || isPoolEntity(e) || !(glm::length(normal) > .01f)) return false;
    auto& w = *m_structure;
    const auto& mr = r.get<MeshRenderer>(e);
    if (!mr.visible || mr.meshId >= scene.meshes().size() || mr.materialId >= scene.materials().size()) return false;
    auto& src = scene.meshes()[mr.meshId];
    if (!w.sites.contains(e)) {
        // Align tri limit strictly with max Destr_Structure page capacity (32,768 minus carve headroom) -> ZERO silent ghost shots!
        if (src.dynamic || src.indices.empty() || src.indices.size() > 30500 * 3 ||
            src.name.starts_with("G | Formation") || src.name.starts_with("G | Corner grade") ||
            src.name.find("Courtyard sod") != std::string::npos || std::abs(glm::determinant(r.get<Transform>(e).matrix())) < 1e-12f) return false;
        auto& s = w.sites[e];
        s.key = paneKey(scene, e);
        s.original = mr.meshId;
        s.material = mr.materialId;
        s.center = point;
    }
    auto& s = w.sites.at(e);
    u32 mat;
    const auto kind = classifySurfaceMaterial(scene, e, mat);
    auto type = structure::classify(scene.meshes()[s.original].name + " " + scene.materials()[mat].name, kind);
    // Soft fabric/upholstery (sofas, cushions, rugs) never carves white drywall rim holes!
    if (type == structure::Substance::fabric) return false;
    s.substance = type;
    const auto layer = structure::properties(type);
    const float scale = std::clamp(energy, 0.30f, 5.0f);
    const glm::vec3 n = glm::normalize(normal);

    f32 skinThickM = 0.024f;
    bool punchThrough = true;
    bool addCavityBacking = false;
    if (StructuralBay* bay = m_blueprints.findBay(point, n)) {
        const f32 dOut = glm::dot(n, bay->outNormal);
        skinThickM = (dOut >= 0.0f) ? bay->outerSkinThickM : bay->innerSkinThickM;
        // NEVER punch a bottomless void hole into ground slabs/sidewalks; only open portals on walls or elevated 2F FloorJoistDeck!
        if (bay->archetype == WallArchetype::ConcreteFootingSlab) {
            punchThrough = false;
        } else {
            punchThrough = true;
            // Hollow single-sided DP_* neighbor houses have no interior rooms: add dark recessed backing behind studs (no blue sky void!)
            if (bay->buildingIdx < m_blueprints.buildings().size() &&
                m_blueprints.buildings()[bay->buildingIdx].name.starts_with("DP_")) {
                addCavityBacking = true;
            }
        }
    } else if (type == structure::Substance::pavement || n.y > 0.65f) {
        // Never shoot bottomless holes through roads, sidewalks, driveways, curbs, or terrain sheets!
        skinThickM = (type == structure::Substance::pavement || type == structure::Substance::concrete) ? 0.036f : 0.024f;
        punchThrough = false;
    } else if (type == structure::Substance::concrete || type == structure::Substance::masonry) {
        skinThickM = 0.040f;
        punchThrough = (std::abs(n.y) < 0.72f);
    } else if (type == structure::Substance::plaster || type == structure::Substance::stucco) {
        skinThickM = (type == structure::Substance::stucco) ? 0.026f : 0.018f;
        punchThrough = true;
    } else if (type == structure::Substance::timber) {
        skinThickM = 0.024f;
        punchThrough = true;
    }

    w.queue.push_back({e, {point, n, layer.radius * scale, layer.depth * scale, type}, impulse, scale, skinThickM, punchThrough, addCavityBacking, false});
    return true;
}

void DestructionSystem::advanceDamage(Scene& scene, const PhysicsWorld* physics, bool wait) {
    auto& w = *m_structure;
    auto& reg = scene.registry();

    auto rimMaterialFor = [&](structure::Substance sub) -> u32 {
        switch (sub) {
        case structure::Substance::concrete:
        case structure::Substance::pavement:
            return m_bank.mats.concreteAggregate;
        case structure::Substance::stucco:
        case structure::Substance::masonry:
            return m_bank.mats.stuccoOuter;
        case structure::Substance::metal:
            return m_bank.mats.emtConduit;
        case structure::Substance::timber:
            return m_bank.mats.douglasFir;
        case structure::Substance::glass:
            return m_bank.mats.shatteredGlass;
        case structure::Substance::pottery:
            return m_bank.mats.osbSheathing;
        default:
            return m_bank.mats.gypsumCore;
        }
    };

    auto installSkinAndRim = [&](Entity e, StructuralWorld::Site& s,
                                 const std::vector<VertexGPU>& localRem, glm::vec3 remMin, glm::vec3 remMax,
                                 const std::shared_ptr<StaticMeshBVH>& prebuiltBvh,
                                 const std::vector<VertexGPU>& localRim, glm::vec3 rimMin, glm::vec3 rimMax,
                                 structure::Substance sub) -> bool {
        auto& mr = reg.get<MeshRenderer>(e);
        int next = -1;
        if (!localRem.empty()) {
            for (int pass = 0; pass < 2 && next < 0; ++pass) {
                for (int i = 0; i < int(w.pages.size()); ++i) {
                    auto& p = w.pages[i];
                    if (scene.meshes()[p.id].vertices.size() < localRem.size()) continue;
                    if (p.owner != INVALID_ENTITY && p.owner != e) {
                        if (!pass) continue;
                        auto& old = w.sites.at(p.owner);
                        if (glm::distance(old.center, m_focus) < 65.f || glm::distance(old.center, m_focus) <= glm::distance(s.center, m_focus)) continue;
                        reg.get<MeshRenderer>(p.owner).meshId = old.original;
                        scene.markStaticColliderDirty(p.owner);
                        old.slot = -1;
                        if (old.rimSlot >= 0 && old.rimSlot < int(kRimPool) && m_rims[old.rimSlot].owner == p.owner) {
                            auto& orim = m_rims[old.rimSlot];
                            reg.get<MeshRenderer>(orim.entity).visible = false;
                            orim.owner = INVALID_ENTITY;
                            old.rimSlot = -1;
                        }
                    }
                    next = i;
                    break;
                }
            }
            if (next < 0) return false;
            auto& p = w.pages[next];
            auto& m = scene.meshes()[p.id];
            std::copy(localRem.begin(), localRem.end(), m.vertices.begin());
            const std::size_t prevLive = (m.livePrefix != ~0u) ? std::min<std::size_t>(m.livePrefix, m.vertices.size()) : m.vertices.size();
            if (localRem.size() < prevLive) {
                std::fill(m.vertices.begin() + localRem.size(), m.vertices.begin() + prevLive, VertexGPU{});
            }
            m.livePrefix = static_cast<u32>(localRem.size());
            m.cutTriangles = u32(localRem.size() / 3);
            ++m.cutRevision;
            m.aabbMin = remMin;
            m.aabbMax = remMax;
            m.gpuDirty = m.resetPrevVb = true;
            if (prebuiltBvh) {
                prebuiltBvh->cutRevision = m.cutRevision;
                if (physics) physics->publishPrebuiltMeshBVH(p.id, prebuiltBvh);
            }
            mr.meshId = p.id;
            p.owner = e;
        }
        if (s.slot >= 0 && s.slot != next) w.pages[s.slot].owner = INVALID_ENTITY;
        s.slot = next;
        s.gone = localRem.empty();
        mr.visible = !s.gone;
        scene.markStaticColliderDirty(e);

        if (!localRim.empty() && !s.gone) {
            int rSlot = s.rimSlot;
            if (rSlot < 0 || rSlot >= int(kRimPool) || m_rims[rSlot].owner != e) {
                rSlot = -1;
                for (int i = 0; i < int(kRimPool); ++i) {
                    if (m_rims[i].owner == INVALID_ENTITY) { rSlot = i; break; }
                }
                if (rSlot < 0) {
                    f32 farthest = -1.0f;
                    for (int i = 0; i < int(kRimPool); ++i) {
                        auto sit = w.sites.find(m_rims[i].owner);
                        const f32 d = (sit != w.sites.end()) ? glm::distance(sit->second.center, m_focus) : 1e6f;
                        if (d > farthest) { farthest = d; rSlot = i; }
                    }
                    if (rSlot >= 0) {
                        auto oldIt = w.sites.find(m_rims[rSlot].owner);
                        if (oldIt != w.sites.end()) oldIt->second.rimSlot = -1;
                    }
                }
            }
            if (rSlot >= 0) {
                auto& rim = m_rims[rSlot];
                rim.owner = e;
                s.rimSlot = rSlot;
                auto& rm = scene.meshes()[rim.meshId];
                const std::size_t nVerts = std::min(localRim.size(), rm.vertices.size());
                std::copy(localRim.begin(), localRim.begin() + static_cast<std::ptrdiff_t>(nVerts), rm.vertices.begin());
                if (nVerts < rm.vertices.size()) {
                    std::fill(rm.vertices.begin() + static_cast<std::ptrdiff_t>(nVerts), rm.vertices.end(), VertexGPU{});
                }
                rm.livePrefix = static_cast<u32>(nVerts);
                rm.aabbMin = rimMin;
                rm.aabbMax = rimMax;
                rm.gpuDirty = rm.resetPrevVb = true;

                auto& rTf = reg.get<Transform>(rim.entity);
                rTf = reg.get<Transform>(e);
                if (reg.has<PrevTransform>(rim.entity)) reg.get<PrevTransform>(rim.entity).matrix = rTf.matrix();
                auto& rMr = reg.get<MeshRenderer>(rim.entity);
                rMr.materialId = rimMaterialFor(sub);
                rMr.visible = true;
                rMr.primaryVisible = true;
                rMr.secondaryVisible = true;
                rMr.castShadows = true;
                // Opaque pooled Destr_Rim material never changes scene procedural/sss/blend/alphaMask flags -> ZERO 42k-entity rescans!
            }
        } else if (s.gone && s.rimSlot >= 0 && s.rimSlot < int(kRimPool)) {
            auto& rim = m_rims[s.rimSlot];
            reg.get<MeshRenderer>(rim.entity).visible = false;
            rim.owner = INVALID_ENTITY;
            s.rimSlot = -1;
        }
        return true;
    };

    if (w.streamCountdown <= 0) {
        w.streamCountdown = .3f;
        for (auto& [e, s] : w.sites) {
            if (!s.gone && s.slot < 0 && !s.faces.empty() && glm::distance(s.center, m_focus) < 50.f && reg.has<MeshRenderer>(e)) {
                const glm::mat4 model = reg.get<Transform>(e).matrix();
                const glm::mat4 inv = glm::inverse(model);
                const glm::mat3 nMat = glm::transpose(glm::mat3(model));
                const glm::mat3 iMat = glm::mat3(inv);
                std::vector<VertexGPU> locRem(s.faces.size());
                glm::vec3 mn(1e9f), mx(-1e9f);
                for (std::size_t i = 0; i < s.faces.size(); ++i) {
                    VertexGPU v = s.faces[i];
                    v.position = glm::vec3(inv * glm::vec4(v.position, 1.0f));
                    const glm::vec3 nn = nMat * v.normal;
                    if (glm::dot(nn, nn) > 1e-12f) v.normal = glm::normalize(nn);
                    const glm::vec3 tt = iMat * glm::vec3(v.tangent);
                    if (glm::dot(tt, tt) > 1e-12f) v.tangent = glm::vec4(glm::normalize(tt), v.tangent.w);
                    mn = glm::min(mn, v.position);
                    mx = glm::max(mx, v.position);
                    locRem[i] = v;
                }
                std::vector<VertexGPU> locRim(s.rimFaces.size());
                glm::vec3 rmn(1e9f), rmx(-1e9f);
                for (std::size_t i = 0; i < s.rimFaces.size(); ++i) {
                    VertexGPU v = s.rimFaces[i];
                    v.position = glm::vec3(inv * glm::vec4(v.position, 1.0f));
                    const glm::vec3 nn = nMat * v.normal;
                    if (glm::dot(nn, nn) > 1e-12f) v.normal = glm::normalize(nn);
                    rmn = glm::min(rmn, v.position);
                    rmx = glm::max(rmx, v.position);
                    locRim[i] = v;
                }
                if (locRim.empty()) rmn = rmx = glm::vec3(0.0f);
                installSkinAndRim(e, s, locRem, mn, mx, nullptr, locRim, rmn, rmx, s.substance);
            }
        }
    }

    while (!w.queue.empty()) {
        auto ev = w.queue.front();
        auto& s = w.sites.at(ev.entity);
        if (!w.job.valid()) {
            if (s.gone || !reg.has<MeshRenderer>(ev.entity) || !reg.has<Transform>(ev.entity)) { w.queue.pop_front(); continue; }
            const glm::mat4 model = reg.get<Transform>(ev.entity).matrix();
            const glm::mat4 invModel = glm::inverse(model);
            auto faces = s.faces.empty() ? mesh_break::worldSoup(scene.meshes()[s.original], model) : s.faces;
            auto prevRim = s.rimFaces;
            bay_carver::CarveParams cp{};
            cp.point = ev.cut.point;
            cp.normal = ev.cut.normal;
            cp.radiusM = ev.cut.radius;
            cp.skinThicknessM = ev.skinThickM;
            cp.maxPenDepthM = std::max(ev.cut.depth, ev.skinThickM * 1.85f + 0.03f);
            cp.substance = ev.cut.material;
            cp.punchThrough = ev.punchThrough;
            cp.addCavityBacking = ev.addCavityBacking;
            if (s.material < scene.materials().size()) {
                cp.wallColor = glm::clamp(glm::vec3(scene.materials()[s.material].gpu.baseColor), glm::vec3(0.08f), glm::vec3(1.0f));
            }
            cp.seed = static_cast<u32>(s.history.size() * 2654435761u) ^ 0x7A31C9u;

            w.job = std::async(std::launch::async | std::launch::deferred,
                [src = std::move(faces), oldRim = std::move(prevRim), cp, model, invModel]() mutable -> StructuralWorld::CarveJobResult {
                    StructuralWorld::CarveJobResult out{};
                    out.carve = bay_carver::carveWallLayer(src, cp);
                    if (!out.carve.changed) return out;

                    const glm::mat3 nMat = glm::transpose(glm::mat3(model));
                    const glm::mat3 iMat = glm::mat3(invModel);
                    auto toLocal = [&](const mesh_break::Soup& worldSoup, std::vector<VertexGPU>& dst, glm::vec3& mn, glm::vec3& mx) {
                        dst.resize(worldSoup.size());
                        mn = glm::vec3(1e9f);
                        mx = glm::vec3(-1e9f);
                        for (std::size_t i = 0; i < worldSoup.size(); ++i) {
                            VertexGPU v = worldSoup[i];
                            v.position = glm::vec3(invModel * glm::vec4(v.position, 1.0f));
                            const glm::vec3 nn = nMat * v.normal;
                            if (glm::dot(nn, nn) > 1e-12f) v.normal = glm::normalize(nn);
                            const glm::vec3 tt = iMat * glm::vec3(v.tangent);
                            if (glm::dot(tt, tt) > 1e-12f) v.tangent = glm::vec4(glm::normalize(tt), v.tangent.w);
                            mn = glm::min(mn, v.position);
                            mx = glm::max(mx, v.position);
                            dst[i] = v;
                        }
                        if (dst.empty()) { mn = mx = glm::vec3(0.0f); }
                    };

                    toLocal(out.carve.remainderSkin, out.localRemainder, out.localRemMin, out.localRemMax);

                    // Clip old overlapping rim rings against the new cut prism (ZERO floating rim loops inside widened holes!)
                    mesh_break::Soup mergedRim = oldRim.empty() ? mesh_break::Soup{} : bay_carver::clipSoupOutsidePrism(oldRim, cp);
                    mergedRim.insert(mergedRim.end(), out.carve.fractureRim.begin(), out.carve.fractureRim.end());
                    const std::size_t maxRimVerts = static_cast<std::size_t>(kRimMaxTris) * 3u;
                    if (mergedRim.size() > maxRimVerts) {
                        const std::size_t drop = ((mergedRim.size() - maxRimVerts + 2u) / 3u) * 3u;
                        mergedRim.erase(mergedRim.begin(), mergedRim.begin() + static_cast<std::ptrdiff_t>(drop));
                    }
                    out.carve.fractureRim = std::move(mergedRim);
                    toLocal(out.carve.fractureRim, out.localRim, out.localRimMin, out.localRimMax);

                    if (!out.localRemainder.empty()) {
                        MeshData tmp{};
                        tmp.vertices = out.localRemainder;
                        tmp.indices.resize(tmp.vertices.size());
                        std::iota(tmp.indices.begin(), tmp.indices.end(), 0u);
                        tmp.cutTriangles = static_cast<u32>(tmp.vertices.size() / 3u);
                        tmp.cutRevision = 1u;
                        out.prebuiltBvh = bay_carver::buildMeshBVHOffThread(tmp);
                    }
                    return out;
                });
        }
        if (!wait && w.job.wait_for(std::chrono::seconds(0)) == std::future_status::timeout) return;
        auto res = w.job.get();
        w.queue.pop_front();
        if (!res.carve.changed || !reg.has<MeshRenderer>(ev.entity)) continue;

        if (!installSkinAndRim(ev.entity, s,
                               res.localRemainder, res.localRemMin, res.localRemMax, res.prebuiltBvh,
                               res.localRim, res.localRimMin, res.localRimMax, ev.cut.material)) {
            if (!ev.replay) {
                // Never silently swallow a failed page allocation: place a flush impact crater + dust/chips instead!
                u32 dummyM = 0u;
                const u8 mk = classifySurfaceMaterial(scene, ev.entity, dummyM);
                placeImpactDecal(scene, ev.cut.point, ev.cut.normal, mk, std::clamp(ev.cut.radius * 0.45f, 0.025f, 0.065f), ev.entity);
                if (mk != 1u) scene.tireTraces.emitPlasterDustBurst(ev.cut.point, ev.cut.normal, 0.35f);
                continue;
            }
            if (s.slot >= 0) {
                w.pages[s.slot].owner = INVALID_ENTITY;
                s.slot = -1;
                reg.get<MeshRenderer>(ev.entity).meshId = s.original;
                scene.markStaticColliderDirty(ev.entity);
            }
        }
        s.faces = std::move(res.carve.remainderSkin);
        s.rimFaces = std::move(res.carve.fractureRim);
        s.history.push_back(ev.cut);

        // Hide any old bullet decals sitting inside the freshly carved opening (ZERO floating stickers inside holes!)
        const f32 singleHoleRad = std::max(ev.cut.radius, 0.5f * glm::length(res.carve.holeMax - res.carve.holeMin));
        // Track cumulative breach radius per nearby hit cluster so repeated 5.56mm rifle hits naturally widen past 8.5 cm & reveal studs/pipes!
        f32 effectiveHoleRad = singleHoleRad;
        glm::vec3 revealCenter = ev.cut.point;
        {
            bool mergedCluster = false;
            for (auto& cl : s.clusters) {
                if (glm::distance(cl.center, ev.cut.point) <= 0.24f) {
                    cl.accumRadius = std::min(0.45f, std::hypot(cl.accumRadius, ev.cut.radius * 0.92f));
                    cl.center = glm::mix(cl.center, ev.cut.point, 0.35f);
                    effectiveHoleRad = std::max(singleHoleRad, cl.accumRadius);
                    revealCenter = cl.center;
                    mergedCluster = true;
                    break;
                }
            }
            if (!mergedCluster && s.clusters.size() < 64u) {
                s.clusters.push_back({ev.cut.point, singleHoleRad});
            }
        }
        const f32 actualHoleRad = effectiveHoleRad;
        clearDecalsInsideHole(scene, ev.entity, revealCenter, actualHoleRad + 0.03f);

        // Reveal strictly hole-clipped, recessed architectural internals ONLY on genuine architectural walls (NEVER glass/palms/poles/garages/fences!)
        StructuralBay* bay = (ev.cut.material != structure::Substance::glass) ? m_blueprints.findBay(ev.cut.point, ev.cut.normal) : nullptr;
        if (!bay && ev.cut.material != structure::Substance::glass && ev.cut.material != structure::Substance::pavement &&
            actualHoleRad >= 0.085f && std::abs(ev.cut.normal.y) < 0.72f) {
            const auto& origMesh = scene.meshes()[s.original];
            const std::string_view onm(origMesh.name);
            const bool isNonWallProp =
                onm.find("Garage") != std::string_view::npos || onm.find("Palm") != std::string_view::npos ||
                onm.find("Pole") != std::string_view::npos   || onm.find("Fence") != std::string_view::npos ||
                onm.find("Lattice") != std::string_view::npos || onm.find("Trunk") != std::string_view::npos ||
                onm.find("Glass") != std::string_view::npos  || onm.find("Glazing") != std::string_view::npos ||
                onm.find("Bench") != std::string_view::npos  || onm.find("Bin") != std::string_view::npos ||
                onm.find("Sign") != std::string_view::npos   || onm.find("Hydrant") != std::string_view::npos;
            if (!isNonWallProp) {
                const glm::mat4 m = reg.get<Transform>(ev.entity).matrix();
                const glm::vec3 wMin = glm::vec3(m * glm::vec4(origMesh.aabbMin, 1.0f));
                const glm::vec3 wMax = glm::vec3(m * glm::vec4(origMesh.aabbMax, 1.0f));
                const glm::vec3 lo = glm::min(wMin, wMax), hi = glm::max(wMin, wMax);
                const f32 horizSpan = std::max(hi.x - lo.x, hi.z - lo.z);
                if (hi.y - lo.y >= 1.40f && horizSpan >= 1.10f) {
                    const WallArchetype arch = inferWallArchetype(ev.cut.material, ev.cut.normal, origMesh.name);
                    bay = m_blueprints.synthesizeFallbackBay(ev.cut.point, ev.cut.normal, lo, hi, arch);
                }
            }
        }
        if (bay) {
            revealBayInternalsAround(scene, *bay, revealCenter, actualHoleRad, ev.cut.normal, ev.skinThickM);
            // High-energy RC wall breaches plastically bend exposed clipped #5 steel rebar inside the crater!
            if (!ev.replay && ev.energy >= 1.15f && actualHoleRad >= 0.085f &&
                bay->archetype == WallArchetype::ReinforcedConcreteWall) {
                bendExposedRebarAt(scene, ev.cut.point, -ev.cut.normal, ev.energy, nullptr);
            }
            // Phase 4: Only real named building blueprints (never DynamicSynthesized) & heavy blasts/vehicles feed DSM!
            if (!ev.replay && ev.energy >= 1.15f && bay->buildingIdx < m_blueprints.buildings().size() &&
                m_blueprints.buildings()[bay->buildingIdx].name != "DynamicSynthesized") {
                const auto& bBays = m_blueprints.buildings()[bay->buildingIdx].bays;
                if (bay >= bBays.data() && bay < bBays.data() + bBays.size()) {
                    const u32 bayIdx = static_cast<u32>(bay - bBays.data());
                    const f32 bayDmg = std::clamp((ev.energy - 0.85f) * 0.14f, 0.05f, 0.85f);
                    m_collapse.reportBayDamage(m_blueprints, bay->buildingIdx, bayIdx,
                                               bayDmg, ev.energy >= 2.8f, ev.cut.point, -ev.cut.normal);
                }
            }
        }

        if (!ev.replay) {
            if (std::abs(ev.cut.normal.y) > .6f && w.lost.size() < 192)
                w.lost.emplace_back(ev.entity, ev.cut.point);
            if (s.gone) w.sever(ev.entity);
            w.lostSupport(ev.entity, res.carve.removedChips);
            for (auto& island : res.carve.unsupported) w.lostSupport(ev.entity, island);

            if (ev.cut.material == structure::Substance::metal) {
                scene.tireTraces.emitSparkBurst(ev.cut.point, ev.cut.normal, ev.cut.normal * 2.2f, std::clamp(ev.energy, 0.40f, 1.0f));
            } else if (ev.cut.material != structure::Substance::glass) {
                scene.tireTraces.emitPlasterDustBurst(ev.cut.point, ev.cut.normal, std::clamp(ev.energy, 0.30f, 1.15f));
            }
            u32 dummyMat = 0u;
            const u8 matKind = classifySurfaceMaterial(scene, ev.entity, dummyMat);
            const u8 shardCat = shardCategoryFromSubstance(ev.cut.material, matKind);
            const u32 shardCount = static_cast<u32>(std::clamp(int(4 + ev.energy * 5.0f), 4, 14));
            const glm::vec3 ext = glm::max(glm::vec3(0.05f), 0.45f * (res.carve.holeMax - res.carve.holeMin));
            // Front-face spall chips ALWAYS eject outward along +hitNormal (NEVER backwards into the wall along bullet rayDir!)
            const glm::vec3 tangImp = ev.impulse - ev.cut.normal * glm::dot(ev.impulse, ev.cut.normal);
            const glm::vec3 ejectVel = tangImp * 0.45f + ev.cut.normal * (2.5f + 1.8f * ev.energy);
            spawnStaticShardBurst(scene, ev.cut.point + ev.cut.normal * 0.055f, ext, shardCat, shardCount,
                                  ev.cut.point, ejectVel);
        }
        if (!wait) return;
    }
}

void DestructionSystem::finishDamage(Scene& scene, const PhysicsWorld* physics) {
    if (m_structure) advanceDamage(scene, physics, true);
}

} // namespace aether
