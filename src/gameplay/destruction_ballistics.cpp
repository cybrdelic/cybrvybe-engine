#include "gameplay/destruction_internal.hpp"

namespace aether {
using namespace destr_detail;

void DestructionSystem::placeImpactDecal(Scene& scene, const glm::vec3& pos, const glm::vec3& normal, u8 matKind, f32 radiusM, Entity owner) {
    if (!m_ready) return;
    const u32 slot = m_decalCursor % kDecalPool;
    const Entity e = m_decals[slot];
    ++m_decalCursor;
    if (!scene.registry().has<Transform>(e)) return;

    const glm::vec3 n = (glm::length(normal) > 0.1f) ? glm::normalize(normal) : glm::vec3(0.0f, 1.0f, 0.0f);
    const glm::vec3 ref = (std::abs(n.y) > 0.94f) ? glm::vec3(1.0f, 0.0f, 0.0f) : glm::vec3(0.0f, 1.0f, 0.0f);
    const glm::vec3 t = glm::normalize(glm::cross(ref, n));
    const glm::vec3 b = glm::cross(t, n);
    // CRITICAL: Right-handed det = +1 basis (t, n, b)! Previous (t, n, -b) was a det = -1 reflection that rotated every vertical decal 90 deg out of walls!
    glm::mat3 rotM(t, n, b);
    const glm::quat q = glm::normalize(glm::quat_cast(rotM) * glm::angleAxis(nextRand() * 6.2831853f, glm::vec3(0.0f, 1.0f, 0.0f)));

    auto& tf = scene.registry().get<Transform>(e);
    tf.position = pos + n * 0.0010f;
    tf.rotation = q;
    tf.scale = glm::vec3(radiusM, 0.28f, radiusM);
    if (scene.registry().has<PrevTransform>(e)) {
        scene.registry().get<PrevTransform>(e).matrix = tf.matrix();
    }
    if (scene.registry().has<MeshRenderer>(e)) {
        auto& mr = scene.registry().get<MeshRenderer>(e);
        mr.materialId = (matKind == 2u) ? m_matHoleMetal : ((matKind == 3u) ? m_matHoleWood : m_matHoleDark);
        mr.visible = true;
    }
    // Always clear previous door/vehicle attachment on slot reuse (fixes shotgun decal teleporting onto interactive doors!)
    m_parents[slot] = Attachment{-1, -1, owner, tf.position, {}, glm::quat(1.0f, 0.0f, 0.0f, 0.0f)};
    scene.bumpVisualVersion();
}

void DestructionSystem::placeVehicleBulletDecal(Scene& scene, i32 vehicleIndex, const glm::mat4& invWorld,
                                                const glm::vec3& worldPos, const glm::vec3& worldNormal, f32 radiusM) {
    if (!m_ready || vehicleIndex < 0) return;
    const u32 slot = m_decalCursor % kDecalPool;
    placeImpactDecal(scene, worldPos, worldNormal, 2u, radiusM, INVALID_ENTITY);
    const auto& tf = scene.registry().get<Transform>(m_decals[slot]);
    m_parents[slot] = Attachment{
        -1,
        vehicleIndex,
        INVALID_ENTITY,
        tf.position,
        glm::vec3(invWorld * glm::vec4(tf.position, 1.0f)),
        glm::normalize(glm::quat_cast(glm::mat3(invWorld)) * tf.rotation)
    };
}

void DestructionSystem::syncVehicleDecals(Scene& scene, i32 vehicleIndex, const glm::mat4& worldMatrix) {
    if (!m_ready || vehicleIndex < 0) return;
    const glm::quat worldRot = glm::normalize(glm::quat_cast(glm::mat3(worldMatrix)));
    for (std::size_t i = 0; i < m_parents.size(); ++i) {
        if (m_parents[i].vehicle != vehicleIndex) continue;
        const Entity de = m_decals[i];
        if (!scene.registry().has<MeshRenderer>(de) || !scene.registry().get<MeshRenderer>(de).visible) continue;
        auto& tf = scene.registry().get<Transform>(de);
        if (scene.registry().has<PrevTransform>(de)) {
            scene.registry().get<PrevTransform>(de).matrix = tf.matrix();
        }
        tf.position = glm::vec3(worldMatrix * glm::vec4(m_parents[i].point, 1.0f));
        tf.rotation = glm::normalize(worldRot * m_parents[i].orientation);
    }
}

void DestructionSystem::clearDecalsInsideHole(Scene& scene, Entity owner, glm::vec3 center, f32 radiusM) {
    if (!m_ready) return;
    const f32 r2 = radiusM * radiusM;
    for (u32 i = 0; i < kDecalPool; ++i) {
        if (m_parents[i].owner != owner && m_parents[i].owner != INVALID_ENTITY) continue;
        const Entity de = m_decals[i];
        if (!scene.registry().has<MeshRenderer>(de)) continue;
        auto& mr = scene.registry().get<MeshRenderer>(de);
        if (!mr.visible) continue;
        const glm::vec3 dp = scene.registry().get<Transform>(de).position - center;
        if (glm::dot(dp, dp) <= r2) {
            mr.visible = false;
            m_parents[i] = {};
        }
    }
}

void DestructionSystem::disturb(const glm::vec3& origin, const glm::vec3& velocity) {
    const float speed = glm::length(velocity);
    if (speed < .5f) return;
    if (m_jolt && m_jolt->isReady()) {
        m_jolt->disturbRadius(origin, velocity, 2.2f);
    }
    for (auto& piece : m_debris) {
        if (!piece.active || !piece.resting) continue;
        const auto offset = piece.pos - origin;
        const float d2 = glm::dot(offset, offset);
        if (d2 >= 1.f) continue;
        const float impulse = std::min(speed, 6.f) * (1.f - d2);
        piece.vel = impulse * (.35f * velocity / speed + .24f * offset + glm::vec3(0, .45f, 0));
        piece.spin = glm::cross(piece.vel, glm::vec3(0, 4, 0));
        piece.age = std::min(piece.age, piece.maxLife - 2.f);
        piece.bounces = 0;
        piece.resting = false;
    }
}

bool DestructionSystem::fractureEntity(Scene& scene, Entity source, glm::vec3 point,
                                       glm::vec3 impulse, glm::vec3 inherited, bool vehicle, int door) {
    auto& reg = scene.registry();
    if (!m_ready || source == INVALID_ENTITY || !reg.has<MeshRenderer>(source) ||
        !reg.has<Transform>(source) || isPoolEntity(source)) return false;
    auto& mr = reg.get<MeshRenderer>(source);
    if (!mr.visible || mr.meshId >= scene.meshes().size()) return false;
    const auto& src = scene.meshes()[mr.meshId];
    const auto transform = reg.get<Transform>(source);
    const auto size = glm::abs(transform.scale * (src.aabbMax - src.aabbMin));
    const float largest = std::max({size.x, size.y, size.z});
    u32 mat = 0;
    const auto kind = classifySurfaceMaterial(scene, source, mat);
    if (mat >= scene.materials().size() || (src.dynamic && !vehicle) ||
        (door >= 0 && size_t(door) >= scene.interactiveDoors().size())) return false;
    const bool brittle = vehicle || door >= 0 || kind == 1 || kind == 5;
    if (!vehicle && door < 0) {
        if (m_structure && m_structure->sites.contains(source)) return false;
        // Require high kinetic impulse (rifle/shotgun, not a single 9mm round!) to shatter non-brittle solid wood props!
        const bool highImpulse = (glm::length(impulse) >= 2.5f);
        if (scene.isInteractiveDoorEntity(source) || reg.has<VisualEffect>(source) ||
            (!brittle && !(highImpulse && (kind == 3 || src.name.starts_with("IV2_Move_") || src.name.starts_with("IV2_CoffeeTable")))) ||
            largest > (kind == 1 ? 4.5f : 1.35f)) return false;
        const auto& name = src.name;
        for (auto term : {"Floor", "Roof", "Wall", "Stair", "Foundation", "Deck", "Ceiling", "Ground", "Terrain",
                          "Newel", "Baluster", "Rail", "Post", "Mailbox", "Frame", "Trim", "Casing", "Veranda"})
            if (name.find(term) != std::string::npos) return false;
        // Solid wood furniture takes 2 rifle hits (or 1 close shotgun blast) before shattering into splinters!
        if (!brittle && m_structure && glm::length(impulse) < 3.6f) {
            f32& dmg = m_structure->propDamage[source];
            dmg += glm::length(impulse);
            if (dmg < 4.8f) {
                const glm::vec3 outN = (glm::length(impulse) > 1e-4f) ? -glm::normalize(impulse) : glm::vec3(0.0f, 1.0f, 0.0f);
                placeImpactDecal(scene, point, outN, 3u, 0.034f, source);
                spawnStaticShardBurst(scene, point + outN * 0.04f, glm::vec3(0.06f), 3u, 4u, point, outN * 2.4f);
                return false;
            }
        }
    }

    if (!vehicle) {
        const glm::mat4 worldM = transform.matrix();
        const glm::vec3 worldMin = glm::min(glm::vec3(worldM * glm::vec4(src.aabbMin, 1.0f)),
                                            glm::vec3(worldM * glm::vec4(src.aabbMax, 1.0f)));
        const glm::vec3 worldMax = glm::max(glm::vec3(worldM * glm::vec4(src.aabbMin, 1.0f)),
                                            glm::vec3(worldM * glm::vec4(src.aabbMax, 1.0f)));

        m_broken.push_back({source, door, mr.visible, mr.primaryVisible, mr.secondaryVisible, mr.castShadows});
        if (door >= 0) scene.interactiveDoors()[door].glassBroken = true;
        mr.primaryVisible = mr.secondaryVisible = mr.castShadows = false;
        mr.visible = false;
        scene.markStaticColliderDirty(source);
        if (door < 0 && m_structure) {
            m_structure->sever(source);
            m_structure->propDamage.erase(source);
        }

        // Cascade-release any small loose seat cushions/pillows resting directly on a shattered wood chair/sofa frame (zero floating cushions!)
        if (!brittle && door < 0) {
            for (Entity oe : reg.view<MeshRenderer>()) {
                if (oe == source || isPoolEntity(oe) || scene.isInteractiveDoorEntity(oe)) continue;
                if (!reg.has<Transform>(oe) || reg.has<RigidBody>(oe) || reg.has<SkinnedMesh>(oe) || reg.has<VisualEffect>(oe)) continue;
                auto& omr = reg.get<MeshRenderer>(oe);
                if (!omr.visible || omr.meshId >= scene.meshes().size()) continue;
                const auto& om = scene.meshes()[omr.meshId];
                if (om.dynamic) continue;
                const auto& otf = reg.get<Transform>(oe);
                const glm::mat4 omM = otf.matrix();
                const glm::vec3 oLo = glm::min(glm::vec3(omM * glm::vec4(om.aabbMin, 1.0f)),
                                               glm::vec3(omM * glm::vec4(om.aabbMax, 1.0f)));
                const glm::vec3 oHi = glm::max(glm::vec3(omM * glm::vec4(om.aabbMin, 1.0f)),
                                               glm::vec3(omM * glm::vec4(om.aabbMax, 1.0f)));
                const glm::vec3 oSpan = oHi - oLo;
                if (std::max({oSpan.x, oSpan.y, oSpan.z}) > 1.15f) continue;
                if (oLo.y >= worldMin.y - 0.04f && oLo.y <= worldMax.y + 0.14f &&
                    oHi.x >= worldMin.x - 0.06f && oLo.x <= worldMax.x + 0.06f &&
                    oHi.z >= worldMin.z - 0.06f && oLo.z <= worldMax.z + 0.06f) {
                    const std::string_view onm(om.name);
                    if (onm.find("Cushion") != std::string_view::npos || onm.find("cushion") != std::string_view::npos ||
                        onm.find("Pillow") != std::string_view::npos  || onm.find("Seat") != std::string_view::npos ||
                        onm.find("Pad") != std::string_view::npos     || onm.find("IV2_Move_") != std::string_view::npos) {
                        m_broken.push_back({oe, -1, omr.visible, omr.primaryVisible, omr.secondaryVisible, omr.castShadows});
                        omr.visible = omr.primaryVisible = omr.secondaryVisible = omr.castShadows = false;
                        scene.markStaticColliderDirty(oe);
                        spawnStaticShardBurst(scene, 0.5f * (oLo + oHi), glm::clamp(oSpan * 0.4f, glm::vec3(0.05f), glm::vec3(0.35f)),
                                              3u, 4u, point, glm::vec3(0.0f, -1.2f, 0.0f));
                    }
                }
            }
        }

        const glm::vec3 worldCenter = 0.5f * (worldMin + worldMax);
        const glm::vec3 spreadExt = glm::clamp(size * 0.42f, glm::vec3(0.08f), glm::vec3(0.85f));
        const u8 cat = (kind == 1u) ? 4u : (kind == 3u ? 3u : (kind == 5u ? 2u : 0u));
        const u32 nShards = (kind == 1u) ? 14u : (brittle ? 10u : 8u);
        const glm::vec3 ejectN = (glm::length(impulse) > 1e-4f) ? glm::normalize(impulse) : glm::vec3(0.0f, 1.0f, 0.0f);
        spawnStaticShardBurst(scene, worldCenter, spreadExt, cat, nShards, point, ejectN * 2.8f, inherited);
        if (kind != 1u) {
            scene.tireTraces.emitPlasterDustBurst(point, -ejectN, 0.48f);
        }
        scene.bumpVisualVersion();
        return true;
    }

    const size_t available = std::count_if(m_debris.begin(), m_debris.end(), [](const auto& p) { return !p.active || (p.resting && p.age >= 2.f); });
    std::vector<mesh_break::Soup> pieces;
    const auto startCut = street_perf::enabled ? street_perf::Clock::now() : street_perf::Clock::time_point{};
    if (available >= 2 && src.indices.size() <= available * 3 * mesh_break::triangleBudget && m_structure && !src.dynamic)
        pieces = m_structure->contactGeometry(mr.meshId, src, transform.matrix(), point, available);

    mr.visible = false;
    if (!pieces.empty() && pieces.size() <= available) {
        const auto layer = structure::properties(structure::classify(scene.materials()[mat].name, kind));
        emitPieces(scene, pieces, mat, point, impulse, inherited, layer.density, layer.rebound, layer.friction);
    } else {
        const glm::vec3 worldCenter = glm::vec3(transform.matrix() * glm::vec4(0.5f * (src.aabbMin + src.aabbMax), 1.0f));
        spawnStaticShardBurst(scene, worldCenter, glm::clamp(size * 0.40f, glm::vec3(0.06f), glm::vec3(0.55f)),
                              4u, 10u, point, impulse, inherited);
    }
    if (street_perf::enabled) {
        street_perf::append("cutPrep", street_perf::elapsed(startCut, street_perf::Clock::now()));
    }
    scene.bumpVisualVersion();
    return true;
}

void DestructionSystem::emitPieces(Scene& scene, std::vector<mesh_break::Soup>& pieces, u32 mat,
                                   glm::vec3 point, glm::vec3 impulse, glm::vec3 inherited, float density, float rebound, float friction) {
    auto& reg = scene.registry();
    struct Build { mesh_break::Soup* source; FlyingPiece* part; MeshData* mesh; Transform* tf; PrevTransform* prev; };
    std::array<Build, kDebrisPool> jobs;
    size_t count = 0;
    for (auto& soup : pieces) {
        if (soup.empty() || soup.size() > mesh_break::triangleBudget * 3) continue;
        unsigned chosen = kDebrisPool;
        for (unsigned i = 0; i < kDebrisPool; ++i) {
            auto idx = (m_debrisCursor + i) % kDebrisPool;
            auto& p = m_debris[idx];
            if (!p.active) { chosen = idx; break; }
            if (p.resting && p.age >= 2.f && (chosen == kDebrisPool || p.age > m_debris[chosen].age)) chosen = idx;
        }
        if (chosen == kDebrisPool) break;
        m_debrisCursor = (chosen + 1) % kDebrisPool;
        auto& part = m_debris[chosen];
        const Entity e = part.entity;
        part = FlyingPiece{};
        part.entity = e;
        auto& render = reg.get<MeshRenderer>(e);
        render.materialId = mat;
        render.visible = true;
        render.secondaryVisible = true;
        auto& mesh = scene.meshes()[render.meshId];
        if (mesh.cutTriangles) {
            mesh.cutTriangles = 0; ++mesh.cutRevision;
            ++scene.fragmentRevision;
        }
        part.active = true;
        jobs[count++] = {&soup, &part, &mesh, &reg.get<Transform>(e), &reg.get<PrevTransform>(e)};
    }
    auto build = [&](const Build& job) {
        auto& soup = *job.source;
        auto& part = *job.part;
        auto& mesh = *job.mesh;
        const mesh_break::Bounds bounds(soup);
        const auto extent = glm::max(bounds.hi - bounds.lo, glm::vec3(.004f));
        const auto sq = extent * extent;
        part.pos = bounds.center();
        part.half = extent * .5f;
        double volume = 0, area = 0;
        for (size_t i = 0; i < soup.size(); i += 3) {
            auto a = soup[i].position - part.pos, b = soup[i + 1].position - part.pos, c = soup[i + 2].position - part.pos;
            volume += glm::dot(a, glm::cross(b, c)) / 6.;
            area += glm::length(glm::cross(b - a, c - a)) * .5;
        }
        part.mass = std::clamp(float(std::max(std::abs(volume), area * .004) * density), .008f, 200.f);
        part.radius = .5f * glm::length(extent);
        part.invInertia = 12.f / glm::vec3(sq.y + sq.z, sq.x + sq.z, sq.x + sq.y);
        part.count = unsigned(soup.size());
        part.support.reserve(soup.size());
        for (auto& v : soup) { v.position -= part.pos; part.support.push_back(v.position); }
        std::sort(part.support.begin(), part.support.end(), [](auto a, auto b) {
            return a.x != b.x ? a.x < b.x : a.y != b.y ? a.y < b.y : a.z < b.z;
        });
        part.support.erase(std::unique(part.support.begin(), part.support.end()), part.support.end());
        part.indexSupport();
        std::copy(soup.begin(), soup.end(), mesh.vertices.begin());
        if (mesh.livePrefix > part.count)
            std::fill(mesh.vertices.begin() + part.count, mesh.vertices.begin() + std::min<size_t>(mesh.livePrefix, mesh.vertices.size()), VertexGPU{});
        mesh.livePrefix = part.count;
        mesh.aabbMin = bounds.lo - part.pos;
        mesh.aabbMax = bounds.hi - part.pos;
        mesh.gpuDirty = mesh.resetPrevVb = true;
        const auto arm = glm::clamp(point - part.pos, -extent * .5f, extent * .5f);
        const auto offset = part.pos - point;
        const float attenuation = 1.f / (1.f + 4.f * glm::dot(offset, offset));
        const auto dv = (impulse - 1.6f * arm) * attenuation / std::sqrt(std::max(.45f, part.mass));
        part.vel = inherited + dv;
        part.spin = glm::cross(arm, dv) * part.invInertia;
        part.spin *= std::min(1.f, 24.f / std::max(.01f, glm::length(part.spin)));
        part.active = part.fresh = true;
        part.restitution = rebound;
        part.tangentRetention = 1.f - .64f * friction;
        part.maxLife = 12;
        auto& tf = *job.tf;
        tf = Transform{};
        tf.position = part.pos;
        job.prev->matrix = tf.matrix();
    };
    static const bool linear = aether::envCStr("IV_LINEAR_DEBRIS") != nullptr;
    bool independent = !linear && count >= 4;
    for (size_t i = 1; independent && i < count; ++i) for (size_t j = 0; j < i; ++j)
        if (jobs[i].mesh == jobs[j].mesh || jobs[i].tf == jobs[j].tf) independent = false;
    if (independent) std::for_each(std::execution::par, jobs.begin(), jobs.begin() + count, build);
    else std::for_each(jobs.begin(), jobs.begin() + count, build);
    if (mat < scene.materials().size() && scene.materials()[mat].features != MaterialFeatureFlags::None) {
        ++scene.activeMaterialRevision;
    }
    disturb(point, impulse);
    scene.bumpVisualVersion();
}

void DestructionSystem::onBulletHit(Scene& scene,
                                    const PhysicsWorld& physics,
                                    WeaponAudioEngine& audio,
                                    const PhysicsRayHit& hit,
                                    const glm::vec3& rayDir,
                                    u8 weaponType,
                                    VehicleManager* /*vehicles*/) {
    if (!m_ready || !hit.hit) return;

    const glm::vec3 dir = (glm::dot(rayDir, rayDir) > 1e-6f) ? glm::normalize(rayDir) : glm::vec3(0.0f, 0.0f, -1.0f);
    // Exact cybr::motion::WeaponType mapping: 1 = Carbine (5.56mm), 2 = Shotgun (12ga), 3 = Pistol (9mm)!
    const bool isCarbine = (weaponType == 1u);
    const bool isShotgun = (weaponType == 2u);
    const f32 energy = isCarbine ? 0.58f : (isShotgun ? 0.85f : 0.34f);
    const f32 impulseMag = isCarbine ? 2.8f : (isShotgun ? 3.4f : 1.8f);

    // 1. Direct hit on an exposed internal member or already-promoted ductile bent rebar cage!
    for (u32 i = 0; i < kDuctilePool; ++i) {
        if (m_ductileCages[i].inUse && m_ductileCages[i].entity == hit.entity && m_ductileCages[i].linkedInternalSlot < kInternalPool) {
            tryDamageInternalSlot(scene, m_ductileCages[i].linkedInternalSlot, hit.point, hit.normal, dir, energy * 1.35f, &audio);
            return;
        }
    }
    for (u32 i = 0; i < kInternalPool; ++i) {
        if (m_internals[i].inUse && m_internals[i].entity == hit.entity) {
            tryDamageInternalSlot(scene, i, hit.point, hit.normal, dir, energy * 1.35f, &audio);
            return;
        }
    }

    u32 matId = 0u;
    Entity surface = hit.entity;
    bool pane = false;
    if (hit.doorIndex >= 0 && size_t(hit.doorIndex) < scene.interactiveDoors().size()) {
        auto& door = scene.interactiveDoors()[hit.doorIndex];
        if (door.glassSubEntryIdx < door.prop.entries.size() && door.prop.entries[door.glassSubEntryIdx].entity == surface) {
            if (door.glassBroken) return;
            surface = door.prop.entries[door.glassSubEntryIdx].entity;
            pane = true;
        }
    }
    const u8 matKind = pane ? 1u : classifySurfaceMaterial(scene, surface, matId);
    const f32 craterScale = isCarbine ? 0.036f : (isShotgun ? 0.048f : 0.024f);

    if (fractureEntity(scene, surface, hit.point, dir * impulseMag, {}, false, pane ? hit.doorIndex : -1)) {
        if (matKind == 1) audio.playGlassShatter(hit.distance);
        else audio.playMaterialImpact(matKind, hit.distance);
        return;
    }

    // 5.56 carbine & 12ga carve clean wall perforations; 9mm pistol leaves crisp concave craters + small dust/chip puffs!
    const bool allowSurfaceCarve = isCarbine || isShotgun || (matKind == 3u);
    if (allowSurfaceCarve && hit.doorIndex < 0 && damageSurface(scene, surface, hit.point, hit.normal, dir * impulseMag, energy)) {
        if (matKind == 2u) {
            scene.tireTraces.emitSparkBurst(hit.point, hit.normal, -dir * 2.0f, energy);
        }
        audio.playMaterialImpact(matKind, hit.distance);

        if (isCarbine) {
            bool stoppedBySteel = false;
            f32 cavitySpan = 0.24f;
            if (StructuralBay* bay = m_blueprints.findBay(hit.point, hit.normal)) {
                cavitySpan = bay->totalThicknessM() + 0.12f;
                hitTestCavityMembers(scene, *bay, hit.point, hit.point + dir * cavitySpan, dir, energy, &audio, stoppedBySteel);
            }
            if (!stoppedBySteel) {
                const Entity ignoreEnt = surface;
                const PhysicsRayHit exitHit = physics.raycast(scene, hit.point + dir * 0.04f, dir, std::min(0.45f, cavitySpan + 0.14f),
                                                              true, &ignoreEnt, 1, false, false, false);
                if (exitHit.hit && exitHit.entity != INVALID_ENTITY && exitHit.entity != surface && exitHit.doorIndex < 0) {
                    bool hitInt = false;
                    for (u32 i = 0; i < kInternalPool; ++i) {
                        if (m_internals[i].inUse && m_internals[i].entity == exitHit.entity) {
                            tryDamageInternalSlot(scene, i, exitHit.point, exitHit.normal, dir, energy, &audio);
                            hitInt = true;
                            break;
                        }
                    }
                    if (!hitInt) {
                        damageSurface(scene, exitHit.entity, exitHit.point, exitHit.normal, dir * (impulseMag * 0.85f), energy * 0.85f);
                    }
                }
            }
        }
        return;
    }

    const auto slot = m_decalCursor % kDecalPool;
    placeImpactDecal(scene, hit.point, hit.normal, matKind, craterScale, surface);
    if (hit.doorIndex >= 0 && size_t(hit.doorIndex) < scene.interactiveDoors().size()) {
        const auto inv = glm::inverse(scene.interactiveDoors()[hit.doorIndex].currentRoot);
        const auto& tf = scene.registry().get<Transform>(m_decals[slot]);
        m_parents[slot] = {hit.doorIndex, -1, surface, tf.position, glm::vec3(inv * glm::vec4(tf.position, 1)), glm::quat_cast(inv) * tf.rotation};
    }
    if (matKind == 2u) {
        scene.tireTraces.emitSparkBurst(hit.point, hit.normal, -dir * 2.0f, 0.55f);
    } else if (matKind != 1u) {
        scene.tireTraces.emitPlasterDustBurst(hit.point, hit.normal, isCarbine ? 0.36f : 0.24f);
        const u8 chipCat = (matKind == 3u) ? 3u : ((matKind == 5u) ? 2u : 1u);
        spawnStaticShardBurst(scene, hit.point + hit.normal * 0.045f, glm::vec3(0.045f), chipCat,
                              isCarbine ? 4u : 3u, hit.point, hit.normal * (isCarbine ? 2.6f : 2.0f));
    }
    audio.playMaterialImpact(matKind, hit.distance);
}

void DestructionSystem::onShotgunBlast(Scene& scene,
                                       const PhysicsWorld& physics,
                                       WeaponAudioEngine& audio,
                                       const PhysicsRayHit& avgHit,
                                       const glm::vec3& avgDir,
                                       u32 pelletCount) {
    if (!m_ready || !avgHit.hit || pelletCount == 0u) return;

    const glm::vec3 dir = (glm::dot(avgDir, avgDir) > 1e-6f) ? glm::normalize(avgDir) : glm::vec3(0.0f, 0.0f, -1.0f);
    const u32 clampedPellets = std::min(pelletCount, 7u);
    const f32 blastEnergy = 1.15f + 0.09f * static_cast<f32>(clampedPellets);
    const f32 blastImpulse = 3.8f + 0.30f * static_cast<f32>(clampedPellets);

    for (u32 i = 0; i < kInternalPool; ++i) {
        if (m_internals[i].inUse && m_internals[i].entity == avgHit.entity) {
            tryDamageInternalSlot(scene, i, avgHit.point, avgHit.normal, dir, blastEnergy * 1.4f, &audio);
            return;
        }
    }

    u32 matId = 0u;
    const u8 matKind = classifySurfaceMaterial(scene, avgHit.entity, matId);
    if (fractureEntity(scene, avgHit.entity, avgHit.point, dir * blastImpulse, {}, false, avgHit.doorIndex)) {
        if (matKind == 1u) audio.playGlassShatter(avgHit.distance);
        else audio.playMaterialImpact(matKind, avgHit.distance);
        return;
    }

    if (avgHit.doorIndex < 0 && damageSurface(scene, avgHit.entity, avgHit.point, avgHit.normal, dir * blastImpulse, blastEnergy)) {
        audio.playMaterialImpact(matKind, avgHit.distance);
        bool stoppedBySteel = false;
        if (StructuralBay* bay = m_blueprints.findBay(avgHit.point, avgHit.normal)) {
            hitTestCavityMembers(scene, *bay, avgHit.point, avgHit.point + dir * (bay->totalThicknessM() + 0.12f),
                                 dir, blastEnergy * 0.85f, &audio, stoppedBySteel);
        }
        if (!stoppedBySteel && avgHit.distance < 9.5f) {
            const Entity ignoreEnt = avgHit.entity;
            const PhysicsRayHit exitHit = physics.raycast(scene, avgHit.point + dir * 0.04f, dir, 0.38f,
                                                          true, &ignoreEnt, 1, false, false, false);
            if (exitHit.hit && exitHit.entity != INVALID_ENTITY && exitHit.entity != avgHit.entity && exitHit.doorIndex < 0) {
                damageSurface(scene, exitHit.entity, exitHit.point, exitHit.normal, dir * (blastImpulse * 0.70f), blastEnergy * 0.72f);
            }
        }
        return;
    }

    placeImpactDecal(scene, avgHit.point, avgHit.normal, matKind, 0.055f, avgHit.entity);
    if (matKind != 1u) {
        scene.tireTraces.emitPlasterDustBurst(avgHit.point, avgHit.normal, 0.65f);
        spawnStaticShardBurst(scene, avgHit.point + avgHit.normal * 0.03f, glm::vec3(0.09f), (matKind == 3u) ? 3u : 1u, 6u, avgHit.point, dir * 2.2f + avgHit.normal * 2.0f);
    }
    audio.playMaterialImpact(matKind, avgHit.distance);
}

void DestructionSystem::onVehicleStructuralImpact(Scene& scene, Entity obstacle, glm::vec3 hitPt, glm::vec3 hitNormal,
                                                  glm::vec3 impulse, f32 impactSpeedMps, f32 vehicleMassKg,
                                                  WeaponAudioEngine* audio) {
    if (!m_ready) return;
    // True kinetic energy E_k = 0.5 * m * v^2 in kJ (75..1200 kJ range for passenger vehicles)
    const f32 keKj = 0.0005f * std::max(400.0f, vehicleMassKg) * impactSpeedMps * impactSpeedMps;
    const f32 sev = std::clamp((impactSpeedMps - 2.0f) / 14.0f, 0.10f, 1.0f);
    const f32 surfEnergy = std::clamp(1.0f + 4.0f * sev, 1.0f, 5.0f);
    const glm::vec3 pushDir = (glm::dot(impulse, impulse) > 1e-6f) ? glm::normalize(impulse) : -hitNormal;

    if (obstacle != INVALID_ENTITY) {
        damageSurface(scene, obstacle, hitPt, hitNormal, impulse, surfEnergy);
    }

    // Check impacted building(s) in BlueprintRegistry -> trigger wide-bay severance ONLY on heavy ~30+ mph collisions (>= 155 kJ)!
    const f32 impactRadiusM = std::clamp(1.35f + 0.0045f * keKj, 1.45f, 3.25f);
    const f32 dmg01 = std::clamp(0.45f + keKj / 110.0f, 0.45f, 1.0f);
    const bool severCore = (keKj >= 155.0f);

    for (u32 bi = 0; bi < static_cast<u32>(m_blueprints.buildings().size()); ++bi) {
        const auto& bld = m_blueprints.buildings()[bi];
        if (hitPt.x < bld.boundsMin.x - impactRadiusM || hitPt.x > bld.boundsMax.x + impactRadiusM ||
            hitPt.y < bld.boundsMin.y - impactRadiusM || hitPt.y > bld.boundsMax.y + impactRadiusM ||
            hitPt.z < bld.boundsMin.z - impactRadiusM || hitPt.z > bld.boundsMax.z + impactRadiusM) {
            continue;
        }
        m_collapse.reportWorldImpact(m_blueprints, bi, hitPt, pushDir, impactRadiusM, dmg01, severCore);
    }

    // Plastically bend any exposed steel rebar within the crash zone & disturb Jolt debris piles!
    bendExposedRebarAt(scene, hitPt, pushDir, surfEnergy, audio);
    disturb(hitPt, pushDir * std::clamp(impactSpeedMps * 0.7f, 2.0f, 9.0f));
    if (severCore) {
        spawnStaticShardBurst(scene, hitPt + hitNormal * 0.12f, glm::vec3(0.45f, 0.35f, 0.45f),
                              2u, 10u, hitPt, pushDir * std::clamp(impactSpeedMps * 0.55f, 2.5f, 7.5f));
        if (audio) audio->playTimberGroan(std::clamp(sev * 1.1f, 0.45f, 1.0f), glm::distance(hitPt, m_focus));
    }
}

} // namespace aether
