#include "app/self_tests.hpp"
#include "core/job_system.hpp"
#include "core/log.hpp"
#include "core/surface_types.hpp"
#include "scene/world_module.hpp"
#ifdef AETHER_WITH_ISLA_VISTA
#include "scene/isla_vista/destructible_chunker.hpp"
#endif
#include "gameplay/camera.hpp"
#include "gameplay/controller.hpp"
#include "gameplay/destruction.hpp"
#include "gameplay/structural.hpp"
#include "gameplay/structural_solver.hpp"
#include "gameplay/weapon_audio.hpp"
#include "physics/physics.hpp"
#include "renderer/renderer.hpp"
#include "scene/gltf_loader.hpp"
#include "scene/scene.hpp"
#include "scene/skeleton.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

namespace aether {

bool runEngineSelfTests() {
    AETHER_INFO("SelfTest", "=== Running CYBRVYBE Engine Self-Test ===");

    // 1. JobSystem test
    {
        JobSystem jobs(4);
        std::vector<int> data(256, 0);
        jobs.parallelFor(0, data.size(), [&](std::size_t i) { data[i] = static_cast<int>(i * 2); });
        for (std::size_t i = 0; i < data.size(); ++i) {
            if (data[i] != static_cast<int>(i * 2)) return false;
        }
        AETHER_INFO("SelfTest", "JobSystem parallelFor passed");
    }

    // 2. Physical Camera ISO 2720 EV100 + Camera Rig calibration test
    {
        PhysicalCamera cam;
        cam.fStop = 16.0f;
        cam.shutterSpeedInv = 125.0f;
        cam.iso = 100.0f;
        const f32 sunny16EV = cam.computeManualEV100();
        if (std::abs(sunny16EV - 14.96578f) > 0.02f) {
            AETHER_ERROR("SelfTest", "Sunny-16 EV100 calibration mismatch: got %.4f", sunny16EV);
            return false;
        }
        cam.setMode(CameraMode::Orbit);
        cam.setMode(CameraMode::Drone);
        cam.setMode(CameraMode::Play);
        AETHER_INFO("SelfTest", "PhysicalCamera ISO 2720 EV100 (%.2f) & Orbit/Drone/Play modes passed", sunny16EV);
    }

    // 3. Scene + Procedural Mesh + ECS + Physics test
    {
        Scene scene;
        scene.loadShowcase(ShowcaseSceneId::Courtyard);
        if (scene.meshes().empty() || scene.materials().empty() || scene.emissiveTris().empty()) {
            AETHER_ERROR("SelfTest", "Scene showcase failed to populate meshes/materials/emissive lights");
            return false;
        }
        for (const auto& m : scene.meshes()) {
            if (m.vertices.empty() || m.indices.empty()) return false;
            for (const auto& v : m.vertices) {
                if (!std::isfinite(v.normal.x) || !std::isfinite(v.tangent.x)) {
                    AETHER_ERROR("SelfTest", "Non-finite vertex attributes in mesh %s", m.name.c_str());
                    return false;
                }
            }
        }
        // Verify UVSphere outward triangle winding consistency
        {
            MeshData sph = procedural::createUVSphere(1.0f, 16, 12);
            for (std::size_t i = 0; i + 2 < sph.indices.size(); i += 3) {
                const auto& v0 = sph.vertices[sph.indices[i]];
                const auto& v1 = sph.vertices[sph.indices[i + 1]];
                const auto& v2 = sph.vertices[sph.indices[i + 2]];
                glm::vec3 gn = glm::cross(v1.position - v0.position, v2.position - v0.position);
                if (glm::dot(gn, gn) < 1e-10f) continue;
                glm::vec3 vn = v0.normal + v1.normal + v2.normal;
                if (glm::dot(gn, vn) < 0.0f) {
                    AETHER_ERROR("SelfTest", "UVSphere triangle %zu has inverted winding", i / 3);
                    return false;
                }
            }
        }

        PhysicsWorld physics;
        for (int i = 0; i < 15; ++i) {
            physics.step(scene, 1.0f / 60.0f, static_cast<f32>(i) / 60.0f);
        }

        // Verify static triangle-mesh BVH collision in an isolated clean scene (sphere bounces cleanly off static wall)
        {
            Scene bvhScene;
            bvhScene.loadShowcase(ShowcaseSceneId::Cornell); // clean room with open center
            PhysicsWorld bvhPhys;
            u32 wallMesh = bvhScene.addMesh(procedural::createBox({2.0f, 2.0f, 0.25f}));
            u32 wallMat = bvhScene.addMaterial(materials::makeMatte("TestWall", {0.7f, 0.7f, 0.7f}, 0.6f));
            Entity wall = bvhScene.registry().create();
            Transform wTf{};
            wTf.position = glm::vec3(0.0f, 1.5f, -1.5f);
            bvhScene.registry().emplace<Transform>(wall, wTf);
            bvhScene.registry().emplace<PrevTransform>(wall, PrevTransform{wTf.matrix()});
            bvhScene.registry().emplace<MeshRenderer>(wall, MeshRenderer{wallMesh, wallMat, true, true});

            Entity proj = bvhScene.spawnPhysicsSphere({0.0f, 1.5f, 0.0f}, {0.0f, 0.5f, -12.0f}, 0.25f, bvhScene.goldBallMaterialId(), 2.0f);
            for (int f = 0; f < 16; ++f) {
                bvhPhys.step(bvhScene, 1.0f / 60.0f, static_cast<f32>(f) / 60.0f);
            }
            const auto& pTf = bvhScene.registry().get<Transform>(proj);
            const auto& pRb = bvhScene.registry().get<RigidBody>(proj);
            if (!(pTf.position.z > -1.25f && pRb.velocity.z > 0.5f)) {
                AETHER_ERROR("SelfTest", "Static mesh BVH sphere collision failed (z=%.3f, vz=%.3f)", pTf.position.z, pRb.velocity.z);
                return false;
            }
            PhysicsRayHit staticHit = bvhPhys.raycast(bvhScene, {0.0f, 1.5f, 1.0f}, {0.0f, 0.0f, -1.0f}, 20.0f, true);
            if (!staticHit.hit || staticHit.entity != wall) {
                AETHER_ERROR("SelfTest", "Static mesh BVH raycast failed");
                return false;
            }

            // Verify spatial-hash broadphase (>64 bodies) still resolves Plane-vs-Box collisions cleanly
            for (int si = 0; si < 70; ++si) {
                f32 fx = -2.0f + static_cast<f32>(si % 10) * 0.4f;
                f32 fz = -2.0f + static_cast<f32>(si / 10) * 0.4f;
                bvhScene.spawnPhysicsSphere({fx, 1.2f, fz}, {0.0f, 0.0f, 0.0f}, 0.12f, bvhScene.glassBallMaterialId(), 1.0f);
            }
            Entity testBox = bvhScene.spawnPhysicsBox({0.0f, 0.6f, 1.2f}, {0.25f, 0.25f, 0.25f}, bvhScene.goldBallMaterialId(), 2.0f);
            for (int f = 0; f < 45; ++f) {
                bvhPhys.step(bvhScene, 1.0f / 60.0f, static_cast<f32>(f) / 60.0f);
            }
            const f32 boxY = bvhScene.registry().get<Transform>(testBox).position.y;
            if (!std::isfinite(boxY) || boxY < 0.15f) {
                AETHER_ERROR("SelfTest", "Spatial-hash >64-body Plane-vs-Box collision failed (boxY=%.3f)", boxY);
                return false;
            }
        }
        AETHER_INFO("SelfTest", "ECS + Procedural Meshes + Static BVH / Rigid / XPBD Physics passed");
    }

    // 4. Skeletal Animation Hierarchy & 4-Bone Linear Blend Skinning (LBS) unit test
    {
        SkeletonData skel{};
        skel.name = "TestRig";
        skel.joints.resize(2);
        skel.joints[0].name = "Root";
        skel.joints[0].parentIndex = -1;
        skel.joints[0].bindTranslation = glm::vec3(0.0f, 0.0f, 0.0f);
        skel.joints[1].name = "Tip";
        skel.joints[1].parentIndex = 0;
        skel.joints[1].bindTranslation = glm::vec3(0.0f, 1.0f, 0.0f);
        skel.evaluate(UINT32_MAX, 0.0f, true);
        for (auto& j : skel.joints) j.inverseBindMatrix = glm::inverse(j.worldMatrix);

        AnimationClip clip{};
        clip.name = "Bend90";
        clip.duration = 1.0f;
        AnimationChannel ch{};
        ch.targetJoint = 1;
        ch.path = AnimationPath::Rotation;
        ch.interp = AnimationInterp::Linear;
        ch.times = {0.0f, 1.0f};
        ch.quatValues = {
            glm::quat(1.0f, 0.0f, 0.0f, 0.0f),
            glm::angleAxis(glm::half_pi<f32>(), glm::vec3(0.0f, 0.0f, 1.0f)) // +90 deg around Z
        };
        clip.channels.push_back(std::move(ch));
        skel.clips.push_back(std::move(clip));

        // Vertex sitting at (0, 2, 0) bound 100% to bone 1 (pivot at (0, 1, 0)):
        // Rotating bone 1 by +90 deg around Z moves local offset (0, 1, 0) -> (-1, 0, 0), world pos -> (-1, 1, 0).
        MeshData m{};
        m.dynamic = true;
        VertexGPU v{};
        v.position = glm::vec3(0.0f, 2.0f, 0.0f);
        v.normal = glm::vec3(1.0f, 0.0f, 0.0f);
        v.tangent = glm::vec4(0.0f, 1.0f, 0.0f, 1.0f);
        m.vertices.push_back(v);
        std::vector<glm::vec3> bindP = {v.position};
        std::vector<glm::vec3> bindN = {v.normal};
        std::vector<glm::vec4> bindT = {v.tangent};
        std::vector<glm::uvec4> jts = {glm::uvec4(1u, 0u, 0u, 0u)};
        std::vector<glm::vec4> wts = {glm::vec4(1.0f, 0.0f, 0.0f, 0.0f)};

        skel.evaluate(0u, 1.0f, false);
        applyLinearBlendSkinning(skel, bindP, bindN, bindT, jts, wts, m);
        glm::vec3 expectedPos(-1.0f, 1.0f, 0.0f);
        glm::vec3 expectedNrm(0.0f, 1.0f, 0.0f);
        if (glm::length(m.vertices[0].position - expectedPos) > 1e-4f ||
            glm::length(m.vertices[0].normal - expectedNrm) > 1e-4f || !m.gpuDirty) {
            AETHER_ERROR("SelfTest", "Skeletal 4-bone LBS mismatch: pos=(%.3f,%.3f,%.3f) nrm=(%.3f,%.3f,%.3f)",
                m.vertices[0].position.x, m.vertices[0].position.y, m.vertices[0].position.z,
                m.vertices[0].normal.x, m.vertices[0].normal.y, m.vertices[0].normal.z);
            return false;
        }

        // Verify cross-fade animation blending (evaluateBlended midpoint between 0 deg and +90 deg = +45 deg)
        AnimationClip clipIdle{};
        clipIdle.name = "IdleZero";
        clipIdle.duration = 1.0f;
        AnimationChannel chIdle{};
        chIdle.targetJoint = 1;
        chIdle.path = AnimationPath::Rotation;
        chIdle.interp = AnimationInterp::Linear;
        chIdle.times = {0.0f, 1.0f};
        chIdle.quatValues = {glm::quat(1.0f, 0.0f, 0.0f, 0.0f), glm::quat(1.0f, 0.0f, 0.0f, 0.0f)};
        clipIdle.channels.push_back(std::move(chIdle));
        skel.clips.push_back(std::move(clipIdle));

        skel.evaluateBlended(1u, 0.0f, true, 0u, 1.0f, false, 0.5f);
        applyLinearBlendSkinning(skel, bindP, bindN, bindT, jts, wts, m);
        const f32 c45 = std::sqrt(0.5f);
        glm::vec3 expectedBlendPos(-c45, 1.0f + c45, 0.0f);
        if (glm::length(m.vertices[0].position - expectedBlendPos) > 1e-3f) {
            AETHER_ERROR("SelfTest", "Skeletal cross-fade blend mismatch: pos=(%.3f,%.3f,%.3f)",
                m.vertices[0].position.x, m.vertices[0].position.y, m.vertices[0].position.z);
            return false;
        }

        // Verify Character Capsule-vs-Static-BVH grounding & gravity settling
        {
            Scene capScene;
            capScene.loadShowcase(ShowcaseSceneId::Cornell);
            PhysicsWorld capPhys;
            // Open front floor in Cornell box (away from center wax sphere at z=0.55)
            glm::vec3 capPos(0.0f, 0.85f, 1.65f);
            glm::vec3 capVel(0.0f, 0.0f, 0.0f);
            bool capGrounded = false;
            for (int step = 0; step < 60; ++step) {
                capPhys.moveCharacterCapsule(capScene, capPos, capVel, 0.34f, 1.72f, 1.0f / 60.0f, capGrounded);
            }
            if (!capGrounded || std::abs(capPos.y) > 0.02f || std::abs(capVel.y) > 0.02f) {
                AETHER_ERROR("SelfTest", "Character capsule grounding failed: y=%.3f vy=%.3f grounded=%d",
                    capPos.y, capVel.y, capGrounded ? 1 : 0);
                return false;
            }
        }
        AETHER_INFO("SelfTest", "Skeletal Animation, 4-Bone LBS Cross-Fade Blending & Character Capsule BVH passed");
    }

    // 4b. Asset Spawner & Base-Center 3D Placement Pivot Normalization / Ray-Picking test
    {
        Scene spScene;
        spScene.loadShowcase(ShowcaseSceneId::Cornell);
        int relicCat = Scene::findCatalogAssetBySlug("prop_torus_relic");
        if (relicCat < 0 || Scene::assetCatalog().size() < 25) {
            AETHER_ERROR("SelfTest", "Asset catalog missing expected entries");
            return false;
        }
        int g0 = spScene.spawnCatalogAsset(relicCat, {1.15f, 0.42f, -0.35f}, 45.0f, 1.25f);
        if (g0 < 0 || spScene.placedAssets().size() != 1) {
            AETHER_ERROR("SelfTest", "spawnCatalogAsset failed");
            return false;
        }
        // Verify base-center ground contact pivot (localBoundsMin.y == 0)
        if (std::abs(spScene.placedAssets()[g0].localBoundsMin.y) > 1e-4f) {
            AETHER_ERROR("SelfTest", "PlacedAssetGroup base-center ground pivot failed (minY=%.4f)",
                spScene.placedAssets()[g0].localBoundsMin.y);
            return false;
        }
        // Verify 3D ray picking hits the placed asset at its relocated world position
        int picked = spScene.pickPlacedAsset({1.15f, 0.72f, 2.0f}, {0.0f, 0.0f, -1.0f}, 10.0f);
        if (picked != g0) {
            AETHER_ERROR("SelfTest", "pickPlacedAsset failed (expected %d, got %d)", g0, picked);
            return false;
        }
        int g1 = spScene.duplicatePlacedAsset(g0, {-1.8f, 0.0f, 0.0f});
        if (g1 < 0 || spScene.placedAssets().size() != 2) {
            AETHER_ERROR("SelfTest", "duplicatePlacedAsset failed");
            return false;
        }
        spScene.removePlacedAsset(g0);
        if (spScene.placedAssets().size() != 1) {
            AETHER_ERROR("SelfTest", "removePlacedAsset failed");
            return false;
        }

        // Verify SpawnerTemplate VRAM/mesh deduplication (even after removing all placed instances!)
        spScene.clearPlacedAssets();
        const std::size_t meshesAfterFirstLoad = spScene.meshes().size();
        int g2 = spScene.spawnCatalogAsset(relicCat, {-0.75f, 0.0f, 0.25f}, 15.0f, 2.5f);
        if (g2 < 0 || spScene.meshes().size() != meshesAfterFirstLoad) {
            AETHER_ERROR("SelfTest", "SpawnerTemplate failed to reuse existing BLASes (meshes %zu -> %zu)",
                meshesAfterFirstLoad, spScene.meshes().size());
            return false;
        }

        // Verify PhysicsWorld static BVH dynamically tracks moved & scaled (2.5x) placed assets at long range (14m)
        PhysicsWorld spPhys;
        PhysicsRayHit hitOld = spPhys.raycast(spScene, {1.15f, 0.72f, 14.0f}, {0.0f, 0.0f, -1.0f}, 14.1f, true);
        if (hitOld.hit && std::find(spScene.placedAssets()[g2].entities.begin(),
                                    spScene.placedAssets()[g2].entities.end(), hitOld.entity) != spScene.placedAssets()[g2].entities.end()) {
            AETHER_ERROR("SelfTest", "PhysicsWorld hit stale position of deleted placed asset");
            return false;
        }
        PhysicsRayHit hitNew = spPhys.raycast(spScene, {-0.75f, 0.35f, 14.0f}, {0.0f, 0.0f, -1.0f}, 15.0f, true);
        if (!hitNew.hit || std::find(spScene.placedAssets()[g2].entities.begin(),
                                     spScene.placedAssets()[g2].entities.end(), hitNew.entity) == spScene.placedAssets()[g2].entities.end()) {
            AETHER_ERROR("SelfTest", "PhysicsWorld failed to hit 2.5x scaled placed asset at (-0.75, 0.35, 0.25)");
            return false;
        }
        spScene.placedAssets()[g2].position = glm::vec3(0.85f, 0.0f, 4.5f);
        spScene.updatePlacedAssetTransform(g2, true);
        PhysicsRayHit hitMoved = spPhys.raycast(spScene, {0.85f, 0.35f, 18.0f}, {0.0f, 0.0f, -1.0f}, 18.0f, true);
        if (!hitMoved.hit || std::find(spScene.placedAssets()[g2].entities.begin(),
                                       spScene.placedAssets()[g2].entities.end(), hitMoved.entity) == spScene.placedAssets()[g2].entities.end()) {
            AETHER_ERROR("SelfTest", "PhysicsWorld failed to track moved placed asset without bumpTopologyVersion()");
            return false;
        }

        // Verify spawning & deleting fire brazier compacts particleEmitters cleanly (zero leaked emitter slots)
        int bzCat = Scene::findCatalogAssetBySlug("fx_fire_brazier");
        if (bzCat >= 0) {
            const std::size_t emBefore = spScene.particleEmitters().size();
            int gBz = spScene.spawnCatalogAsset(bzCat, {0.0f, 0.0f, 0.0f}, 0.0f, 1.0f);
            if (gBz < 0 || spScene.particleEmitters().size() <= emBefore) {
                AETHER_ERROR("SelfTest", "Fire brazier spawn did not register particle emitter");
                return false;
            }
            spScene.removePlacedAsset(gBz);
            if (spScene.particleEmitters().size() != emBefore) {
                AETHER_ERROR("SelfTest", "removePlacedAsset leaked fire brazier particle emitter (%zu vs %zu)",
                    spScene.particleEmitters().size(), emBefore);
                return false;
            }
        }
        AETHER_INFO("SelfTest", "Asset Spawner (%zu catalog items), Template Deduplication, Emitter Compaction & Dynamic Scaled BVH passed",
            Scene::assetCatalog().size());
    }

    // 4c. UV-Textured Emissive NEE Culling, Mirrored Negative-Scale Outward Normals, Solid Glass vs Gobo Colliders & Camera Isolation test
    {
        Scene emScene;
        emScene.clear();
        // 4x4 RGBA8 emissive atlas: left half (x=0,1) pitch black, right half (x=2,3) bright orange
        TextureData td{};
        td.name = "HalfLitEmissiveAtlas";
        td.width = 4;
        td.height = 4;
        td.srgb = false;
        td.format = TextureFormat::RGBA8;
        td.pixels.resize(4 * 4 * 4, 0);
        for (u32 y = 0; y < 4; ++y) {
            for (u32 x = 2; x < 4; ++x) {
                std::size_t off = (y * 4 + x) * 4;
                td.pixels[off + 0] = 255;
                td.pixels[off + 1] = 128;
                td.pixels[off + 2] = 0;
                td.pixels[off + 3] = 255;
            }
        }
        i32 texId = emScene.addTexture(std::move(td));
        // Simulate Renderer::syncSceneResources retaining 16x16 thumbnail and freeing raw CPU pixels!
        emScene.mutableTextures()[static_cast<std::size_t>(texId)].ensureLinearThumb();
        std::vector<u8>().swap(emScene.mutableTextures()[static_cast<std::size_t>(texId)].pixels);

        MaterialEntry emMat{};
        emMat.name = "TexturedEmissiveSign";
        emMat.gpu.emissive = glm::vec4(1.0f, 1.0f, 1.0f, 500.0f);
        emMat.gpu.emissiveTex = texId;
        u32 emMatId = emScene.addMaterial(std::move(emMat));

        MeshData quad{};
        quad.name = "SplitUvQuad";
        // Tri 0: dark left half (u in [0.05, 0.35]); Tri 1: lit right half (u in [0.65, 0.95]), facing +Z locally
        quad.vertices = {
            {{-1.0f, 0.0f, 0.0f}, 0.05f, {0,0,1}, 0.1f, {1,0,0,1}, {1,1,1,1}},
            {{ 0.0f, 0.0f, 0.0f}, 0.35f, {0,0,1}, 0.1f, {1,0,0,1}, {1,1,1,1}},
            {{-0.5f, 1.0f, 0.0f}, 0.20f, {0,0,1}, 0.9f, {1,0,0,1}, {1,1,1,1}},
            {{ 0.0f, 0.0f, 0.0f}, 0.65f, {0,0,1}, 0.1f, {1,0,0,1}, {1,1,1,1}},
            {{ 1.0f, 0.0f, 0.0f}, 0.95f, {0,0,1}, 0.1f, {1,0,0,1}, {1,1,1,1}},
            {{ 0.5f, 1.0f, 0.0f}, 0.80f, {0,0,1}, 0.9f, {1,0,0,1}, {1,1,1,1}},
        };
        quad.indices = {0, 1, 2, 3, 4, 5};
        computeBounds(quad);
        u32 quadMeshId = emScene.addMesh(std::move(quad));

        Entity mirEnt = emScene.registry().create();
        Transform mirTf{};
        mirTf.scale = glm::vec3(-1.0f, 1.0f, 1.0f); // negative-determinant mirrored transform!
        emScene.registry().emplace<Transform>(mirEnt, mirTf);
        emScene.registry().emplace<PrevTransform>(mirEnt, PrevTransform{mirTf.matrix()});
        emScene.registry().emplace<MeshRenderer>(mirEnt, MeshRenderer{quadMeshId, emMatId, true, true});
        emScene.rebuildEmissiveLights();

        if (emScene.emissiveTris().size() != 1u) {
            AETHER_ERROR("SelfTest", "UV-textured rebuildEmissiveLights failed to cull unlit black triangle (got %zu tris, expected 1)",
                emScene.emissiveTris().size());
            return false;
        }
        const auto& et = emScene.emissiveTris()[0];
        glm::vec3 emN = glm::cross(glm::vec3(et.v1) - glm::vec3(et.v0), glm::vec3(et.v2) - glm::vec3(et.v0));
        if (emN.z <= 0.0f || et.emission.g <= 0.0f || et.emission.b > 1e-2f) {
            AETHER_ERROR("SelfTest", "Mirrored textured EmissiveTriGPU normal/color mismatch (emN.z=%.3f rgb=%.1f,%.1f,%.1f)",
                emN.z, et.emission.r, et.emission.g, et.emission.b);
            return false;
        }

        // Verify shadow-only gobo (!primaryVisible) is non-solid, while alphaTested transmissive glTF glass IS solid!
        MeshData pane = procedural::createBox({1.0f, 1.0f, 0.1f});
        pane.alphaTested = true;
        u32 paneMesh = emScene.addMesh(std::move(pane));
        MaterialEntry glassMat = materials::makeGlass("TestGltfWindshield", {0.95f, 0.98f, 1.0f}, 0.02f, 1.50f);
        glassMat.gpu.gltfAlphaMode = 1u;
        u32 glassMatId = emScene.addMaterial(std::move(glassMat));
        u32 goboMatId = emScene.addMaterial(materials::makeMatte("TestVenetianGobo", {0.1f, 0.1f, 0.1f}, 0.8f));

        Entity goboEnt = emScene.registry().create();
        Transform goboTf{{0.0f, 0.0f, 2.0f}};
        emScene.registry().emplace<Transform>(goboEnt, goboTf);
        emScene.registry().emplace<PrevTransform>(goboEnt, PrevTransform{goboTf.matrix()});
        emScene.registry().emplace<MeshRenderer>(goboEnt, MeshRenderer{paneMesh, goboMatId, true, true, false, false});

        Entity glassEnt = emScene.registry().create();
        Transform glassTf{{0.0f, 0.0f, -2.0f}};
        emScene.registry().emplace<Transform>(glassEnt, glassTf);
        emScene.registry().emplace<PrevTransform>(glassEnt, PrevTransform{glassTf.matrix()});
        emScene.registry().emplace<MeshRenderer>(glassEnt, MeshRenderer{paneMesh, glassMatId, true, false, true, true});

        PhysicsWorld gPhys;
        PhysicsRayHit gHit = gPhys.raycast(emScene, {0.0f, -0.5f, 5.0f}, {0.0f, 0.0f, -1.0f}, 20.0f, true);
        if (!gHit.hit || gHit.entity != glassEnt) {
            AETHER_ERROR("SelfTest", "Gobo/Glass collider filter failed (hit=%d entity=%u expected=%u)",
                gHit.hit ? 1 : 0, gHit.entity, glassEnt);
            return false;
        }

        // Verify PhysicalCamera preset isolation & close-up 0.55m Orbit re-entry
        PhysicalCamera pCam;
        SceneEnvironment defEnv{};
        defEnv.defaultSensorHeightMm = 24.0f;
        pCam.applySceneDefaults(defEnv);
        pCam.lensShiftUpNdc = 0.30f;
        pCam.applyCameraPreset({"Macro20", {0, 1, 1}, {0, 1, 0.45f}, 85.0f, 2.0f, 0.55f, 0.0f, 20.25f});
        if (std::abs(pCam.sensorHeightMm - 20.25f) > 1e-3f || std::abs(pCam.lensShiftUpNdc) > 1e-5f) {
            AETHER_ERROR("SelfTest", "Camera preset sensorHeight/lensShift apply failed");
            return false;
        }
        pCam.applyCameraPreset({"StandardDefaultSensor", {0, 1, 3}, {0, 1, 0}, 50.0f, 4.0f, 0.55f, 0.0f, 0.0f});
        if (std::abs(pCam.sensorHeightMm - 24.0f) > 1e-3f) {
            AETHER_ERROR("SelfTest", "Camera preset failed to restore default 24mm sensor height (got %.2f)", pCam.sensorHeightMm);
            return false;
        }
        pCam.updateBasis(1920, 1080);
        pCam.setMode(CameraMode::Drone);
        pCam.focusDistance = 0.55f;
        pCam.setMode(CameraMode::Orbit);
        if (std::abs(pCam.orbitDistance - 0.55f) > 1e-3f) {
            AETHER_ERROR("SelfTest", "Close-up Orbit re-entry clamped focusDistance (got %.3f, expected 0.550)", pCam.orbitDistance);
            return false;
        }
        AETHER_INFO("SelfTest", "UV-Textured Emissive Culling, Mirrored Normals, Glass/Gobo Colliders & Camera Preset Isolation passed");
    }

    // 4d. Pure-CPU Real Physics-Based Structural Internals, Portal Carving & Zero-Full-Rebuild Destruction Test
    {
        ensureBuiltInWorldsRegistered();
        BlueprintRegistry bpReg;
        if (const IWorldModule* ivMod = WorldRegistry::instance().find(ShowcaseSceneId::IslaVista)) {
            ivMod->buildStructuralBlueprints(bpReg);
            if (bpReg.buildings().size() < 54u || bpReg.totalBayCount() < 400u) {
                AETHER_ERROR("SelfTest", "World structural blueprints insufficient coverage (%zu blds, %zu bays)",
                    bpReg.buildings().size(), bpReg.totalBayCount());
                return false;
            }
        } else {
            // World-free standalone engine blueprint coverage test (synthetic 2-story timber/stucco + slab structure)
            const u32 bi = bpReg.addBuilding("EngineTest_Building");
            auto& b = bpReg.buildings()[bi];
            bpReg.addWallBays(b, bi, {91.22f, -0.20f, 14.32f}, {100.24f, -0.20f, 14.32f}, 3.04f, {0, 0, 1},
                              WallArchetype::WoodFrameExterior2x6, 0.022f, 0.140f, 0.013f,
                              {{2.08f, 3.76f, 1.08f, 2.40f, false}}, false);
            bpReg.addWallBays(b, bi, {78.52f, -0.25f, 1.64f}, {78.52f, -0.25f, 11.18f}, 3.05f, {-1, 0, 0},
                              WallArchetype::WoodFrameExterior2x6, 0.022f, 0.140f, 0.013f, {}, true);
            bpReg.addSlabBay(b, bi, {91.28f, -0.82f, 1.10f}, {100.18f, -0.36f, 14.26f}, WallArchetype::ConcreteFootingSlab);
        }
        StructuralBay* eastFront = bpReg.findBay({94.0f, 1.4f, 14.32f}, {0.0f, 0.0f, 1.0f});
        StructuralBay* westWet   = bpReg.findBay({78.52f, 1.4f, 6.50f}, {-1.0f, 0.0f, 0.0f});
        StructuralBay* eastSlab  = bpReg.findBay({95.0f, -0.34f, 6.0f}, {0.0f, 1.0f, 0.0f});
        if (!eastFront || !westWet || !eastSlab) {
            AETHER_ERROR("SelfTest", "BlueprintRegistry::findBay missed test bays (east=%d west=%d slab=%d)",
                eastFront ? 1 : 0, westWet ? 1 : 0, eastSlab ? 1 : 0);
            return false;
        }
        BlueprintRegistry::populateBayInternals(*eastFront);
        BlueprintRegistry::populateBayInternals(*westWet);
        BlueprintRegistry::populateBayInternals(*eastSlab);
        bool hasStud = false, hasHeader = false, hasBatt = false, hasLath = false, hasConduit = false;
        for (const auto& m : eastFront->members) {
            if (m.kind == InternalKind::Stud2x6 || m.kind == InternalKind::KingStud) hasStud = true;
            if (m.kind == InternalKind::HeaderBeam) hasHeader = true;
            if (m.kind == InternalKind::FiberglassBatt) hasBatt = true;
            if (m.kind == InternalKind::WireLath) hasLath = true;
            if (m.kind == InternalKind::EMTConduit) hasConduit = true;
        }
        bool hasWaterPipe = false;
        for (const auto& m : westWet->members) {
            if (m.kind == InternalKind::CopperPipe && m.isPressurizedWater) hasWaterPipe = true;
        }
        bool hasRebar = false, hasStirrup = false;
        for (const auto& m : eastSlab->members) {
            if (m.kind == InternalKind::RebarLongitudinal) hasRebar = true;
            if (m.kind == InternalKind::RebarStirrup) hasStirrup = true;
        }
        if (!hasStud || !hasHeader || !hasBatt || !hasLath || !hasConduit || !hasWaterPipe || !hasRebar || !hasStirrup) {
            AETHER_ERROR("SelfTest", "Blueprint internals missing expected layers (stud=%d hdr=%d batt=%d lath=%d emt=%d pipe=%d rebar=%d stirrup=%d)",
                hasStud, hasHeader, hasBatt, hasLath, hasConduit, hasWaterPipe, hasRebar, hasStirrup);
            return false;
        }

        // (b) Verify DestructionSystem pools, opaque FractureBank invariant, portal carving, off-thread BVH & 0 full static rebuilds!
        auto dScenePtr = std::make_unique<Scene>();
        auto& dScene = *dScenePtr;
        dScene.clear();
        const u32 stuccoMatId = dScene.addMaterial(materials::makeMatte("Test_Stucco_Exterior", {0.78f, 0.72f, 0.64f}, 0.86f));
        const u32 drywallMatId = dScene.addMaterial(materials::makeMatte("Test_Drywall_Interior", {0.90f, 0.88f, 0.84f}, 0.88f));

        // Hollow 2-skin exterior wall: outer stucco at Z=+0.10 (22mm thick), inner drywall at Z=-0.10 (13mm thick)
        MeshData outerWall = procedural::createBox({4.0f, 2.8f, 0.022f});
        outerWall.name = "Test_StuccoWall_Outer";
        const u32 outerMeshId = dScene.addMesh(std::move(outerWall));
        MeshData innerWall = procedural::createBox({4.0f, 2.8f, 0.013f});
        innerWall.name = "Test_Drywall_Inner";
        const u32 innerMeshId = dScene.addMesh(std::move(innerWall));

        Entity outerEnt = dScene.registry().create();
        Transform outerTf{{0.0f, 1.4f, 0.10f}};
        dScene.registry().emplace<Transform>(outerEnt, outerTf);
        dScene.registry().emplace<PrevTransform>(outerEnt, PrevTransform{outerTf.matrix()});
        dScene.registry().emplace<MeshRenderer>(outerEnt, MeshRenderer{outerMeshId, stuccoMatId, true, true, true, true});

        Entity innerEnt = dScene.registry().create();
        Transform innerTf{{0.0f, 1.4f, -0.10f}};
        dScene.registry().emplace<Transform>(innerEnt, innerTf);
        dScene.registry().emplace<PrevTransform>(innerEnt, PrevTransform{innerTf.matrix()});
        dScene.registry().emplace<MeshRenderer>(innerEnt, MeshRenderer{innerMeshId, drywallMatId, true, true, true, true});

        auto destrPtr = std::make_unique<DestructionSystem>();
        auto& destr = *destrPtr;
        destr.ensurePools(dScene);
        const auto& bank = destr.fractureBank();
        if (!bank.ready || !bank.mats.initialized) {
            AETHER_ERROR("SelfTest", "FractureBank failed to initialize");
            return false;
        }
        // Verify ALL FractureBank materials keep fastDryRR / staticAlpha=0 invariants!
        for (u32 mid : {bank.mats.gypsumCore, bank.mats.concreteAggregate, bank.mats.douglasFir,
                        bank.mats.steelRebar, bank.mats.fiberglassBatt, bank.mats.osbSheathing,
                        bank.mats.wireLath, bank.mats.pvcPipe, bank.mats.copperPipe,
                        bank.mats.emtConduit, bank.mats.drywallPaper, bank.mats.stuccoOuter,
                        bank.mats.shatteredGlass}) {
            const auto& g = dScene.materials()[mid].gpu;
            if (g.gltfAlphaMode != 1u || g.proceduralType != 0u || g.subsurfaceColor.w != 0.0f) {
                AETHER_ERROR("SelfTest", "FractureBank material %u violates opaque fastDryRR invariant", mid);
                return false;
            }
        }
        // Verify static BLAS meshes (dynamic == false)
        for (u32 mId : {bank.stud2x6Intact, bank.stud2x6SnapBot, bank.rebarRodUnit, bank.rebarStirrup,
                        bank.copperPipeSeg, bank.glassShards[0], bank.concreteShards[0]}) {
            if (mId >= dScene.meshes().size() || dScene.meshes()[mId].dynamic || dScene.meshes()[mId].indices.empty()) {
                AETHER_ERROR("SelfTest", "FractureBank static BLAS mesh %u invalid or dynamic", mId);
                return false;
            }
        }

        auto dPhysPtr = std::make_unique<PhysicsWorld>();
        auto& dPhys = *dPhysPtr;
        // Prime initial static collider sync once
        const PhysicsRayHit preHit = dPhys.raycast(dScene, {0.0f, 1.4f, 2.0f}, {0.0f, 0.0f, -1.0f}, 10.0f, true);
        if (!preHit.hit || preHit.entity != outerEnt) {
            AETHER_ERROR("SelfTest", "Pre-breach raycast failed to hit outer wall (hit=%d ent=%u)", preHit.hit ? 1 : 0, preHit.entity);
            return false;
        }
        const u64 rebuildsBefore = dPhys.fullStaticRebuildCount();

        // Carve open portal in outer stucco wall (12ga blast energy = 1.4) + finish off-thread job with prebuilt BVH publish!
        if (!destr.damageSurface(dScene, outerEnt, preHit.point, preHit.normal, {0.0f, 0.0f, -4.5f}, 1.45f)) {
            AETHER_ERROR("SelfTest", "DestructionSystem::damageSurface rejected outer stucco wall");
            return false;
        }
        destr.finishDamage(dScene, &dPhys);

        if (dPhys.fullStaticRebuildCount() != rebuildsBefore) {
            AETHER_ERROR("SelfTest", "Destruction triggered full static collider rebuild (%llu -> %llu)!",
                static_cast<unsigned long long>(rebuildsBefore), static_cast<unsigned long long>(dPhys.fullStaticRebuildCount()));
            return false;
        }
        if (destr.activeInternalMemberCount() == 0u || destr.activeStaticDebrisCount() == 0u || dScene.tireTraces.gpu[0].extra.x <= 0.0f) {
            AETHER_ERROR("SelfTest", "Post-breach state missing internals/shards/dust (internals=%u shards=%u clouds=%.1f)",
                destr.activeInternalMemberCount(), destr.activeStaticDebrisCount(), dScene.tireTraces.gpu[0].extra.x);
            return false;
        }

        // Verify architectural substance classification (exterior stucco/float-coat -> stucco, interior drywall -> plaster, fabric -> fabric, never concrete!)
        if (structure::classify("6570 | Float coat 0 Render / White render", 0u) != structure::Substance::stucco ||
            structure::classify("DP_6558_Wall Ochre siding", 0u) != structure::Substance::timber ||
            structure::classify("DP_6560_Wall Stucco render", 0u) != structure::Substance::stucco ||
            structure::classify("6570 | Interior Drywall", 0u) != structure::Substance::plaster ||
            structure::classify("Living_Sofa Cushion Linen", 0u) != structure::Substance::fabric ||
            structure::classify("Test_Reinforced_Concrete_Wall Concrete", 0u) != structure::Substance::concrete) {
            AETHER_ERROR("SelfTest", "structure::classify regressed stucco/plaster/fabric/timber/concrete material mapping");
            return false;
        }

        // Verify carved opening is a TRUE open portal (ray passes PAST Z=+0.10 into cavity/inner wall, NO blind back-cap!)
        // AND verify ZERO protruding rods/studs and ZERO rebar inside a stucco wood-frame wall!
        for (Entity ie : dScene.registry().view<VisualEffect>()) {
            const auto& imr = dScene.registry().get<MeshRenderer>(ie);
            if (!imr.visible || imr.meshId >= dScene.meshes().size()) continue;
            const auto& imn = dScene.meshes()[imr.meshId].name;
            if (imn.find("Rebar") != std::string::npos) {
                AETHER_ERROR("SelfTest", "Stucco wood-frame house wall erroneously revealed rebar (%s)!", imn.c_str());
                return false;
            }
            if (imn.starts_with("FB_Int_")) {
                const auto& itf = dScene.registry().get<Transform>(ie);
                const auto& im = dScene.meshes()[imr.meshId];
                const glm::vec3 worldExt = glm::abs(itf.scale * (im.aabbMax - im.aabbMin));
                const f32 spanLen = std::max({worldExt.x, worldExt.y, worldExt.z});
                if (spanLen > 0.45f) {
                    AETHER_ERROR("SelfTest", "Revealed internal %s protruded unclipped outside hole (ext=%.3f m)!", imn.c_str(), spanLen);
                    return false;
                }
            }
        }
        const PhysicsRayHit postHit = dPhys.raycast(dScene, {0.0f, 1.4f, 2.0f}, {0.0f, 0.0f, -1.0f}, 10.0f, true);
        if (!postHit.hit || postHit.entity == outerEnt || postHit.distance <= preHit.distance + 0.03f) {
            AETHER_ERROR("SelfTest", "Carved wall failed open-portal check (preDist=%.3f postDist=%.3f sameEnt=%d)",
                preHit.distance, postHit.distance, (postHit.entity == outerEnt) ? 1 : 0);
            return false;
        }
        // Surrounding intact wall 1.2m to the side must STILL be solid!
        const PhysicsRayHit sideHit = dPhys.raycast(dScene, {1.2f, 1.4f, 2.0f}, {0.0f, 0.0f, -1.0f}, 10.0f, true);
        if (!sideHit.hit || sideHit.entity != outerEnt) {
            AETHER_ERROR("SelfTest", "Surrounding intact wall collider missing after portal carve");
            return false;
        }

        // Regression guard: (1) Pistol decal on vertical wall MUST lie flush against surface normal (det=+1, not rotated 90 deg!)
        // and (2) Carbine (weaponType=1u) MUST carve through the stucco wall instead of being misclassified as pistol!
        {
            auto mutedAudioPtr = std::make_unique<WeaponAudioEngine>();
            auto& mutedAudio = *mutedAudioPtr;
            mutedAudio.setMuted(true);
            destr.onBulletHit(dScene, dPhys, mutedAudio, sideHit, {0.0f, 0.0f, -1.0f}, 3u); // 3u = Pistol
            bool foundAlignedDecal = false;
            for (Entity de : dScene.registry().view<VisualEffect>()) {
                const auto& dmr = dScene.registry().get<MeshRenderer>(de);
                if (!dmr.visible || dmr.meshId >= dScene.meshes().size()) continue;
                if (dScene.meshes()[dmr.meshId].name == "Destr_BulletCrater") {
                    const auto& dtf = dScene.registry().get<Transform>(de);
                    const glm::vec3 decalUp = glm::normalize(dtf.rotation * glm::vec3(0.0f, 1.0f, 0.0f));
                    const f32 align = glm::dot(decalUp, glm::normalize(sideHit.normal));
                    if (align < 0.99f) {
                        AETHER_ERROR("SelfTest", "Vertical-wall impact decal misaligned (dot=%.4f, det=-1 regression!)", align);
                        return false;
                    }
                    foundAlignedDecal = true;
                }
            }
            if (!foundAlignedDecal) {
                AETHER_ERROR("SelfTest", "Pistol wall hit failed to place a visible Destr_Decal");
                return false;
            }

            const PhysicsRayHit carbHit = dPhys.raycast(dScene, {-1.2f, 1.4f, 2.0f}, {0.0f, 0.0f, -1.0f}, 10.0f, true);
            if (!carbHit.hit || carbHit.entity != outerEnt) {
                AETHER_ERROR("SelfTest", "Carbine target raycast missed intact left side of outer wall");
                return false;
            }
            destr.onBulletHit(dScene, dPhys, mutedAudio, carbHit, {0.0f, 0.0f, -1.0f}, 1u); // 1u = 5.56 Carbine
            destr.finishDamage(dScene, &dPhys);
            const PhysicsRayHit postCarb = dPhys.raycast(dScene, {-1.2f, 1.4f, 2.0f}, {0.0f, 0.0f, -1.0f}, 10.0f, true);
            if (postCarb.hit && (postCarb.entity == outerEnt || postCarb.distance <= carbHit.distance + 0.03f)) {
                AETHER_ERROR("SelfTest", "Carbine (weaponType=1u) failed to carve open portal in stucco wall (pre=%.3f post=%.3f)",
                    carbHit.distance, postCarb.distance);
                return false;
            }
        }

        // Step physics debris & reset cleanly with 0 full static collider rebuilds!
        for (int s = 0; s < 5; ++s) destr.step(dScene, dPhys, 1.0f / 60.0f);
        destr.reset(dScene);
        if (destr.activeInternalMemberCount() != 0u || destr.activeStaticDebrisCount() != 0u) {
            AETHER_ERROR("SelfTest", "DestructionSystem::reset leaked active internals (%u) or shards (%u)",
                destr.activeInternalMemberCount(), destr.activeStaticDebrisCount());
            return false;
        }
        if (dPhys.fullStaticRebuildCount() != rebuildsBefore) {
            AETHER_ERROR("SelfTest", "Destruction step/reset triggered full static collider rebuild (%llu -> %llu)!",
                static_cast<unsigned long long>(rebuildsBefore), static_cast<unsigned long long>(dPhys.fullStaticRebuildCount()));
            return false;
        }
        AETHER_INFO("SelfTest", "Structural Internals (%zu Isla Vista bays), Portal Carving, Off-Thread BVH & Zero-Rebuild Destruction passed",
            bpReg.totalBayCount());
    }

    // 4e. Phase 3 Pure-CPU Test: Jolt Physics v5.2.0 Debris Stacking, Kinematic Vehicle Scatter, Rubble Merger & GPU Ductile Rebar (kind=6)
    {
        auto p3ScenePtr = std::make_unique<Scene>();
        auto& p3Scene = *p3ScenePtr;
        p3Scene.clear();
        const u32 concMat = p3Scene.addMaterial(materials::makeMatte("Test_Concrete_Wall", {0.52f, 0.51f, 0.49f}, 0.88f));

        // Solid concrete floor slab (top at Y = 0.0)
        MeshData floorMesh = procedural::createBox({16.0f, 0.40f, 16.0f});
        floorMesh.name = "Test_Concrete_Floor";
        const u32 floorMeshId = p3Scene.addMesh(std::move(floorMesh));
        Entity floorEnt = p3Scene.registry().create();
        Transform floorTf{{0.0f, -0.20f, 0.0f}};
        p3Scene.registry().emplace<Transform>(floorEnt, floorTf);
        p3Scene.registry().emplace<PrevTransform>(floorEnt, PrevTransform{floorTf.matrix()});
        p3Scene.registry().emplace<MeshRenderer>(floorEnt, MeshRenderer{floorMeshId, concMat, true, true, true, true});

        // Reinforced concrete wall at Z = -2.2 (outer face at Z = -2.08)
        MeshData rcWall = procedural::createBox({4.0f, 2.8f, 0.24f});
        rcWall.name = "Test_Reinforced_Concrete_Wall";
        const u32 rcWallId = p3Scene.addMesh(std::move(rcWall));
        Entity wallEnt = p3Scene.registry().create();
        Transform wallTf{{0.0f, 1.4f, -2.20f}};
        p3Scene.registry().emplace<Transform>(wallEnt, wallTf);
        p3Scene.registry().emplace<PrevTransform>(wallEnt, PrevTransform{wallTf.matrix()});
        p3Scene.registry().emplace<MeshRenderer>(wallEnt, MeshRenderer{rcWallId, concMat, true, true, true, true});

        // Grass / flora distractors right inside the 25m focus bubble (MUST be 100% excluded from Jolt static MeshShapes!)
        const u32 tillerMat = p3Scene.addMaterial(materials::makeMatte("Tiller lime", {0.22f, 0.42f, 0.12f}, 0.84f));
        MeshData sodMesh = procedural::createBox({0.6f, 0.2f, 0.6f});
        sodMesh.name = "6570 | Sod tillers";
        const u32 sodId = p3Scene.addMesh(std::move(sodMesh));
        MeshData clumpMesh = procedural::createBox({0.5f, 0.25f, 0.5f});
        clumpMesh.name = "MicroMid/flora_grass_clump_feathered.glb";
        const u32 clumpId = p3Scene.addMesh(std::move(clumpMesh));
        MeshData genericPatchMesh = procedural::createBox({0.5f, 0.2f, 0.5f});
        genericPatchMesh.name = "YardPatch_01";
        const u32 patchId = p3Scene.addMesh(std::move(genericPatchMesh));
        for (int gi = 0; gi < 3; ++gi) {
            Entity ge = p3Scene.registry().create();
            Transform gtf{{1.0f + gi * 0.8f, 0.1f, 0.5f}};
            p3Scene.registry().emplace<Transform>(ge, gtf);
            p3Scene.registry().emplace<PrevTransform>(ge, PrevTransform{gtf.matrix()});
            p3Scene.registry().emplace<MeshRenderer>(ge, MeshRenderer{gi == 0 ? sodId : (gi == 1 ? clumpId : patchId), tillerMat, true, true, true, true});
        }

        auto p3DestrPtr = std::make_unique<DestructionSystem>();
        auto& p3Destr = *p3DestrPtr;
        p3Destr.ensurePools(p3Scene);
        p3Destr.focus({0.0f, 1.0f, 0.0f});
        auto* jolt = p3Destr.joltWorld();
        if (!jolt || !jolt->isReady()) {
            AETHER_ERROR("SelfTest", "Phase 3 JoltDestructionWorld failed to initialize");
            return false;
        }

        auto p3PhysPtr = std::make_unique<PhysicsWorld>();
        auto& p3Phys = *p3PhysPtr;
        const PhysicsRayHit wHit = p3Phys.raycast(p3Scene, {0.0f, 1.2f, 1.0f}, {0.0f, 0.0f, -1.0f}, 10.0f, true);
        if (!wHit.hit || wHit.entity != wallEnt) {
            AETHER_ERROR("SelfTest", "Phase 3 pre-breach RC wall raycast failed");
            return false;
        }
        const u64 rebuildsBase = p3Phys.fullStaticRebuildCount();

        // (1) Spawn 24 Jolt concrete chunks in a tight pile above the floor and simulate 2.5s (150 steps)
        p3Destr.spawnStaticShardBurst(p3Scene, {0.0f, 0.75f, 0.0f}, {0.22f, 0.15f, 0.22f}, 0u, 24u,
                                      {0.0f, 0.75f, 0.0f}, {0.0f, -0.5f, 0.0f});
        for (int s = 0; s < 150; ++s) {
            p3Destr.step(p3Scene, p3Phys, 1.0f / 60.0f);
        }
        if (jolt->staticBubbleBodyCount() != 2u || jolt->activeDebrisBodyCount() < 20u) {
            AETHER_ERROR("SelfTest", "Phase 3 Jolt bubble/debris count invalid (static=%u expected=2 excluding grass, debris=%u)",
                jolt->staticBubbleBodyCount(), jolt->activeDebrisBodyCount());
            return false;
        }
        // Verify ZERO concrete chunks tunneled through the floor!
        u32 aboveFloor = 0u;
        for (Entity e : p3Scene.registry().view<VisualEffect>()) {
            const auto& mr = p3Scene.registry().get<MeshRenderer>(e);
            if (!mr.visible) continue;
            const auto& mn = p3Scene.meshes()[mr.meshId].name;
            if (!mn.starts_with("FB_ConcreteChunk_")) continue;
            const f32 y = p3Scene.registry().get<Transform>(e).position.y;
            if (y < -0.15f) {
                AETHER_ERROR("SelfTest", "Phase 3 Jolt concrete shard tunneled below floor (y=%.3f)", y);
                return false;
            }
            ++aboveFloor;
        }
        if (aboveFloor < 20u) {
            AETHER_ERROR("SelfTest", "Phase 3 too few active concrete shards above floor (%u)", aboveFloor);
            return false;
        }

        // (2) Verify Settled Rubble-Mound Consolidation (merges sleeping concrete cluster -> FB_RubbleMound + Jolt static mound!)
        const u32 activeBeforeMerge = p3Destr.activeStaticDebrisCount();
        const u32 merged = p3Destr.consolidateSettledRubble(p3Scene, true);
        if (merged == 0u || p3Destr.activeRubbleMoundCount() == 0u || jolt->rubbleMoundCount() == 0u ||
            p3Destr.activeStaticDebrisCount() >= activeBeforeMerge) {
            AETHER_ERROR("SelfTest", "Phase 3 rubble-mound consolidation failed (merged=%u mounds=%u joltMounds=%u debris %u->%u)",
                merged, p3Destr.activeRubbleMoundCount(), jolt->rubbleMoundCount(), activeBeforeMerge, p3Destr.activeStaticDebrisCount());
            return false;
        }

        // (3) Verify Kinematic Vehicle OBB scatters Jolt debris pile cleanly!
        p3Destr.spawnStaticShardBurst(p3Scene, {0.0f, 0.30f, 2.5f}, {0.25f, 0.08f, 0.25f}, 0u, 10u,
                                      {0.0f, 0.30f, 2.5f}, {0.0f, -0.2f, 0.0f});
        for (int s = 0; s < 30; ++s) p3Destr.step(p3Scene, p3Phys, 1.0f / 60.0f);
        // Sweep a kinematic car OBB right through (X: -2.8 -> +2.8, Y: 0.45, Z: 2.5)
        for (int s = 0; s < 30; ++s) {
            const f32 vx = -2.8f + (5.6f * static_cast<f32>(s) / 29.0f);
            DynamicVehicleOBB car{};
            car.vehicleIndex = 0;
            car.halfExtents = {1.10f, 0.55f, 0.90f};
            car.world = glm::translate(glm::mat4(1.0f), glm::vec3(vx, 0.50f, 2.5f));
            car.invWorld = glm::inverse(car.world);
            car.worldMin = glm::vec3(vx - 1.1f, -0.05f, 1.6f);
            car.worldMax = glm::vec3(vx + 1.1f, 1.05f, 3.4f);
            p3Phys.setDynamicVehicleOBBs({car});
            p3Destr.step(p3Scene, p3Phys, 1.0f / 60.0f);
        }
        if (jolt->vehicleBodyCount() != 1u) {
            AETHER_ERROR("SelfTest", "Phase 3 kinematic vehicle body sync failed (count=%u)", jolt->vehicleBodyCount());
            return false;
        }
        f32 maxScatterDist = 0.0f;
        for (Entity e : p3Scene.registry().view<VisualEffect>()) {
            const auto& mr = p3Scene.registry().get<MeshRenderer>(e);
            if (!mr.visible) continue;
            if (!p3Scene.meshes()[mr.meshId].name.starts_with("FB_ConcreteChunk_")) continue;
            const glm::vec3 p = p3Scene.registry().get<Transform>(e).position;
            maxScatterDist = std::max(maxScatterDist, glm::length(glm::vec2(p.x, p.z - 2.5f)));
        }
        if (maxScatterDist < 0.35f) {
            AETHER_ERROR("SelfTest", "Phase 3 kinematic vehicle failed to scatter Jolt debris (maxScatter=%.3f m)", maxScatterDist);
            return false;
        }

        // (4) Verify High-Energy Concrete Breach -> GPU Ductile Rebar Plastic Bending (deform.comp kind=6)!
        p3Destr.damageSurface(p3Scene, wallEnt, wHit.point, wHit.normal, {0.0f, 0.0f, -6.5f}, 1.85f);
        p3Destr.finishDamage(p3Scene, &p3Phys);
        p3Destr.step(p3Scene, p3Phys, 1.0f / 60.0f);
        if (p3Destr.activeDuctileCageCount() == 0u) {
            AETHER_ERROR("SelfTest", "Phase 3 RC wall breach failed to promote exposed #5 rebar into GPU ductile cage");
            return false;
        }
        // Verify exposed RC rebar is strictly hole-clipped (ZERO 2.8m protruding rods!)
        for (Entity ie : p3Scene.registry().view<VisualEffect>()) {
            const auto& imr = p3Scene.registry().get<MeshRenderer>(ie);
            if (!imr.visible || imr.meshId >= p3Scene.meshes().size()) continue;
            const auto& imn = p3Scene.meshes()[imr.meshId].name;
            if (imn.starts_with("FB_Int_Rebar") || imn.starts_with("Destr_DuctileCage_")) {
                const auto& itf = p3Scene.registry().get<Transform>(ie);
                if (itf.scale.y > 0.45f) {
                    AETHER_ERROR("SelfTest", "Phase 3 RC rebar protruded unclipped outside hole (%s len=%.3f m)!", imn.c_str(), itf.scale.y);
                    return false;
                }
            }
        }
        f32 maxRebarBendM = 0.0f;
        bool validKind6Layout = false;
        for (const auto& m : p3Scene.meshes()) {
            if (!m.name.starts_with("Destr_DuctileCage_") || !m.deform.pending) continue;
            if (m.deform.kind == 6u && m.deform.frame.size() == sizeof(RodCageFrameGPU) &&
                m.deform.fixed.size() == m.vertices.size() * sizeof(VertexGPU)) {
                validKind6Layout = true;
                const auto* rest = reinterpret_cast<const VertexGPU*>(m.deform.fixed.data());
                for (std::size_t vi = 0; vi < m.vertices.size(); ++vi) {
                    maxRebarBendM = std::max(maxRebarBendM, glm::distance(m.vertices[vi].position, rest[vi].position));
                    if (!std::isfinite(m.vertices[vi].normal.x) || glm::length(m.vertices[vi].normal) < 0.9f) {
                        AETHER_ERROR("SelfTest", "Phase 3 bent rebar normal degenerate");
                        return false;
                    }
                }
            }
        }
        if (!validKind6Layout || maxRebarBendM < 0.025f) {
            AETHER_ERROR("SelfTest", "Phase 3 deform.comp kind=6 rebar bend validation failed (valid=%d maxBend=%.4f m)",
                validKind6Layout ? 1 : 0, maxRebarBendM);
            return false;
        }
        if (p3Phys.fullStaticRebuildCount() != rebuildsBase) {
            AETHER_ERROR("SelfTest", "Phase 3 triggered full static collider rebuild (%llu -> %llu)",
                static_cast<unsigned long long>(rebuildsBase), static_cast<unsigned long long>(p3Phys.fullStaticRebuildCount()));
            return false;
        }
        p3Destr.reset(p3Scene);
        AETHER_INFO("SelfTest", "Phase 3 Jolt v5.2.0 Debris Stacking, Vehicle Scatter (%.2fm), Rubble Merger (%u mounds) & GPU Ductile Rebar kind=6 (%.3fm bend) passed",
            maxScatterDist, merged, maxRebarBendM);
    }

    // 4f. Phase 4 Macro Structural Mechanics: CSR Sparse 3D Timoshenko DSM + Anisotropic Failure Envelopes
    //     + Vehicle Ramming 6570 Corner -> Load Redistribution -> Groan -> Sequential Collapse + Jolt 6-DOF Hinges!
    {
        // (1) Verify Anisotropic Material Failure Envelopes (Douglas Fir Hankinson/Norris & RC Mohr-Coulomb + Von Mises Rebar)
        const auto firSafe = BuildingStructuralSolver::evaluateDouglasFirTimber(
            -18000.0f, 1500.0f, 0.0f, 0.0f, 2200.0f, 0.089f * 0.235f, 0.089f, 0.235f, 2.6f, 1.38e-5f, 9.63e-5f);
        const auto firFail = BuildingStructuralSolver::evaluateDouglasFirTimber(
            -25000.0f, 48000.0f, 0.0f, 0.0f, 42000.0f, 0.089f * 0.235f, 0.089f, 0.235f, 2.6f, 1.38e-5f, 9.63e-5f);
        if (firSafe.utilization >= 0.65f || firFail.utilization < 1.0f || !firFail.grainSplit) {
            AETHER_ERROR("SelfTest", "Phase 4 Douglas Fir Hankinson/Norris envelope failed (safeU=%.2f failU=%.2f split=%d)",
                firSafe.utilization, firFail.utilization, firFail.grainSplit ? 1 : 0);
            return false;
        }
        const auto rcSpallElastic = BuildingStructuralSolver::evaluateReinforcedConcrete(
            160000.0f, 10000.0f, 0.0f, 0.0f, 22000.0f, 0.24f * 0.20f, 0.24f, 0.20f, 0.014f, 0.0f);
        const auto rcPlasticHinge = BuildingStructuralSolver::evaluateReinforcedConcrete(
            260000.0f, 25000.0f, 0.0f, 0.0f, 18000.0f, 0.24f * 0.20f, 0.24f, 0.20f, 0.014f, 0.0f);
        const auto rcRupture = BuildingStructuralSolver::evaluateReinforcedConcrete(
            450000.0f, 40000.0f, 0.0f, 0.0f, 38000.0f, 0.24f * 0.20f, 0.24f, 0.20f, 0.014f, 0.0f);
        if (!rcSpallElastic.concreteSpalled || rcSpallElastic.rebarYielding || rcSpallElastic.utilization >= 0.90f ||
            !rcPlasticHinge.rebarYielding || rcPlasticHinge.plasticHingeRad <= 0.02f || rcPlasticHinge.utilization >= 1.0f ||
            rcRupture.utilization < 1.0f) {
            AETHER_ERROR("SelfTest", "Phase 4 RC Mohr-Coulomb + Von Mises rebar envelope failed (spallU=%.2f hingeU=%.2f hRad=%.3f rupU=%.2f)",
                rcSpallElastic.utilization, rcPlasticHinge.utilization, rcPlasticHinge.plasticHingeRad, rcRupture.utilization);
            return false;
        }

        // (2) Verify Intact 2-Story CSR Sparse 3D Timoshenko DSM Stability
        auto populatePhase4Blueprints = [](BlueprintRegistry& reg) {
            if (const IWorldModule* ivMod = WorldRegistry::instance().find(ShowcaseSceneId::IslaVista)) {
                ivMod->buildStructuralBlueprints(reg);
                return;
            }
            reg.clear();
            const u32 bi = reg.addBuilding("EngineTest_2Story");
            auto& b = reg.buildings()[bi];
            const f32 x0 = 91.22f, x1 = 100.24f, z0 = 1.04f, z1 = 14.32f;
            reg.addWallBays(b, bi, {x0, -0.20f, z1}, {x1, -0.20f, z1}, 3.04f, {0, 0, 1}, WallArchetype::WoodFrameExterior2x6, 0.022f, 0.140f, 0.013f, {}, false);
            reg.addWallBays(b, bi, {x1, -0.20f, z0}, {x0, -0.20f, z0}, 3.04f, {0, 0, -1}, WallArchetype::WoodFrameExterior2x6, 0.022f, 0.140f, 0.013f, {}, false);
            reg.addWallBays(b, bi, {x1, -0.20f, z1}, {x1, -0.20f, z0}, 3.04f, {1, 0, 0}, WallArchetype::WoodFrameExterior2x6, 0.022f, 0.140f, 0.013f, {}, false);
            reg.addWallBays(b, bi, {x0, -0.20f, z0}, {x0, -0.20f, z1}, 3.04f, {-1, 0, 0}, WallArchetype::WoodFrameExterior2x6, 0.022f, 0.140f, 0.013f, {}, false);
            reg.addWallBays(b, bi, {x0, 2.95f, z1}, {x1, 2.95f, z1}, 2.69f, {0, 0, 1}, WallArchetype::WoodFrameExterior2x6, 0.022f, 0.140f, 0.013f, {}, false);
            reg.addWallBays(b, bi, {x1, 2.95f, z0}, {x0, 2.95f, z0}, 2.69f, {0, 0, -1}, WallArchetype::WoodFrameExterior2x6, 0.022f, 0.140f, 0.013f, {}, false);
            reg.addWallBays(b, bi, {x1, 2.95f, z1}, {x1, 2.95f, z0}, 2.69f, {1, 0, 0}, WallArchetype::WoodFrameExterior2x6, 0.022f, 0.140f, 0.013f, {}, false);
            reg.addWallBays(b, bi, {x0, 2.95f, z0}, {x0, 2.95f, z1}, 2.69f, {-1, 0, 0}, WallArchetype::WoodFrameExterior2x6, 0.022f, 0.140f, 0.013f, {}, false);
            reg.addSlabBay(b, bi, {93.25f, 2.84f, 1.20f}, {99.98f, 2.95f, 14.16f}, WallArchetype::FloorJoistDeck);
            reg.addSlabBay(b, bi, {91.28f, -0.82f, 1.10f}, {100.18f, -0.36f, 14.26f}, WallArchetype::ConcreteFootingSlab);
        };
        BlueprintRegistry ivReg;
        populatePhase4Blueprints(ivReg);
        if (ivReg.buildings().empty()) {
            AETHER_ERROR("SelfTest", "Phase 4 failed to locate primary test building blueprint");
            return false;
        }
        BuildingStructuralSolver dsm6570;
        dsm6570.buildFromBlueprint(0u, ivReg.buildings()[0]);
        const StructuralSolveResult intactRes = dsm6570.solve();
        if (!intactRes.converged || intactRes.dofCount < 120u || intactRes.maxUtilization >= 0.58f ||
            !intactRes.detachedBayIndices.empty()) {
            AETHER_ERROR("SelfTest", "Phase 4 intact DSM invalid (conv=%d dof=%u maxU=%.3f detached=%zu)",
                intactRes.converged ? 1 : 0, intactRes.dofCount, intactRes.maxUtilization, intactRes.detachedBayIndices.size());
            return false;
        }

        // (3) End-to-End Cascading Collapse: 1,850 kg Vehicle Rams SW 1F Corner Bearing Walls!
        auto p4ScenePtr = std::make_unique<Scene>();
        auto& p4Scene = *p4ScenePtr;
        MaterialEntry flMat{}; flMat.name = "P4_GroundConcrete"; flMat.gpu.baseColor = {0.5f,0.5f,0.5f,1.0f};
        const u32 flMatId = p4Scene.addMaterial(std::move(flMat));
        MeshData ground = procedural::createBox({28.0f, 0.50f, 32.0f});
        ground.name = "P4_GroundSlab";
        const u32 groundId = p4Scene.addMesh(std::move(ground));
        Entity groundEnt = p4Scene.registry().create();
        p4Scene.registry().emplace<Transform>(groundEnt, Transform{{96.0f, -0.58f, 8.0f}, glm::quat(1,0,0,0), {1,1,1}});
        p4Scene.registry().emplace<MeshRenderer>(groundEnt, MeshRenderer{groundId, flMatId, true, true, true, true});

        // Place a discrete 2F exterior wall panel inside SW corner bay to verify zero floating severed walls!
        MeshData upperWall = procedural::createBox({2.4f, 2.4f, 0.20f});
        upperWall.name = "Test_SW_2F_WallPanel";
        const u32 upperWallId = p4Scene.addMesh(std::move(upperWall));
        Entity upperWallEnt = p4Scene.registry().create();
        p4Scene.registry().emplace<Transform>(upperWallEnt, Transform{{92.4f, 4.25f, 14.24f}, glm::quat(1,0,0,0), {1,1,1}});
        p4Scene.registry().emplace<MeshRenderer>(upperWallEnt, MeshRenderer{upperWallId, flMatId, true, true, true, true});

        auto p4DestrPtr = std::make_unique<DestructionSystem>();
        auto& p4Destr = *p4DestrPtr;
        p4Destr.ensurePools(p4Scene);
        populatePhase4Blueprints(p4Destr.blueprints());
        p4Destr.focus({92.5f, 1.5f, 13.5f});

        auto p4PhysPtr = std::make_unique<PhysicsWorld>();
        auto& p4Phys = *p4PhysPtr;
        (void)p4Phys.raycast(p4Scene, {92.4f, 4.25f, 18.0f}, {0.0f, 0.0f, -1.0f}, 10.0f, true);
        const u64 p4RebuildsBase = p4Phys.fullStaticRebuildCount();

        // Verify minor localized 12ga skin damage (0.25) on 1 bay does NOT collapse the intact building!
        p4Destr.collapseOrchestrator().reportBayDamage(p4Destr.blueprints(), 0u, 0u, 0.25f, false,
                                                       {92.0f, 1.2f, 14.2f}, {0.0f, 0.0f, -1.0f});
        p4Destr.step(p4Scene, p4Phys, 1.0f / 60.0f, nullptr, true);
        if (p4Destr.collapseOrchestrator().stats().totalCollapsedBays != 0u) {
            AETHER_ERROR("SelfTest", "Phase 4 minor single-bay damage caused premature collapse (%u bays)",
                p4Destr.collapseOrchestrator().stats().totalCollapsedBays);
            return false;
        }

        // Ram SW 1F corner load-bearing walls of 6570_East at 14.5 m/s (1,850 kg SUV -> ~194 kJ!)
        p4Destr.onVehicleStructuralImpact(p4Scene, INVALID_ENTITY, {91.45f, 1.15f, 14.20f}, {0.0f, 0.0f, 1.0f},
                                          {2.5f, 0.0f, -12.0f}, 14.5f, 1850.0f, nullptr);
        // Second broadside crush along adjacent 1F South & West corner bays to trigger full corner collapse cascade
        p4Destr.onVehicleStructuralImpact(p4Scene, INVALID_ENTITY, {93.40f, 1.15f, 14.20f}, {0.0f, 0.0f, 1.0f},
                                          {1.5f, 0.0f, -11.5f}, 14.0f, 1850.0f, nullptr);

        f32 maxProxyDropM = 0.0f;
        std::unordered_map<Entity, f32> initialProxyY;
        for (int f = 0; f < 105; ++f) {
            p4Destr.step(p4Scene, p4Phys, 1.0f / 60.0f, nullptr, true);
            for (Entity e : p4Scene.registry().view<MeshRenderer>()) {
                const auto& mr = p4Scene.registry().get<MeshRenderer>(e);
                if (!mr.visible || mr.meshId >= p4Scene.meshes().size()) continue;
                if (p4Scene.meshes()[mr.meshId].name != "FB_CollapseSlab") continue;
                const f32 y = p4Scene.registry().get<Transform>(e).position.y;
                auto [it, ins] = initialProxyY.emplace(e, y);
                maxProxyDropM = std::max(maxProxyDropM, it->second - y);
            }
        }

        const CollapseStats cs = p4Destr.collapseOrchestrator().stats();
        const u32 snappedHinges = p4Destr.joltWorld() ? p4Destr.joltWorld()->totalSnappedHingeCount() : 0u;
        const bool upperWallDetached = !p4Scene.registry().get<MeshRenderer>(upperWallEnt).visible;

        if (cs.totalDsmSolves < 2u || cs.maxObservedUtilization <= intactRes.maxUtilization + 0.35f) {
            AETHER_ERROR("SelfTest", "Phase 4 DSM load redistribution failed (solves=%u intactU=%.2f maxU=%.2f)",
                cs.totalDsmSolves, intactRes.maxUtilization, cs.maxObservedUtilization);
            return false;
        }
        if (cs.totalMemberSnaps < 2u || cs.totalCollapsedBays < 2u || !upperWallDetached) {
            AETHER_ERROR("SelfTest", "Phase 4 cascading collapse failed (snaps=%u collapsedBays=%u upperWallHidden=%d)",
                cs.totalMemberSnaps, cs.totalCollapsedBays, upperWallDetached ? 1 : 0);
            return false;
        }
        // Verify localized progressive collapse (undamaged far North wing of 6570_East stays standing!)
        if (cs.totalCollapsedBays >= static_cast<u32>(ivReg.buildings()[0].bays.size()) - 6u) {
            AETHER_ERROR("SelfTest", "Phase 4 corner impact over-collapsed entire building (%u / %zu bays)",
                cs.totalCollapsedBays, ivReg.buildings()[0].bays.size());
            return false;
        }
        if (snappedHinges == 0u || maxProxyDropM < 0.35f) {
            AETHER_ERROR("SelfTest", "Phase 4 Jolt SixDOFConstraint hinge collapse failed (snappedHinges=%u maxDrop=%.2fm)",
                snappedHinges, maxProxyDropM);
            return false;
        }
        if (cs.maxSingleFrameBayCollapses > CollapseOrchestrator::kMaxBayCollapsesPerFrame ||
            cs.maxSingleFrameShardsSpawned > CollapseOrchestrator::kMaxShardsPerFrame) {
            AETHER_ERROR("SelfTest", "Phase 4 per-frame fracture budget exceeded (maxBays=%u maxShards=%u)",
                cs.maxSingleFrameBayCollapses, cs.maxSingleFrameShardsSpawned);
            return false;
        }
        if (p4Phys.fullStaticRebuildCount() != p4RebuildsBase) {
            AETHER_ERROR("SelfTest", "Phase 4 collapse triggered full static collider rebuild (%llu -> %llu)",
                static_cast<unsigned long long>(p4RebuildsBase), static_cast<unsigned long long>(p4Phys.fullStaticRebuildCount()));
            return false;
        }

        // (4) Verify compact save/restore persistence & clean reset() restoring hidden upper wall!
        std::vector<CollapseSaveRecord> savedRecs;
        p4Destr.collapseOrchestrator().exportSaveRecords(savedRecs);
        if (savedRecs.empty()) {
            AETHER_ERROR("SelfTest", "Phase 4 exportSaveRecords returned empty");
            return false;
        }
        p4Destr.reset(p4Scene);
        if (!p4Scene.registry().get<MeshRenderer>(upperWallEnt).visible) {
            AETHER_ERROR("SelfTest", "Phase 4 reset() failed to restore hidden detached wall");
            return false;
        }
        for (const auto& rec : savedRecs) {
            p4Destr.collapseOrchestrator().applySavedRecord(p4Scene, p4Destr.blueprints(), rec);
        }
        if (p4Scene.registry().get<MeshRenderer>(upperWallEnt).visible) {
            AETHER_ERROR("SelfTest", "Phase 4 save/restore failed to replay collapsed wall state");
            return false;
        }
        p4Destr.reset(p4Scene);
        AETHER_INFO("SelfTest", "Phase 4 Sparse 3D Timoshenko DSM (%u DOFs, %.2fms, intactU=%.2f->%.2f), Cascading Collapse (%u snaps, %u bays), Jolt 6-DOF Hinges (%u snapped, %.2fm drop) & Budget Governor passed",
            intactRes.dofCount, intactRes.solveMs, intactRes.maxUtilization, cs.maxObservedUtilization,
            cs.totalMemberSnaps, cs.totalCollapsedBays, snappedHinges, maxProxyDropM);
    }

    // 4g. Phase 4 Regression Guards: Monolithic Wall Spatial Chunker, Multi-Window Glass Splitter,
    //     PBR Bullet Crater Albedo/Tag50, Zero activeMaterialRevision Spam, Solid Palm Trunks & Airtight Jolt Ground!
    {
        auto rScenePtr = std::make_unique<Scene>();
        auto& rScene = *rScenePtr;
        rScene.clear();

        const u32 stuccoMat = rScene.addMaterial(materials::makeMatte("6570 | Float coat", {0.78f, 0.72f, 0.64f}, 0.86f));
        MaterialEntry glassMat{};
        glassMat.name = "Test_WindowGlass";
        glassMat.gpu.baseColor = {0.88f, 0.94f, 0.96f, 1.0f};
        glassMat.gpu.roughness = 0.03f;
        glassMat.gpu.transmission = 0.92f;
        const u32 glassMatId = rScene.addMaterial(std::move(glassMat));
        const u32 palmTrunkMat = rScene.addMaterial(materials::makeMatte("Palm 70 Cortex", {0.52f, 0.48f, 0.42f}, 0.86f));
        const u32 palmLeafMat  = rScene.addMaterial(materials::makeMatte("IV2_PalmCanopyAll", {0.22f, 0.38f, 0.14f}, 0.65f));
        const u32 roadMat      = rScene.addMaterial(materials::makeMatte("G | Running surface", {0.22f, 0.22f, 0.22f}, 0.78f));

        // (1) Monolithic 12,800-tri stucco wall spanning 16m x 4m (previously > 6k/30k rejected -> now chunked <= 3.6k tris!)
        MeshData bigWall{};
        bigWall.name = "6570 | Float coat 0";
        constexpr int nxW = 80, nyW = 80;
        for (int iy = 0; iy <= nyW; ++iy) {
            for (int ix = 0; ix <= nxW; ++ix) {
                VertexGPU v{};
                v.position = {-8.0f + 16.0f * (f32(ix) / nxW), 4.0f * (f32(iy) / nyW), -3.0f};
                v.normal = {0.0f, 0.0f, 1.0f};
                v.u = f32(ix) / nxW; v.v = f32(iy) / nyW;
                v.color = glm::vec4(1.0f);
                bigWall.vertices.push_back(v);
            }
        }
        for (int iy = 0; iy < nyW; ++iy) {
            for (int ix = 0; ix < nxW; ++ix) {
                const u32 a = u32(iy * (nxW + 1) + ix);
                const u32 b = a + 1u;
                const u32 c = a + u32(nxW + 1);
                const u32 d = c + 1u;
                bigWall.indices.push_back(a); bigWall.indices.push_back(b); bigWall.indices.push_back(d);
                bigWall.indices.push_back(a); bigWall.indices.push_back(d); bigWall.indices.push_back(c);
            }
        }
        computeBounds(bigWall);
        const u32 bigWallId = rScene.addMesh(std::move(bigWall));
        Entity bigWallEnt = rScene.registry().create();
        rScene.registry().emplace<Transform>(bigWallEnt, Transform{});
        rScene.registry().emplace<PrevTransform>(bigWallEnt, PrevTransform{glm::mat4(1.0f)});
        rScene.registry().emplace<MeshRenderer>(bigWallEnt, MeshRenderer{bigWallId, stuccoMat, true, true, true, true});

        // (2) Combined 2-pane disconnected glass mesh (> 3.5m wide) -> must split into 2 independent window pane entities!
        MeshData twinGlass{};
        twinGlass.name = "Test_CombinedWindows";
        auto addPane = [&](f32 x0, f32 x1) {
            const u32 base = static_cast<u32>(twinGlass.vertices.size());
            VertexGPU v0{}, v1{}, v2{}, v3{};
            v0.position = {x0, 1.0f, -6.0f}; v0.normal = {0,0,1}; v0.color = glm::vec4(1.0f);
            v1.position = {x1, 1.0f, -6.0f}; v1.normal = {0,0,1}; v1.color = glm::vec4(1.0f);
            v2.position = {x1, 2.2f, -6.0f}; v2.normal = {0,0,1}; v2.color = glm::vec4(1.0f);
            v3.position = {x0, 2.2f, -6.0f}; v3.normal = {0,0,1}; v3.color = glm::vec4(1.0f);
            twinGlass.vertices.insert(twinGlass.vertices.end(), {v0, v1, v2, v3});
            twinGlass.indices.insert(twinGlass.indices.end(), {base, base+1, base+2, base, base+2, base+3});
        };
        addPane(-2.4f, -1.2f);
        addPane( 1.2f,  2.4f);
        computeBounds(twinGlass);
        const u32 twinGlassId = rScene.addMesh(std::move(twinGlass));
        Entity glassEnt = rScene.registry().create();
        rScene.registry().emplace<Transform>(glassEnt, Transform{});
        rScene.registry().emplace<PrevTransform>(glassEnt, PrevTransform{glm::mat4(1.0f)});
        rScene.registry().emplace<MeshRenderer>(glassEnt, MeshRenderer{twinGlassId, glassMatId, true, true, true, true});

        u32 stuccoChunkCount = 0u, glassPaneCount = 0u;
#ifdef AETHER_WITH_ISLA_VISTA
        isla_vista::partitionLargeDestructibleMeshes(rScene);
        for (Entity e : rScene.registry().view<MeshRenderer>()) {
            const auto& mr = rScene.registry().get<MeshRenderer>(e);
            const auto& m = rScene.meshes()[mr.meshId];
            if (mr.materialId == stuccoMat) {
                ++stuccoChunkCount;
                if (m.indices.size() / 3u > 3600u) {
                    AETHER_ERROR("SelfTest", "Spatial chunker left oversized wall chunk (%zu tris > 3600)", m.indices.size() / 3u);
                    return false;
                }
            } else if (mr.materialId == glassMatId) {
                ++glassPaneCount;
            }
        }
        if (stuccoChunkCount < 4u || glassPaneCount != 2u) {
            AETHER_ERROR("SelfTest", "Spatial chunker/glass splitter failed (stuccoChunks=%u glassPanes=%u)", stuccoChunkCount, glassPaneCount);
            return false;
        }
#endif

        // (3) Palm trunk MUST be solid to raycasts; palm frond MUST be pass-through!
        MeshData trunkM = procedural::createBox({0.35f, 4.0f, 0.35f});
        trunkM.name = "Palm 70 Cortex Trunk";
        const u32 trunkId = rScene.addMesh(std::move(trunkM));
        Entity trunkEnt = rScene.registry().create();
        rScene.registry().emplace<Transform>(trunkEnt, Transform{{5.0f, 2.0f, 0.0f}});
        rScene.registry().emplace<PrevTransform>(trunkEnt, PrevTransform{glm::translate(glm::mat4(1.0f), {5.0f, 2.0f, 0.0f})});
        rScene.registry().emplace<MeshRenderer>(trunkEnt, MeshRenderer{trunkId, palmTrunkMat, true, true, true, true});

        MeshData frondM = procedural::createBox({1.2f, 0.25f, 1.2f});
        frondM.name = "Palm 70 Leaf rib Frond";
        const u32 frondId = rScene.addMesh(std::move(frondM));
        Entity frondEnt = rScene.registry().create();
        rScene.registry().emplace<Transform>(frondEnt, Transform{{-5.0f, 2.0f, 0.0f}});
        rScene.registry().emplace<PrevTransform>(frondEnt, PrevTransform{glm::translate(glm::mat4(1.0f), {-5.0f, 2.0f, 0.0f})});
        rScene.registry().emplace<MeshRenderer>(frondEnt, MeshRenderer{frondId, palmLeafMat, true, true, true, true});

        // (4) High-density ground road sheet for airtight Jolt static bubble verification (zero Swiss-cheese tunneling!)
        MeshData roadM{};
        roadM.name = "G | Running surface";
        constexpr int nxR = 55, nzR = 55; // 6,050 tris across 44m x 44m
        for (int iz = 0; iz <= nzR; ++iz) {
            for (int ix = 0; ix <= nxR; ++ix) {
                VertexGPU v{};
                v.position = {-22.0f + 44.0f * (f32(ix) / nxR), 0.0f, -22.0f + 44.0f * (f32(iz) / nzR)};
                v.normal = {0.0f, 1.0f, 0.0f};
                v.color = glm::vec4(1.0f);
                roadM.vertices.push_back(v);
            }
        }
        for (int iz = 0; iz < nzR; ++iz) {
            for (int ix = 0; ix < nxR; ++ix) {
                const u32 a = u32(iz * (nxR + 1) + ix);
                const u32 b = a + 1u;
                const u32 c = a + u32(nxR + 1);
                const u32 d = c + 1u;
                roadM.indices.push_back(a); roadM.indices.push_back(c); roadM.indices.push_back(d);
                roadM.indices.push_back(a); roadM.indices.push_back(d); roadM.indices.push_back(b);
            }
        }
        computeBounds(roadM);
        const u32 roadId = rScene.addMesh(std::move(roadM));
        Entity roadEnt = rScene.registry().create();
        rScene.registry().emplace<Transform>(roadEnt, Transform{});
        rScene.registry().emplace<PrevTransform>(roadEnt, PrevTransform{glm::mat4(1.0f)});
        rScene.registry().emplace<MeshRenderer>(roadEnt, MeshRenderer{roadId, roadMat, true, true, true, true});

        auto rPhysPtr = std::make_unique<PhysicsWorld>();
        auto& rPhys = *rPhysPtr;
        const PhysicsRayHit trunkHit = rPhys.raycast(rScene, {5.0f, 1.5f, 3.0f}, {0.0f, 0.0f, -1.0f}, 10.0f, true);
        if (!trunkHit.hit || trunkHit.entity != trunkEnt) {
            AETHER_ERROR("SelfTest", "Solid palm trunk (Palm 70 Cortex) failed collision raycast!");
            return false;
        }
        const PhysicsRayHit frondHit = rPhys.raycast(rScene, {-5.0f, 2.0f, 3.0f}, {0.0f, 0.0f, -1.0f}, 5.0f, true);
        if (frondHit.hit && frondHit.entity == frondEnt) {
            AETHER_ERROR("SelfTest", "Pass-through palm frond erroneously blocked raycast!");
            return false;
        }

        // (5) Verify PBR Bullet Crater UVs + Tag 50 + non-double-darkened albedo AND zero activeMaterialRevision spam during carving!
        auto rDestrPtr = std::make_unique<DestructionSystem>();
        auto& rDestr = *rDestrPtr;
        rDestr.ensurePools(rScene);
        rDestr.focus({0.0f, 1.2f, 0.0f});

        bool verifiedCraterMesh = false, verifiedCraterMat = false;
        for (const auto& m : rScene.meshes()) {
            if (m.name == "Destr_BulletCrater") {
                f32 uvSpread = 0.0f;
                for (const auto& v : m.vertices) uvSpread = std::max(uvSpread, std::abs(v.u - 0.5f) + std::abs(v.v - 0.5f));
                verifiedCraterMesh = (m.vertices.size() >= 33u && uvSpread > 0.35f);
            }
        }
        for (const auto& mat : rScene.materials()) {
            if (mat.name == "Destr_HoleStone") {
                verifiedCraterMat = (getMaterialDetailTag(mat.gpu) == SurfaceDetailTag::BulletCrater &&
                                     mat.gpu.baseColor.r >= 0.70f);
            }
        }
        if (!verifiedCraterMesh || !verifiedCraterMat) {
            AETHER_ERROR("SelfTest", "PBR BulletCrater regression (meshUV=%d matTag50Albedo=%d)",
                verifiedCraterMesh ? 1 : 0, verifiedCraterMat ? 1 : 0);
            return false;
        }

        const u64 matRevBefore = rScene.activeMaterialRevision;
        const PhysicsRayHit wallChunkHit = rPhys.raycast(rScene, {0.0f, 1.5f, 1.0f}, {0.0f, 0.0f, -1.0f}, 10.0f, true);
        if (!wallChunkHit.hit || !rDestr.damageSurface(rScene, wallChunkHit.entity, wallChunkHit.point, wallChunkHit.normal, {0.0f, 0.0f, -4.0f}, 1.35f)) {
            AETHER_ERROR("SelfTest", "Chunked monolithic 12.8k-tri wall failed damageSurface!");
            return false;
        }
        rDestr.finishDamage(rScene, &rPhys);
        if (rScene.activeMaterialRevision != matRevBefore) {
            AETHER_ERROR("SelfTest", "Opaque destruction carve bumped activeMaterialRevision (%llu -> %llu)!",
                static_cast<unsigned long long>(matRevBefore), static_cast<unsigned long long>(rScene.activeMaterialRevision));
            return false;
        }
        // Drop concrete shards onto dense 6k-tri road and verify zero tunneling!
        rDestr.spawnStaticShardBurst(rScene, {0.0f, 0.65f, 0.0f}, {0.25f, 0.10f, 0.25f}, 0u, 12u, {0.0f, 0.65f, 0.0f}, {0.0f, -0.5f, 0.0f});
        for (int s = 0; s < 90; ++s) rDestr.step(rScene, rPhys, 1.0f / 60.0f);
        u32 landed = 0u;
        for (Entity e : rScene.registry().view<VisualEffect>()) {
            const auto& mr = rScene.registry().get<MeshRenderer>(e);
            if (!mr.visible) continue;
            if (!rScene.meshes()[mr.meshId].name.starts_with("FB_ConcreteChunk_")) continue;
            const glm::vec3 p = rScene.registry().get<Transform>(e).position;
            if (p.y < -0.12f) {
                AETHER_ERROR("SelfTest", "Jolt shard tunneled through dense 6k-tri road (pos=(%.3f, %.3f, %.3f) staticBodies=%u roadRoles=0x%x)!",
                    p.x, p.y, p.z, rDestr.joltWorld() ? rDestr.joltWorld()->staticBubbleBodyCount() : 0u,
                    static_cast<u32>(rScene.meshes()[roadId].roleFlags));
                return false;
            }
            ++landed;
        }
        if (landed < 10u) {
            AETHER_ERROR("SelfTest", "Too few shards remained on dense road (%u)", landed);
            return false;
        }
        rDestr.reset(rScene);
        AETHER_INFO("SelfTest", "Phase 4 Regression Guards (chunker %u chunks / %u glass panes, solid palm trunk, Tag50 PBR crater, 0 matRev spam, airtight Jolt road) passed",
            stuccoChunkCount, glassPaneCount);
    }

    // 5. GLSL 4.60 -> SPIR-V 1.6 compilation test (all Realtime + Post-FX + DLSS Prep shaders)
    if (!Renderer::runShaderCompileSelfTest()) {
        return false;
    }

    AETHER_INFO("SelfTest", "=== All Self-Tests Passed ===");
    return true;
}


} // namespace aether
