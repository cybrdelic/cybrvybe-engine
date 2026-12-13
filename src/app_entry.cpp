#include "app_entry.hpp"
#include "core/job_system.hpp"
#include "core/log.hpp"
#include "core/timer.hpp"
#include "editor/ui.hpp"
#include "gameplay/camera.hpp"
#include "gameplay/controller.hpp"
#include "gameplay/sandbox_course.hpp"
#include "physics/physics.hpp"
#include "renderer/renderer.hpp"
#include "scene/gltf_loader.hpp"
#include "scene/scene.hpp"
#include "scene/skeleton.hpp"

#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_vulkan.h>
#include <stb_image.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>

#ifdef _WIN32
#include <windows.h>
#endif

namespace {

using namespace aether;

bool runSelfTest() {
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

    // 5. GLSL 4.60 -> SPIR-V 1.6 compilation test (all Realtime + Post-FX + DLSS Prep shaders)
    if (!Renderer::runShaderCompileSelfTest()) {
        return false;
    }

    AETHER_INFO("SelfTest", "=== All Self-Tests Passed ===");
    return true;
}

ShowcaseSceneId parseSceneArg(const std::string& s) {
    if (s == "cornell") return ShowcaseSceneId::Cornell;
    if (s == "calibration") return ShowcaseSceneId::Calibration;
    if (s == "sponza_base" || s == "sponza-base") return ShowcaseSceneId::SponzaBase;
    if (s == "sponza_ivy" || s == "sponza-ivy" || s == "ivy") return ShowcaseSceneId::SponzaIvy;
    if (s == "jungle_ruins" || s == "jungle-ruins" || s == "pyramid" || s == "jungle") return ShowcaseSceneId::JungleRuins;
    if (s == "gems" || s == "spectrocity" || s == "spectrocity_gems") return ShowcaseSceneId::SpectrocityGems;
    if (s == "firearms" || s == "guns" || s == "armory") return ShowcaseSceneId::FirearmsStudio;
    if (s == "cars" || s == "automotive" || s == "showroom" || s == "vehicles") return ShowcaseSceneId::AutomotiveShowroom;
    if (s == "sandbox" || s == "obstacle" || s == "parkour" || s == "motion_sandbox" || s == "motion-sandbox") return ShowcaseSceneId::MotionSandbox;
    if (s == "kino_archive" || s == "kino-archive" || s == "deakins" || s == "wallace") return ShowcaseSceneId::KinoDeakinsArchive;
    if (s == "kino_rain" || s == "kino-rain" || s == "noir_alley" || s == "noir-alley") return ShowcaseSceneId::KinoNoirRainAlley;
    if (s == "kino_venetian" || s == "kino-venetian" || s == "noir_office" || s == "venetian") return ShowcaseSceneId::KinoVenetianNoir;
    if (s == "kino_fire" || s == "kino-fire" || s == "sanctuary" || s == "fire_sanctuary") return ShowcaseSceneId::KinoFireSanctuary;

    // Codex 01a26228 — 8 Sculta Human Performance Kino Scenes
    if (s == "kino_be_breach" || s == "kino_human_breach" || s == "be_01" || s == "the_breach") return ShowcaseSceneId::KinoHumanBreach;
    if (s == "kino_be_train" || s == "kino_be_night_train" || s == "kino_human_train" || s == "be_02" || s == "night_train") return ShowcaseSceneId::KinoHumanNightTrain;
    if (s == "kino_be_after_hours" || s == "kino_human_after_hours" || s == "be_03" || s == "after_hours") return ShowcaseSceneId::KinoHumanAfterHours;
    if (s == "kino_be_call" || s == "kino_be_the_call" || s == "kino_human_call" || s == "be_04" || s == "the_call") return ShowcaseSceneId::KinoHumanTheCall;
    if (s == "kino_be_underpass" || s == "kino_human_underpass" || s == "be_05" || s == "underpass") return ShowcaseSceneId::KinoHumanUnderpass;
    if (s == "kino_be_below_deck" || s == "kino_human_below_deck" || s == "be_06" || s == "below_deck") return ShowcaseSceneId::KinoHumanBelowDeck;
    if (s == "kino_be_challenge" || s == "kino_human_challenge" || s == "be_07" || s == "challenge") return ShowcaseSceneId::KinoHumanChallenge;
    if (s == "kino_be_first_light" || s == "kino_human_first_light" || s == "be_08" || s == "first_light") return ShowcaseSceneId::KinoHumanFirstLight;

    // Codex 01a261e9 — 8 Toyota RAV4 & 2AZ-FE Kino Scene Suites
    if (s == "kino_rav4_feature" || s == "rav4_feature" || s == "rav4_eventide") return ShowcaseSceneId::KinoRav4Feature;
    if (s == "kino_rav4_noir" || s == "rav4_noir") return ShowcaseSceneId::KinoRav4Noir;
    if (s == "kino_rav4_premiere" || s == "rav4_premiere") return ShowcaseSceneId::KinoRav4Premiere;
    if (s == "kino_rav4_loft" || s == "rav4_loft") return ShowcaseSceneId::KinoRav4Loft;
    if (s == "kino_rav4_atlas" || s == "rav4_atlas" || s == "2az_atlas") return ShowcaseSceneId::KinoRav4Atlas;
    if (s == "kino_rav4_fine" || s == "rav4_fine" || s == "rav4_foundry") return ShowcaseSceneId::KinoRav4Fine;
    if (s == "kino_rav4_bench" || s == "rav4_bench") return ShowcaseSceneId::KinoRav4Bench;
    if (s == "kino_rav4_garage" || s == "rav4_garage" || s == "rav4_service") return ShowcaseSceneId::KinoRav4Garage;

    // Codex 01a261e9 — 7 Willys MB & Go-Devil L134 Kino Scene Suites
    if (s == "kino_willys_vigil" || s == "willys_vigil" || s == "willys_blue") return ShowcaseSceneId::KinoWillysVigil;
    if (s == "kino_willys_horizon" || s == "willys_horizon" || s == "willys_salt") return ShowcaseSceneId::KinoWillysHorizon;
    if (s == "kino_willys_timber" || s == "willys_timber" || s == "willys_pine") return ShowcaseSceneId::KinoWillysTimber;
    if (s == "kino_willys_chassis" || s == "willys_chassis" || s == "willys_rolling") return ShowcaseSceneId::KinoWillysChassis;
    if (s == "kino_willys_motor" || s == "willys_motor" || s == "godevil") return ShowcaseSceneId::KinoWillysMotor;
    if (s == "kino_willys_rods" || s == "willys_rods") return ShowcaseSceneId::KinoWillysRods;
    if (s == "kino_willys_rails" || s == "willys_rails") return ShowcaseSceneId::KinoWillysRails;
    if (s == "sponza" || s == "sponza_curtains" || s == "sponza-curtains") return ShowcaseSceneId::Sponza;
    return ShowcaseSceneId::Courtyard;
}

bool parseVec3(const std::string& s, glm::vec3& out) {
    std::size_t c1 = s.find(',');
    std::size_t c2 = (c1 == std::string::npos) ? std::string::npos : s.find(',', c1 + 1);
    if (c1 == std::string::npos || c2 == std::string::npos) return false;
    try {
        out = glm::vec3(std::stof(s.substr(0, c1)),
                        std::stof(s.substr(c1 + 1, c2 - c1 - 1)),
                        std::stof(s.substr(c2 + 1)));
        return true;
    } catch (...) {
        return false;
    }
}

void showGuiError(const char* msg) {
#ifdef _WIN32
    if (GetConsoleWindow() == nullptr) {
        MessageBoxA(nullptr, msg, "CYBRVYBE Engine — Startup Error", MB_OK | MB_ICONERROR);
    }
#else
    (void)msg;
#endif
}

const char* showcaseTitle(ShowcaseSceneId id) {
    switch (id) {
    case ShowcaseSceneId::Courtyard:   return "Sunlit Courtyard";
    case ShowcaseSceneId::Cornell:     return "Cornell Box";
    case ShowcaseSceneId::Calibration: return "Calibration Studio";
    case ShowcaseSceneId::Sponza:      return "Full-Fledged Sponza (Main + Curtains + Ivy)";
    case ShowcaseSceneId::SponzaBase:  return "Intel Sponza Architecture (3.7M tris)";
    case ShowcaseSceneId::SponzaIvy:          return "Intel Sponza + Ivy Growth";
    case ShowcaseSceneId::JungleRuins:        return "Intel Jungle Ruins";
    case ShowcaseSceneId::SpectrocityGems:    return "Spectrocity Gems Studio";
    case ShowcaseSceneId::FirearmsStudio:     return "CYBR-Geo Firearms Studio";
    case ShowcaseSceneId::AutomotiveShowroom: return "5-Car Automotive Showroom";
    case ShowcaseSceneId::KinoDeakinsArchive: return "Kino: Blade Runner 2049 Water Archive";
    case ShowcaseSceneId::KinoNoirRainAlley:  return "Kino: Midnight Neon Rain Alley (1969 Charger)";
    case ShowcaseSceneId::KinoVenetianNoir:   return "Kino: Venetian Blind Noir Office";
    case ShowcaseSceneId::KinoFireSanctuary:  return "Kino: Sanctuary of Fire & Moon";
    case ShowcaseSceneId::KinoHumanBreach:    return "Kino Human 01: The Breach (Codex 01a26228)";
    case ShowcaseSceneId::KinoHumanNightTrain:return "Kino Human 02: Night Train (Codex 01a26228)";
    case ShowcaseSceneId::KinoHumanAfterHours:return "Kino Human 03: After Hours (Codex 01a26228)";
    case ShowcaseSceneId::KinoHumanTheCall:   return "Kino Human 04: The Call (Codex 01a26228)";
    case ShowcaseSceneId::KinoHumanUnderpass: return "Kino Human 05: Underpass (Codex 01a26228)";
    case ShowcaseSceneId::KinoHumanBelowDeck: return "Kino Human 06: Below Deck (Codex 01a26228)";
    case ShowcaseSceneId::KinoHumanChallenge: return "Kino Human 07: Challenge (Codex 01a26228)";
    case ShowcaseSceneId::KinoHumanFirstLight:return "Kino Human 08: First Light (Codex 01a26228)";
    case ShowcaseSceneId::KinoRav4Feature:    return "Kino RAV4: Eventide, Surge & Cinder Sets";
    case ShowcaseSceneId::KinoRav4Noir:       return "Kino RAV4: Nocturne, Optics & Exploded Noir";
    case ShowcaseSceneId::KinoRav4Premiere:   return "Kino RAV4: Premiere, Unlatched & Driver";
    case ShowcaseSceneId::KinoRav4Loft:       return "Kino RAV4: Overhead Exploded Loft";
    case ShowcaseSceneId::KinoRav4Atlas:      return "Kino RAV4: Architectural & 2AZ-FE Cutaway Atlas";
    case ShowcaseSceneId::KinoRav4Fine:       return "Kino RAV4: Garnet, Tide & 2AZ-FE Foundry";
    case ShowcaseSceneId::KinoRav4Bench:      return "Kino RAV4: After-Hours Service Bay & Intake";
    case ShowcaseSceneId::KinoRav4Garage:     return "Kino RAV4: Midnight Service Open-Hood Garage";
    case ShowcaseSceneId::KinoWillysVigil:    return "Kino Willys MB: Night Hangar Vigil";
    case ShowcaseSceneId::KinoWillysHorizon:  return "Kino Willys MB: Desert Salt Horizon";
    case ShowcaseSceneId::KinoWillysTimber:   return "Kino Willys MB: Pine Forest Timber";
    case ShowcaseSceneId::KinoWillysChassis:  return "Kino Willys MB: Rolling Chassis & Undercarriage";
    case ShowcaseSceneId::KinoWillysMotor:    return "Kino Willys MB: Go-Devil L134 Flathead Engine";
    case ShowcaseSceneId::KinoWillysRods:     return "Kino Willys MB: Crankshaft, Rods & Valve Train";
    case ShowcaseSceneId::KinoWillysRails:    return "Kino Willys MB: Boxed Double-Drop Ladder Frame";
    }
    return "CYBRVYBE Scene";
}

void drawLoadingOverlay(const std::string& sceneTitle, const std::string& statusLabel,
                        f32 progress, u32 texDone, u32 texTotal, f64 elapsedSec) {
    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();

    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(vp->GetCenter(), ImGuiCond_Always, ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSize(ImVec2(540.0f, 0.0f), ImGuiCond_Always);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(24.0f, 20.0f));
    ImGui::Begin("##CybrvybeLoading", nullptr,
        ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
        ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_AlwaysAutoResize);

    ImGui::TextColored(ImVec4(0.45f, 0.78f, 1.0f, 1.0f), "CYBRVYBE ENGINE // VULKAN 1.3 PATH TRACING");
    ImGui::Separator();
    ImGui::Spacing();
    ImGui::Text("Loading: %s", sceneTitle.c_str());
    ImGui::Spacing();

    char barText[64];
    std::snprintf(barText, sizeof(barText), "%d%%", static_cast<int>(std::clamp(progress, 0.0f, 1.0f) * 100.0f));
    ImGui::ProgressBar(std::clamp(progress, 0.0f, 1.0f), ImVec2(-1.0f, 22.0f), barText);
    ImGui::Spacing();

    ImGui::TextWrapped("%s", statusLabel.c_str());
    if (texTotal > 0) {
        ImGui::TextColored(ImVec4(0.75f, 0.80f, 0.86f, 1.0f),
            "Textures decoded: %u / %u   |   Elapsed: %.1f s", texDone, texTotal, elapsedSec);
    } else {
        ImGui::TextColored(ImVec4(0.75f, 0.80f, 0.86f, 1.0f), "Elapsed: %.1f s", elapsedSec);
    }

    ImGui::End();
    ImGui::PopStyleVar();
    ImGui::Render();
}

void loadSceneAsyncWithSplash(GLFWwindow* window, Renderer& renderer, Scene& scene,
                              const std::string& title, std::function<void()> loadFn) {
    resetLoadProgress();
    std::atomic<bool> loadDone{false};
    auto t0 = std::chrono::steady_clock::now();

    std::thread loader([&]() {
        loadFn();
        loadDone.store(true, std::memory_order_release);
    });

    while (!loadDone.load(std::memory_order_acquire) && !glfwWindowShouldClose(window)) {
        glfwPollEvents();
        int fbW = 0, fbH = 0;
        glfwGetFramebufferSize(window, &fbW, &fbH);
        if (fbW >= 16 && fbH >= 16) {
            if (static_cast<u32>(fbW) != renderer.width() || static_cast<u32>(fbH) != renderer.height()) {
                renderer.resize(static_cast<u32>(fbW), static_cast<u32>(fbH));
            }
            std::string statusLabel;
            f32 frac = 0.0f;
            u32 texDone = 0, texTotal = 0;
            getLoadProgress(statusLabel, frac, texDone, texTotal);
            f64 elapsed = std::chrono::duration<f64>(std::chrono::steady_clock::now() - t0).count();
            drawLoadingOverlay(title, statusLabel, std::min(0.88f, frac), texDone, texTotal, elapsed);
            renderer.renderLoadingFrame([](VkCommandBuffer cmd) {
                ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cmd);
            });
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(16));
    }

    if (loader.joinable()) loader.join();

    if (!glfwWindowShouldClose(window)) {
        int fbW = 0, fbH = 0;
        glfwGetFramebufferSize(window, &fbW, &fbH);
        if (fbW >= 16 && fbH >= 16) {
            std::string unused;
            f32 frac = 0.0f;
            u32 texDone = 0, texTotal = 0;
            getLoadProgress(unused, frac, texDone, texTotal);
            f64 elapsed = std::chrono::duration<f64>(std::chrono::steady_clock::now() - t0).count();
            drawLoadingOverlay(title,
                "Building Vulkan RT Acceleration Structures (BLAS) & Uploading GPU Textures...",
                0.94f, texDone, texTotal, elapsed);
            renderer.renderLoadingFrame([](VkCommandBuffer cmd) {
                ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cmd);
            });
        }
        glfwPollEvents();
        renderer.syncSceneResources(scene);
        glfwPollEvents();
    }
}

void settleScenePhysicsIfDynamic(Scene& sc, PhysicsWorld& phys, int steps = 48) {
    phys.snapshotPrevTransforms(sc);
    bool hasActive = !sc.registry().view<ClothBody>().empty();
    if (!hasActive) {
        for (Entity e : sc.registry().view<RigidBody>()) {
            const auto& rb = sc.registry().get<RigidBody>(e);
            if (!rb.isStatic && rb.invMass > 0.0f) {
                hasActive = true;
                break;
            }
        }
    }
    if (hasActive) {
        for (int i = 0; i < steps; ++i) {
            phys.step(sc, 1.0f / 60.0f, static_cast<f32>(i) / 60.0f);
        }
    }
}

} // namespace

namespace aether {

int runAetherApp(int argc, char** argv) {

    bool selfTest = false;
    bool verifyRtx = false;
    bool verifySkipFps = false;
    bool verifyFastGates = false;
    bool daemonMode = false;
    bool headless = false;
    bool headlessPhysics = false;
    bool benchmark = false;
    bool forceReference = false;
    bool forceRealtime = false;
    bool forceGameFx = false;
    bool sceneExplicit = false;
    bool framesExplicit = false;
    bool shootDemo = false;
    bool hasResOverride = false;
    u32 width = 1600;
    u32 height = 900;
    u32 samples = 64;
    u32 benchFrames = 120;
    f32 renderScaleOverride = -1.0f;
    bool hasCamPos = false, hasCamTarget = false;
    glm::vec3 camPosOverride(0.0f), camTargetOverride(0.0f);
    f32 focalOverride = -1.0f, fstopOverride = -1.0f;
    ShowcaseSceneId sceneId = ShowcaseSceneId::Courtyard;
    std::string renderFramePath = "renders/frame.png";
    std::string recordRawPath;
    std::string courseConfigPath;
    std::string recordBatchPath;
    std::string camMotionMode = "default";
    std::string qualityPresetArg;
    std::string dlssArg;
    int dlssFgOverride = -1; // -1 = default (ON in interactive Studio, OFF in headless), 0 = force off, 1 = force on
    f32 drsTargetFps = 0.0f;
    bool disableReflex = false;
    u32 maxFpsOverride = 0;
    u32 exitAfterFrames = 0;
    std::string captureOnExitPath;
    std::string studioTourSpec;
    u32 studioTourFrames = 36;
    f32 studioTourOrbitDeg = 0.0f;
    bool studioTourMotionPair = false;
    int initialCamPreset = -1;
    f32 fogDensityOverride = -1.0f;
    f32 wetnessOverride = -1.0f;
    f32 puddleOverride = -1.0f;
    f32 rainOverride = -1.0f;
    f32 causticsOverride = -1.0f;
    f32 focusOverride = -1.0f;
    bool forceDof = false;
    int debugViewOverride = -1;
    bool forceFlashlight = false;
    std::string gltfPath;
    std::string characterGltfPath;
    std::string characterClip;
    f32 characterScale = 1.0f;
    f32 characterYawDeg = -90.0f;
    bool neutralGltf = false;
    f32 sceneExposureScale = 0.0f;
    std::string authoredHdrPath;
    f32 hdrRotate = 0.0f, hdrStrength = 1.0f, lensShiftY = 0.0f;
    glm::vec3 hdrSunDir(0.0f,1.0f,0.0f);
    bool hasHdrPeakDir = false;
    std::string envMapOverride;
    f32 envIntensityOverride = -1.0f;
    f32 envRotOverride = 1e9f;
    bool hasSunDirOverride = false;
    glm::vec3 sunDirOverride(0.0f, 1.0f, 0.0f);
    f32 sunIntensityOverride = -1.0f;
    bool hasSunColorOverride = false;
    glm::vec3 sunColorOverride(1.0f);
    f32 skyExposureOverride = -1.0f;
    f32 expCompOverride = 1e9f;
    int toneMapperOverride = -1;
    f32 contrastOverride = -1.0f;
    f32 saturationOverride = -1.0f;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--self-test") selfTest = true;
        else if (arg == "--verify-rtx") verifyRtx = true;
        else if (arg == "--skip-fps") verifySkipFps = true;
        else if (arg == "--fast-gates") verifyFastGates = true;
        else if (arg == "--daemon") { daemonMode = true; headless = true; }
        else if (arg == "--headless") headless = true;
        else if (arg == "--headless-physics") headlessPhysics = true;
        else if (arg == "--benchmark") benchmark = true;
        else if (arg == "--reference") forceReference = true;
        else if (arg == "--realtime") forceRealtime = true;
        else if (arg == "--game-fx") forceGameFx = true;
        else if (arg == "--shoot-demo") shootDemo = true;
        else if (arg == "--width" && i + 1 < argc) { width = static_cast<u32>(std::clamp(std::stoi(argv[++i]), 64, 7680)); hasResOverride = true; }
        else if (arg == "--height" && i + 1 < argc) { height = static_cast<u32>(std::clamp(std::stoi(argv[++i]), 64, 4320)); hasResOverride = true; }
        else if (arg == "--samples" && i + 1 < argc) samples = static_cast<u32>(std::stoi(argv[++i]));
        else if (arg == "--frames" && i + 1 < argc) { benchFrames = static_cast<u32>(std::stoi(argv[++i])); framesExplicit = true; }
        else if ((arg == "--scale" || arg == "--render-scale") && i + 1 < argc) renderScaleOverride = std::clamp(std::stof(argv[++i]), 0.5f, 1.0f);
        else if (arg == "--cam-pos" && i + 1 < argc) hasCamPos = parseVec3(argv[++i], camPosOverride);
        else if (arg == "--cam-target" && i + 1 < argc) hasCamTarget = parseVec3(argv[++i], camTargetOverride);
        else if (arg == "--focal" && i + 1 < argc) focalOverride = std::clamp(std::stof(argv[++i]), 10.0f, 200.0f);
        else if (arg == "--fstop" && i + 1 < argc) fstopOverride = std::clamp(std::stof(argv[++i]), 0.7f, 32.0f);
        else if (arg == "--scene" && i + 1 < argc) { sceneId = parseSceneArg(argv[++i]); sceneExplicit = true; }
        else if (arg == "--render-frame" && i + 1 < argc) renderFramePath = argv[++i];
        else if ((arg == "--record-raw" || arg == "--record-mp4") && i + 1 < argc) recordRawPath = argv[++i];
        else if (arg == "--course-config" && i + 1 < argc) courseConfigPath = argv[++i];
        else if (arg == "--record-batch" && i + 1 < argc) recordBatchPath = argv[++i];
        else if (arg == "--cam-motion" && i + 1 < argc) camMotionMode = argv[++i];
        else if (arg == "--preset" && i + 1 < argc) qualityPresetArg = argv[++i];
        else if (arg == "--dlss" && i + 1 < argc) dlssArg = argv[++i];
        else if (arg == "--dlss-fg") dlssFgOverride = 1;
        else if (arg == "--no-dlss-fg") dlssFgOverride = 0;
        else if (arg == "--no-reflex") disableReflex = true;
        else if (arg == "--fps-cap" && i + 1 < argc) maxFpsOverride = static_cast<u32>(std::clamp(std::stoi(argv[++i]), 0, 360));
        else if (arg == "--exit-after-frames" && i + 1 < argc) exitAfterFrames = static_cast<u32>(std::max(0, std::stoi(argv[++i])));
        else if (arg == "--capture-on-exit" && i + 1 < argc) captureOnExitPath = argv[++i];
        else if (arg == "--studio-tour" && i + 1 < argc) studioTourSpec = argv[++i];
        else if (arg == "--tour-frames" && i + 1 < argc) studioTourFrames = static_cast<u32>(std::clamp(std::stoi(argv[++i]), 2, 600));
        else if (arg == "--tour-orbit-deg" && i + 1 < argc) studioTourOrbitDeg = std::stof(argv[++i]);
        else if (arg == "--tour-motion-pair") studioTourMotionPair = true;
        else if (arg == "--cam-preset" && i + 1 < argc) initialCamPreset = std::stoi(argv[++i]);
        else if (arg == "--target-fps" && i + 1 < argc) drsTargetFps = std::clamp(std::stof(argv[++i]), 15.0f, 240.0f);
        else if (arg == "--fog" && i + 1 < argc) fogDensityOverride = std::clamp(std::stof(argv[++i]), 0.0f, 0.25f);
        else if (arg == "--wetness" && i + 1 < argc) wetnessOverride = std::clamp(std::stof(argv[++i]), 0.0f, 1.0f);
        else if (arg == "--puddles" && i + 1 < argc) puddleOverride = std::clamp(std::stof(argv[++i]), 0.0f, 1.0f);
        else if (arg == "--rain" && i + 1 < argc) rainOverride = std::clamp(std::stof(argv[++i]), 0.0f, 1.0f);
        else if (arg == "--caustics" && i + 1 < argc) causticsOverride = std::clamp(std::stof(argv[++i]), 0.0f, 1.0f);
        else if (arg == "--focus" && i + 1 < argc) focusOverride = std::clamp(std::stof(argv[++i]), 0.3f, 100.0f);
        else if (arg == "--dof") forceDof = true;
        else if (arg == "--debug-view" && i + 1 < argc) debugViewOverride = std::clamp(std::stoi(argv[++i]), 0, 6);
        else if (arg == "--flashlight") forceFlashlight = true;
        else if (arg == "--gltf" && i + 1 < argc) gltfPath = argv[++i];
        else if (arg == "--character-gltf" && i + 1 < argc) characterGltfPath = argv[++i];
        else if (arg == "--character-scale" && i + 1 < argc) characterScale = std::clamp(std::stof(argv[++i]), 0.0005f, 100.0f);
        else if (arg == "--character-clip" && i + 1 < argc) characterClip = argv[++i];
        else if (arg == "--character-yaw" && i + 1 < argc) characterYawDeg = std::stof(argv[++i]);
        else if (arg == "--neutral-gltf") neutralGltf = true;
        else if (arg == "--authored-hdr" && i + 1 < argc) authoredHdrPath = argv[++i];
        else if (arg == "--hdr-rotation-deg" && i + 1 < argc) hdrRotate = std::stof(argv[++i]);
        else if (arg == "--hdr-strength" && i + 1 < argc) hdrStrength = std::stof(argv[++i]);
        else if (arg == "--hdr-peak-dir" && i + 1 < argc) {
            if (!parseVec3(argv[++i], hdrSunDir) || !std::isfinite(glm::length(hdrSunDir)) || glm::length(hdrSunDir) < 0.01f) return 2;
            hasHdrPeakDir = true;
        }
        else if (arg == "--lens-shift-up-ndc" && i + 1 < argc) lensShiftY = std::stof(argv[++i]);
        else if (arg == "--scene-exposure-scale" && i + 1 < argc)
            sceneExposureScale = std::stof(argv[++i]);
        else if (arg == "--env-map" && i + 1 < argc) envMapOverride = argv[++i];
        else if (arg == "--env-intensity" && i + 1 < argc) envIntensityOverride = std::max(0.0f, std::stof(argv[++i]));
        else if (arg == "--env-rot" && i + 1 < argc) envRotOverride = std::stof(argv[++i]);
        else if (arg == "--sun-dir" && i + 1 < argc) hasSunDirOverride = parseVec3(argv[++i], sunDirOverride);
        else if (arg == "--sun-intensity" && i + 1 < argc) sunIntensityOverride = std::max(0.0f, std::stof(argv[++i]));
        else if (arg == "--sun-color" && i + 1 < argc) hasSunColorOverride = parseVec3(argv[++i], sunColorOverride);
        else if (arg == "--sky-exposure" && i + 1 < argc) skyExposureOverride = std::max(0.0f, std::stof(argv[++i]));
        else if (arg == "--exp-comp" && i + 1 < argc) expCompOverride = std::clamp(std::stof(argv[++i]), -8.0f, 8.0f);
        else if (arg == "--tone-mapper" && i + 1 < argc) {
            std::string tm = argv[++i];
            if (tm == "agx") toneMapperOverride = 0;
            else if (tm == "aces") toneMapperOverride = 1;
            else if (tm == "reinhard") toneMapperOverride = 2;
        }
        else if (arg == "--contrast" && i + 1 < argc) contrastOverride = std::clamp(std::stof(argv[++i]), 0.5f, 2.0f);
        else if (arg == "--saturation" && i + 1 < argc) saturationOverride = std::clamp(std::stof(argv[++i]), 0.0f, 2.5f);
    }

    struct StudioTourStop {
        ShowcaseSceneId scene = ShowcaseSceneId::Courtyard;
        int presetIdx = -1;
        std::string outPath;
    };
    std::vector<StudioTourStop> tourStops;
    if (!studioTourSpec.empty()) {
        std::size_t pos = 0;
        while (pos < studioTourSpec.size()) {
            std::size_t semi = studioTourSpec.find(';', pos);
            std::string item = studioTourSpec.substr(pos, (semi == std::string::npos) ? std::string::npos : (semi - pos));
            pos = (semi == std::string::npos) ? studioTourSpec.size() : (semi + 1);
            if (item.empty()) continue;
            std::size_t eq = item.find('=');
            if (eq == std::string::npos) continue;
            std::string lhs = item.substr(0, eq);
            std::string rhs = item.substr(eq + 1);
            if (lhs.empty() || rhs.empty()) continue;
            StudioTourStop stop{};
            stop.outPath = rhs;
            std::size_t colon = lhs.find(':');
            if (colon != std::string::npos) {
                stop.scene = parseSceneArg(lhs.substr(0, colon));
                stop.presetIdx = std::stoi(lhs.substr(colon + 1));
            } else {
                stop.scene = parseSceneArg(lhs);
            }
            tourStops.push_back(std::move(stop));
        }
        if (!tourStops.empty()) {
            sceneId = tourStops[0].scene;
            sceneExplicit = true;
            initialCamPreset = tourStops[0].presetIdx;
        }
    }

    const bool interactiveMode = (!benchmark && !headless && !headlessPhysics && !verifyRtx && !daemonMode && recordRawPath.empty() && recordBatchPath.empty());
    if ((!authoredHdrPath.empty() || lensShiftY != 0.0f) && !neutralGltf) return 2;
    if (!std::isfinite(hdrRotate) || !std::isfinite(hdrStrength) || hdrStrength <= 0.0f ||
        !std::isfinite(lensShiftY) || std::abs(lensShiftY) > 2.0f) return 2;
    if (!authoredHdrPath.empty() && !std::filesystem::exists(authoredHdrPath)) {
        AETHER_ERROR("Main", "Explicit authored HDR does not exist: %s", authoredHdrPath.c_str());
        return 2;
    }
    if (neutralGltf && (gltfPath.empty() || sceneExplicit || interactiveMode ||
                       (!forceReference && !forceRealtime) ||
                       !std::isfinite(sceneExposureScale) || sceneExposureScale <= 0.0f)) {
        AETHER_ERROR("Main", "--neutral-gltf requires standalone --gltf, non-interactive --reference or --realtime, and positive --scene-exposure-scale.");
        return 2;
    }
    const bool offlineReference = headless && forceReference && !forceRealtime &&
        !benchmark && recordRawPath.empty();
    if (selfTest) {
        return runSelfTest() ? 0 : 1;
    }

    if (headlessPhysics) {
        // Ultra-fast zero-Vulkan / zero-glTF / zero-LBS C++ physics-only course validator (<1s for 28s parkour run!)
        const auto wallT0 = std::chrono::steady_clock::now();
        if (!sceneExplicit) sceneId = ShowcaseSceneId::MotionSandbox;
        const u32 simFrames = framesExplicit ? benchFrames : 840u;

        Scene hpScene;
        PhysicalCamera hpCamera;
        PhysicsWorld hpPhysics;
        hpScene.loadShowcase(sceneId);
        hpCamera.applySceneDefaults(hpScene.environment());
        for (int i = 0; i < 48; ++i) {
            hpPhysics.step(hpScene, 1.0f / 60.0f, static_cast<f32>(i) / 60.0f);
        }

        SandboxCourseConfig sbCfg{};
        loadSandboxCourseConfig(courseConfigPath, sbCfg);

        PlayableCharacterController charCtrl{};
        charCtrl.useActiveRagdoll = true;
        charCtrl.useZeroRootPolicy = sbCfg.useZeroRoot;
        const glm::vec3 gpStart(sbCfg.startX, sbCfg.startY, sbCfg.startZ);
        const f32 gpYaw = glm::radians(sbCfg.startYawDeg);
        charCtrl.spawnOrAttach(hpScene, gpStart, gpYaw);
        if (!charCtrl.isRagdollRunning()) {
            AETHER_ERROR("HeadlessPhysics", "cybr::motion runtime failed to start.");
            return 1;
        }
        charCtrl.camYawRad = glm::radians(sbCfg.camInitYawDeg);
        charCtrl.camPitchRad = sbCfg.camInitPitchRad;
        charCtrl.springArmDist = sbCfg.camSpringArmDist;
        charCtrl.currArmDist = sbCfg.camSpringArmDist;

        CharacterInput settleInp{};
        for (u32 s = 0; s < 24; ++s) {
            charCtrl.step(hpScene, hpPhysics, hpCamera, settleInp, 1.0f / 30.0f);
            charCtrl.postPhysicsUpdate(hpScene, hpPhysics, hpCamera, 1.0f / 30.0f);
        }

        SandboxParkourState sbState{};
        const f32 dt = 1.0f / 30.0f;
        for (u32 f = 0; f < simFrames; ++f) {
            const f32 t = static_cast<f32>(f) * dt;
            CharacterInput inp{};
            stepSandboxCourse(sbCfg, sbState, charCtrl, inp, f, t);
            charCtrl.step(hpScene, hpPhysics, hpCamera, inp, dt);
            hpPhysics.step(hpScene, dt, t);
            charCtrl.postPhysicsUpdate(hpScene, hpPhysics, hpCamera, dt);
            recordSandboxCourseMetrics(sbState, charCtrl);

            if (((sbState.phase == 3) ? (f % 15 == 0) : (f % 30 == 0)) || f == simFrames - 1) {
                const auto tel = charCtrl.ragdollTelemetry();
                AETHER_INFO("CybrMotion",
                    "f=%3u (t=%5.2fs) pos=(%5.2f,%4.2f,%5.2f) headY=%4.2f spd=%4.2f bal=%3.0f%% mus=%2.0f%% grf=%4.0fN frac=%d | %s",
                    f, t, charCtrl.position.x, charCtrl.position.y, charCtrl.position.z,
                    charCtrl.headWorldPos.y, tel.speed, tel.balanceIntegrity * 100.0f,
                    tel.muscleTorqueShare * 100.0f, tel.totalGrfN, tel.fractureCount,
                    tel.phaseLabel.c_str());
            }
        }

        const f64 wallMs = std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - wallT0).count();
        printSandboxCourseScorecard(sbState, simFrames, wallMs);
        return (sbState.koFrames == 0 && sbState.maxFractures == 0) ? 0 : 1;
    }

    if (verifyRtx) {
        auto tSuite0 = std::chrono::steady_clock::now();
        std::printf("=== 1. Running --self-test ===\n");
        std::fflush(stdout);
        if (!runSelfTest()) {
            std::fprintf(stderr, "FAIL: --self-test failed!\n");
            return 1;
        }
        std::printf("PASS: --self-test (all compute shaders + ECS/Physics/Skeleton)\n");

        const u32 vw = hasResOverride ? width : 1920u;
        const u32 vh = hasResOverride ? height : 1080u;
        const f32 vScale = (renderScaleOverride > 0.0f) ? renderScaleOverride : 0.60f;
        const u32 vFrames = (benchFrames != 120u) ? benchFrames : 45u;

        Renderer renderer;
        if (!renderer.init(nullptr, vw, vh, true, true)) {
            std::fprintf(stderr, "FAIL: Renderer initialization failed!\n");
            return 1;
        }

        std::printf("=== 2. Running RTX Real-Time Regression Gates (%ux%u scale=%.2f, single-process) ===\n", vw, vh, vScale);
        std::fflush(stdout);

        std::vector<std::string> failures;
        auto check = [&](bool cond, const std::string& msg) {
            if (!cond) {
                failures.push_back(msg);
                std::printf("  [FAIL] %s\n", msg.c_str());
            }
        };
        auto checkFps = [&](f64 fpsVal, f64 minFps, const char* tag) {
            if (!verifySkipFps) {
                char buf[128];
                std::snprintf(buf, sizeof(buf), "%s FPS %.1f < %.1f", tag, fpsVal, minFps);
                check(fpsVal >= minFps, buf);
            }
        };

        auto loadAndSettle = [&](ShowcaseSceneId sid, Scene& sc, PhysicalCamera& cam, PhysicsWorld& phys) {
            sc.loadShowcase(sid);
            cam.applySceneDefaults(sc.environment());
            settleScenePhysicsIfDynamic(sc, phys, 48);
        };

        Scene vScene;
        PhysicalCamera vCam;
        PhysicsWorld vPhys;
        RendererSettings vSet;
        vSet.applyRealtimePreset();
        vSet.renderScale = vScale;

        // 1. Sponza (loaded ONCE for BOTH DLSS-RR and DLSS-SR!)
        loadAndSettle(ShowcaseSceneId::Sponza, vScene, vCam, vPhys);

        vSet.upscalerMode = UpscalerMode::DLSS_RR;
        VerifyGateMetrics spRR{};
        renderer.runVerifyGate(vScene, vCam, vSet, vFrames, spRR);
        std::printf("sponza_rr  : %5.1f FPS (%5.2fms) | mean=%5.2f L_curt=%4.1f R_curt=%4.1f L_col=%4.1f | diff=%.3f pct>20=%.4f%%\n",
            spRR.fps, spRR.avgMs, spRR.meanLuma, spRR.leftCurtLuma, spRR.rightCurtLuma, spRR.leftColLuma, spRR.meanDiff, spRR.pctGt20);
        std::fflush(stdout);
        checkFps(spRR.fps, 35.0, "sponza_rr");
        check(spRR.meanLuma >= 58.0, "sponza_rr mean < 58.0");
        check(spRR.leftCurtLuma >= 12.0, "sponza_rr L_curt < 12.0");
        check(spRR.rightCurtLuma >= 16.0, "sponza_rr R_curt < 16.0");
        check(spRR.leftColLuma >= 40.0, "sponza_rr L_col < 40.0");
        check(spRR.meanDiff <= 0.25, "sponza_rr diff > 0.25");
        check(spRR.pctGt20 <= 0.01, "sponza_rr pct>20 > 0.01%");
        check(spRR.nanCount == 0u, "sponza_rr NaNs detected");

        vSet.upscalerMode = UpscalerMode::DLSS_SR;
        VerifyGateMetrics spSR{};
        renderer.runVerifyGate(vScene, vCam, vSet, vFrames, spSR);
        std::printf("sponza_sr  : %5.1f FPS (%5.2fms) | mean=%5.2f | diff=%.3f pct>20=%.4f%%\n",
            spSR.fps, spSR.avgMs, spSR.meanLuma, spSR.meanDiff, spSR.pctGt20);
        std::fflush(stdout);
        checkFps(spSR.fps, 35.0, "sponza_sr");
        check(std::abs(spSR.meanLuma - spRR.meanLuma) <= 5.0, "DLSS-SR/RR mean drift > 5.0");
        check(spSR.nanCount == 0u, "sponza_sr NaNs detected");

        // 1b. Weather & Firebending Dynamic FX Gates (reusing loaded Sponza BVHs, zero reload cost!)
        const u32 vFxFrames = std::min(30u, vFrames);
        vSet.upscalerMode = UpscalerMode::DLSS_RR;
        vSet.rainWetness = 1.0f;
        vSet.puddleCoverage = 0.72f;
        vSet.rainIntensity = 0.90f;
        vSet.waterCausticsStrength = 0.45f;
        vSet.dofEnabled = false;
        vScene.setRuntimeRainIntensity(vSet.rainIntensity);
        VerifyGateMetrics rainFX{};
        renderer.runVerifyGate(vScene, vCam, vSet, vFxFrames, rainFX);
        std::printf("sponza_fx_rain : %5.1f FPS (%5.2fms) | mean=%5.2f | diff=%.3f pct>20=%.4f%%\n",
            rainFX.fps, rainFX.avgMs, rainFX.meanLuma, rainFX.meanDiff, rainFX.pctGt20);
        std::fflush(stdout);
        checkFps(rainFX.fps, 24.0, "sponza_fx_rain");
        check(rainFX.meanLuma >= 35.0, "sponza_fx_rain mean < 35.0");
        check(rainFX.pctGt20 <= 3.0, "sponza_fx_rain pct>20 > 3.0%");
        check(rainFX.nanCount == 0u, "sponza_fx_rain NaNs detected");
        vSet.rainWetness = 0.0f;
        vSet.puddleCoverage = 0.55f;
        vSet.rainIntensity = 0.0f;
        vSet.waterCausticsStrength = 0.0f;
        vScene.setRuntimeRainIntensity(0.0f);

        vScene.setBrazierBaseLightPower(14000.0f);
        vScene.spawnFireBrazierFixture(glm::vec3(3.4f, 0.0f, 2.35f), glm::vec3(1.0f, 0.34f, 0.05f), 6500.0f);
        vScene.spawnFireBrazierFixture(glm::vec3(-2.6f, 0.0f, -2.35f), glm::vec3(1.0f, 0.34f, 0.05f), 6500.0f);
        vScene.castFireball(glm::vec3(4.0f, 1.4f, 0.0f), glm::normalize(glm::vec3(-1.0f, -0.08f, 0.05f)), 12.0f, 28000.0f, 0.22f);
        vScene.stepDynamicEffects(1.8f, 0.016f);
        vSet.fireParticlesEnabled = true;
        VerifyGateMetrics fireFX{};
        renderer.runVerifyGate(vScene, vCam, vSet, vFxFrames, fireFX);
        std::printf("sponza_fx_fire : %5.1f FPS (%5.2fms) | mean=%5.2f | diff=%.3f pct>20=%.4f%%\n",
            fireFX.fps, fireFX.avgMs, fireFX.meanLuma, fireFX.meanDiff, fireFX.pctGt20);
        std::fflush(stdout);
        checkFps(fireFX.fps, 20.0, "sponza_fx_fire");
        check(fireFX.meanLuma >= 35.0, "sponza_fx_fire mean < 35.0");
        check(fireFX.nanCount == 0u, "sponza_fx_fire NaNs detected");
        vSet.fireParticlesEnabled = false;
        vScene.clearLightFixtures();
        vScene.clearDynamicLights();

        if (!verifyFastGates) {
            // 2. Jungle Ruins (DLSS-RR)
            loadAndSettle(ShowcaseSceneId::JungleRuins, vScene, vCam, vPhys);
            vSet.upscalerMode = UpscalerMode::DLSS_RR;
            VerifyGateMetrics jgRR{};
            renderer.runVerifyGate(vScene, vCam, vSet, vFrames, jgRR);
            std::printf("jungle_rr  : %5.1f FPS (%5.2fms) | mean=%5.2f | diff=%.3f pct>20=%.4f%%\n",
                jgRR.fps, jgRR.avgMs, jgRR.meanLuma, jgRR.meanDiff, jgRR.pctGt20);
            std::fflush(stdout);
            checkFps(jgRR.fps, 22.0, "jungle_rr");
            check(jgRR.meanLuma >= 42.0, "jungle_rr mean < 42.0");
            check(jgRR.meanDiff <= 0.30, "jungle_rr diff > 0.30");
            check(jgRR.pctGt20 <= 0.01, "jungle_rr pct>20 > 0.01%");
            check(jgRR.nanCount == 0u, "jungle_rr NaNs detected");

            // 3. Automotive Showroom (DLSS-RR)
            loadAndSettle(ShowcaseSceneId::AutomotiveShowroom, vScene, vCam, vPhys);
            vSet.upscalerMode = UpscalerMode::DLSS_RR;
            VerifyGateMetrics carsRR{};
            renderer.runVerifyGate(vScene, vCam, vSet, vFrames, carsRR);
            std::printf("cars_rr    : %5.1f FPS (%5.2fms) | mean=%5.2f | diff=%.3f pct>20=%.4f%%\n",
                carsRR.fps, carsRR.avgMs, carsRR.meanLuma, carsRR.meanDiff, carsRR.pctGt20);
            std::fflush(stdout);
            checkFps(carsRR.fps, 36.0, "cars_rr");
            check(carsRR.meanLuma >= 52.0, "cars_rr mean < 52.0");
            check(carsRR.meanDiff <= 0.15, "cars_rr diff > 0.15");
            check(carsRR.pctGt20 <= 0.01, "cars_rr pct>20 > 0.01%");
            check(carsRR.nanCount == 0u, "cars_rr NaNs detected");
        }

        renderer.shutdown();
        f64 totalSec = std::chrono::duration<f64>(std::chrono::steady_clock::now() - tSuite0).count();
        if (!failures.empty()) {
            std::fprintf(stderr, "\nREGRESSION SUITE FAILED (%zu checks failed) in %.2f s.\n", failures.size(), totalSec);
            return 1;
        }
        std::printf("\nALL RTX REGRESSION GATES PASSED! (%.2f s total)\n", totalSec);
        return 0;
    }

    if (interactiveMode && !sceneExplicit && gltfPath.empty()) {
        sceneId = ShowcaseSceneId::Sponza;
    }

    Scene scene;
    PhysicalCamera camera;
    PhysicsWorld physics;
    RendererSettings settings;
    if (forceReference) {
        settings.applyUnbiasedReferencePreset();
        settings.offlineReference = offlineReference;
    } else {
        // Default interactive & Realtime path-tracing configuration (ReSTIR DI + GI + Radiance Cache + DLSS-RR / SVGF)
        settings.applyRealtimePreset();
    }
    if (forceRealtime) {
        settings.applyRealtimePreset();
    }
    if (forceGameFx) {
        settings.applyGameEffectsPreset();
        camera.autoExposure = true;
    }

    auto populateScene = [&]() {
        if (!gltfPath.empty() && !sceneExplicit) {
            scene.clear();
            scene.environment().sunDir = glm::normalize(glm::vec3(-0.34f, 0.80f, -0.48f));
            auto& env = scene.environment();
            env.sunIntensity = neutralGltf ? 0.0f : 95000.0f;
            env.skyExposure = neutralGltf ? 0.0f : 1.25f;
            if (!authoredHdrPath.empty()) {
                env.envMapPath = authoredHdrPath;
                env.envMapRotationDeg = hdrRotate;
                env.envMapIntensity = hdrStrength;
                env.envMapPreserveRadiance = true;
                env.envMapAutoPeakDir = !hasHdrPeakDir;
                env.sunDir = glm::normalize(hdrSunDir); // direction for sampling proposal only; intensity remains zero
                AETHER_INFO("Scene", "Authored HDR sole source, yaw=%.3f, gain=%.4f, lens offset up %.6f (NDC); no separate sun.", hdrRotate, hdrStrength, lensShiftY);
            }
            env.defaultFStop = neutralGltf ? 1.0f : 9.5f;
            env.defaultShutterInv = neutralGltf ? 1.0f : 125.0f;
            env.defaultISO = 100.0f;
            if (neutralGltf) {
                // tonemap.comp divides by 1.2 * 2^EV100; EV100=0 for f/1, 1 s, ISO 100.
                env.defaultExpComp = std::log2(1.2f * sceneExposureScale);
                AETHER_INFO("Scene", "Neutral glTF: no sun/sky, authored emission, display exposure x%.4f", sceneExposureScale);
            }
            if (!loadGltfScene(gltfPath, scene, {0.0f, 0.0f, 0.0f}, 1.0f, {neutralGltf}) && neutralGltf)
                throw std::runtime_error("Authored glTF scene failed to load");
        } else {
            scene.loadShowcase(sceneId);
            if (!gltfPath.empty()) {
                loadGltfScene(gltfPath, scene, {0.0f, 0.5f, 0.0f}, 1.0f);
            }
        }
        if (!characterGltfPath.empty()) {
            GltfImportOptions charOpts{};
            charOpts.yawRad = glm::radians(characterYawDeg);
            charOpts.initialClipName = characterClip;
            loadGltfScene(characterGltfPath, scene, {4.2f, 0.0f, 0.0f}, characterScale, charOpts);
            scene.stepAnimations(0.0f);
        }
    };

    auto finalizeSceneCameraAndScale = [&]() {
        if (hasCamPos) scene.environment().defaultCamPos = camPosOverride;
        if (hasCamTarget) scene.environment().defaultOrbitTarget = camTargetOverride;
        if (hasCamPos || hasCamTarget) {
            glm::vec3 toTarget = scene.environment().defaultOrbitTarget - scene.environment().defaultCamPos;
            f32 dist = std::max(0.1f, glm::length(toTarget));
            glm::vec3 dir = toTarget / dist;
            scene.environment().defaultYawDeg = glm::degrees(std::atan2(dir.z, dir.x));
            scene.environment().defaultPitchDeg = glm::degrees(std::asin(std::clamp(dir.y, -0.99f, 0.99f)));
            scene.environment().defaultFocusDist = dist;
        }
        if (focalOverride > 0.0f) scene.environment().defaultFocalMm = focalOverride;
        if (fstopOverride > 0.0f) {
            scene.environment().defaultFStop = fstopOverride;
            f32 ev = std::log2((fstopOverride * fstopOverride * scene.environment().defaultShutterInv * 100.0f) /
                               std::max(1.0f, scene.environment().defaultISO));
            scene.environment().exposureEV100 = ev;
        }
        camera.applySceneDefaults(scene.environment());
        camera.lensShiftUpNdc = lensShiftY;
        if (!forceReference && !neutralGltf && !(headless && samples > 1u)) {
            settings.renderScale = scene.environment().defaultRenderScale;
        }
        if (!qualityPresetArg.empty() && !forceReference) {
            if (qualityPresetArg == "ultra")       settings.applyQualityPreset(QualityPreset::Ultra);
            else if (qualityPresetArg == "high")   settings.applyQualityPreset(QualityPreset::High);
            else if (qualityPresetArg == "medium") settings.applyQualityPreset(QualityPreset::Medium);
            else if (qualityPresetArg == "low")    settings.applyQualityPreset(QualityPreset::Low);
        }
        if (renderScaleOverride > 0.0f) {
            settings.renderScale = renderScaleOverride;
        }
        if (drsTargetFps > 0.0f && !forceReference) {
            settings.dynamicResEnabled = true;
            settings.targetFps = drsTargetFps;
        }
        if (!dlssArg.empty() && !forceReference) {
            if (dlssArg == "sr" || dlssArg == "dlss" || dlssArg == "on") settings.upscalerMode = UpscalerMode::DLSS_SR;
            else if (dlssArg == "rr" || dlssArg == "dlss-rr" || dlssArg == "dlssd") settings.upscalerMode = UpscalerMode::DLSS_RR;
            else settings.upscalerMode = UpscalerMode::NativeTSR;
        }
        if (dlssFgOverride >= 0 && !forceReference) {
            settings.dlssFrameGenEnabled = (dlssFgOverride == 1);
        }
        if (forceFlashlight) {
            settings.flashlightEnabled = true;
        }
        if (!neutralGltf) {
            settings.applySceneEnvironmentFX(scene.environment());
        }
        if (fogDensityOverride >= 0.0f) {
            scene.environment().fogDensity = fogDensityOverride;
            scene.environment().fogHeightFalloff = 0.14f;
            scene.environment().godRayStrength = (fogDensityOverride > 0.001f) ? 1.0f : 0.0f;
            settings.volumetricEnabled = (fogDensityOverride > 0.001f);
        }
        if (wetnessOverride >= 0.0f) settings.rainWetness = wetnessOverride;
        if (puddleOverride >= 0.0f) settings.puddleCoverage = puddleOverride;
        if (rainOverride >= 0.0f) settings.rainIntensity = rainOverride;
        if (causticsOverride >= 0.0f) settings.waterCausticsStrength = causticsOverride;
        if (focusOverride > 0.0f) camera.focusDistance = focusOverride;
        if (forceDof) settings.dofEnabled = true;
        if (debugViewOverride >= 0) {
            settings.debugView = static_cast<DebugViewMode>(debugViewOverride);
        }
        if (!neutralGltf) {
            auto& env = scene.environment();
            if (!envMapOverride.empty()) {
                env.envMapPath = envMapOverride;
                env.envMapPreserveRadiance = false;
                env.envMapAutoPeakDir = false;
                if (env.envMapIntensity <= 2.0f && envIntensityOverride < 0.0f) env.envMapIntensity = 12000.0f;
            }
            if (envIntensityOverride >= 0.0f) env.envMapIntensity = envIntensityOverride;
            if (envRotOverride < 1e8f) env.envMapRotationDeg = envRotOverride;
            if (hasSunDirOverride && glm::length(sunDirOverride) > 1e-4f) env.sunDir = glm::normalize(sunDirOverride);
            if (sunIntensityOverride >= 0.0f) env.sunIntensity = sunIntensityOverride;
            if (hasSunColorOverride) env.sunColor = sunColorOverride;
            if (skyExposureOverride >= 0.0f) env.skyExposure = skyExposureOverride;
            if (expCompOverride < 1e8f) {
                env.defaultExpComp = expCompOverride;
                camera.exposureCompensation = expCompOverride;
            }
        }
        if (toneMapperOverride >= 0) {
            settings.toneMapper = static_cast<ToneMapperMode>(toneMapperOverride);
        }
        if (contrastOverride > 0.0f) {
            settings.colorContrast = contrastOverride;
            settings.colorGradingEnabled = true;
        }
        if (saturationOverride >= 0.0f) {
            settings.colorSaturation = saturationOverride;
            settings.colorGradingEnabled = true;
        }
    };

    if (!interactiveMode) {
        if (!recordBatchPath.empty()) {
            struct BatchShot {
                ShowcaseSceneId sc;
                std::string camMotion;
                u32 frames;
                std::string outPath;
            };
            std::ifstream bf(recordBatchPath);
            if (!bf.is_open()) {
                AETHER_ERROR("Main", "Failed to open --record-batch manifest: %s", recordBatchPath.c_str());
                return 1;
            }
            std::vector<BatchShot> batchShots;
            std::string line;
            while (std::getline(bf, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                auto firstNonWs = line.find_first_not_of(" \t");
                if (firstNonWs == std::string::npos || line[firstNonWs] == '#') continue;
                std::istringstream iss(line);
                std::string scStr, motionStr, outStr;
                u32 nFrames = 110;
                if (iss >> scStr >> motionStr >> nFrames) {
                    std::getline(iss >> std::ws, outStr);
                    if (!outStr.empty()) {
                        if (outStr.size() >= 2 && outStr.front() == '"' && outStr.back() == '"') {
                            outStr = outStr.substr(1, outStr.size() - 2);
                        }
                        batchShots.push_back({parseSceneArg(scStr), motionStr, std::max(1u, nFrames), outStr});
                    }
                }
            }
            if (batchShots.empty()) {
                AETHER_ERROR("Main", "No valid shots found in --record-batch manifest: %s", recordBatchPath.c_str());
                return 1;
            }

            // Apply CLI preset / DLSS settings before init so needDlss reflects batch flags accurately
            if (!qualityPresetArg.empty() && !forceReference) {
                if (qualityPresetArg == "ultra")       settings.applyQualityPreset(QualityPreset::Ultra);
                else if (qualityPresetArg == "high")   settings.applyQualityPreset(QualityPreset::High);
                else if (qualityPresetArg == "medium") settings.applyQualityPreset(QualityPreset::Medium);
                else if (qualityPresetArg == "low")    settings.applyQualityPreset(QualityPreset::Low);
            }
            if (!dlssArg.empty() && !forceReference) {
                if (dlssArg == "sr" || dlssArg == "dlss" || dlssArg == "on") settings.upscalerMode = UpscalerMode::DLSS_SR;
                else if (dlssArg == "rr" || dlssArg == "dlss-rr" || dlssArg == "dlssd") settings.upscalerMode = UpscalerMode::DLSS_RR;
                else settings.upscalerMode = UpscalerMode::NativeTSR;
            }
            if (dlssFgOverride >= 0 && !forceReference) {
                settings.dlssFrameGenEnabled = (dlssFgOverride == 1);
            }
            const bool needBatchDlss = !forceReference && ((settings.upscalerMode != UpscalerMode::NativeTSR) || settings.dlssFrameGenEnabled);

            const auto batchT0 = std::chrono::steady_clock::now();
            Renderer renderer;
            if (!renderer.init(nullptr, width, height, true, needBatchDlss)) {
                AETHER_ERROR("Main", "Batch video renderer initialization failed.");
                return 1;
            }

            bool hasLoadedScene = false;
            ShowcaseSceneId loadedSceneId = ShowcaseSceneId::Sponza;
            bool allOk = true;
            for (std::size_t si = 0; si < batchShots.size(); ++si) {
                const auto& sh = batchShots[si];
                if (!hasLoadedScene || sh.sc != loadedSceneId) {
                    sceneId = sh.sc;
                    populateScene();
                    finalizeSceneCameraAndScale();
    if (initialCamPreset >= 0 && initialCamPreset < static_cast<int>(scene.environment().cameraPresets.size())) {
        camera.applyCameraPreset(scene.environment().cameraPresets[initialCamPreset]);
    }
                    settleScenePhysicsIfDynamic(scene, physics, 48);
                    loadedSceneId = sh.sc;
                    hasLoadedScene = true;
                } else {
                    camera.applySceneDefaults(scene.environment());
                    camera.lensShiftUpNdc = lensShiftY;
                }
                AETHER_INFO("Batch", "[%zu/%zu] Recording %s (%u frames) -> %s",
                    si + 1, batchShots.size(), sh.camMotion.c_str(), sh.frames, sh.outPath.c_str());
                if (!renderer.recordRealtimeRaw(scene, camera, settings, sh.frames, sh.outPath, sh.camMotion)) {
                    allOk = false;
                    break;
                }
            }
            renderer.shutdown();
            const f64 batchWallSec = std::chrono::duration<f64>(std::chrono::steady_clock::now() - batchT0).count();
            AETHER_INFO("Batch", "Completed %zu batch video shots in %.2f s total wall time!", batchShots.size(), batchWallSec);
            return allOk ? 0 : 1;
        }

        populateScene();
        finalizeSceneCameraAndScale();
    if (initialCamPreset >= 0 && initialCamPreset < static_cast<int>(scene.environment().cameraPresets.size())) {
        camera.applyCameraPreset(scene.environment().cameraPresets[initialCamPreset]);
    }

        if (daemonMode) {
            settleScenePhysicsIfDynamic(scene, physics, 48);
            Renderer renderer;
            if (!renderer.init(nullptr, width, height, true, true)) {
                std::printf("ERR init_failed\n");
                std::fflush(stdout);
                return 1;
            }
            renderer.syncSceneResources(scene);
            std::printf("READY %ux%u scale=%.2f\n", width, height, settings.renderScale);
            std::fflush(stdout);

            std::string line;
            while (std::getline(std::cin, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                std::istringstream iss(line);
                std::string cmd;
                if (!(iss >> cmd)) continue;
                auto tCmd0 = std::chrono::steady_clock::now();
                if (cmd == "quit" || cmd == "exit") {
                    std::printf("OK bye\n");
                    std::fflush(stdout);
                    break;
                } else if (cmd == "reload") {
                    bool ok = renderer.reloadShaders();
                    f64 ms = std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - tCmd0).count();
                    std::printf("%s reload %.1fms\n", ok ? "OK" : "ERR", ms);
                } else if (cmd == "verify") {
                    u32 nFrames = 30u;
                    iss >> nFrames;
                    nFrames = std::clamp(nFrames, 4u, 240u);
                    VerifyGateMetrics vm{};
                    bool ok = renderer.runVerifyGate(scene, camera, settings, nFrames, vm);
                    f64 wallMs = std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - tCmd0).count();
                    std::printf("%s verify fps=%.1f gpu_ms=%.2f mean=%.2f diff=%.3f pct20=%.4f L_curt=%.1f R_curt=%.1f L_col=%.1f wall_ms=%.0f\n",
                        ok ? "OK" : "ERR", vm.fps, vm.avgMs, vm.meanLuma, vm.meanDiff, vm.pctGt20,
                        vm.leftCurtLuma, vm.rightCurtLuma, vm.leftColLuma, wallMs);
                } else if (cmd == "bench") {
                    u32 nFrames = 30u;
                    iss >> nFrames;
                    bool ok = renderer.runRealtimeBenchmark(scene, camera, settings, std::clamp(nFrames, 4u, 240u));
                    f64 wallMs = std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - tCmd0).count();
                    std::printf("%s bench wall_ms=%.0f\n", ok ? "OK" : "ERR", wallMs);
                } else if (cmd == "dlss") {
                    std::string mode;
                    iss >> mode;
                    if (mode == "rr") settings.upscalerMode = UpscalerMode::DLSS_RR;
                    else if (mode == "sr") settings.upscalerMode = UpscalerMode::DLSS_SR;
                    else settings.upscalerMode = UpscalerMode::NativeTSR;
                    renderer.requestDlssReset();
                    std::printf("OK dlss=%s\n", mode.c_str());
                } else if (cmd == "scale") {
                    f32 sc = settings.renderScale;
                    if (iss >> sc) settings.renderScale = std::clamp(sc, 0.50f, 1.0f);
                    std::printf("OK scale=%.2f\n", settings.renderScale);
                } else if (cmd == "scene") {
                    std::string sname;
                    if (iss >> sname) {
                        scene.loadShowcase(parseSceneArg(sname));
                        camera.applySceneDefaults(scene.environment());
                        settings.applySceneEnvironmentFX(scene.environment());
                        settleScenePhysicsIfDynamic(scene, physics, 48);
                        renderer.syncSceneResources(scene);
                        f64 wallMs = std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - tCmd0).count();
                        std::printf("OK scene=%s wall_ms=%.0f\n", sname.c_str(), wallMs);
                    } else {
                        std::printf("ERR missing_scene\n");
                    }
                } else if (cmd == "cam") {
                    std::string pStr, tStr;
                    f32 foc = 0.0f;
                    glm::vec3 p, t;
                    if ((iss >> pStr >> tStr) && parseVec3(pStr, p) && parseVec3(tStr, t)) {
                        f32 useFoc = camera.focalLengthMm;
                        if (iss >> foc && foc > 5.0f) useFoc = foc;
                        camera.applyCameraPreset({"daemon_cam", p, t, useFoc, camera.fStop});
                        camera.updateBasis(width, height);
                        renderer.requestDlssReset();
                        std::printf("OK cam\n");
                    } else {
                        std::printf("ERR bad_cam\n");
                    }
                } else if (cmd == "png") {
                    std::string outP;
                    u32 nSpp = 1u;
                    if (iss >> outP) {
                        iss >> nSpp;
                        bool ok = renderer.renderHeadlessToPNG(scene, camera, settings, std::max(1u, nSpp), outP);
                        std::printf("%s png %s\n", ok ? "OK" : "ERR", outP.c_str());
                    } else {
                        std::printf("ERR missing_path\n");
                    }
                } else if (cmd == "shot") {
                    std::string motion, outP;
                    u32 nFrames = 36u;
                    if (iss >> motion >> nFrames >> outP) {
                        bool ok = renderer.recordRealtimeRaw(scene, camera, settings, std::max(1u, nFrames), outP, motion);
                        f64 wallMs = std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - tCmd0).count();
                        std::printf("%s shot %s frames=%u wall_ms=%.0f -> %s\n", ok ? "OK" : "ERR", motion.c_str(), nFrames, wallMs, outP.c_str());
                    } else {
                        std::printf("ERR usage_shot_<motion>_<frames>_<outPath>\n");
                    }
                } else if (cmd == "spawn") {
                    std::string slugOrPath, posStr;
                    glm::vec3 pos(0.0f);
                    f32 yawDeg = 0.0f, sc = 1.0f;
                    if ((iss >> slugOrPath >> posStr) && parseVec3(posStr, pos)) {
                        iss >> yawDeg;
                        iss >> sc;
                        int catIdx = Scene::findCatalogAssetBySlug(slugOrPath);
                        int grpIdx = (catIdx >= 0)
                            ? scene.spawnCatalogAsset(catIdx, pos, yawDeg, sc)
                            : scene.spawnCustomGltfAsset(slugOrPath, pos, yawDeg, sc, true);
                        if (grpIdx >= 0) {
                            renderer.syncSceneResources(scene);
                            renderer.requestDlssReset();
                            std::printf("OK spawn idx=%d label=\"%s\"\n", grpIdx, scene.placedAssets()[grpIdx].label.c_str());
                        } else {
                            std::printf("ERR spawn_failed %s\n", slugOrPath.c_str());
                        }
                    } else {
                        std::printf("ERR usage_spawn_<slug_or_path>_<x,y,z>_[yawDeg]_[scale]\n");
                    }
                } else if (cmd == "clear_placed") {
                    scene.clearPlacedAssets();
                    renderer.requestDlssReset();
                    std::printf("OK clear_placed\n");
                } else if (cmd == "weather") {
                    f32 rain = 0.0f, wet = 0.0f, pud = 0.0f, caus = 0.5f;
                    if (iss >> rain >> wet >> pud) {
                        iss >> caus;
                        settings.rainIntensity = std::clamp(rain, 0.0f, 1.0f);
                        settings.rainWetness = std::clamp(wet, 0.0f, 1.0f);
                        settings.puddleCoverage = std::clamp(pud, 0.0f, 1.0f);
                        settings.waterCausticsStrength = std::clamp(caus, 0.0f, 1.0f);
                        std::printf("OK weather rain=%.2f wet=%.2f pud=%.2f caus=%.2f\n",
                            settings.rainIntensity, settings.rainWetness, settings.puddleCoverage, settings.waterCausticsStrength);
                    } else {
                        std::printf("ERR usage_weather_<rain>_<wet>_<puddles>_[caustics]\n");
                    }
                } else {
                    std::printf("ERR unknown_cmd %s\n", cmd.c_str());
                }
                std::fflush(stdout);
            }
            renderer.shutdown();
            return 0;
        }

        const bool needDlss = !forceReference && ((settings.upscalerMode != UpscalerMode::NativeTSR) || settings.dlssFrameGenEnabled);

        if (benchmark) {
            settleScenePhysicsIfDynamic(scene, physics, 48);
            Renderer renderer;
            if (!renderer.init(nullptr, width, height, true, needDlss)) {
                AETHER_ERROR("Main", "Benchmark renderer initialization failed.");
                return 1;
            }
            bool ok = renderer.runRealtimeBenchmark(scene, camera, settings, benchFrames);
            renderer.shutdown();
            return ok ? 0 : 1;
        }

        if (!recordRawPath.empty()) {
            settleScenePhysicsIfDynamic(scene, physics, 48);
            Renderer renderer;
            if (!renderer.init(nullptr, width, height, true, needDlss)) {
                AETHER_ERROR("Main", "Video recording renderer initialization failed.");
                return 1;
            }
            bool ok = renderer.recordRealtimeRaw(scene, camera, settings, benchFrames, recordRawPath, camMotionMode, courseConfigPath);
            renderer.shutdown();
            return ok ? 0 : 1;
        }

        if (headless) {
            // Settle XPBD cloth gracefully for 1.2s so drapes look natural before static capture
            settleScenePhysicsIfDynamic(scene, physics, 72);
            if (shootDemo) {
                struct ShotSpec { glm::vec3 dir; f32 speed; f32 rad; u32 mat; };
                camera.updateBasis(width, height);
                glm::vec3 fwd = camera.forward();
                glm::vec3 rgt = camera.right();
                glm::vec3 upv = camera.up();
                u32 mGlass = scene.glassBallMaterialId();
                u32 mGold = scene.goldBallMaterialId();
                u32 mEmissive = scene.emissiveBallMaterialId();
                std::vector<ShotSpec> shots = {
                    {glm::normalize(fwd - rgt * 0.28f + upv * 0.04f), 14.0f, 0.28f, mEmissive},
                    {glm::normalize(fwd + rgt * 0.26f + upv * 0.05f), 15.0f, 0.28f, mGold},
                    {glm::normalize(fwd - rgt * 0.08f + upv * 0.02f), 12.5f, 0.30f, mGlass},
                    {glm::normalize(fwd + rgt * 0.10f + upv * 0.06f), 13.5f, 0.27f, mEmissive},
                    {glm::normalize(fwd - rgt * 0.18f + upv * 0.12f), 16.0f, 0.25f, mGold},
                    {glm::normalize(fwd + rgt * 0.18f - upv * 0.02f), 11.0f, 0.29f, mGlass},
                    {glm::normalize(fwd + upv * 0.08f),               10.0f, 0.30f, mEmissive},
                };
                std::vector<Entity> balls;
                for (const auto& s : shots) {
                    glm::vec3 pos = camera.position + s.dir * 2.2f + glm::vec3(0.0f, -0.15f, 0.0f);
                    balls.push_back(scene.spawnPhysicsSphere(pos, s.dir * s.speed + glm::vec3(0.0f, 1.5f, 0.0f), s.rad, s.mat, 2.2f));
                }
                for (int f = 0; f < 95; ++f) {
                    physics.step(scene, 1.0f / 60.0f, 1.2f + static_cast<f32>(f) / 60.0f);
                }
                scene.rebuildEmissiveLights();
                for (std::size_t bi = 0; bi < balls.size(); ++bi) {
                    const auto& tf = scene.registry().get<Transform>(balls[bi]);
                    const auto& rb = scene.registry().get<RigidBody>(balls[bi]);
                    AETHER_INFO("ShootDemo", "Ball %zu final pos=(%.2f, %.2f, %.2f) vel=(%.2f, %.2f, %.2f)",
                                bi, tf.position.x, tf.position.y, tf.position.z, rb.velocity.x, rb.velocity.y, rb.velocity.z);
                }
            }
            Renderer renderer;
            if (!renderer.init(nullptr, width, height, true, false)) {
                AETHER_ERROR("Main", "Headless renderer initialization failed.");
                return 1;
            }
            bool ok = renderer.renderHeadlessToPNG(scene, camera, settings, samples, renderFramePath);
            renderer.shutdown();
            return ok ? 0 : 1;
        }
        return 0;
    }

    // Interactive Windowed Mode: open Vulkan window immediately with animated loading splash
    setLogFile("cybrvybe_engine.log");
    if (!glfwInit()) {
        AETHER_ERROR("Main", "glfwInit failed");
        showGuiError("Failed to initialize GLFW windowing system.");
        return 1;
    }
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    GLFWwindow* window = glfwCreateWindow(static_cast<int>(width), static_cast<int>(height),
                                          "CYBRVYBE Engine // Vulkan 1.3 Real-Time Path Tracing", nullptr, nullptr);
    if (!window) {
        AETHER_ERROR("Main", "glfwCreateWindow failed");
        showGuiError("Failed to create Vulkan application window.");
        glfwTerminate();
        return 1;
    }

    {
        std::filesystem::path iconPath = "assets/aether_icon.png";
        if (!std::filesystem::exists(iconPath)) {
            iconPath = std::filesystem::path(AETHER_SHADER_DIR).parent_path() / "assets/aether_icon.png";
        }
        int iw = 0, ih = 0, ic = 0;
        if (stbi_uc* ipx = stbi_load(iconPath.string().c_str(), &iw, &ih, &ic, 4)) {
            GLFWimage gImg{iw, ih, ipx};
            glfwSetWindowIcon(window, 1, &gImg);
            stbi_image_free(ipx);
        }
    }

    Renderer renderer;
    if (!renderer.init(window, width, height, false)) {
        AETHER_ERROR("Main", "Renderer Vulkan initialization failed.");
        showGuiError("Failed to initialize Vulkan 1.3 ray-tracing renderer.\nCheck cybrvybe_engine.log for details.");
        glfwDestroyWindow(window);
        glfwTerminate();
        return 1;
    }

    const std::string initialTitle = (!gltfPath.empty() && !sceneExplicit)
        ? std::filesystem::path(gltfPath).filename().string()
        : showcaseTitle(sceneId);
    loadSceneAsyncWithSplash(window, renderer, scene, initialTitle, [&]() {
        populateScene();
        settleScenePhysicsIfDynamic(scene, physics, 64);
    });

    if (glfwWindowShouldClose(window)) {
        renderer.shutdown();
        glfwDestroyWindow(window);
        glfwTerminate();
        return 0;
    }

    finalizeSceneCameraAndScale();
    if (initialCamPreset >= 0 && initialCamPreset < static_cast<int>(scene.environment().cameraPresets.size())) {
        camera.applyCameraPreset(scene.environment().cameraPresets[initialCamPreset]);
    }
    if (!forceReference) {
        settings.applyInteractiveRealtimePreset(renderer.isDlssRRAvailable(), renderer.isDlssSRAvailable(), renderer.isDlssFGAvailable());
        if (!neutralGltf) {
            settings.applySceneEnvironmentFX(scene.environment());
        }
        if (!qualityPresetArg.empty()) {
            if (qualityPresetArg == "ultra")       settings.applyQualityPreset(QualityPreset::Ultra);
            else if (qualityPresetArg == "high")   settings.applyQualityPreset(QualityPreset::High);
            else if (qualityPresetArg == "medium") settings.applyQualityPreset(QualityPreset::Medium);
            else if (qualityPresetArg == "low")    settings.applyQualityPreset(QualityPreset::Low);
        }
        if (!dlssArg.empty()) {
            if (dlssArg == "sr" || dlssArg == "dlss" || dlssArg == "on") settings.upscalerMode = UpscalerMode::DLSS_SR;
            else if (dlssArg == "rr" || dlssArg == "dlss-rr" || dlssArg == "dlssd") settings.upscalerMode = UpscalerMode::DLSS_RR;
            else settings.upscalerMode = UpscalerMode::NativeTSR;
        }
        if (dlssFgOverride >= 0) {
            settings.dlssFrameGenEnabled = (dlssFgOverride == 1);
        }
        if (disableReflex) {
            settings.reflexEnabled = false;
            settings.reflexBoost = false;
        }
        if (maxFpsOverride > 0u) {
            settings.maxFps = maxFpsOverride;
        }
        if (drsTargetFps > 0.0f) {
            settings.dynamicResEnabled = true;
            settings.targetFps = drsTargetFps;
        }
        if (renderScaleOverride > 0.0f) {
            settings.renderScale = renderScaleOverride;
        }
        if (forceFlashlight) {
            settings.flashlightEnabled = true;
        }
        if (!neutralGltf) {
            settings.applySceneEnvironmentFX(scene.environment());
        }
        if (fogDensityOverride >= 0.0f) {
            settings.volumetricEnabled = (fogDensityOverride > 0.001f);
        }
        if (debugViewOverride >= 0) {
            settings.debugView = static_cast<DebugViewMode>(debugViewOverride);
        }
        if (forceGameFx) {
            settings.applyGameEffectsPreset();
        }
    }
    camera.autoExposure = forceGameFx;
    renderer.resetCacheAndExposure(camera.computeManualEV100());

    GameplayController controller;
    SceneModifiers modifiers;
    modifiers.onSceneLoaded(scene, physics);
    StudioUI ui;
    Clock clock;
    f32 totalTime = 0.0f;
    u32 screenshotCounter = 1;
    u32 interactiveFramesRendered = 0;
    std::size_t activeTourIdx = 0;
    u32 tourStopFrames = 0;
    bool tourPendingSwitch = false;
    bool tourPendingPreset = false;

    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();
        int fbW = 0, fbH = 0;
        glfwGetFramebufferSize(window, &fbW, &fbH);
        if (fbW < 16 || fbH < 16) {
            glfwWaitEventsTimeout(0.05);
            continue;
        }
        renderer.beginInteractiveFrame(settings);
        f32 dt = clock.tick();
        totalTime += dt;

        if (static_cast<u32>(fbW) != renderer.width() || static_cast<u32>(fbH) != renderer.height()) {
            renderer.resize(static_cast<u32>(fbW), static_cast<u32>(fbH));
        }

        EngineActions actions{};
        ImGui_ImplVulkan_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();
        ui.draw(scene, camera, physics, renderer, settings, controller, modifiers, clock.fps(), actions);
        ImGui::Render();

        controller.update(window, camera, scene, physics, dt, actions);
        bool modifiersActive = modifiers.update(scene, camera, physics, settings, dt, actions);

        if (!tourStops.empty() && activeTourIdx < tourStops.size()) {
            if (tourPendingSwitch) {
                tourPendingSwitch = false;
                actions.switchScene = true;
                actions.targetScene = tourStops[activeTourIdx].scene;
                tourPendingPreset = (tourStops[activeTourIdx].presetIdx >= 0);
            } else if (tourPendingPreset) {
                tourPendingPreset = false;
                actions.applyPresetIdx = tourStops[activeTourIdx].presetIdx;
            } else if (std::abs(studioTourOrbitDeg) > 1e-3f && tourStopFrames >= 4u) {
                // Drive active interactive Orbit motion every frame (simulating user mouse-drag orbit + pitch)
                f32 activeMotionFrames = static_cast<f32>(std::max(1u, studioTourFrames - 4u));
                f32 yawStep = studioTourOrbitDeg / activeMotionFrames;
                f32 pitchStep = 0.18f * yawStep * std::cos(0.25f * static_cast<f32>(tourStopFrames));
                camera.targetOrbitYawDeg += yawStep;
                camera.targetOrbitPitchDeg = std::clamp(camera.targetOrbitPitchDeg + pitchStep, -75.0f, 75.0f);
                camera.markMoved();
                camera.stepOrbitDamping(std::max(dt, 1.0f / 60.0f));
            }
        }

        if (actions.setRenderMode >= 0) {
            if (actions.setRenderMode == 1) {
                UpscalerMode prevUp = settings.upscalerMode;
                bool prevFg = settings.dlssFrameGenEnabled;
                settings.applyInteractiveRealtimePreset(renderer.isDlssRRAvailable(), renderer.isDlssSRAvailable(), renderer.isDlssFGAvailable());
                settings.upscalerMode = prevUp;
                settings.dlssFrameGenEnabled = prevFg || (dlssFgOverride == 1);
                if (dlssFgOverride == 0) settings.dlssFrameGenEnabled = false;
                if (renderScaleOverride > 0.0f) settings.renderScale = renderScaleOverride;
            } else {
                settings.applyUnbiasedReferencePreset();
            }
            camera.autoExposure = false;
            renderer.resetCacheAndExposure(camera.computeManualEV100());
        }
        if (actions.setUpscalerMode >= 0) {
            if (actions.setUpscalerMode == 2 && renderer.isDlssRRAvailable()) settings.upscalerMode = UpscalerMode::DLSS_RR;
            else if (actions.setUpscalerMode == 1 && renderer.isDlssSRAvailable()) settings.upscalerMode = UpscalerMode::DLSS_SR;
            else settings.upscalerMode = UpscalerMode::NativeTSR;
            renderer.resetCacheAndExposure(camera.computeManualEV100());
        }
        if (actions.setFrameGen >= 0) {
            dlssFgOverride = actions.setFrameGen;
            settings.dlssFrameGenEnabled = (actions.setFrameGen == 1) && renderer.isDlssFGAvailable();
            renderer.requestDlssReset();
        }
        if (actions.setDrsEnabled >= 0) {
            settings.dynamicResEnabled = (actions.setDrsEnabled == 1);
            if (!settings.dynamicResEnabled) {
                settings.renderScale = renderer.activeRenderScale();
            }
        }
        if (actions.setTargetFps > 0.0f) {
            settings.targetFps = actions.setTargetFps;
        }
        if (actions.setReflexMode >= 0) {
            settings.reflexEnabled = (actions.setReflexMode > 0);
            settings.reflexBoost = (actions.setReflexMode == 2);
        }
        if (actions.setMaxFps >= 0) {
            settings.maxFps = static_cast<u32>(actions.setMaxFps);
        }
        if (actions.setRenderScale > 0.0f) {
            renderScaleOverride = actions.setRenderScale;
            settings.dynamicResEnabled = false;
            settings.renderScale = actions.setRenderScale;
            renderer.resetCacheAndExposure(camera.computeManualEV100());
        }
        if (actions.exitPlayMode && controller.playMode) {
            if (controller.character.active) scene.setCharacterVisible(controller.character.skeletonId, true);
            controller.exitPlayMode(window, camera);
        }
        if (actions.applyPresetIdx >= 0) {
            const auto& presets = scene.environment().cameraPresets;
            if (actions.applyPresetIdx < static_cast<int>(presets.size())) {
                const glm::vec3 prevPos = camera.position;
                camera.applyCameraPreset(presets[actions.applyPresetIdx]);
                if (glm::distance(prevPos, camera.position) > 3.5f) {
                    renderer.resetCacheAndExposure(camera.computeManualEV100());
                } else {
                    renderer.resetAccumulation();
                    renderer.requestDlssReset();
                }
            }
        }
        if (actions.setCameraMode) {
            camera.setMode(actions.targetCameraMode);
            controller.droneCursorLocked = false;
            glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
        }
        if (actions.togglePlayCharacter) {
            if (controller.playMode) {
                if (controller.character.active) scene.setCharacterVisible(controller.character.skeletonId, true);
                controller.exitPlayMode(window, camera);
            } else {
                controller.enterPlayMode(window, camera, scene, actions);
            }
        }
        if (controller.playMode && controller.character.active && !controller.character.firstPerson) {
            settings.useFlashlightOriginOverride = true;
            settings.flashlightOriginOverride = controller.character.position + glm::vec3(0.0f, 1.32f, 0.0f)
                + camera.forward() * 0.48f + camera.right() * 0.24f;
        } else {
            settings.useFlashlightOriginOverride = false;
        }
        if (actions.toggleFlashlight) {
            settings.flashlightEnabled = !settings.flashlightEnabled;
            renderer.resetAccumulation();
        }
        if (actions.sceneGeometryAdded) {
            renderer.syncSceneResources(scene);
        }
        if (actions.autofocus) {
            PhysicsRayHit hit = physics.raycast(scene, camera.position, camera.forward(), 120.0f, true, nullptr, 0, true);
            if (hit.hit) {
                camera.focusDistance = std::clamp(hit.distance, 0.35f, 40.0f);
                AETHER_INFO("Camera", "Autofocus locked at %.2f m", camera.focusDistance);
            } else {
                camera.focusDistance = std::clamp(glm::length(camera.orbitTarget - camera.position), 0.5f, 40.0f);
            }
            renderer.resetAccumulation();
        }
        if (actions.switchScene) {
            if (controller.playMode) controller.exitPlayMode(window, camera);
            controller.character.reset();
            ShowcaseSceneId target = actions.targetScene;
            loadSceneAsyncWithSplash(window, renderer, scene, showcaseTitle(target), [&]() {
                scene.loadShowcase(target);
                settleScenePhysicsIfDynamic(scene, physics, 64);
            });
            if (glfwWindowShouldClose(window)) break;
            camera.applySceneDefaults(scene.environment());
            settings.applySceneEnvironmentFX(scene.environment());
            modifiers.onSceneLoaded(scene, physics);
            camera.autoExposure = false;
            if (settings.restirDIEnabled) {
                UpscalerMode prevUpscaler = settings.upscalerMode;
                bool prevFg = settings.dlssFrameGenEnabled;
                bool prevDrs = settings.dynamicResEnabled;
                f32 prevTargetFps = settings.targetFps;
                bool prevReflex = settings.reflexEnabled;
                bool prevReflexBoost = settings.reflexBoost;
                u32 prevMaxFps = settings.maxFps;
                settings.applyInteractiveRealtimePreset(renderer.isDlssRRAvailable(), renderer.isDlssSRAvailable(), renderer.isDlssFGAvailable());
                settings.applySceneEnvironmentFX(scene.environment());
                settings.upscalerMode = prevUpscaler;
                settings.dlssFrameGenEnabled = prevFg;
                settings.dynamicResEnabled = prevDrs;
                settings.targetFps = prevTargetFps;
                settings.reflexEnabled = prevReflex;
                settings.reflexBoost = prevReflexBoost;
                settings.maxFps = prevMaxFps;
                if (renderScaleOverride > 0.0f) settings.renderScale = renderScaleOverride;
            } else {
                settings.applyUnbiasedReferencePreset();
            }
            renderer.resetCacheAndExposure(camera.computeManualEV100());
            continue;
        }
        if (actions.resetScene) {
            if (controller.playMode) controller.exitPlayMode(window, camera);
            controller.character.reset();
            ShowcaseSceneId current = scene.activeShowcase();
            loadSceneAsyncWithSplash(window, renderer, scene, showcaseTitle(current), [&]() {
                scene.loadShowcase(current);
                settleScenePhysicsIfDynamic(scene, physics, 64);
            });
            if (glfwWindowShouldClose(window)) break;
            camera.applySceneDefaults(scene.environment());
            settings.applySceneEnvironmentFX(scene.environment());
            modifiers.onSceneLoaded(scene, physics);
            renderer.resetCacheAndExposure(camera.computeManualEV100());
            continue;
        }
        if (actions.reloadShaders) {
            renderer.reloadShaders();
        }
        if (actions.sceneMutated) {
            renderer.resetAccumulation();
        }

        scene.setRuntimeRainIntensity(settings.rainIntensity);
        bool physChanged = physics.step(scene, dt, totalTime);
        scene.stepDynamicEffects(totalTime, dt);
        bool anyDynamicMotion = physChanged || modifiersActive
                             || !scene.fireProjectiles().empty() || !scene.fireForces().empty() || !scene.heroDroplets().empty();
        if (controller.character.active && controller.character.isRagdollRunning()) {
            controller.character.postPhysicsUpdate(scene, physics, camera, dt);
            anyDynamicMotion = true;
        }
        if (scene.stepAnimations(dt)) {
            anyDynamicMotion = true;
        }
        camera.updateBasis(renderer.width(), renderer.height());

        renderer.renderInteractiveFrame(scene, camera, settings, totalTime, dt, anyDynamicMotion, [](VkCommandBuffer cmd) {
            ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cmd);
        });

        if (actions.captureScreenshot) {
            std::error_code ec;
            std::filesystem::create_directories("renders", ec);
            std::string path = "renders/capture_" + std::to_string(screenshotCounter++) + ".png";
            renderer.captureOutputPNG(path);
        }
        ++interactiveFramesRendered;
        if (!tourStops.empty() && activeTourIdx < tourStops.size() && !tourPendingSwitch && !tourPendingPreset) {
            ++tourStopFrames;
            if (studioTourMotionPair && studioTourFrames >= 3u && tourStopFrames == studioTourFrames - 1u) {
                std::error_code ec;
                std::filesystem::path pOut(tourStops[activeTourIdx].outPath);
                if (!pOut.parent_path().empty()) std::filesystem::create_directories(pOut.parent_path(), ec);
                std::filesystem::path prevOut = pOut.parent_path() / (pOut.stem().string() + "_prev" + pOut.extension().string());
                renderer.captureOutputPNG(prevOut.string());
            }
            if (tourStopFrames >= studioTourFrames) {
                std::error_code ec;
                auto parentDir = std::filesystem::path(tourStops[activeTourIdx].outPath).parent_path();
                if (!parentDir.empty()) std::filesystem::create_directories(parentDir, ec);
                renderer.captureOutputPNG(tourStops[activeTourIdx].outPath);
                AETHER_INFO("StudioTour", "Captured stop %zu/%zu (%s, preset=%d) after %u interactive frames (%.1f FPS) -> %s",
                    activeTourIdx + 1, tourStops.size(), showcaseTitle(tourStops[activeTourIdx].scene),
                    tourStops[activeTourIdx].presetIdx, tourStopFrames, clock.fps(), tourStops[activeTourIdx].outPath.c_str());
                ++activeTourIdx;
                tourStopFrames = 0;
                if (activeTourIdx >= tourStops.size()) {
                    glfwSetWindowShouldClose(window, GLFW_TRUE);
                } else if (tourStops[activeTourIdx].scene != tourStops[activeTourIdx - 1].scene) {
                    tourPendingSwitch = true;
                } else if (tourStops[activeTourIdx].presetIdx >= 0) {
                    tourPendingPreset = true;
                }
            }
        }
        if (exitAfterFrames > 0u && interactiveFramesRendered >= exitAfterFrames) {
            if (!captureOnExitPath.empty()) {
                std::error_code ec;
                auto parentDir = std::filesystem::path(captureOnExitPath).parent_path();
                if (!parentDir.empty()) std::filesystem::create_directories(parentDir, ec);
                renderer.captureOutputPNG(captureOnExitPath);
            }
            AETHER_INFO("Main", "Completed %u interactive Studio frames (%.1f FPS); shutting down cleanly.",
                interactiveFramesRendered, clock.fps());
            glfwSetWindowShouldClose(window, GLFW_TRUE);
        }
    }

    renderer.shutdown();
    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}

} // namespace aether
