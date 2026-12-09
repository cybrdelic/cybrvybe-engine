#include "scene/scene.hpp"
#include "scene/gltf_loader.hpp"
#include "core/log.hpp"

#include <cmath>
#include <filesystem>
#include <glm/gtc/constants.hpp>
#include <glm/gtx/quaternion.hpp>

namespace aether {

void Scene::buildCourtyard() {
    // Golden-hour sun diagonally cutting across pergola slats & columns (SI lux scale)
    m_env.sunDir = glm::normalize(glm::vec3(-0.60f, 0.56f, 0.57f));
    m_env.sunIntensity = 95000.0f;
    m_env.sunColor = glm::vec3(1.0f, 0.87f, 0.68f);
    m_env.skyTurbidity = 2.6f;
    m_env.skyExposure = 1.25f;
    m_env.fogDensity = 0.007f;
    m_env.fogHeightFalloff = 0.065f;
    m_env.godRayStrength = 0.85f;
    m_env.hgG = 0.76f;
    m_env.exposureEV100 = 13.75f;

    m_env.defaultCamPos = glm::vec3(0.0f, 2.45f, 9.0f);
    m_env.defaultOrbitTarget = glm::vec3(0.0f, 1.35f, -0.3f);
    m_env.defaultYawDeg = -90.0f;
    m_env.defaultPitchDeg = -7.5f;
    m_env.defaultFocalMm = 36.0f;
    m_env.defaultFStop = 10.5f;
    m_env.defaultShutterInv = 125.0f;
    m_env.defaultISO = 100.0f;
    m_env.defaultExpComp = 0.0f;
    m_env.defaultFocusDist = 9.3f;

    // Materials
    u32 travertineMat = addMaterial(materials::makeMatte("TravertineMarble", {0.72f, 0.65f, 0.54f}, 0.30f, ProceduralMaterialType::TravertineMarble, 0.55f));
    u32 warmStoneMat  = addMaterial(materials::makeMatte("LimestoneWall", {0.64f, 0.57f, 0.47f}, 0.52f, ProceduralMaterialType::TravertineMarble, 0.42f));
    u32 darkSlateMat  = addMaterial(materials::makeMatte("DarkBasaltPool", {0.07f, 0.08f, 0.095f}, 0.25f, ProceduralMaterialType::ArchitecturalConcrete, 1.2f));
    u32 concreteMat   = addMaterial(materials::makeMatte("ArchitecturalConcrete", {0.46f, 0.44f, 0.41f}, 0.76f, ProceduralMaterialType::ArchitecturalConcrete, 0.8f));
    u32 walnutMat     = addMaterial(materials::makeClearcoat("WalnutPergolaWood", {0.28f, 0.15f, 0.07f}, 0.36f, 0.5f, 0.10f));
    m_materials[walnutMat].gpu.proceduralType = static_cast<u32>(ProceduralMaterialType::WalnutWood);
    m_materials[walnutMat].gpu.proceduralScale = 1.6f;

    u32 waterMat        = addMaterial(materials::makeWater("ReflectingPoolWater"));
    u32 emeraldGlassMat = addMaterial(materials::makeGlass("EmeraldCrystal", {0.86f, 0.99f, 0.93f}, 0.012f, 1.54f, {0.95f, 0.08f, 0.38f}, 0.025f));
    u32 clearGlassMat   = addMaterial(materials::makeGlass("BorosilicateGoblet", {0.98f, 0.99f, 1.0f}, 0.01f, 1.50f, {0.04f, 0.02f, 0.01f}, 0.02f));
    u32 obsidianCoatMat = addMaterial(materials::makeClearcoat("ObsidianLacquer", {0.03f, 0.032f, 0.04f}, 0.14f, 1.0f, 0.018f));
    u32 alabasterSssMat = addMaterial(materials::makeSubsurface("WarmAlabasterSSS", {0.88f, 0.80f, 0.72f}, {0.98f, 0.44f, 0.18f}, 0.88f, 0.24f));
    u32 velvetMat       = addMaterial(materials::makeVelvet("CrimsonVelvetTapestry", {0.28f, 0.016f, 0.032f}, 0.85f, 0.80f));
    u32 lanternGlowMat  = addMaterial(materials::makeEmissive("WarmLanternCore", {1.0f, 0.56f, 0.18f}, 14000.0f));
    u32 bronzeMat       = addMaterial(materials::makeMetal("AgedBronze", {0.66f, 0.46f, 0.26f}, 0.22f, ProceduralMaterialType::BrushedMetal, 3.0f, 0.25f));

    // Meshes
    u32 floorMesh      = addMesh(procedural::createSubdividedPlane(32.0f, 32.0f, 4, 4, false));
    u32 poolWaterMesh  = addMesh(procedural::createSubdividedPlane(6.8f, 7.6f, 24, 24, false));
    u32 columnMesh     = addMesh(procedural::createFlutedColumn(0.38f, 5.2f, 20, 84, 10));
    u32 beamMesh       = addMesh(procedural::createBeveledBox({6.4f, 0.18f, 0.22f}, 0.025f, 3));
    u32 slatMesh       = addMesh(procedural::createBeveledBox({0.09f, 0.16f, 5.6f}, 0.015f, 2));
    u32 plinthMesh     = addMesh(procedural::createBeveledBox({0.68f, 0.48f, 0.68f}, 0.035f, 4));
    u32 widePlinthMesh = addMesh(procedural::createBeveledBox({1.35f, 0.22f, 1.35f}, 0.03f, 4));
    u32 standMesh      = addMesh(procedural::createSculptureStand(0.38f, 0.26f));
    u32 knotMesh       = addMesh(procedural::createTorusKnot(2, 3, 0.56f, 0.20f, 0.11f, 192, 32));
    u32 chaliceMesh    = addMesh(procedural::createLatheChalice(64));
    u32 archMesh       = addMesh(procedural::createArchway(5.6f, 5.4f, 0.65f, 0.72f, 32));
    u32 heroSphereMesh = addMesh(procedural::createUVSphere(0.48f, 64, 40));
    u32 lanternBulbMesh= addMesh(procedural::createUVSphere(0.15f, 12, 8)); // compact 192-tri emissive bulb for crisp NEE
    u32 lanternPedMesh = addMesh(procedural::createBeveledBox({0.22f, 0.32f, 0.22f}, 0.02f, 2));
    u32 poolRimXMesh   = addMesh(procedural::createBeveledBox({3.75f, 0.16f, 0.24f}, 0.025f, 3));
    u32 poolRimZMesh   = addMesh(procedural::createBeveledBox({0.24f, 0.16f, 4.05f}, 0.025f, 3));
    u32 curtainRodMesh = addMesh(procedural::createCurtainRod(2.65f, 0.032f));

    // Perimeter enclosure walls framing the rear archway (keeps sky framed cleanly with zero infinite-floor void)
    u32 rearWingWallMesh = addMesh(procedural::createBeveledBox({3.6f, 2.5f, 0.28f}, 0.03f, 2));
    u32 sideWallMesh     = addMesh(procedural::createBeveledBox({0.32f, 2.3f, 7.6f}, 0.03f, 2));
    u32 copingMesh       = addMesh(procedural::createBeveledBox({3.65f, 0.08f, 0.34f}, 0.02f, 2));

    auto placeStatic = [&](u32 mesh, u32 mat, glm::vec3 pos, glm::vec3 rotDeg = {0,0,0}, glm::vec3 scl = {1,1,1}) -> Entity {
        Entity e = m_registry.create();
        Transform tf{};
        tf.position = pos;
        tf.rotation = glm::quat(glm::radians(rotDeg));
        tf.scale = scl;
        m_registry.emplace<Transform>(e, tf);
        m_registry.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
        m_registry.emplace<MeshRenderer>(e, MeshRenderer{mesh, mat, true, true});
        return e;
    };

    // Main travertine courtyard floor + physics plane collider
    {
        Entity floorE = placeStatic(floorMesh, travertineMat, {0.0f, 0.0f, 0.0f});
        Collider col{};
        col.shape = ColliderShape::Plane;
        col.planeNormal = {0.0f, 1.0f, 0.0f};
        col.planeOffset = 0.0f;
        m_registry.emplace<Collider>(floorE, col);
        RigidBody rb{};
        rb.isStatic = true;
        rb.invMass = 0.0f;
        rb.invInertia = glm::vec3(0.0f);
        m_registry.emplace<RigidBody>(floorE, rb);
    }

    // Enclosed Mediterranean perimeter walls + distant garden terrace coping behind archway
    placeStatic(rearWingWallMesh, warmStoneMat, {-6.4f, 2.5f, -6.2f});
    placeStatic(rearWingWallMesh, warmStoneMat, { 6.4f, 2.5f, -6.2f});
    placeStatic(copingMesh, travertineMat, {-6.4f, 5.05f, -6.2f});
    placeStatic(copingMesh, travertineMat, { 6.4f, 5.05f, -6.2f});
    placeStatic(sideWallMesh, warmStoneMat, {-7.2f, 2.3f, 1.2f});
    placeStatic(sideWallMesh, warmStoneMat, { 7.2f, 2.3f, 1.2f});
    // Low distant garden parapet wall visible through archway so floor doesn't cut abruptly into sky
    placeStatic(addMesh(procedural::createBeveledBox({10.0f, 0.65f, 0.35f}, 0.03f, 2)), warmStoneMat, {0.0f, 0.65f, -13.5f});

    // Dark slate reflecting pool basin & water sheet
    placeStatic(addMesh(procedural::createBeveledBox({3.45f, 0.05f, 3.85f}, 0.01f, 2)), darkSlateMat, {0.0f, 0.02f, -0.3f});
    placeStatic(poolWaterMesh, waterMat, {0.0f, 0.14f, -0.3f});
    placeStatic(poolRimXMesh, travertineMat, {0.0f, 0.14f,  3.65f});
    placeStatic(poolRimXMesh, travertineMat, {0.0f, 0.14f, -4.25f});
    placeStatic(poolRimZMesh, travertineMat, {-3.55f, 0.14f, -0.3f});
    placeStatic(poolRimZMesh, travertineMat, { 3.55f, 0.14f, -0.3f});

    // Architectural colonnade flanking the pool
    for (int i = 0; i < 4; ++i) {
        f32 z = 3.8f - static_cast<f32>(i) * 2.8f;
        placeStatic(columnMesh, travertineMat, {-4.8f, 0.0f, z});
        placeStatic(columnMesh, travertineMat, { 4.8f, 0.0f, z});
    }

    // Rear monumental archway framing the sunlit cloudy sky
    placeStatic(archMesh, travertineMat, {0.0f, 0.0f, -6.2f});

    // Pergola beams & walnut timber slats casting dappled sunlight & god-rays
    placeStatic(beamMesh, concreteMat, {0.0f, 5.38f,  3.8f});
    placeStatic(beamMesh, concreteMat, {0.0f, 5.38f, -1.8f});
    placeStatic(beamMesh, concreteMat, {0.0f, 5.38f, -4.6f});
    for (int i = -6; i <= 6; ++i) {
        f32 x = static_cast<f32>(i) * 0.78f;
        placeStatic(slatMesh, walnutMat, {x, 5.66f, -0.4f});
    }

    // Center hero island: travertine base + obsidian plinth + brushed-bronze stand + emerald crystal torus knot
    placeStatic(widePlinthMesh, travertineMat, {0.0f, 0.22f, -0.3f});
    placeStatic(plinthMesh, obsidianCoatMat, {0.0f, 0.90f, -0.3f});
    placeStatic(standMesh, bronzeMat, {0.0f, 1.38f, -0.3f});
    placeStatic(knotMesh, emeraldGlassMat, {0.0f, 1.98f, -0.3f}, {22.0f, 35.0f, 0.0f});

    // Flanking showcase pedestals on left & right
    placeStatic(plinthMesh, travertineMat, {-2.35f, 0.48f, 1.95f});
    placeStatic(heroSphereMesh, m_goldBallMat, {-2.35f, 1.44f, 1.95f});

    placeStatic(plinthMesh, travertineMat, {2.35f, 0.48f, 1.95f});
    placeStatic(heroSphereMesh, alabasterSssMat, {2.35f, 1.44f, 1.95f});

    // Front bevel plinth with crystal chalice
    placeStatic(plinthMesh, travertineMat, {-1.55f, 0.38f, 4.10f}, {0, 18, 0}, {0.72f, 0.8f, 0.72f});
    placeStatic(chaliceMesh, clearGlassMat, {-1.55f, 0.76f, 4.10f});

    // Warm glowing bronze lanterns nicely framed inside the colonnade
    for (int side : {-1, 1}) {
        f32 x = static_cast<f32>(side) * 3.65f;
        for (f32 z : {2.1f, -3.2f}) {
            placeStatic(lanternPedMesh, bronzeMat, {x, 0.32f, z});
            placeStatic(lanternBulbMesh, lanternGlowMat, {x, 0.81f, z});
        }
    }

    // Forged-bronze curtain rod + high-res 28x32 XPBD Crimson Velvet Tapestry
    placeStatic(curtainRodMesh, bronzeMat, {-2.65f, 4.30f, -4.6f});
    createClothBanner({-2.65f, 4.26f, -4.6f}, 2.4f, 2.75f, 28, 32, velvetMat);

    // Interactive foreground physics spheres cleanly inside the frame
    spawnPhysicsSphere({1.15f, 0.35f, 4.05f}, {0.0f, 0.0f, 0.0f}, 0.34f, m_glassBallMat, 2.8f);
    spawnPhysicsSphere({1.95f, 0.35f, 4.15f}, {0.0f, 0.0f, 0.0f}, 0.34f, bronzeMat, 3.2f);
}

void Scene::buildCornell() {
    m_env.sunDir = glm::normalize(glm::vec3(0.2f, 0.8f, 0.3f));
    m_env.sunIntensity = 0.0f;
    m_env.sunColor = glm::vec3(0.9f, 0.94f, 1.0f);
    m_env.skyTurbidity = 2.0f;
    m_env.skyExposure = 0.02f;
    m_env.fogDensity = 0.0f;
    m_env.godRayStrength = 0.0f;
    m_env.exposureEV100 = 8.88f;

    m_env.defaultCamPos = glm::vec3(0.0f, 2.25f, 7.05f);
    m_env.defaultOrbitTarget = glm::vec3(0.0f, 1.85f, -0.2f);
    m_env.defaultYawDeg = -90.0f;
    m_env.defaultPitchDeg = -1.5f;
    m_env.defaultFocalMm = 38.0f;
    m_env.defaultFStop = 4.0f;
    m_env.defaultShutterInv = 60.0f;
    m_env.defaultISO = 200.0f;
    m_env.defaultExpComp = 0.0f;
    m_env.defaultFocusDist = 7.1f;

    u32 whiteWall = addMaterial(materials::makeMatte("CornellWhite", {0.74f, 0.72f, 0.68f}, 0.88f, ProceduralMaterialType::ArchitecturalConcrete, 1.4f));
    u32 redWall   = addMaterial(materials::makeMatte("CornellCrimson", {0.64f, 0.06f, 0.05f}, 0.88f));
    u32 greenWall = addMaterial(materials::makeMatte("CornellEmerald", {0.08f, 0.48f, 0.12f}, 0.88f));
    u32 areaLight = addMaterial(materials::makeEmissive("CeilingPanelLight", {1.0f, 0.92f, 0.80f}, 6800.0f));
    u32 chromeMat = addMaterial(materials::makeMetal("PureChrome", {0.96f, 0.97f, 0.99f}, 0.025f));
    u32 glassMat  = addMaterial(materials::makeGlass("FlintCrystal", {0.96f, 0.99f, 1.0f}, 0.01f, 1.54f, {0.06f, 0.02f, 0.02f}, 0.025f));
    u32 waxSssMat = addMaterial(materials::makeSubsurface("SubsurfaceWax", {0.92f, 0.82f, 0.68f}, {0.98f, 0.36f, 0.14f}, 0.90f, 0.28f));

    u32 wallQuad   = addMesh(procedural::createSubdividedPlane(4.5f, 4.5f, 2, 2, false));
    u32 lightQuad  = addMesh(procedural::createSubdividedPlane(1.75f, 1.75f, 2, 2, false));
    u32 tallBlock  = addMesh(procedural::createBeveledBox({0.62f, 1.35f, 0.62f}, 0.025f, 3));
    u32 prismBlock = addMesh(procedural::createBeveledBox({0.55f, 0.75f, 0.55f}, 0.03f, 4));
    u32 sphereMesh = addMesh(procedural::createUVSphere(0.56f, 64, 40));
    u32 chaliceMesh= addMesh(procedural::createLatheChalice(64));

    auto placeWall = [&](u32 mesh, u32 mat, glm::vec3 pos, glm::vec3 rotDeg) -> Entity {
        Entity e = m_registry.create();
        Transform tf{pos, glm::quat(glm::radians(rotDeg)), {1,1,1}};
        m_registry.emplace<Transform>(e, tf);
        m_registry.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
        m_registry.emplace<MeshRenderer>(e, MeshRenderer{mesh, mat, true, true});
        return e;
    };

    Entity floorE = placeWall(wallQuad, whiteWall, {0, 0, 0}, {0, 0, 0});
    m_registry.emplace<Collider>(floorE, Collider{ColliderShape::Plane, 0.0f, {}, {0,1,0}, 0.0f});
    m_registry.emplace<RigidBody>(floorE, RigidBody{{}, {}, 0.0f, glm::vec3(0.0f), 0.4f, 0.6f, 0.0f, 0.0f, true, false});

    placeWall(wallQuad, whiteWall, {0, 4.5f, 0}, {180, 0, 0});
    placeWall(wallQuad, whiteWall, {0, 2.25f, -2.25f}, {90, 0, 0});
    placeWall(wallQuad, redWall,   {-2.25f, 2.25f, 0}, {0, 0, -90});
    placeWall(wallQuad, greenWall, { 2.25f, 2.25f, 0}, {0, 0,  90});
    placeWall(lightQuad, areaLight, {0, 4.48f, 0}, {180, 0, 0});

    // Tall matte box + mirror chrome orb + crystal prism & chalice + glowing subsurface wax sphere
    placeWall(tallBlock, whiteWall, {-0.88f, 1.35f, -0.75f}, {0, 22, 0});
    placeWall(sphereMesh, chromeMat, {-0.88f, 3.26f, -0.75f}, {0, 0, 0});

    placeWall(prismBlock, glassMat, {0.95f, 0.75f, 0.25f}, {0, -24, 0});
    placeWall(chaliceMesh, glassMat, {0.95f, 1.50f, 0.25f}, {0, 0, 0});

    placeWall(sphereMesh, waxSssMat, {-0.02f, 0.56f, 0.55f}, {0, 0, 0});

    // Cleanly separated physics cubes on front-left floor
    spawnPhysicsBox({-1.52f, 0.26f, 1.32f}, {0.26f, 0.26f, 0.26f}, m_goldBallMat, 2.0f);
    spawnPhysicsBox({-1.52f, 0.78f, 1.32f}, {0.24f, 0.24f, 0.24f}, m_glassBallMat, 2.0f);
}

void Scene::buildCalibration() {
    m_env.sunDir = glm::normalize(glm::vec3(0.45f, 0.62f, 0.64f));
    m_env.sunIntensity = 0.0f;
    m_env.sunColor = glm::vec3(1.0f, 0.96f, 0.92f);
    m_env.skyTurbidity = 2.0f;
    m_env.skyExposure = 0.08f;
    m_env.fogDensity = 0.0f;
    m_env.godRayStrength = 0.0f;
    m_env.exposureEV100 = 7.88f;

    m_env.defaultCamPos = glm::vec3(0.0f, 2.55f, 8.15f);
    m_env.defaultOrbitTarget = glm::vec3(0.0f, 0.72f, 0.0f);
    m_env.defaultYawDeg = -90.0f;
    m_env.defaultPitchDeg = -13.0f;
    m_env.defaultFocalMm = 45.0f;
    m_env.defaultFStop = 2.8f;
    m_env.defaultShutterInv = 60.0f;
    m_env.defaultISO = 200.0f;
    m_env.defaultExpComp = 0.0f;
    m_env.defaultFocusDist = 8.2f;

    // Dark studio cyclorama + 3-point photographic softbox lighting (SI nit scale)
    u32 studioFloorMat = addMaterial(materials::makeMatte("StudioCyclorama", {0.06f, 0.065f, 0.075f}, 0.58f, ProceduralMaterialType::StudioFloor, 1.0f));
    u32 keySoftboxMat  = addMaterial(materials::makeEmissive("KeySoftboxWarm", {1.0f, 0.95f, 0.88f}, 5600.0f));
    u32 rimSoftboxMat  = addMaterial(materials::makeEmissive("RimSoftboxCool", {0.72f, 0.86f, 1.0f}, 4200.0f));
    u32 fillSoftboxMat = addMaterial(materials::makeEmissive("TopFillSoftbox", {0.96f, 0.97f, 1.0f}, 1600.0f));

    u32 backdropMesh   = addMesh(procedural::createCurvedBackdrop(24.0f, 20.0f, 9.0f, 4.0f));
    u32 softboxMesh    = addMesh(procedural::createSubdividedPlane(4.5f, 2.8f, 2, 2, false));
    u32 shaderBallMesh = addMesh(procedural::createShaderBall(0.55f));
    u32 plinthMesh     = addMesh(procedural::createBeveledBox({0.46f, 0.12f, 0.46f}, 0.025f, 3));

    Entity bg = m_registry.create();
    Transform bgTf{};
    m_registry.emplace<Transform>(bg, bgTf);
    m_registry.emplace<PrevTransform>(bg, PrevTransform{glm::mat4(1.0f)});
    m_registry.emplace<MeshRenderer>(bg, MeshRenderer{backdropMesh, studioFloorMat, true, true});
    m_registry.emplace<Collider>(bg, Collider{ColliderShape::Plane, 0.0f, {}, {0,1,0}, 0.0f});
    m_registry.emplace<RigidBody>(bg, RigidBody{{}, {}, 0.0f, glm::vec3(0.0f), 0.4f, 0.6f, 0.0f, 0.0f, true, false});

    auto placeAimedLight = [&](glm::vec3 pos, glm::vec3 target, u32 mat) {
        glm::vec3 dir = glm::normalize(target - pos);
        Entity l = m_registry.create();
        Transform lTf{pos, glm::rotation(glm::vec3(0.0f, 1.0f, 0.0f), dir), {1,1,1}};
        m_registry.emplace<Transform>(l, lTf);
        m_registry.emplace<PrevTransform>(l, PrevTransform{lTf.matrix()});
        m_registry.emplace<MeshRenderer>(l, MeshRenderer{softboxMesh, mat, true, false});
    };

    // 3-point softbox setup aimed cleanly at the Lookdev Orbs (out of camera frustum)
    placeAimedLight({-5.2f, 5.2f,  4.4f}, {0.0f, 0.7f, 0.0f}, keySoftboxMat);
    placeAimedLight({ 6.0f, 5.6f, -2.0f}, {0.0f, 0.7f, 0.0f}, rimSoftboxMat);
    placeAimedLight({ 0.0f, 7.6f,  0.8f}, {0.0f, 0.7f, 0.0f}, fillSoftboxMat);

    // 2x4 Grid of Smooth Parametric Lookdev Orbs
    std::vector<MaterialEntry> swatches = {
        materials::makeMetal("01_MirrorChrome", {0.96f, 0.96f, 0.98f}, 0.028f),
        materials::makeMetal("02_BrushedGold", {0.95f, 0.76f, 0.35f}, 0.16f, ProceduralMaterialType::BrushedMetal, 4.0f, 0.45f),
        materials::makeGlass("03_SapphireGlass", {0.88f, 0.95f, 1.0f}, 0.012f, 1.62f, {0.55f, 0.18f, 0.04f}, 0.025f),
        materials::makeClearcoat("04_CarPaintCrimson", {0.58f, 0.025f, 0.045f}, 0.25f, 1.0f, 0.018f),
        materials::makeSubsurface("05_JadeSSS", {0.18f, 0.65f, 0.44f}, {0.14f, 0.85f, 0.42f}, 0.88f, 0.24f),
        materials::makeVelvet("06_RoyalVelvet", {0.10f, 0.14f, 0.54f}, 0.90f, 0.80f),
        materials::makeMatte("07_Travertine", {0.82f, 0.76f, 0.66f}, 0.30f, ProceduralMaterialType::TravertineMarble, 0.9f),
        materials::makeClearcoat("08_WalnutWood", {0.42f, 0.22f, 0.10f}, 0.34f, 0.80f, 0.035f)
    };
    swatches[7].gpu.proceduralType = static_cast<u32>(ProceduralMaterialType::WalnutWood);
    swatches[7].gpu.proceduralScale = 2.0f;

    for (u32 i = 0; i < swatches.size(); ++i) {
        u32 row = i / 4;
        u32 col = i % 4;
        f32 x = (static_cast<f32>(col) - 1.5f) * 1.82f;
        f32 z = (static_cast<f32>(row) - 0.5f) * 2.15f;

        u32 matId = addMaterial(std::move(swatches[i]));

        Entity p = m_registry.create();
        Transform pTf{{x, 0.12f, z}, glm::quat(1,0,0,0), {1,1,1}};
        m_registry.emplace<Transform>(p, pTf);
        m_registry.emplace<PrevTransform>(p, PrevTransform{pTf.matrix()});
        m_registry.emplace<MeshRenderer>(p, MeshRenderer{plinthMesh, studioFloorMat, true, true});

        Entity ball = m_registry.create();
        Transform bTf{{x, 0.724f, z}, glm::quat(glm::radians(glm::vec3(0.0f, -15.0f, 0.0f))), {1,1,1}};
        m_registry.emplace<Transform>(ball, bTf);
        m_registry.emplace<PrevTransform>(ball, PrevTransform{bTf.matrix()});
        m_registry.emplace<MeshRenderer>(ball, MeshRenderer{shaderBallMesh, matId, true, true});
    }
}

void Scene::buildSponza(bool withCurtains, bool withIvy, bool ivyCamera) {
    // Authentic Intel Sponza glTF SUN angle & sky settings calibrated to official renders
    m_env.defaultRenderScale = 0.84f;
    m_env.envMapPath.clear();
    m_env.envMapIntensity = 1.0f;
    m_env.envMapRotationDeg = 0.0f;
    m_env.sunDir = ivyCamera
        ? glm::normalize(glm::vec3(0.16f, 0.96f, -0.22f))
        : glm::normalize(glm::vec3(-0.551f, 0.828f, -0.105f));
    m_env.sunIntensity = ivyCamera ? 58000.0f : 34000.0f;
    m_env.sunColor = ivyCamera ? glm::vec3(1.0f, 0.92f, 0.80f) : glm::vec3(1.0f, 0.97f, 0.94f);
    m_env.skyTurbidity = ivyCamera ? 3.55f : 3.95f;
    m_env.skyExposure = ivyCamera ? 2.05f : 5.45f;
    m_env.fogDensity = 0.002f;
    m_env.fogHeightFalloff = 0.06f;
    m_env.godRayStrength = 0.45f;
    m_env.hgG = 0.74f;
    m_env.exposureEV100 = ivyCamera ? 10.82f : (withCurtains ? 8.00f : 8.15f);

    if (ivyCamera) {
        m_env.defaultCamPos = glm::vec3(-1.65f, 18.73f, -3.30f);
        m_env.defaultYawDeg = 140.47f;
        m_env.defaultPitchDeg = -39.15f;
        f32 ry = glm::radians(m_env.defaultYawDeg);
        f32 rp = glm::radians(m_env.defaultPitchDeg);
        glm::vec3 fwd(std::cos(ry) * std::cos(rp), std::sin(rp), std::sin(ry) * std::cos(rp));
        m_env.defaultOrbitTarget = m_env.defaultCamPos + fwd * 9.5f;
        m_env.defaultFocalMm = 40.3f;
        m_env.defaultFStop = 4.35f;
        m_env.defaultFocusDist = 9.5f;
    } else {
        // Exact Intel glTF PhysCamera001 alignment
        m_env.defaultCamPos = glm::vec3(-8.80743f, 1.59222f, -0.85826f);
        m_env.defaultYawDeg = 10.6914f;
        m_env.defaultPitchDeg = 11.2046f;
        f32 ry = glm::radians(m_env.defaultYawDeg);
        f32 rp = glm::radians(m_env.defaultPitchDeg);
        glm::vec3 fwd(std::cos(ry) * std::cos(rp), std::sin(rp), std::sin(ry) * std::cos(rp));
        m_env.defaultOrbitTarget = m_env.defaultCamPos + fwd * 11.8f;
        m_env.defaultFocalMm = 21.4223f;
        m_env.defaultFStop = withCurtains ? 2.22f : 2.38f;
        m_env.defaultFocusDist = 11.8f;
    }
    m_env.defaultShutterInv = ivyCamera ? 96.0f : (withCurtains ? 52.0f : 50.0f);
    m_env.defaultISO = 100.0f;
    m_env.defaultExpComp = 0.0f;

    namespace fs = std::filesystem;
    std::vector<fs::path> mainCandidates = {
        "assets/intel_sponza/NewSponza_Main_glTF_003.gltf",
        "../assets/intel_sponza/NewSponza_Main_glTF_003.gltf",
        fs::path(AETHER_SHADER_DIR).parent_path() / "assets/intel_sponza/NewSponza_Main_glTF_003.gltf",
        "assets/sponza/Sponza.gltf",
        "../assets/sponza/Sponza.gltf",
        fs::path(AETHER_SHADER_DIR).parent_path() / "assets/sponza/Sponza.gltf"
    };

    fs::path foundMain;
    for (const auto& p : mainCandidates) {
        if (fs::exists(p)) {
            foundMain = p;
            break;
        }
    }

    if (foundMain.empty() || !loadGltfScene(foundMain.string(), *this, {0.0f, 0.0f, 0.0f}, 1.0f)) {
        AETHER_ERROR("Scene", "Intel 2022 Sponza glTF asset not found in assets/intel_sponza/ or assets/sponza/.");
    } else {
        if (withCurtains) {
            fs::path curtainsPath = foundMain.parent_path() / "NewSponza_Curtains_glTF.gltf";
            if (fs::exists(curtainsPath)) {
                loadGltfScene(curtainsPath.string(), *this, {0.0f, 0.0f, 0.0f}, 1.0f);
            }
        }
        if (withIvy) {
            fs::path ivyPath = foundMain.parent_path() / "NewSponza_IvyGrowth_glTF.gltf";
            if (!fs::exists(ivyPath)) {
                for (const auto& entry : fs::directory_iterator(foundMain.parent_path())) {
                    if (entry.path().extension() == ".gltf") {
                        std::string fn = entry.path().filename().string();
                        if (fn.find("Ivy") != std::string::npos || fn.find("ivy") != std::string::npos) {
                            ivyPath = entry.path();
                            break;
                        }
                    }
                }
            }
            if (fs::exists(ivyPath)) {
                loadGltfScene(ivyPath.string(), *this, {0.0f, 0.0f, 0.0f}, 1.0f);
            }
        }
    }

    // Dark matte exterior backstop behind the far-east wooden doorway (seals 1-px sky gap cleanly for both camera & sun shadow rays)
    {
        u32 blockerMesh = addMesh(procedural::createBox({0.20f, 2.80f, 2.80f}));
        u32 blockerMat = addMaterial(materials::makeMatte("SponzaDoorBlocker", {0.10f, 0.09f, 0.085f}, 0.96f));
        Entity blocker = m_registry.create();
        Transform btf{};
        btf.position = glm::vec3(19.85f, 1.80f, 0.03f);
        m_registry.emplace<Transform>(blocker, btf);
        m_registry.emplace<PrevTransform>(blocker, PrevTransform{btf.matrix()});
        m_registry.emplace<MeshRenderer>(blocker, MeshRenderer{blockerMesh, blockerMat, true, true});
    }

    // Camera location presets for quick navigation
    m_env.cameraPresets = {
        {"Courtyard Hero",    m_env.defaultCamPos, m_env.defaultOrbitTarget, m_env.defaultFocalMm, m_env.defaultFStop},
        {"2nd-Floor Balcony", { 4.2f, 6.85f, -5.05f}, {-3.5f, 6.50f, -5.05f}, 24.0f, 4.0f},
        {"Balcony Overlook",  { 5.0f, 6.90f, -3.55f}, {-2.0f, 2.20f,  2.20f}, 24.0f, 4.0f},
        {"Ivy & Lion Relief", {-1.65f, 18.73f, -3.30f}, {-6.8f, 12.2f, 1.5f}, 38.0f, 4.5f},
        {"Curtains Close-Up", {-3.2f, 2.15f, -0.40f}, { 2.8f, 2.40f,  3.20f}, 32.0f, 2.8f},
    };

    // Physics floor plane collider at y = 0 so Play projectiles bounce across Sponza's marble courtyard
    {
        Entity physFloor = m_registry.create();
        Transform tf{};
        m_registry.emplace<Transform>(physFloor, tf);
        Collider col{};
        col.shape = ColliderShape::Plane;
        col.planeNormal = {0.0f, 1.0f, 0.0f};
        col.planeOffset = 0.0f;
        m_registry.emplace<Collider>(physFloor, col);
        RigidBody rb{};
        rb.isStatic = true;
        rb.invMass = 0.0f;
        rb.invInertia = glm::vec3(0.0f);
        m_registry.emplace<RigidBody>(physFloor, rb);
    }
}

void Scene::buildJungleRuins() {
    // Official Intel kloppenheim_06_puresky HDRI dome (elevated morning sun clearing right canopy onto pyramid tiers)
    m_env.defaultRenderScale = 0.86f;
    m_env.envMapPath = "assets/intel_jungle_ruins/USD/kloppenheim_06_puresky_8k.hdr";
    m_env.envMapIntensity = 12000.0f;
    m_env.envMapRotationDeg = -55.0f;
    m_env.sunDir = glm::normalize(glm::vec3(0.86f, 0.25f, 0.26f));
    m_env.sunIntensity = 520000.0f;
    m_env.sunColor = glm::vec3(1.0f, 0.85f, 0.62f);
    m_env.skyTurbidity = 1.6f;
    m_env.skyExposure = 1.0f;
    m_env.fogDensity = 0.0055f;
    m_env.fogHeightFalloff = 0.08f;
    m_env.godRayStrength = 0.85f;
    m_env.hgG = 0.76f;
    m_env.exposureEV100 = 15.0f;

    // Official USD defaultCam origin (0, 1.385, 0), tight lock vs Cycles
    m_env.defaultCamPos = glm::vec3(0.0f, 1.385f, 0.0f);
    glm::vec3 dir = glm::normalize(glm::vec3(-0.624f, -0.098f, -0.781f));
    m_env.defaultOrbitTarget = m_env.defaultCamPos + dir * 48.0f;
    m_env.defaultYawDeg = glm::degrees(std::atan2(dir.z, dir.x));
    m_env.defaultPitchDeg = glm::degrees(std::asin(std::clamp(dir.y, -0.99f, 0.99f)));
    m_env.defaultFocalMm = 36.27f;
    m_env.defaultFStop = 16.0f;
    m_env.defaultFocusDist = 48.0f;
    m_env.defaultShutterInv = 128.0f;
    m_env.defaultISO = 100.0f;
    m_env.defaultExpComp = 0.0f;

    namespace fs = std::filesystem;
    std::vector<fs::path> candidates = {
        "assets/intel_jungle_ruins/JungleRuins.gltf",
        "../assets/intel_jungle_ruins/JungleRuins.gltf",
        fs::path(AETHER_SHADER_DIR).parent_path() / "assets/intel_jungle_ruins/JungleRuins.gltf"
    };

    fs::path found;
    for (const auto& p : candidates) {
        if (fs::exists(p)) {
            found = p;
            break;
        }
    }

    if (found.empty() || !loadGltfScene(found.string(), *this, {0.0f, 0.0f, 0.0f}, 1.0f)) {
        AETHER_ERROR("Scene", "Intel Jungle Ruins glTF asset not found in assets/intel_jungle_ruins/JungleRuins.gltf.");
    }

    m_env.cameraPresets = {
        {"Pyramid Approach", m_env.defaultCamPos, m_env.defaultOrbitTarget, m_env.defaultFocalMm, 16.0f},
        {"Temple Steps",     {-11.5f, -1.4f, -12.0f}, {-22.0f, 4.5f, -24.0f}, 30.0f, 8.0f},
        {"Canopy Overlook",  {  4.0f,  7.5f,   3.5f}, {-18.0f, 2.0f, -20.0f}, 28.0f, 11.0f},
    };

    // Physics floor plane collider at y = 0 for Play mode projectiles
    {
        Entity physFloor = m_registry.create();
        Transform tf{};
        m_registry.emplace<Transform>(physFloor, tf);
        Collider col{};
        col.shape = ColliderShape::Plane;
        col.planeNormal = {0.0f, 1.0f, 0.0f};
        col.planeOffset = 0.0f;
        m_registry.emplace<Collider>(physFloor, col);
        RigidBody rb{};
        rb.isStatic = true;
        rb.invMass = 0.0f;
        rb.invInertia = glm::vec3(0.0f);
        m_registry.emplace<RigidBody>(physFloor, rb);
    }
}

void Scene::buildSpectrocityGems() {
    // Spectrocity Spectral Gemstones Studio: dark velvet/obsidian jewelry stage + pinpoint softboxes for intense dispersion fire & caustics
    m_env.defaultRenderScale = 0.67f;
    m_env.envMapPath.clear();
    m_env.envMapIntensity = 0.0f;
    m_env.sunDir = glm::normalize(glm::vec3(0.30f, 0.90f, 0.30f));
    m_env.sunIntensity = 0.0f;
    m_env.skyExposure = 0.0f;
    m_env.fogDensity = 0.0f;
    m_env.godRayStrength = 0.0f;
    m_env.exposureEV100 = 10.6f;

    m_env.defaultCamPos = glm::vec3(0.0f, 0.78f, 2.38f);
    m_env.defaultOrbitTarget = glm::vec3(0.0f, 0.24f, 0.04f);
    glm::vec3 defFwd = glm::normalize(m_env.defaultOrbitTarget - m_env.defaultCamPos);
    m_env.defaultYawDeg = glm::degrees(std::atan2(defFwd.z, defFwd.x));
    m_env.defaultPitchDeg = glm::degrees(std::asin(std::clamp(defFwd.y, -0.99f, 0.99f)));
    m_env.defaultFocalMm = 42.0f;
    m_env.defaultFStop = 5.6f;
    m_env.defaultShutterInv = 125.0f;
    m_env.defaultISO = 100.0f;
    m_env.defaultExpComp = 0.0f;
    m_env.defaultFocusDist = glm::length(m_env.defaultOrbitTarget - m_env.defaultCamPos);

    // Studio cyclorama & luxury jewelry pedestal materials
    u32 studioFloorMat = addMaterial(materials::makeClearcoat("ObsidianVelvetStage", {0.018f, 0.019f, 0.024f}, 0.26f, 0.65f, 0.14f));
    u32 plinthMat      = addMaterial(materials::makeClearcoat("BrushedObsidianPlinth", {0.024f, 0.026f, 0.032f}, 0.20f, 0.85f, 0.06f));
    u32 goldRingMat    = addMaterial(materials::makeMetal("JewelryGoldTrim", {0.96f, 0.78f, 0.42f}, 0.14f));
    u32 softboxWarmMat = addMaterial(materials::makeEmissive("GemKeySoftbox",   {1.00f, 0.98f, 0.94f}, 18000.0f));
    u32 softboxCoolMat = addMaterial(materials::makeEmissive("GemRimSoftbox",   {0.84f, 0.92f, 1.00f}, 14000.0f));
    u32 sparkStripMat  = addMaterial(materials::makeEmissive("GemSparkleStrip", {1.00f, 1.00f, 1.00f}, 42000.0f));

    // Spectrocity physical mineralogical presets (exact IOR, Cauchy dispersion & Beer-Lambert absorption)
    u32 diamondMat    = addMaterial(materials::makeGlass("SpectroDiamond",    {1.00f, 1.00f, 1.00f}, 0.006f, 2.417f, {0.02f, 0.02f, 0.02f}, 0.044f));
    u32 moissaniteMat = addMaterial(materials::makeGlass("SpectroMoissanite", {0.99f, 1.00f, 1.00f}, 0.006f, 2.650f, {0.03f, 0.02f, 0.02f}, 0.104f));
    u32 emeraldMat    = addMaterial(materials::makeGlass("SpectroEmerald",    {0.88f, 1.00f, 0.92f}, 0.010f, 1.570f, {6.50f, 0.45f, 4.20f}, 0.014f));
    u32 rubyMat       = addMaterial(materials::makeGlass("SpectroRuby",       {1.00f, 0.86f, 0.88f}, 0.008f, 1.770f, {0.35f, 7.20f, 5.40f}, 0.018f));
    u32 sapphireMat   = addMaterial(materials::makeGlass("SpectroSapphire",   {0.86f, 0.92f, 1.00f}, 0.008f, 1.770f, {6.80f, 3.40f, 0.30f}, 0.018f));
    u32 amethystMat   = addMaterial(materials::makeGlass("SpectroAmethyst",   {0.96f, 0.88f, 1.00f}, 0.010f, 1.544f, {2.10f, 5.40f, 1.25f}, 0.013f));
    u32 topazMat      = addMaterial(materials::makeGlass("SpectroTopaz",      {1.00f, 0.95f, 0.84f}, 0.008f, 1.620f, {0.40f, 1.45f, 5.20f}, 0.014f));

    auto placeMesh = [&](u32 meshId, u32 matId, glm::vec3 pos, glm::vec3 rotDeg = {0,0,0}, glm::vec3 sc = {1,1,1}, bool castShadow = true) {
        Entity e = m_registry.create();
        Transform tf{};
        tf.position = pos;
        tf.rotation = glm::quat(glm::radians(rotDeg));
        tf.scale = sc;
        m_registry.emplace<Transform>(e, tf);
        m_registry.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
        m_registry.emplace<MeshRenderer>(e, MeshRenderer{meshId, matId, true, castShadow});
    };

    // Seamless dark studio cyclorama backdrop
    u32 backdropMesh = addMesh(procedural::createCurvedBackdrop(10.0f, 9.0f, 4.5f, 2.2f));
    placeMesh(backdropMesh, studioFloorMat, {0.0f, 0.0f, -0.8f});

    // Overhead & flanking photographic softboxes + pinpoint sparkle strips (drive crisp facet flashes & fire)
    u32 lightPanelMesh = addMesh(procedural::createSubdividedPlane(1.0f, 1.0f, 1, 1));
    placeMesh(lightPanelMesh, softboxWarmMat, { 0.0f, 2.35f,  0.25f}, { 180.0f,   0.0f,  0.0f}, {2.6f, 1.0f, 1.4f}, false);
    placeMesh(lightPanelMesh, softboxCoolMat, {-2.1f, 1.35f,  0.40f}, { 125.0f,  60.0f,  0.0f}, {1.6f, 1.0f, 0.8f}, false);
    placeMesh(lightPanelMesh, softboxWarmMat, { 2.1f, 1.35f,  0.40f}, { 125.0f, -60.0f,  0.0f}, {1.6f, 1.0f, 0.8f}, false);
    // High-contrast pinpoint sparkle strips overhead for intense diamond & moissanite fire
    placeMesh(lightPanelMesh, sparkStripMat,  {-0.85f, 1.95f,  0.95f}, { 150.0f,  25.0f, 0.0f}, {0.22f, 1.0f, 0.22f}, false);
    placeMesh(lightPanelMesh, sparkStripMat,  { 0.85f, 1.95f,  0.95f}, { 150.0f, -25.0f, 0.0f}, {0.22f, 1.0f, 0.22f}, false);
    placeMesh(lightPanelMesh, sparkStripMat,  { 0.00f, 1.65f, -1.15f}, { 130.0f, 180.0f, 0.0f}, {1.80f, 1.0f, 0.14f}, false);

    // Crisp studio accent spotlights for dramatic dispersive sparkle & floor caustics
    addSpotLight({-1.1f, 2.1f,  1.2f}, glm::normalize(glm::vec3(0.0f, 0.22f, 0.0f) - glm::vec3(-1.1f, 2.1f, 1.2f)), {1.0f, 0.97f, 0.92f}, 18000.0f, 18.0f, 36.0f, 0.03f, 12.0f);
    addSpotLight({ 1.2f, 2.0f,  1.0f}, glm::normalize(glm::vec3(0.0f, 0.22f, 0.0f) - glm::vec3( 1.2f, 2.0f, 1.0f)), {0.88f, 0.94f, 1.0f}, 14000.0f, 18.0f, 36.0f, 0.03f, 12.0f);

    // Procedural faceted gem meshes
    u32 brilliantMesh = addMesh(procedural::createBrilliantCutGem(0.16f));
    u32 emeraldMesh   = addMesh(procedural::createEmeraldCutGem(0.14f));
    u32 cushionMesh   = addMesh(procedural::createCushionCutGem(0.14f));
    u32 pearMesh      = addMesh(procedural::createPearCutGem(0.14f));
    u32 princessMesh  = addMesh(procedural::createPrincessCutGem(0.135f));

    u32 plinthTallMesh = addMesh(procedural::createBeveledBox({0.20f, 0.10f, 0.20f}, 0.012f, 3));
    u32 plinthMedMesh  = addMesh(procedural::createBeveledBox({0.17f, 0.065f, 0.17f}, 0.010f, 3));
    u32 plinthLowMesh  = addMesh(procedural::createBeveledBox({0.16f, 0.045f, 0.16f}, 0.008f, 3));
    u32 trimRingMesh   = addMesh(procedural::createBeveledBox({0.18f, 0.006f, 0.18f}, 0.002f, 2));

    struct GemSlot {
        const char* name;
        u32 mesh;
        u32 mat;
        glm::vec3 pos;
        f32 plinthH;
        u32 plinthMesh;
        glm::vec3 rotDeg;
        f32 scale;
    };
    std::vector<GemSlot> gems = {
        {"Diamond (Round Brilliant)",  brilliantMesh, diamondMat,    { 0.00f, 0.0f,  0.00f}, 0.20f, plinthTallMesh, {18.0f,  12.0f,  0.0f}, 1.12f},
        {"Moissanite (High Fire)",     brilliantMesh, moissaniteMat, {-0.46f, 0.0f,  0.14f}, 0.13f, plinthMedMesh,  {22.0f, -24.0f,  8.0f}, 0.96f},
        {"Colombian Emerald (Step)",   emeraldMesh,   emeraldMat,    { 0.46f, 0.0f,  0.14f}, 0.13f, plinthMedMesh,  {20.0f,  26.0f, -6.0f}, 1.00f},
        {"Pigeon-Blood Ruby (Cushion)",cushionMesh,   rubyMat,       {-0.86f, 0.0f,  0.34f}, 0.09f, plinthLowMesh,  {24.0f, -35.0f,  6.0f}, 0.94f},
        {"Royal Sapphire (Pear)",      pearMesh,      sapphireMat,   { 0.86f, 0.0f,  0.34f}, 0.09f, plinthLowMesh,  {22.0f,  42.0f, -8.0f}, 0.96f},
        {"Amethyst (Princess Cut)",    princessMesh,  amethystMat,   {-0.42f, 0.0f, -0.38f}, 0.13f, plinthMedMesh,  {16.0f,  18.0f,  0.0f}, 0.92f},
        {"Imperial Topaz (Step Cut)",  emeraldMesh,   topazMat,      { 0.42f, 0.0f, -0.38f}, 0.13f, plinthMedMesh,  {16.0f, -22.0f,  0.0f}, 0.92f},
    };

    m_env.cameraPresets.push_back({"Full Collection", m_env.defaultCamPos, m_env.defaultOrbitTarget, 42.0f, 5.6f});
    for (const auto& g : gems) {
        // Pedestal + gold trim accent
        placeMesh(g.plinthMesh, plinthMat, {g.pos.x, g.plinthH * 0.5f, g.pos.z});
        placeMesh(trimRingMesh, goldRingMat, {g.pos.x, g.plinthH + 0.004f, g.pos.z}, {0.0f, 0.0f, 0.0f},
                  {g.plinthH > 0.15f ? 1.08f : 0.92f, 1.0f, g.plinthH > 0.15f ? 1.08f : 0.92f});
        // Rest gem culet kissing the pedestal with a subtle tilt so crown facets flash straight into camera
        glm::vec3 gemPos(g.pos.x, g.plinthH + 0.012f, g.pos.z);
        placeMesh(g.mesh, g.mat, gemPos, g.rotDeg, glm::vec3(g.scale));

        glm::vec3 center = gemPos + glm::vec3(0.0f, 0.11f * g.scale, 0.0f);
        m_env.cameraPresets.push_back({
            g.name,
            center + glm::vec3(0.18f, 0.24f, 0.56f),
            center,
            68.0f,
            4.0f
        });
    }

    // Physics floor plane collider
    {
        Entity physFloor = m_registry.create();
        m_registry.emplace<Transform>(physFloor, Transform{});
        Collider col{}; col.shape = ColliderShape::Plane; col.planeNormal = {0,1,0}; col.planeOffset = 0.0f;
        m_registry.emplace<Collider>(physFloor, col);
        RigidBody rb{}; rb.isStatic = true; rb.invMass = 0.0f; rb.invInertia = glm::vec3(0.0f);
        m_registry.emplace<RigidBody>(physFloor, rb);
    }
}

void Scene::buildFirearmsStudio() {
    // CYBR-Geo Dark Armory Photographic Studio: all modeled firearms & optics at 1:1 physical meters with strip softboxes
    m_env.defaultRenderScale = 0.67f;
    m_env.envMapPath.clear();
    m_env.envMapIntensity = 0.0f;
    m_env.sunDir = glm::normalize(glm::vec3(0.25f, 0.92f, 0.28f));
    m_env.sunIntensity = 0.0f;
    m_env.skyExposure = 0.0f;
    m_env.fogDensity = 0.0f;
    m_env.godRayStrength = 0.0f;
    m_env.exposureEV100 = 10.8f;

    m_env.defaultCamPos = glm::vec3(0.22f, 1.48f, 3.10f);
    m_env.defaultOrbitTarget = glm::vec3(0.22f, 0.94f, 0.02f);
    glm::vec3 defFwd = glm::normalize(m_env.defaultOrbitTarget - m_env.defaultCamPos);
    m_env.defaultYawDeg = glm::degrees(std::atan2(defFwd.z, defFwd.x));
    m_env.defaultPitchDeg = glm::degrees(std::asin(std::clamp(defFwd.y, -0.99f, 0.99f)));
    m_env.defaultFocalMm = 36.0f;
    m_env.defaultFStop = 5.6f;
    m_env.defaultShutterInv = 125.0f;
    m_env.defaultISO = 100.0f;
    m_env.defaultExpComp = 0.0f;
    m_env.defaultFocusDist = glm::length(m_env.defaultOrbitTarget - m_env.defaultCamPos);

    // Dark-graphite armory studio materials
    u32 studioCyMat    = addMaterial(materials::makeMatte("DarkGraphiteCyclorama", {0.018f, 0.020f, 0.024f}, 0.68f));
    u32 benchTopMat    = addMaterial(materials::makeClearcoat("MachinedSlateBench", {0.032f, 0.034f, 0.040f}, 0.32f, 0.50f, 0.12f));
    u32 standMetalMat  = addMaterial(materials::makeMetal("AnodizedRiserSteel", {0.14f, 0.15f, 0.17f}, 0.28f));
    u32 keySoftboxMat  = addMaterial(materials::makeEmissive("ArmoryOverheadKey", {1.00f, 0.97f, 0.93f}, 14500.0f));
    u32 flankSoftMat   = addMaterial(materials::makeEmissive("ArmoryFlankStrip",  {0.90f, 0.94f, 1.00f}, 9500.0f));
    u32 rimAmberMat    = addMaterial(materials::makeEmissive("ArmoryRimAccent",   {1.00f, 0.86f, 0.72f}, 11000.0f));

    auto placeMesh = [&](u32 meshId, u32 matId, glm::vec3 pos, glm::vec3 rotDeg = {0,0,0}, glm::vec3 sc = {1,1,1}, bool castShadow = true) {
        Entity e = m_registry.create();
        Transform tf{};
        tf.position = pos;
        tf.rotation = glm::quat(glm::radians(rotDeg));
        tf.scale = sc;
        m_registry.emplace<Transform>(e, tf);
        m_registry.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
        m_registry.emplace<MeshRenderer>(e, MeshRenderer{meshId, matId, true, castShadow});
    };

    // Seamless dark cyclorama + armory exhibition workbench (top surface y = 0.80 m)
    u32 cyMesh = addMesh(procedural::createCurvedBackdrop(12.0f, 10.0f, 5.2f, 2.4f));
    placeMesh(cyMesh, studioCyMat, {0.0f, 0.0f, -1.2f});

    const f32 tableTopY = 0.80f;
    u32 tableMesh = addMesh(procedural::createBeveledBox({2.20f, tableTopY * 0.5f, 0.64f}, 0.015f, 3));
    placeMesh(tableMesh, benchTopMat, {0.22f, tableTopY * 0.5f, 0.0f});

    // Machined display riser pads
    u32 padWideMesh = addMesh(procedural::createBeveledBox({0.46f, 0.014f, 0.13f}, 0.004f, 2));
    u32 padShotMesh = addMesh(procedural::createBeveledBox({0.58f, 0.014f, 0.13f}, 0.004f, 2));
    u32 padSmallMesh= addMesh(procedural::createBeveledBox({0.16f, 0.014f, 0.11f}, 0.004f, 2));
    const f32 padTopY = tableTopY + 0.028f;

    // Overhead & flank photographic softboxes (illuminate flat anodized receivers, slides & rails crisply)
    u32 panelMesh = addMesh(procedural::createSubdividedPlane(1.0f, 1.0f, 1, 1));
    placeMesh(panelMesh, keySoftboxMat, { 0.2f, 2.95f,  0.35f}, { 180.0f,   0.0f,  0.0f}, {4.8f, 1.0f, 1.4f}, false);
    placeMesh(panelMesh, flankSoftMat,  { 0.2f, 1.65f,  4.60f}, {  96.0f, 180.0f,  0.0f}, {4.4f, 1.0f, 0.8f}, false);
    placeMesh(panelMesh, rimAmberMat,   {-2.8f, 1.70f, -0.40f}, { 115.0f,  75.0f,  0.0f}, {2.0f, 1.0f, 0.8f}, false);
    placeMesh(panelMesh, flankSoftMat,  { 2.8f, 1.70f, -0.40f}, { 115.0f, -75.0f,  0.0f}, {2.0f, 1.0f, 0.8f}, false);
    placeMesh(panelMesh, rimAmberMat,   { 0.0f, 2.05f, -1.85f}, { 125.0f,   0.0f,  0.0f}, {4.2f, 1.0f, 0.45f}, false);

    // Optional studio HDRI if available locally (gracefully skipped if absent)
    namespace fs = std::filesystem;
    const std::vector<fs::path> hdrCands = {
        "assets/studios/cybr_firearm_studio_dark_v3.hdr",
        "../cybr-geo/demo_outputs/cybr_2011_pistol/zorah_dark/_tmp_aether/cybr_firearm_studio_dark_v3.hdr",
        fs::path(AETHER_SHADER_DIR).parent_path().parent_path() / "cybr-geo/demo_outputs/cybr_2011_pistol/zorah_dark/_tmp_aether/cybr_firearm_studio_dark_v3.hdr"
    };
    for (const auto& hp : hdrCands) {
        if (fs::exists(hp)) {
            m_env.envMapPath = hp.string();
            m_env.envMapIntensity = 900.0f;
            m_env.envMapRotationDeg = 28.0f;
            break;
        }
    }

    auto resolveAsset = [](const std::string& relAsset, const std::string& relCybrGeo) -> fs::path {
        std::vector<fs::path> cands = {
            fs::path("assets/firearms") / relAsset,
            fs::path(AETHER_SHADER_DIR).parent_path() / "assets/firearms" / relAsset,
            fs::path(AETHER_SHADER_DIR).parent_path().parent_path() / "cybr-geo/demo_outputs" / relCybrGeo,
            fs::path("C:/Users/alexf/.gemini/antigravity/scratch/cybr-geo/demo_outputs") / relCybrGeo
        };
        for (const auto& c : cands) {
            if (fs::exists(c)) return c;
        }
        return {};
    };

    GltfImportOptions opt{};
    opt.authoredMaterialsOnly = true;

    // 1. Center Hero: CYBR-MK18 Carbine (0.78 m long, minY = -0.204)
    glm::vec3 mk18Pos(-0.18f, padTopY + 0.204f, -0.04f);
    placeMesh(padWideMesh, standMetalMat, {-0.08f, tableTopY + 0.014f, -0.04f});
    if (auto p = resolveAsset("cybr_mk18_game_lod0.glb", "cybr_mk18_carbine/cybr_mk18_game_lod0.glb"); !p.empty()) {
        opt.yawRad = glm::radians(6.0f);
        loadGltfScene(p.string(), *this, mk18Pos, 1.0f, opt);
    }

    // 2. Right Bay: CYBR-M4 Tactical Shotgun (1.08 m long, minY = -0.129)
    glm::vec3 m4Pos(0.95f, padTopY + 0.129f, -0.08f);
    placeMesh(padShotMesh, standMetalMat, {1.14f, tableTopY + 0.014f, -0.08f}, {0.0f, -8.0f, 0.0f});
    if (auto p = resolveAsset("cybr_m4_game_lod0.glb", "cybr_m4_shotgun/cybr_m4_game_lod0.glb"); !p.empty()) {
        opt.yawRad = glm::radians(-8.0f);
        loadGltfScene(p.string(), *this, m4Pos, 1.0f, opt);
    }

    // 3. Left Foreground Bay: CYBR-2011 Competition Pistol (0.216 m long, minY = -0.133)
    glm::vec3 p2011Pos(-1.12f, padTopY + 0.133f, 0.12f);
    placeMesh(padSmallMesh, standMetalMat, {-1.04f, tableTopY + 0.014f, 0.12f}, {0.0f, 16.0f, 0.0f});
    if (auto p = resolveAsset("cybr_2011_game_lod0.glb", "cybr_2011_pistol/cybr_2011_game_lod0.glb"); !p.empty()) {
        opt.yawRad = glm::radians(16.0f);
        loadGltfScene(p.string(), *this, p2011Pos, 1.0f, opt);
    }

    // 4. Front-Left Optics Pad: CYBR-Holo Optic & CYBR-Optic Mk4
    glm::vec3 holoPos(-0.46f, padTopY + 0.002f, 0.34f);
    glm::vec3 mk4Pos ( 0.16f, padTopY - 0.012f, 0.34f);
    placeMesh(padSmallMesh, standMetalMat, {-0.38f, tableTopY + 0.014f, 0.34f}, {0.0f,  12.0f, 0.0f});
    placeMesh(padSmallMesh, standMetalMat, { 0.20f, tableTopY + 0.014f, 0.34f}, {0.0f, -12.0f, 0.0f});
    if (auto p = resolveAsset("cybr_holo_game_lod0.glb", "cybr_holo_optic/cybr_holo_game_lod0.glb"); !p.empty()) {
        opt.yawRad = glm::radians(12.0f);
        loadGltfScene(p.string(), *this, holoPos, 1.0f, opt);
    }
    if (auto p = resolveAsset("cybr_optic_game_lod0.glb", "cybr_optic_mk4/cybr_optic_game_lod0.glb"); !p.empty()) {
        opt.yawRad = glm::radians(-12.0f);
        loadGltfScene(p.string(), *this, mk4Pos, 1.0f, opt);
    }

    // Per-weapon macro & hero camera presets
    m_env.cameraPresets = {
        {"Armory Overview",     { 0.22f, 1.48f, 3.10f}, { 0.22f, 0.94f,  0.02f}, 36.0f, 5.6f},
        {"MK18 Carbine Hero",   {-0.22f, 1.12f, 0.92f}, {-0.06f, 0.98f, -0.04f}, 55.0f, 5.6f},
        {"MK18 Receiver Macro", {-0.34f, 1.08f, 0.42f}, {-0.14f, 1.01f, -0.04f}, 75.0f, 4.0f},
        {"M4 Shotgun Hero",     { 1.25f, 1.14f, 1.12f}, { 1.14f, 0.94f, -0.08f}, 55.0f, 5.6f},
        {"2011 Pistol Hero",    {-1.08f, 1.04f, 0.56f}, {-1.04f, 0.94f,  0.12f}, 65.0f, 4.5f},
        {"2011 Slide Detail",   {-0.82f, 1.06f, 0.36f}, {-1.04f, 0.97f,  0.12f}, 85.0f, 4.0f},
        {"Optics Showcase",     {-0.10f, 1.04f, 0.94f}, {-0.10f, 0.87f,  0.34f}, 60.0f, 4.5f},
    };

    // Physics floor collider
    {
        Entity physFloor = m_registry.create();
        m_registry.emplace<Transform>(physFloor, Transform{});
        Collider col{}; col.shape = ColliderShape::Plane; col.planeNormal = {0,1,0}; col.planeOffset = 0.0f;
        m_registry.emplace<Collider>(physFloor, col);
        RigidBody rb{}; rb.isStatic = true; rb.invMass = 0.0f; rb.invInertia = glm::vec3(0.0f);
        m_registry.emplace<RigidBody>(physFloor, rb);
    }
}

void Scene::buildAutomotiveShowroom() {
    // Grand 5-Car Luxury Automotive Studio Showroom with dedicated overhead softboxes & per-car camera presets
    m_env.defaultRenderScale = 0.60f;
    m_env.envMapPath.clear();
    m_env.envMapIntensity = 0.0f;
    m_env.sunDir = glm::normalize(glm::vec3(0.35f, 0.85f, 0.38f));
    m_env.sunIntensity = 0.0f;
    m_env.skyExposure = 0.0f;
    m_env.fogDensity = 0.0f;
    m_env.godRayStrength = 0.0f;
    m_env.exposureEV100 = 10.6f;

    m_env.defaultCamPos = glm::vec3(0.0f, 4.65f, 20.8f);
    m_env.defaultOrbitTarget = glm::vec3(0.0f, 0.95f, -0.4f);
    glm::vec3 defFwd = glm::normalize(m_env.defaultOrbitTarget - m_env.defaultCamPos);
    m_env.defaultYawDeg = glm::degrees(std::atan2(defFwd.z, defFwd.x));
    m_env.defaultPitchDeg = glm::degrees(std::asin(std::clamp(defFwd.y, -0.99f, 0.99f)));
    m_env.defaultFocalMm = 28.0f;
    m_env.defaultFStop = 5.6f;
    m_env.defaultShutterInv = 125.0f;
    m_env.defaultISO = 100.0f;
    m_env.defaultExpComp = 0.0f;
    m_env.defaultFocusDist = glm::length(m_env.defaultOrbitTarget - m_env.defaultCamPos);

    // Showroom architecture materials (satin dark concrete floor reflects car silhouettes & lightbanks crisply)
    u32 studioFloorMat = addMaterial(materials::makeClearcoat("ShowroomSatinConcrete", {0.068f, 0.072f, 0.078f}, 0.34f, 0.55f, 0.16f));
    u32 wallMat        = addMaterial(materials::makeMatte("ShowroomMatteWall", {0.085f, 0.088f, 0.095f}, 0.82f));
    u32 lightBankMat   = addMaterial(materials::makeEmissive("OverheadLightBank", {0.99f, 0.98f, 0.96f}, 18500.0f));
    u32 fillWallMat    = addMaterial(materials::makeEmissive("SideStudioFill",    {0.92f, 0.95f, 1.00f}, 6200.0f));
    u32 rimStripMat    = addMaterial(materials::makeEmissive("BackAccentRibbon",  {1.00f, 0.94f, 0.86f}, 7500.0f));
    u32 bayPadMat      = addMaterial(materials::makeClearcoat("ShowroomBayTrim",  {0.032f, 0.035f, 0.042f}, 0.24f, 0.80f, 0.08f));

    auto placeMesh = [&](u32 meshId, u32 matId, glm::vec3 pos, glm::vec3 rotDeg = {0,0,0}, glm::vec3 sc = {1,1,1}, bool castShadow = true) {
        Entity e = m_registry.create();
        Transform tf{};
        tf.position = pos;
        tf.rotation = glm::quat(glm::radians(rotDeg));
        tf.scale = sc;
        m_registry.emplace<Transform>(e, tf);
        m_registry.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
        m_registry.emplace<MeshRenderer>(e, MeshRenderer{meshId, matId, true, castShadow});
    };

    // Grand curved cyclorama (46m wide x 34m deep, 12m tall)
    u32 backdropMesh = addMesh(procedural::createCurvedBackdrop(46.0f, 34.0f, 12.0f, 6.0f));
    placeMesh(backdropMesh, studioFloorMat, {0.0f, 0.0f, -2.5f});

    // Side & ceiling matte enclosure walls so reflections stay clean dark-studio photographic
    u32 sideWallMesh = addMesh(procedural::createBox({0.25f, 6.5f, 20.0f}));
    placeMesh(sideWallMesh, wallMat, {-23.0f, 6.5f, -1.0f});
    placeMesh(sideWallMesh, wallMat, { 23.0f, 6.5f, -1.0f});
    u32 ceilMesh = addMesh(procedural::createSubdividedPlane(46.0f, 38.0f, 1, 1));
    placeMesh(ceilMesh, wallMat, {0.0f, 11.5f, -1.0f}, {180.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}, false);

    // Subtle side fill lightwalls & elevated rear ceiling cove (clean dark cyclorama behind all 5 cars)
    u32 lightPlaneMesh = addMesh(procedural::createSubdividedPlane(1.0f, 1.0f, 1, 1));
    placeMesh(lightPlaneMesh, fillWallMat, {-22.4f, 3.6f,  0.5f}, { 90.0f,  90.0f, 0.0f}, {18.0f, 1.0f, 3.2f}, false);
    placeMesh(lightPlaneMesh, fillWallMat, { 22.4f, 3.6f,  0.5f}, { 90.0f, -90.0f, 0.0f}, {18.0f, 1.0f, 3.2f}, false);
    placeMesh(lightPlaneMesh, rimStripMat, {  0.0f, 9.4f, -12.5f},{135.0f,   0.0f, 0.0f}, {32.0f, 1.0f, 1.6f}, false);

    // Optional studio HDRI for subtle upper-dome reflections if available locally
    namespace fs = std::filesystem;
    const std::vector<fs::path> hdrCands = {
        "assets/vehicles/studio.hdr",
        "C:/Users/alexf/Documents/ChatGPT/cybr/cybr-drive/assets/studio.hdr"
    };
    for (const auto& hp : hdrCands) {
        if (fs::exists(hp)) {
            m_env.envMapPath = hp.string();
            m_env.envMapIntensity = 650.0f;
            m_env.envMapRotationDeg = 0.0f;
            break;
        }
    }

    auto resolveCar = [](const std::string& localAsset, const std::string& workshopRel, const std::string& fallbackAbs = "") -> fs::path {
        std::vector<fs::path> cands = {
            fs::path("assets/vehicles") / localAsset,
            fs::path(AETHER_SHADER_DIR).parent_path() / "assets/vehicles" / localAsset,
            fs::path("C:/Users/alexf/Documents/ChatGPT/cybr/vehicle-workshop") / workshopRel
        };
        if (!fallbackAbs.empty()) cands.push_back(fs::path(fallbackAbs));
        for (const auto& c : cands) {
            if (fs::exists(c)) return c;
        }
        return {};
    };

    // Semicircular 5-car museum layout — all 5 vehicles face -X in native GLB space, so yaw = +90 deg points nose straight to +Z
    struct CarBay {
        const char* label;
        glm::vec3 pos;
        f32 yawDeg;          // yaw applied to GLB (+90 = nose facing +Z)
        f32 targetY;         // center height for camera orbit
        f32 heroDist;        // 3/4 orbit radius
        glm::vec3 cockpitCamLocal; // camera pos inside cockpit in car local frame (-X=front, +Y=up, +Z=right)
        glm::vec3 cockpitTgtLocal;
        bool hasCockpit;
    };

    // Generous ~5.8m bay spacing so user can freely orbit 360 deg around EVERY car cleanly
    const CarBay bays[5] = {
        {"Lancia Stratos",     {  0.0f, 0.0f, -3.4f},  78.0f, 0.62f, 4.7f, { 0.15f, 0.88f, -0.32f}, {-1.15f, 0.72f, -0.30f}, true },
        {"1969 Dodge Charger", { -5.8f, 0.0f, -1.6f}, 112.0f, 0.72f, 5.8f, { 0.35f, 1.06f, -0.38f}, {-1.10f, 0.88f, -0.34f}, true },
        {"Lotus Seven S2",     {  5.6f, 0.0f, -1.6f},  68.0f, 0.56f, 4.2f, { 0.48f, 0.92f,  0.26f}, {-0.85f, 0.68f,  0.22f}, true },
        {"2008 Toyota RAV4",   {-11.2f, 0.0f,  1.8f}, 130.0f, 0.86f, 5.5f, { 0.25f, 1.28f,  0.38f}, {-1.15f, 1.08f,  0.34f}, true },
        {"Citroen Type H Van", { 11.2f, 0.0f,  1.8f},  50.0f, 1.12f, 5.8f, {-0.55f, 1.62f, -0.40f}, {-1.85f, 1.38f, -0.36f}, false},
    };

    GltfImportOptions opt{};
    opt.authoredMaterialsOnly = true;

    // 1. Lancia Stratos (center hero — use clean whole-body/Stratos.glb or Fitted+Glazing)
    {
        opt.yawRad = glm::radians(bays[0].yawDeg);
        auto pFitted = resolveCar("stratos_fitted.glb", "stratos/construction/Fitted.glb");
        auto pGlaze  = resolveCar("stratos_glazing.glb", "stratos/construction/Glazing.glb");
        auto pWhole  = resolveCar("stratos.glb", "stratos/fitted.glb", "C:/Users/alexf/Documents/ChatGPT/cybr/stratos-master/whole-body/Stratos.glb");
        if (!pWhole.empty()) {
            loadGltfScene(pWhole.string(), *this, bays[0].pos + glm::vec3(0.0f, 0.004f, 0.0f), 1.0f, opt);
        } else if (!pFitted.empty()) {
            loadGltfScene(pFitted.string(), *this, bays[0].pos + glm::vec3(0.0f, 0.004f, 0.0f), 1.0f, opt);
            if (!pGlaze.empty()) loadGltfScene(pGlaze.string(), *this, bays[0].pos + glm::vec3(0.0f, 0.004f, 0.0f), 1.0f, opt);
        }
    }
    // 2. 1969 Dodge Charger R/T
    if (auto p = resolveCar("charger.glb", "charger/fitted.glb"); !p.empty()) {
        opt.yawRad = glm::radians(bays[1].yawDeg);
        loadGltfScene(p.string(), *this, bays[1].pos, 1.0f, opt);
    }
    // 3. Lotus Seven Series 2
    if (auto p = resolveCar("seven.glb", "seven/fitted.glb"); !p.empty()) {
        opt.yawRad = glm::radians(bays[2].yawDeg);
        loadGltfScene(p.string(), *this, bays[2].pos, 1.0f, opt);
    }
    // 4. 2008 Toyota RAV4 CV
    if (auto p = resolveCar("rav4.glb", "rav4/fitted.glb", "C:/Users/alexf/Documents/ChatGPT/cybr/cybr-drive/assets/rav4.glb"); !p.empty()) {
        opt.yawRad = glm::radians(bays[3].yawDeg);
        loadGltfScene(p.string(), *this, bays[3].pos, 1.0f, opt);
    }
    // 5. Citroen Type H Van
    if (auto p = resolveCar("hvan.glb", "hvan/fitted.glb"); !p.empty()) {
        opt.yawRad = glm::radians(bays[4].yawDeg);
        loadGltfScene(p.string(), *this, bays[4].pos, 1.0f, opt);
    }

    // Dedicated overhead studio lightbank & circular turntable platform for EVERY car + exact car-relative camera presets!
    m_env.cameraPresets.push_back({"Showroom Overview", m_env.defaultCamPos, m_env.defaultOrbitTarget, 28.0f, 5.6f});

    for (const auto& bay : bays) {
        f32 rad = glm::radians(bay.yawDeg);
        glm::mat3 rotY(
            glm::vec3( std::cos(rad), 0.0f, -std::sin(rad)),
            glm::vec3( 0.0f,          1.0f,  0.0f),
            glm::vec3( std::sin(rad), 0.0f,  std::cos(rad))
        );
        // Dedicated overhead photographic softbox directly over this car bay (aligned with car roof!)
        placeMesh(lightPlaneMesh, lightBankMat, {bay.pos.x, 5.8f, bay.pos.z}, {180.0f, 90.0f - bay.yawDeg, 0.0f}, {2.8f, 1.0f, 5.8f}, false);

        glm::vec3 carFront = rotY * glm::vec3(-1.0f, 0.0f, 0.0f);
        glm::vec3 carRight = rotY * glm::vec3( 0.0f, 0.0f, 1.0f);
        glm::vec3 center   = bay.pos + glm::vec3(0.0f, bay.targetY, 0.0f);

        // Front 3/4 Hero preset
        glm::vec3 f34Dir = glm::normalize(carFront * 0.78f + carRight * 0.62f + glm::vec3(0.0f, 0.24f, 0.0f));
        m_env.cameraPresets.push_back({
            std::string(bay.label) + " — Front 3/4",
            center + f34Dir * bay.heroDist,
            center,
            45.0f,
            5.6f
        });
        // Rear 3/4 preset
        glm::vec3 r34Dir = glm::normalize(-carFront * 0.78f - carRight * 0.62f + glm::vec3(0.0f, 0.26f, 0.0f));
        m_env.cameraPresets.push_back({
            std::string(bay.label) + " — Rear 3/4",
            center + r34Dir * bay.heroDist,
            center,
            45.0f,
            5.6f
        });
        // Cockpit / Interior preset (for cars with modeled interiors)
        if (bay.hasCockpit) {
            m_env.cameraPresets.push_back({
                std::string(bay.label) + " — Cockpit",
                bay.pos + rotY * bay.cockpitCamLocal,
                bay.pos + rotY * bay.cockpitTgtLocal,
                28.0f,
                4.0f
            });
        }
    }

    // Physics floor plane collider
    {
        Entity physFloor = m_registry.create();
        m_registry.emplace<Transform>(physFloor, Transform{});
        Collider col{}; col.shape = ColliderShape::Plane; col.planeNormal = {0,1,0}; col.planeOffset = 0.0f;
        m_registry.emplace<Collider>(physFloor, col);
        RigidBody rb{}; rb.isStatic = true; rb.invMass = 0.0f; rb.invInertia = glm::vec3(0.0f);
        m_registry.emplace<RigidBody>(physFloor, rb);
    }
}


} // namespace aether
