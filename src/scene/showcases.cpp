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
    m_env.interactiveRenderScale = 0.67f;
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
    m_env.interactiveRenderScale = 0.67f;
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
        fs::path(AETHER_SHADER_DIR).parent_path() / "assets/studios/cybr_firearm_studio_dark_v3.hdr"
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
    opt.autoPlayAnimations = false;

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
        "../assets/vehicles/studio.hdr",
        fs::path(AETHER_SHADER_DIR).parent_path() / "assets/vehicles/studio.hdr",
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
    opt.autoPlayAnimations = false;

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

void Scene::buildKinoDeakinsArchive() {
    // Roger Deakins (Blade Runner 2049 Wallace Archive): Brutalist water hall, overhead louver blades, molten amber backlight & lone silhouette
    m_env.defaultRenderScale = 0.77f;
    m_env.interactiveRenderScale = 0.77f;
    m_env.envMapPath.clear();
    m_env.envMapIntensity = 0.0f;
    m_env.sunDir = glm::normalize(glm::vec3(-0.34f, 0.52f, -0.78f));
    m_env.sunIntensity = 155000.0f;
    m_env.sunColor = glm::vec3(1.00f, 0.48f, 0.12f);
    m_env.skyTurbidity = 6.8f;
    m_env.skyExposure = 0.055f;
    m_env.fogDensity = 0.028f;
    m_env.fogHeightFalloff = 0.11f;
    m_env.godRayStrength = 1.0f;
    m_env.hgG = 0.86f;

    // Cinema 42mm Anamorphic Prime @ f/4.0, 1/25.3125s, ISO 100 -> EV100 = 8.66 (keeps hero relic & steles Sponza-sharp with gentle far separation)
    m_env.defaultCamPos = glm::vec3(0.0f, 1.16f, 7.35f);
    m_env.defaultOrbitTarget = glm::vec3(0.0f, 1.68f, -3.20f);
    glm::vec3 defFwd = glm::normalize(m_env.defaultOrbitTarget - m_env.defaultCamPos);
    m_env.defaultYawDeg = glm::degrees(std::atan2(defFwd.z, defFwd.x));
    m_env.defaultPitchDeg = glm::degrees(std::asin(std::clamp(defFwd.y, -0.99f, 0.99f)));
    m_env.defaultFocalMm = 42.0f;
    m_env.defaultFStop = 4.0f;
    m_env.defaultShutterInv = 25.3125f;
    m_env.defaultISO = 100.0f;
    m_env.defaultExpComp = 0.0f;
    m_env.defaultFocusDist = glm::length(m_env.defaultOrbitTarget - m_env.defaultCamPos);
    m_env.exposureEV100 = 8.66f;

    // Authored Deakins Cinema Look
    m_env.interactiveRenderScale = 0.77f;
    m_env.defaultDofEnabled = true;
    m_env.defaultWaterCaustics = 1.0f;
    m_env.defaultColorGrading = true;
    m_env.defaultColorTemp = 0.11f;
    m_env.defaultColorTint = -0.02f;
    m_env.defaultColorContrast = 1.20f;
    m_env.defaultColorSaturation = 1.10f;
    m_env.defaultBloomStrength = 0.022f;
    m_env.defaultVignette = true;
    m_env.defaultVignetteStrength = 0.28f;

    // Brutalist Archive Materials (true negative fill behind camera + dark silhouetted colonnade + mirror water)
    u32 darkConcreteMat = addMaterial(materials::makeMatte("WallaceBrutalistConcrete", {0.024f, 0.021f, 0.019f}, 0.78f, ProceduralMaterialType::ArchitecturalConcrete, 0.65f));
    u32 monolithMat     = addMaterial(materials::makeClearcoat("BrutalistTravertinePillar", {0.042f, 0.036f, 0.030f}, 0.42f, 0.38f, 0.16f));
    m_materials[monolithMat].gpu.proceduralType = static_cast<u32>(ProceduralMaterialType::TravertineMarble);
    m_materials[monolithMat].gpu.proceduralScale = 0.50f;
    u32 basaltBasinMat  = addMaterial(materials::makeMatte("ArchiveBasaltBasin", {0.006f, 0.006f, 0.008f}, 0.42f, ProceduralMaterialType::ArchitecturalConcrete, 1.1f));
    u32 obsidianDaisMat = addMaterial(materials::makeClearcoat("WallaceObsidianDais", {0.020f, 0.019f, 0.022f}, 0.16f, 0.94f, 0.025f));
    u32 waterMat        = addMaterial(materials::makeWater("WallaceReflectingPool"));
    // Deep 81cm obsidian archive pool absorption + crisp Wave-PDE ripple strength (eliminates shallow muddy floor bleed-through!)
    m_materials[waterMat].gpu.baseColor = glm::vec4(0.86f, 0.80f, 0.72f, 1.0f);
    m_materials[waterMat].gpu.absorptionSigma = glm::vec4(3.85f, 3.15f, 2.75f, 0.0f);
    m_materials[waterMat].gpu.normalStrength = 0.48f;
    // Rich burnt-umber front reflection + glowing molten-honey subsurface interior when backlit!
    u32 amberSteleMat   = addMaterial(materials::makeSubsurface("WallaceAmberMemoryBlock", {0.26f, 0.105f, 0.020f}, {1.00f, 0.48f, 0.08f}, 0.96f, 0.14f));
    m_materials[amberSteleMat].gpu.clearcoat = 0.55f;
    m_materials[amberSteleMat].gpu.clearcoatRoughness = 0.045f;
    u32 topazRelicMat   = addMaterial(materials::makeGlass("WallaceTopazCore", {1.00f, 0.88f, 0.68f}, 0.006f, 1.82f, {0.12f, 1.35f, 5.20f}, 0.042f));
    u32 bronzeMat       = addMaterial(materials::makeMetal("WallaceAgedBronze", {0.70f, 0.48f, 0.22f}, 0.18f, ProceduralMaterialType::BrushedMetal, 3.0f, 0.30f));
    u32 amberBackdropMat= addMaterial(materials::makeEmissive("DistantSodiumMistWall", {1.00f, 0.40f, 0.08f}, 240.0f));

    auto placeStatic = [&](u32 mesh, u32 mat, glm::vec3 pos, glm::vec3 rotDeg = {0,0,0}, glm::vec3 scl = {1,1,1}, bool castShadow = true) -> Entity {
        Entity e = m_registry.create();
        Transform tf{pos, glm::quat(glm::radians(rotDeg)), scl};
        m_registry.emplace<Transform>(e, tf);
        m_registry.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
        m_registry.emplace<MeshRenderer>(e, MeshRenderer{mesh, mat, true, castShadow});
        return e;
    };

    // Sunken 81cm-deep basalt pool basin + live 2D shallow-water reflecting sheet spanning the entire hall
    u32 basinMesh = addMesh(procedural::createSubdividedPlane(30.0f, 34.0f, 4, 4, false));
    u32 waterMesh = addMesh(procedural::createSubdividedPlane(28.0f, 32.0f, 48, 48, false));
    Entity floorE = placeStatic(basinMesh, basaltBasinMat, {0.0f, -0.65f, -2.0f});
    m_registry.emplace<Collider>(floorE, Collider{ColliderShape::Plane, 0.0f, {}, {0,1,0}, 0.0f});
    m_registry.emplace<RigidBody>(floorE, RigidBody{{}, {}, 0.0f, glm::vec3(0.0f), 0.4f, 0.6f, 0.0f, 0.0f, true, false});
    placeStatic(waterMesh, waterMat, {0.0f, 0.16f, -2.0f});

    // Enclosed brutalist hall walls (front negative-fill wall behind camera + side monolithic walls + rear clerestory wall)
    u32 sideWallMesh  = addMesh(procedural::createBox({0.45f, 6.0f, 17.5f}));
    u32 frontWallMesh = addMesh(procedural::createBox({14.5f, 6.0f, 0.45f}));
    u32 rearLowerWall = addMesh(procedural::createBox({14.5f, 3.35f, 0.45f})); // top at y = 6.7m so 28-deg sun clears rear clerestory!
    placeStatic(sideWallMesh,  darkConcreteMat, {-13.8f, 5.8f, -2.0f});
    placeStatic(sideWallMesh,  darkConcreteMat, { 13.8f, 5.8f, -2.0f});
    placeStatic(frontWallMesh, darkConcreteMat, {  0.0f, 5.8f, 14.5f});
    placeStatic(rearLowerWall, darkConcreteMat, {  0.0f, 3.35f,-17.2f});
    // Distant glowing amber mist cyclorama far behind the rear clerestory so background reads as endless golden dust, never blue sky
    u32 farBaffleMesh = addMesh(procedural::createSubdividedPlane(36.0f, 14.0f, 2, 2, false));
    placeStatic(farBaffleMesh, amberBackdropMat, {0.0f, 6.5f, -25.5f}, {90.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}, false);

    // Side ceiling wings + 14 monumental angled brutalist concrete ceiling louver blades slicing the golden backlight into shafts
    u32 sideCeilMesh = addMesh(procedural::createBox({4.4f, 0.35f, 17.5f}));
    placeStatic(sideCeilMesh, darkConcreteMat, {-9.8f, 10.6f, -2.0f});
    placeStatic(sideCeilMesh, darkConcreteMat, { 9.8f, 10.6f, -2.0f});
    u32 louverMesh = addMesh(procedural::createBeveledBox({5.6f, 0.44f, 0.16f}, 0.02f, 2));
    for (int i = 0; i < 14; ++i) {
        f32 z = -15.4f + static_cast<f32>(i) * 1.48f;
        placeStatic(louverMesh, darkConcreteMat, {0.0f, 10.35f, z}, {-26.0f, 0.0f, 0.0f});
    }

    // Towering brutalist colonnade rising straight out of the dark reflecting water
    u32 megaPillarMesh = addMesh(procedural::createBeveledBox({0.68f, 5.3f, 0.92f}, 0.04f, 3));
    u32 ribColMesh     = addMesh(procedural::createFlutedColumn(0.46f, 10.4f, 16, 64, 8));
    for (int i = 0; i < 6; ++i) {
        f32 z = 4.2f - static_cast<f32>(i) * 3.4f;
        placeStatic(megaPillarMesh, monolithMat, {-5.2f, 5.3f, z});
        placeStatic(megaPillarMesh, monolithMat, { 5.2f, 5.3f, z});
        if (i % 2 == 1) {
            placeStatic(ribColMesh, darkConcreteMat, {-9.2f, 0.0f, z});
            placeStatic(ribColMesh, darkConcreteMat, { 9.2f, 0.0f, z});
        }
    }

    // Stepped obsidian & travertine central archive dais + low water-skimming causeway stones
    u32 daisBaseMesh = addMesh(procedural::createBeveledBox({2.95f, 0.16f, 2.65f}, 0.025f, 3));
    u32 daisMidMesh  = addMesh(procedural::createBeveledBox({2.25f, 0.22f, 1.95f}, 0.025f, 3));
    u32 daisTopMesh  = addMesh(procedural::createBeveledBox({1.55f, 0.28f, 1.35f}, 0.025f, 3));
    u32 stepPadMesh  = addMesh(procedural::createBeveledBox({0.95f, 0.105f, 0.58f}, 0.018f, 3));
    placeStatic(daisBaseMesh, monolithMat,     {0.0f, 0.16f, -3.20f});
    placeStatic(daisMidMesh,  obsidianDaisMat, {0.0f, 0.22f, -3.20f});
    placeStatic(daisTopMesh,  obsidianDaisMat, {0.0f, 0.28f, -3.20f});
    for (int s = 0; s < 5; ++s) {
        placeStatic(stepPadMesh, obsidianDaisMat, {0.0f, 0.095f, 0.35f + static_cast<f32>(s) * 1.32f});
    }

    // Translucent subsurface-scattering amber archive monolith slabs flanking the central Brutalist Archive Sculpture
    u32 steleMesh = addMesh(procedural::createBeveledBox({0.46f, 1.75f, 0.085f}, 0.030f, 4));
    u32 steleBase = addMesh(procedural::createBeveledBox({0.56f, 0.14f, 0.24f}, 0.015f, 2));
    for (f32 sx : {-2.25f, 2.25f}) {
        placeStatic(steleBase, bronzeMat,     {sx, 0.24f, -3.95f}, {0.0f, sx < 0.0f ? 16.0f : -16.0f, 0.0f});
        placeStatic(steleMesh, amberSteleMat, {sx, 2.12f, -3.95f}, {0.0f, sx < 0.0f ? 16.0f : -16.0f, 0.0f});
    }

    // Monumental Central Brutalist Sculpture: Physically Mounted Forged-Bronze Cradle Arms & Torus Portal Holding a Dispersive Topaz Core
    placeStatic(addMesh(procedural::createBeveledBox({0.62f, 0.34f, 0.62f}, 0.03f, 3)), obsidianDaisMat, {0.0f, 0.90f, -3.20f});
    placeStatic(addMesh(procedural::createSculptureStand(0.44f, 0.36f)), bronzeMat, {0.0f, 1.24f, -3.20f});
    u32 armMesh = addMesh(procedural::createBeveledBox({0.055f, 0.34f, 0.055f}, 0.015f, 3));
    placeStatic(armMesh, bronzeMat, {-0.26f, 1.66f, -3.20f}, {0.0f, 0.0f,  24.0f});
    placeStatic(armMesh, bronzeMat, { 0.26f, 1.66f, -3.20f}, {0.0f, 0.0f, -24.0f});
    placeStatic(addMesh(procedural::createFlutedColumn(0.038f, 0.56f, 8, 20, 2)), bronzeMat, {0.0f, 1.48f, -3.20f});
    placeStatic(addMesh(procedural::createTorusKnot(2, 3, 0.68f, 0.22f, 0.115f, 192, 32)), bronzeMat,
                {0.0f, 2.02f, -3.20f}, {18.0f, 32.0f, 0.0f});
    placeStatic(addMesh(procedural::createBrilliantCutGem(0.28f)), topazRelicMat,
                {0.0f, 2.04f, -3.20f}, {22.0f, -24.0f, 0.0f});

    // Motivated overhead golden-sodium louver spotlights grazing BOTH left & right colonnades so the entire reflecting pool shimmers with contrast!
    addSpotLight({-3.6f, 12.2f, -8.8f}, glm::normalize(glm::vec3(-2.4f, 0.2f,  1.2f) - glm::vec3(-3.6f, 12.2f, -8.8f)),
                 {1.00f, 0.50f, 0.12f}, 265000.0f, 8.5f, 19.5f, 0.10f, 34.0f);
    addSpotLight({ 3.6f, 12.2f, -7.8f}, glm::normalize(glm::vec3( 1.2f, 0.3f,  0.8f) - glm::vec3( 3.6f, 12.2f, -7.8f)),
                 {1.00f, 0.44f, 0.10f}, 255000.0f, 8.5f, 19.5f, 0.10f, 34.0f);
    // Dedicated tight rear backlights directly behind EACH translucent subsurface amber stele (molten-honey core + burnt-amber rim!)
    addSpotLight({-2.42f, 2.15f, -5.25f}, glm::normalize(glm::vec3(-2.22f, 2.08f, -3.95f) - glm::vec3(-2.42f, 2.15f, -5.25f)),
                 {1.00f, 0.46f, 0.07f}, 185000.0f, 9.0f, 22.0f, 0.09f, 12.0f);
    addSpotLight({ 2.42f, 2.15f, -5.25f}, glm::normalize(glm::vec3( 2.22f, 2.08f, -3.95f) - glm::vec3( 2.42f, 2.15f, -5.25f)),
                 {1.00f, 0.46f, 0.07f}, 185000.0f, 9.0f, 22.0f, 0.09f, 12.0f);

    m_env.cameraPresets = {
        {"Wallace Archive Hero — 42mm",    { 0.00f, 1.16f,  7.35f}, { 0.00f, 1.68f, -3.20f}, 42.0f, 4.0f},
        {"Sculpture Silhouette — 80mm",    { 0.48f, 1.72f,  1.85f}, { 0.00f, 2.05f, -3.20f}, 80.0f, 4.5f},
        {"Water Caustics Low — 35mm",      {-2.45f, 0.52f,  4.65f}, { 0.15f, 1.65f, -3.40f}, 35.0f, 4.0f},
        {"Louver Blades Upward — 38mm",    { 1.95f, 0.88f,  2.95f}, {-0.60f, 5.40f, -5.80f}, 38.0f, 4.0f},
        {"Amber Monolith & Topaz — 70mm",  { 2.25f, 1.78f,  0.35f}, { 0.55f, 1.95f, -3.35f}, 70.0f, 4.5f},
    };
}

void Scene::buildKinoNoirRainAlley() {
    // Greig Fraser (The Batman) / Ridley Scott Midnight Rain Alley: 1969 Charger headlights blazing through pouring 3D rain & wet puddles
    m_env.defaultRenderScale = 0.77f;
    m_env.interactiveRenderScale = 0.77f;
    m_env.envMapPath.clear();
    m_env.envMapIntensity = 0.0f;
    m_env.sunDir = glm::normalize(glm::vec3(-0.28f, 0.72f, -0.63f));
    m_env.sunIntensity = 1800.0f; // faint cold midnight moon rim
    m_env.sunColor = glm::vec3(0.32f, 0.52f, 0.95f);
    m_env.skyTurbidity = 3.2f;
    m_env.skyExposure = 0.018f;
    m_env.fogDensity = 0.016f;
    m_env.fogHeightFalloff = 0.18f;
    m_env.godRayStrength = 0.92f;
    m_env.hgG = 0.78f;

    // Night Anamorphic 48mm @ f/4.5, 1/10.1136s, ISO 200 -> EV100 = 6.68 (keeps full 5.3m Charger body, BFGoodrich tires & R/T stripe Sponza-sharp!)
    m_env.defaultCamPos = glm::vec3(3.15f, 1.14f, 3.55f);
    m_env.defaultOrbitTarget = glm::vec3(-0.65f, 0.72f, -1.75f);
    glm::vec3 defFwd = glm::normalize(m_env.defaultOrbitTarget - m_env.defaultCamPos);
    m_env.defaultYawDeg = glm::degrees(std::atan2(defFwd.z, defFwd.x));
    m_env.defaultPitchDeg = glm::degrees(std::asin(std::clamp(defFwd.y, -0.99f, 0.99f)));
    m_env.defaultFocalMm = 48.0f;
    m_env.defaultFStop = 4.5f;
    m_env.defaultShutterInv = 10.11358f;
    m_env.defaultISO = 200.0f;
    m_env.defaultExpComp = 0.0f;
    m_env.defaultFocusDist = glm::length(m_env.defaultOrbitTarget - m_env.defaultCamPos);
    m_env.exposureEV100 = 6.68f;

    // Authored Pouring Storm Rain, Mirror Puddles, Anamorphic Flare & Noir Grade
    m_env.defaultRainWetness = 0.96f;
    m_env.defaultPuddleCoverage = 0.78f;
    m_env.defaultRainIntensity = 0.72f;
    m_env.defaultWaterCaustics = 0.85f;
    m_env.defaultDofEnabled = true;
    m_env.defaultAnamorphicFlare = true;
    m_env.defaultFlareStrength = 0.20f;
    m_env.defaultColorGrading = true;
    m_env.defaultColorTemp = -0.03f;
    m_env.defaultColorTint = -0.02f;
    m_env.defaultColorContrast = 1.18f;
    m_env.defaultColorSaturation = 1.06f;
    m_env.defaultBloomStrength = 0.020f;
    m_env.defaultVignette = true;
    m_env.defaultVignetteStrength = 0.28f;
    m_env.defaultFilmGrain = true;
    m_env.defaultGrainStrength = 0.008f;

    u32 asphaltMat   = addMaterial(materials::makeMatte("NoirRainAsphalt", {0.045f, 0.047f, 0.052f}, 0.58f, ProceduralMaterialType::ArchitecturalConcrete, 1.6f));
    u32 sidewalkMat  = addMaterial(materials::makeMatte("WetConcreteCurb", {0.075f, 0.078f, 0.084f}, 0.64f, ProceduralMaterialType::ArchitecturalConcrete, 0.9f));
    u32 alleyWallMat = addMaterial(materials::makeMatte("DarkAlleyMasonry", {0.052f, 0.048f, 0.046f}, 0.82f, ProceduralMaterialType::ArchitecturalConcrete, 0.55f));
    u32 darkSteelMat = addMaterial(materials::makeMetal("WetFireEscapeSteel", {0.12f, 0.13f, 0.15f}, 0.34f, ProceduralMaterialType::BrushedMetal, 2.5f, 0.3f));
    u32 headlightMat = addMaterial(materials::makeEmissive("ChargerHalogenLens", {1.00f, 0.82f, 0.50f}, 68000.0f));
    u32 taillightMat = addMaterial(materials::makeEmissive("ChargerCrimsonTail", {1.00f, 0.04f, 0.06f}, 34000.0f));

    auto placeStatic = [&](u32 mesh, u32 mat, glm::vec3 pos, glm::vec3 rotDeg = {0,0,0}, glm::vec3 scl = {1,1,1}, bool castShadow = true) -> Entity {
        Entity e = m_registry.create();
        Transform tf{pos, glm::quat(glm::radians(rotDeg)), scl};
        m_registry.emplace<Transform>(e, tf);
        m_registry.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
        m_registry.emplace<MeshRenderer>(e, MeshRenderer{mesh, mat, true, castShadow});
        return e;
    };

    // Wet asphalt alley roadway + raised concrete sidewalks + physics plane
    u32 roadMesh = addMesh(procedural::createSubdividedPlane(12.0f, 38.0f, 8, 16, false));
    Entity floorE = placeStatic(roadMesh, asphaltMat, {0.0f, 0.0f, -4.5f});
    m_registry.emplace<Collider>(floorE, Collider{ColliderShape::Plane, 0.0f, {}, {0,1,0}, 0.0f});
    m_registry.emplace<RigidBody>(floorE, RigidBody{{}, {}, 0.0f, glm::vec3(0.0f), 0.4f, 0.6f, 0.0f, 0.0f, true, false});

    u32 curbMesh = addMesh(procedural::createBeveledBox({0.95f, 0.085f, 18.5f}, 0.02f, 2));
    placeStatic(curbMesh, sidewalkMat, {-4.65f, 0.085f, -4.5f});
    placeStatic(curbMesh, sidewalkMat, { 4.65f, 0.085f, -4.5f});

    // Towering urban canyon facades, recessed pilasters, overhead bridge archway & steel fire-escape girders
    u32 canyonWallMesh = addMesh(procedural::createBox({0.45f, 6.8f, 19.0f}));
    u32 endWallMesh    = addMesh(procedural::createBox({6.2f,  6.8f, 0.45f}));
    u32 pilasterMesh   = addMesh(procedural::createBeveledBox({0.34f, 6.5f, 0.42f}, 0.025f, 2));
    u32 girderMesh     = addMesh(procedural::createBeveledBox({5.5f, 0.16f, 0.18f}, 0.015f, 2));
    u32 alleyArchMesh  = addMesh(procedural::createArchway(9.8f, 7.6f, 1.35f, 1.15f, 32));
    placeStatic(canyonWallMesh, alleyWallMat, {-5.65f, 6.6f, -4.5f});
    placeStatic(canyonWallMesh, alleyWallMat, { 5.65f, 6.6f, -4.5f});
    placeStatic(endWallMesh,    alleyWallMat, { 0.0f,  6.6f, -23.0f});
    placeStatic(endWallMesh,    alleyWallMat, { 0.0f,  6.6f,  13.5f});
    placeStatic(alleyArchMesh,  alleyWallMat, { 0.0f,  0.0f, -10.2f});

    for (int i = 0; i < 8; ++i) {
        f32 z = 9.5f - static_cast<f32>(i) * 3.8f;
        placeStatic(pilasterMesh, alleyWallMat, {-5.05f, 6.4f, z});
        placeStatic(pilasterMesh, alleyWallMat, { 5.05f, 6.4f, z});
        if (i % 2 == 0) {
            placeStatic(girderMesh, darkSteelMat, {0.0f, 6.25f, z});
        }
    }

    namespace fs = std::filesystem;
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

    GltfImportOptions opt{};
    opt.authoredMaterialsOnly = true;
    opt.autoPlayAnimations = false;

    // 1. Hero 1969 Dodge Charger R/T angled 3/4 toward camera-left so twin halogen beams slice across the wet puddles without blinding the lens!
    const glm::vec3 chargerPos(-0.75f, 0.0f, -1.85f);
    const f32 chargerYawDeg = 64.0f;
    if (auto p = resolveCar("charger.glb", "charger/fitted.glb"); !p.empty()) {
        opt.yawRad = glm::radians(chargerYawDeg);
        loadGltfScene(p.string(), *this, chargerPos, 1.0f, opt);
    }
    // 2. Background Lancia Stratos parked deeper beneath the misty alley archway
    if (auto p = resolveCar("stratos.glb", "stratos/fitted.glb", "C:/Users/alexf/Documents/ChatGPT/cybr/stratos-master/whole-body/Stratos.glb"); !p.empty()) {
        opt.yawRad = glm::radians(118.0f);
        loadGltfScene(p.string(), *this, {0.85f, 0.004f, -11.4f}, 1.0f, opt);
    }

    // Exact Charger local-to-world basis (native GLB faces -X, yaw=+90 faces +Z)
    const f32 rad = glm::radians(chargerYawDeg);
    const glm::mat3 rotY(
        glm::vec3( std::cos(rad), 0.0f, -std::sin(rad)),
        glm::vec3( 0.0f,          1.0f,  0.0f),
        glm::vec3( std::sin(rad), 0.0f,  std::cos(rad))
    );
    const glm::vec3 carFront = rotY * glm::vec3(-1.0f, 0.0f, 0.0f);
    const glm::vec3 carRight = rotY * glm::vec3( 0.0f, 0.0f, 1.0f);

    // Twin warm-halogen Charger headlight cones raking diagonally across the pouring rain & puddles (no floating exterior bulbs!)
    glm::vec3 beamDir = glm::normalize(carFront + glm::vec3(0.0f, -0.115f, 0.0f));
    for (f32 side : {-0.64f, 0.64f}) {
        glm::vec3 hlPos = chargerPos + carFront * 2.54f + carRight * side + glm::vec3(0.0f, 0.65f, 0.0f);
        addSpotLight(hlPos, beamDir, {1.00f, 0.78f, 0.44f}, 24000.0f, 7.5f, 18.5f, 0.05f, 24.0f);
    }
    // Subtle recessed crimson tail-light strip tucked flush inside the rear bezel + wet-puddle crimson spill
    u32 tailBarMesh = addMesh(procedural::createBeveledBox({0.012f, 0.030f, 0.54f}, 0.004f, 2));
    u32 sleekTailMat = addMaterial(materials::makeEmissive("ChargerSleekCrimsonTail", {1.00f, 0.03f, 0.05f}, 6500.0f));
    glm::vec3 tailPos = chargerPos - carFront * 2.52f + glm::vec3(0.0f, 0.71f, 0.0f);
    placeStatic(tailBarMesh, sleekTailMat, tailPos, {0.0f, chargerYawDeg, 0.0f}, {1.0f, 1.0f, 1.0f}, false);
    addSpotLight(tailPos - carFront * 0.16f, glm::normalize(-carFront + glm::vec3(0.0f, -0.45f, 0.0f)),
                 {1.00f, 0.03f, 0.06f}, 14500.0f, 16.0f, 38.0f, 0.08f, 14.0f);

    // Gordon Willis / Greig Fraser top-down sodium alley streetlamp rim-lighting the wet Charger roof, hood creases & falling rain
    glm::vec3 sodiumPos(-0.45f, 5.15f, -1.95f);
    glm::vec3 sodiumDir = glm::normalize(glm::vec3(-0.75f, 0.4f, -1.85f) - sodiumPos);
    spawnSpotlightFixture(sodiumPos, sodiumDir, {1.00f, 0.56f, 0.16f}, 36000.0f);
    addSpotLight(sodiumPos + sodiumDir * 0.12f, sodiumDir, {1.00f, 0.56f, 0.16f}, 92000.0f, 13.0f, 30.0f, 0.09f, 18.0f);

    // Subtle cool steel-cyan moonlight/alley edge kicker carving out the passenger-side muscle fender & wet asphalt puddles
    addSpotLight({3.85f, 4.65f, -4.85f}, glm::normalize(glm::vec3(-0.35f, 0.45f, -1.65f) - glm::vec3(3.85f, 4.65f, -4.85f)),
                 {0.34f, 0.72f, 1.00f}, 32000.0f, 14.0f, 32.0f, 0.10f, 18.0f);

    // Distant second sodium streetlamp illuminating the background archway & Lancia Stratos silhouette
    glm::vec3 farLampPos(0.75f, 5.35f, -11.2f);
    glm::vec3 farLampDir = glm::normalize(glm::vec3(0.85f, 0.4f, -11.4f) - farLampPos);
    spawnSpotlightFixture(farLampPos, farLampDir, {1.00f, 0.50f, 0.12f}, 28000.0f);
    addSpotLight(farLampPos + farLampDir * 0.12f, farLampDir, {1.00f, 0.50f, 0.12f}, 56000.0f, 15.0f, 34.0f, 0.09f, 18.0f);

    // Vertical wet-wall neon sign tubes motivating arterial-crimson & jade-cyan puddle specular streaks
    spawnNeonTubeFixture({-4.92f, 2.85f, -3.40f}, {0.0f, 1.0f, 0.0f}, 2.15f, 0.036f, {1.00f, 0.06f, 0.16f}, 26000.0f);
    addPointLight({-4.55f, 2.85f, -3.40f}, {1.00f, 0.06f, 0.16f}, 7500.0f, 0.16f, 11.0f);
    spawnNeonTubeFixture({ 4.92f, 3.15f, -7.20f}, {0.0f, 1.0f, 0.0f}, 2.35f, 0.036f, {0.06f, 0.92f, 0.76f}, 24000.0f);
    addPointLight({ 4.55f, 3.15f, -7.20f}, {0.06f, 0.92f, 0.76f}, 6800.0f, 0.16f, 11.0f);

    m_env.cameraPresets = {
        {"The Batman Headlight Rain — 48mm", { 3.15f, 1.14f,  3.55f}, {-0.65f, 0.72f, -1.75f}, 48.0f, 4.5f},
        {"Crimson Tail-Light Puddle — 52mm", { 2.35f, 0.78f, -7.95f}, {-0.55f, 0.64f, -2.55f}, 52.0f, 5.0f, 4.25f},
        {"Low Puddle Headlight Slash — 40mm",{ 1.85f, 0.52f,  4.15f}, {-1.25f, 0.68f, -1.25f}, 40.0f, 4.5f},
        {"Deep Wet Alley & Stratos — 35mm",  { 2.25f, 1.42f,  5.60f}, {-0.15f, 0.95f, -5.80f}, 35.0f, 4.5f},
        {"Rain-Beaded Fender Macro — 85mm",  { 1.65f, 1.08f,  0.85f}, {-0.55f, 0.76f, -1.45f}, 85.0f, 5.0f},
    };
}

void Scene::buildKinoVenetianNoir() {
    // Jordan Cronenweth (Blade Runner Deckard/Tyrell Office) & Classic 1940s Noir:
    // 24 physical 3D Venetian blind slats projecting razor volumetric smoke ribbons & zebra stripes across walnut, steel & bourbon
    m_env.defaultRenderScale = 0.77f;
    m_env.interactiveRenderScale = 0.77f;
    m_env.envMapPath.clear();
    m_env.envMapIntensity = 0.0f;
    // External blazing amber sun entering through the tall left window (-X -> +X at 24.2 deg elevation)
    m_env.sunDir = glm::normalize(glm::vec3(-0.89f, 0.41f, -0.18f));
    m_env.sunIntensity = 420000.0f;
    m_env.sunColor = glm::vec3(1.00f, 0.62f, 0.24f);
    m_env.skyTurbidity = 5.6f;
    m_env.skyExposure = 0.22f;
    m_env.fogDensity = 0.036f;
    m_env.fogHeightFalloff = 0.08f;
    m_env.godRayStrength = 1.0f;
    m_env.hgG = 0.86f;

    // 55mm Cinema Prime @ f/4.5, 1/20s, ISO 100 -> EV100 = 8.66 (keeps 2011 pistol, walnut wood grain & bourbon glass Sponza-sharp!)
    m_env.defaultCamPos = glm::vec3(2.05f, 1.36f, 2.35f);
    m_env.defaultOrbitTarget = glm::vec3(-0.55f, 0.94f, -0.15f);
    glm::vec3 defFwd = glm::normalize(m_env.defaultOrbitTarget - m_env.defaultCamPos);
    m_env.defaultYawDeg = glm::degrees(std::atan2(defFwd.z, defFwd.x));
    m_env.defaultPitchDeg = glm::degrees(std::asin(std::clamp(defFwd.y, -0.99f, 0.99f)));
    m_env.defaultFocalMm = 55.0f;
    m_env.defaultFStop = 4.5f;
    m_env.defaultShutterInv = 20.0f;
    m_env.defaultISO = 100.0f;
    m_env.defaultExpComp = 0.0f;
    m_env.defaultFocusDist = glm::length(m_env.defaultOrbitTarget - m_env.defaultCamPos);
    m_env.exposureEV100 = 8.66f;

    m_env.defaultDofEnabled = true;
    m_env.defaultColorGrading = true;
    m_env.defaultColorTemp = 0.08f;
    m_env.defaultColorTint = -0.01f;
    m_env.defaultColorContrast = 1.18f;
    m_env.defaultColorSaturation = 1.04f;
    m_env.defaultBloomStrength = 0.020f;
    m_env.defaultVignette = true;
    m_env.defaultVignetteStrength = 0.28f;
    m_env.defaultFilmGrain = true;
    m_env.defaultGrainStrength = 0.009f;

    // Neo-Noir Office Materials
    u32 walnutFloorMat = addMaterial(materials::makeClearcoat("NoirWalnutParquet", {0.13f, 0.070f, 0.034f}, 0.34f, 0.65f, 0.12f));
    m_materials[walnutFloorMat].gpu.proceduralType = static_cast<u32>(ProceduralMaterialType::WalnutWood);
    m_materials[walnutFloorMat].gpu.proceduralScale = 6.8f;
    u32 walnutDeskMat  = addMaterial(materials::makeClearcoat("ExecutiveWalnutDesk", {0.18f, 0.092f, 0.042f}, 0.24f, 0.92f, 0.04f));
    m_materials[walnutDeskMat].gpu.proceduralType = static_cast<u32>(ProceduralMaterialType::WalnutWood);
    m_materials[walnutDeskMat].gpu.proceduralScale = 1.8f;
    u32 darkPlasterMat = addMaterial(materials::makeMatte("NoirCharcoalWall", {0.055f, 0.052f, 0.050f}, 0.84f, ProceduralMaterialType::ArchitecturalConcrete, 1.1f));
    u32 wainscotMat    = addMaterial(materials::makeClearcoat("DarkWalnutWainscot", {0.095f, 0.052f, 0.026f}, 0.38f, 0.45f, 0.16f));
    u32 blindSlatMat   = addMaterial(materials::makeMetal("VenetianBlindSlat", {0.24f, 0.21f, 0.18f}, 0.28f));
    u32 leatherPadMat  = addMaterial(materials::makeMatte("DeskLeatherBlotter", {0.028f, 0.026f, 0.028f}, 0.48f));
    u32 brassMat       = addMaterial(materials::makeMetal("VintageBankerBrass", {0.86f, 0.64f, 0.28f}, 0.18f, ProceduralMaterialType::BrushedMetal, 3.5f, 0.35f));
    u32 emeraldShadeMat= addMaterial(materials::makeSubsurface("BankerCasedEmeraldOpaline", {0.015f, 0.28f, 0.09f}, {0.05f, 0.92f, 0.28f}, 0.95f, 0.16f));
    m_materials[emeraldShadeMat].gpu.clearcoat = 0.28f;
    m_materials[emeraldShadeMat].gpu.clearcoatRoughness = 0.05f;
    // Soft internal opaline green illumination from the 2200K filament diffusing through the cased emerald glass hood
    m_materials[emeraldShadeMat].gpu.emissive = glm::vec4(0.06f, 0.78f, 0.24f, 42.0f);
    u32 lampBulbMat    = addMaterial(materials::makeEmissive("WarmTungstenFilament", {1.00f, 0.62f, 0.22f}, 4200.0f));
    u32 crystalGlassMat= addMaterial(materials::makeGlass("CutCrystalTumbler", {0.995f, 0.997f, 1.00f}, 0.006f, 1.54f, {0.04f, 0.03f, 0.02f}, 0.018f));
    u32 bourbonGlassMat= addMaterial(materials::makeGlass("AgedKentuckyBourbon", {1.00f, 0.66f, 0.24f}, 0.005f, 1.36f, {0.35f, 3.80f, 14.5f}, 0.008f));
    u32 velvetCurtMat  = addMaterial(materials::makeVelvet("NoirBurgundyDrape", {0.085f, 0.014f, 0.018f}, 0.88f, 0.72f));

    auto placeStatic = [&](u32 mesh, u32 mat, glm::vec3 pos, glm::vec3 rotDeg = {0,0,0}, glm::vec3 scl = {1,1,1}, bool castShadow = true) -> Entity {
        Entity e = m_registry.create();
        Transform tf{pos, glm::quat(glm::radians(rotDeg)), scl};
        m_registry.emplace<Transform>(e, tf);
        m_registry.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
        m_registry.emplace<MeshRenderer>(e, MeshRenderer{mesh, mat, true, castShadow});
        return e;
    };

    // Light-tight enclosed 7.2m x 8.4m x 4.0m detective office
    u32 floorMesh = addMesh(procedural::createSubdividedPlane(7.4f, 8.6f, 4, 4, false));
    Entity floorE = placeStatic(floorMesh, walnutFloorMat, {0.0f, 0.0f, 0.0f});
    m_registry.emplace<Collider>(floorE, Collider{ColliderShape::Plane, 0.0f, {}, {0,1,0}, 0.0f});
    m_registry.emplace<RigidBody>(floorE, RigidBody{{}, {}, 0.0f, glm::vec3(0.0f), 0.4f, 0.6f, 0.0f, 0.0f, true, false});

    // Ceiling, right wall, front wall, back wall + coffered ceiling beams
    placeStatic(addMesh(procedural::createBox({3.8f, 0.18f, 4.4f})), darkPlasterMat, {0.0f, 4.10f, 0.0f});
    placeStatic(addMesh(procedural::createBox({0.20f, 2.15f, 4.4f})), darkPlasterMat, {3.65f, 2.05f, 0.0f});
    placeStatic(addMesh(procedural::createBox({3.8f, 2.15f, 0.20f})), darkPlasterMat, {0.0f, 2.05f, -4.25f});
    placeStatic(addMesh(procedural::createBox({3.8f, 2.15f, 0.20f})), darkPlasterMat, {0.0f, 2.05f,  4.25f});

    u32 cofferBeamMesh = addMesh(procedural::createBeveledBox({3.65f, 0.11f, 0.14f}, 0.015f, 2));
    for (int b = -2; b <= 2; ++b) {
        placeStatic(cofferBeamMesh, wainscotMat, {0.0f, 3.84f, static_cast<f32>(b) * 1.55f});
    }

    // Left Window Wall (x = -3.60m) watertight around tall Venetian window opening: z in [-1.65, +1.05], y in [0.85, 3.45]
    placeStatic(addMesh(procedural::createBox({0.20f, 0.425f, 4.4f})), wainscotMat,    {-3.60f, 0.425f,  0.0f});   // bottom sill wall
    placeStatic(addMesh(procedural::createBox({0.20f, 0.40f,  4.4f})), darkPlasterMat, {-3.60f, 3.85f,   0.0f});   // top header wall
    placeStatic(addMesh(procedural::createBox({0.20f, 1.30f, 1.35f})), darkPlasterMat, {-3.60f, 2.15f,  -3.00f});  // rear jamb wall
    placeStatic(addMesh(procedural::createBox({0.20f, 1.30f, 1.65f})), darkPlasterMat, {-3.60f, 2.15f,   2.70f});  // front jamb wall
    // Window sill & casing trim
    placeStatic(addMesh(procedural::createBeveledBox({0.26f, 0.03f, 1.44f}, 0.008f, 2)), wainscotMat, {-3.56f, 0.85f, -0.30f});
    placeStatic(addMesh(procedural::createBeveledBox({0.24f, 0.04f, 1.44f}, 0.008f, 2)), wainscotMat, {-3.56f, 3.45f, -0.30f});

    // 24 Physical 3D Horizontal Venetian Window Blind Slats + Vertical Ladder Tapes!
    // Exact geometry: 11.6cm wide horizontal slats pitched every 10.6cm produce 42% razor sun stripes / 58% velvet shadow stripes at 24.2 deg sun elevation!
    u32 slatMesh = addMesh(procedural::createBox({0.058f, 0.0045f, 1.34f}));
    for (int s = 0; s < 24; ++s) {
        f32 sy = 0.93f + static_cast<f32>(s) * 0.105f;
        placeStatic(slatMesh, blindSlatMat, {-3.55f, sy, -0.30f});
    }
    u32 cordMesh = addMesh(procedural::createBox({0.008f, 1.28f, 0.012f}));
    for (f32 cz : {-1.32f, -0.30f, 0.72f}) {
        placeStatic(cordMesh, blindSlatMat, {-3.55f, 2.16f, cz});
    }
    // Exterior dark city building across the street (below the 24-deg sun path!) so looking out the blinds shows urban architecture
    placeStatic(addMesh(procedural::createBox({0.4f, 2.5f, 14.0f})), darkPlasterMat, {-18.5f, 2.3f, -1.0f});

    // Gathered dark burgundy velvet valence drape framing the rear window jamb (windScale = 0 indoors so closed-office shots stay 100% still)
    placeStatic(addMesh(procedural::createCurtainRod(0.62f, 0.022f)), brassMat, {-3.34f, 3.55f, -1.96f}, {0.0f, 90.0f, 0.0f});
    Entity officeDrape = createClothBanner({-3.34f, 3.51f, -1.96f}, 0.52f, 3.35f, 18, 32, velvetCurtMat, 90.0f);
    m_registry.get<ClothBody>(officeDrape).windScale = 0.0f;

    // Rear wall architectural walnut bookcases & pilasters catching the diagonal Venetian blind shadow stripes
    u32 bookcasePillar = addMesh(procedural::createBeveledBox({0.24f, 1.72f, 0.18f}, 0.015f, 2));
    u32 shelfPlank     = addMesh(procedural::createBeveledBox({1.85f, 0.025f, 0.16f}, 0.006f, 2));
    for (int p = -2; p <= 2; ++p) {
        placeStatic(bookcasePillar, wainscotMat, {static_cast<f32>(p) * 0.92f, 1.72f, -3.96f});
    }
    for (int sh = 1; sh <= 5; ++sh) {
        placeStatic(shelfPlank, wainscotMat, {0.0f, static_cast<f32>(sh) * 0.58f, -3.98f});
    }

    // Executive Sculpted Dark Walnut Desk positioned directly inside the Venetian sun-stripe zone (top at y = 0.78m)
    const glm::vec3 deskPos(-0.55f, 0.0f, -0.20f);
    placeStatic(addMesh(procedural::createBeveledBox({0.52f, 0.032f, 1.02f}, 0.012f, 3)), walnutDeskMat, deskPos + glm::vec3(0.0f, 0.748f, 0.0f));
    placeStatic(addMesh(procedural::createBeveledBox({0.44f, 0.36f,  0.26f}, 0.012f, 3)), wainscotMat,   deskPos + glm::vec3(0.0f, 0.36f, -0.68f));
    placeStatic(addMesh(procedural::createBeveledBox({0.44f, 0.36f,  0.26f}, 0.012f, 3)), wainscotMat,   deskPos + glm::vec3(0.0f, 0.36f,  0.68f));
    placeStatic(addMesh(procedural::createBeveledBox({0.03f, 0.32f,  0.44f}, 0.008f, 2)), wainscotMat,   deskPos + glm::vec3(-0.38f, 0.38f, 0.0f));
    // Leather desk blotter pad
    placeStatic(addMesh(procedural::createBeveledBox({0.30f, 0.005f, 0.48f}, 0.003f, 2)), leatherPadMat, deskPos + glm::vec3(0.06f, 0.785f, 0.06f));

    // Modeled Firearms on the Walnut Desk catching razor Venetian blind specular highlights
    namespace fs = std::filesystem;
    auto resolveFirearm = [](const std::string& relAsset, const std::string& relCybrGeo) -> fs::path {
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
    opt.autoPlayAnimations = false;
    u32 gunStandMat = addMaterial(materials::makeMetal("NoirAnodizedStand", {0.12f, 0.13f, 0.15f}, 0.28f));
    u32 padSmallMesh = addMesh(procedural::createBeveledBox({0.15f, 0.012f, 0.10f}, 0.004f, 2));
    // Hero foreground prop: CYBR-2011 Pistol physically locked into a contoured anodized-titanium magwell cradle & dust-cover rest!
    // Pistol origin is deskPos + (0.07, 0.945, 0.34) yawed +24 deg (forward barrel axis = (+cos(24), 0, -sin(24)) or (+sin(24), 0, +cos(24))):
    // Keep a single clean sculpted magwell cradle block gripping the grip base + base plinth (eliminates off-axis floating front peg!)
    placeStatic(padSmallMesh, gunStandMat, deskPos + glm::vec3(0.12f, 0.800f, 0.34f), {0.0f, 24.0f, 0.0f});
    placeStatic(addMesh(procedural::createBeveledBox({0.036f, 0.036f, 0.026f}, 0.005f, 3)), gunStandMat,
                deskPos + glm::vec3(0.080f, 0.836f, 0.318f), {0.0f, 24.0f, -15.0f});
    if (auto p = resolveFirearm("cybr_2011_game_lod0.glb", "cybr_2011_pistol/cybr_2011_game_lod0.glb"); !p.empty()) {
        opt.yawRad = glm::radians(24.0f);
        loadGltfScene(p.string(), *this, deskPos + glm::vec3(0.07f, 0.812f + 0.133f, 0.34f), 1.0f, opt);
    }

    // Smooth 72-slice lathe helper for authentic high-curvature crystal rocks glass, internal bourbon pour & curved Banker's lamp hood!
    auto buildSmoothLathe = [](const char* name, const std::vector<glm::vec2>& prof, u32 segsU) -> MeshData {
        MeshData mesh;
        mesh.name = name;
        const f32 twoPi = glm::two_pi<f32>();
        const u32 nP = static_cast<u32>(prof.size());
        for (u32 iy = 0; iy < nP; ++iy) {
            f32 v = static_cast<f32>(iy) / static_cast<f32>(std::max(1u, nP - 1u));
            for (u32 ix = 0; ix <= segsU; ++ix) {
                f32 u = static_cast<f32>(ix) / static_cast<f32>(segsU);
                f32 phi = u * twoPi;
                VertexGPU vert{};
                vert.position = glm::vec3(prof[iy].x * std::cos(phi), prof[iy].y, prof[iy].x * std::sin(phi));
                vert.u = u;
                vert.v = v;
                mesh.vertices.push_back(vert);
            }
        }
        for (u32 iy = 0; iy + 1 < nP; ++iy) {
            for (u32 ix = 0; ix < segsU; ++ix) {
                u32 a = iy * (segsU + 1) + ix;
                u32 b = a + segsU + 1;
                mesh.indices.push_back(a);
                mesh.indices.push_back(b);
                mesh.indices.push_back(a + 1);
                mesh.indices.push_back(a + 1);
                mesh.indices.push_back(b);
                mesh.indices.push_back(b + 1);
            }
        }
        recomputeNormalsAndTangents(mesh);
        return mesh;
    };

    // Heavy-Sham Crystal Rocks / Old-Fashioned Whiskey Tumbler (26 smooth profile rings x 80 radial slices) + Nested Aged Bourbon Pour!
    std::vector<glm::vec2> tumblerProf = {
        {0.0000f, 0.0000f}, {0.0360f, 0.0000f}, {0.0398f, 0.0016f}, {0.0412f, 0.0050f},
        {0.0416f, 0.0160f}, {0.0422f, 0.0300f}, {0.0430f, 0.0460f}, {0.0438f, 0.0620f},
        {0.0445f, 0.0780f}, {0.0450f, 0.0900f}, {0.0450f, 0.0942f}, {0.0442f, 0.0962f},
        {0.0426f, 0.0970f}, {0.0410f, 0.0962f}, {0.0403f, 0.0942f}, {0.0398f, 0.0780f},
        {0.0391f, 0.0620f}, {0.0384f, 0.0460f}, {0.0378f, 0.0300f}, {0.0366f, 0.0235f},
        {0.0335f, 0.0205f}, {0.0240f, 0.0192f}, {0.0000f, 0.0188f}
    };
    std::vector<glm::vec2> bourbonProf = {
        {0.0000f, 0.0190f}, {0.0245f, 0.0194f}, {0.0338f, 0.0207f}, {0.0369f, 0.0237f},
        {0.0381f, 0.0300f}, {0.0386f, 0.0420f}, {0.0389f, 0.0525f}, {0.0376f, 0.0510f},
        {0.0320f, 0.0498f}, {0.0180f, 0.0494f}, {0.0000f, 0.0493f}
    };
    const glm::vec3 glassPos = deskPos + glm::vec3(0.14f, 0.790f, -0.14f);
    placeStatic(addMesh(buildSmoothLathe("CrystalRocksTumbler", tumblerProf, 80)), crystalGlassMat, glassPos);
    placeStatic(addMesh(buildSmoothLathe("AgedBourbonPour",     bourbonProf, 80)), bourbonGlassMat, glassPos);

    // Authentic Smooth Cylindrical Cased-Emerald Opaline Banker's Desk Lamp (zero square Roman plinth boxes!)
    std::vector<glm::vec2> shadeTubeProf = {
        {0.000f, 0.000f}, {0.058f, 0.000f}, {0.064f, 0.005f}, {0.066f, 0.018f},
        {0.066f, 0.110f}, {0.066f, 0.202f}, {0.064f, 0.215f}, {0.058f, 0.220f}, {0.000f, 0.220f}
    };
    std::vector<glm::vec2> brassEndCapProf = {
        {0.000f, 0.000f}, {0.065f, 0.000f}, {0.068f, 0.004f}, {0.068f, 0.011f}, {0.065f, 0.014f}, {0.000f, 0.014f}
    };
    glm::vec3 lampBase = deskPos + glm::vec3(-0.24f, 0.782f, -0.82f);
    placeStatic(addMesh(procedural::createSculptureStand(0.095f, 0.28f)), brassMat, lampBase);
    u32 shadeCylMesh = addMesh(buildSmoothLathe("BankerEmeraldCylinder", shadeTubeProf, 56));
    u32 shadeCapMesh = addMesh(buildSmoothLathe("BankerBrassEndCap",     brassEndCapProf, 48));
    placeStatic(shadeCylMesh, emeraldShadeMat, lampBase + glm::vec3(0.02f, 0.315f, -0.110f), {90.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 0.74f});
    placeStatic(shadeCapMesh, brassMat,        lampBase + glm::vec3(0.02f, 0.315f, -0.118f), {90.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 0.74f});
    placeStatic(shadeCapMesh, brassMat,        lampBase + glm::vec3(0.02f, 0.315f,  0.106f), {90.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 0.74f});
    addSpotLight(lampBase + glm::vec3(0.04f, 0.265f, 0.0f), glm::normalize(glm::vec3(0.22f, -1.0f, 0.18f)),
                 {1.00f, 0.62f, 0.22f}, 3400.0f, 24.0f, 52.0f, 0.05f, 5.5f);
    addPointLight(lampBase + glm::vec3(0.02f, 0.315f, 0.0f), {0.16f, 0.96f, 0.36f}, 260.0f, 0.05f, 2.6f);

    m_env.cameraPresets = {
        {"Venetian Blind Desk Hero — 55mm",  { 2.05f, 1.36f,  2.35f}, {-0.55f, 0.94f, -0.10f}, 55.0f, 4.5f},
        {"2011 Pistol & Bourbon Macro — 80mm",{ 0.58f, 1.15f,  0.82f}, {-0.44f, 0.945f, 0.16f}, 80.0f, 5.6f},
        {"Window Smoke Ribbons — 35mm",      { 1.65f, 1.24f,  2.85f}, {-2.60f, 1.72f, -0.65f}, 35.0f, 4.5f},
        {"Over-Desk Interrogation — 50mm",   {-1.65f, 1.34f,  1.25f}, {-0.45f, 0.92f, -0.35f}, 50.0f, 4.5f},
        {"Bourbon & Banker's Lamp — 75mm",   { 0.68f, 1.16f,  0.38f}, {-0.58f, 0.94f, -0.46f}, 75.0f, 5.0f},
    };
}

void Scene::buildKinoFireSanctuary() {
    // Jarin Blaschke (The Northman) / Bruno Delbonnel (Macbeth) Chiaroscuro Sanctuary:
    // Nocturnal Sponza temple with 4 roaring 3D Navier-Stokes volumetric fire braziers, mirror stone puddles & a cold moonlit ruby altar
    buildSponza(true, false, false);

    m_env.defaultRenderScale = 0.77f;
    m_env.interactiveRenderScale = 0.77f;
    m_env.envMapPath.clear();
    m_env.envMapIntensity = 0.0f;
    m_env.sunDir = glm::normalize(glm::vec3(0.16f, 0.93f, -0.33f));
    m_env.sunIntensity = 12500.0f;
    m_env.sunColor = glm::vec3(0.42f, 0.64f, 1.00f);
    m_env.skyTurbidity = 2.4f;
    m_env.skyExposure = 0.032f;
    m_env.fogDensity = 0.022f;
    m_env.fogHeightFalloff = 0.14f;
    m_env.godRayStrength = 1.0f;
    m_env.hgG = 0.84f;

    // 40mm Cinema Prime @ f/4.0, 1/50.625s, ISO 100 -> EV100 = 9.66 (keeps Sponza stone, curtains, braziers & bronze relic tack-sharp!)
    m_env.defaultCamPos = glm::vec3(-7.35f, 1.34f, -0.06f);
    m_env.defaultOrbitTarget = glm::vec3(-0.65f, 1.18f, -0.06f);
    glm::vec3 defFwd = glm::normalize(m_env.defaultOrbitTarget - m_env.defaultCamPos);
    m_env.defaultYawDeg = glm::degrees(std::atan2(defFwd.z, defFwd.x));
    m_env.defaultPitchDeg = glm::degrees(std::asin(std::clamp(defFwd.y, -0.99f, 0.99f)));
    m_env.defaultFocalMm = 40.0f;
    m_env.defaultFStop = 4.0f;
    m_env.defaultShutterInv = 50.625f;
    m_env.defaultISO = 100.0f;
    m_env.defaultExpComp = 0.0f;
    m_env.defaultFocusDist = glm::length(m_env.defaultOrbitTarget - m_env.defaultCamPos);
    m_env.exposureEV100 = 9.66f;

    // Still midnight rain puddles on Sponza's courtyard flagstones reflecting live 3D flames + cold moonbeam
    m_env.defaultRainWetness = 0.84f;
    m_env.defaultPuddleCoverage = 0.64f;
    m_env.defaultRainIntensity = 0.0f;
    m_env.defaultWaterCaustics = 0.85f;
    m_env.defaultDofEnabled = true;
    m_env.defaultColorGrading = true;
    m_env.defaultColorTemp = -0.02f;
    m_env.defaultColorTint = 0.0f;
    m_env.defaultColorContrast = 1.20f;
    m_env.defaultColorSaturation = 1.12f;
    m_env.defaultBloomStrength = 0.016f;
    m_env.defaultVignette = true;
    m_env.defaultVignetteStrength = 0.30f;

    u32 obsidianMat = addMaterial(materials::makeClearcoat("SanctuaryObsidianAltar", {0.022f, 0.024f, 0.030f}, 0.16f, 0.95f, 0.025f));
    u32 bronzeMat   = addMaterial(materials::makeMetal("SanctuaryForgedBronze", {0.74f, 0.50f, 0.24f}, 0.18f, ProceduralMaterialType::BrushedMetal, 3.5f, 0.30f));
    u32 rubyMat     = addMaterial(materials::makeGlass("SanctuaryBloodRuby", {1.00f, 0.82f, 0.86f}, 0.006f, 1.77f, {0.25f, 6.80f, 5.10f}, 0.024f));

    auto placeStatic = [&](u32 mesh, u32 mat, glm::vec3 pos, glm::vec3 rotDeg = {0,0,0}, glm::vec3 scl = {1,1,1}) {
        Entity e = m_registry.create();
        Transform tf{pos, glm::quat(glm::radians(rotDeg)), scl};
        m_registry.emplace<Transform>(e, tf);
        m_registry.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
        m_registry.emplace<MeshRenderer>(e, MeshRenderer{mesh, mat, true, true});
    };

    // Stepped Obsidian & Bronze Sacrificial Altar with Physically Mounted Forged-Bronze Cradle & Blood-Ruby Relic
    const glm::vec3 altarPos(-0.65f, 0.0f, -0.06f);
    placeStatic(addMesh(procedural::createBeveledBox({1.15f, 0.14f, 0.85f}, 0.02f, 3)), obsidianMat, altarPos + glm::vec3(0.0f, 0.14f, 0.0f));
    placeStatic(addMesh(procedural::createBeveledBox({0.78f, 0.34f, 0.54f}, 0.02f, 3)), obsidianMat, altarPos + glm::vec3(0.0f, 0.48f, 0.0f));
    placeStatic(addMesh(procedural::createSculptureStand(0.36f, 0.32f)), bronzeMat, altarPos + glm::vec3(0.0f, 0.82f, 0.0f));
    u32 sanctArmMesh = addMesh(procedural::createBeveledBox({0.038f, 0.22f, 0.038f}, 0.010f, 3));
    placeStatic(sanctArmMesh, bronzeMat, altarPos + glm::vec3(0.0f, 1.18f, -0.16f), { 22.0f, 0.0f, 0.0f});
    placeStatic(sanctArmMesh, bronzeMat, altarPos + glm::vec3(0.0f, 1.18f,  0.16f), {-22.0f, 0.0f, 0.0f});
    placeStatic(addMesh(procedural::createFlutedColumn(0.028f, 0.38f, 8, 20, 2)), bronzeMat, altarPos + glm::vec3(0.0f, 1.06f, 0.0f));
    placeStatic(addMesh(procedural::createTorusKnot(2, 3, 0.42f, 0.14f, 0.07f, 144, 24)), bronzeMat, altarPos + glm::vec3(0.0f, 1.38f, 0.0f), {16.0f, 28.0f, 0.0f});
    placeStatic(addMesh(procedural::createCushionCutGem(0.22f)), rubyMat, altarPos + glm::vec3(0.0f, 1.40f, 0.0f), {22.0f, -35.0f, 0.0f});

    // 4 Live 3D Navier-Stokes Volumetric Fire Braziers + 3D Planckian Glowing Embers (calibrated to EV100=9.66 chiaroscuro!)
    spawnFireBrazierFixture({-3.55f, 0.0f,  1.06f}, {1.0f, 0.34f, 0.05f}, 5400.0f);
    spawnFireBrazierFixture({-3.55f, 0.0f, -1.18f}, {1.0f, 0.32f, 0.04f}, 5400.0f);
    spawnFireBrazierFixture({ 1.65f, 0.0f,  1.16f}, {1.0f, 0.34f, 0.05f}, 5400.0f);
    spawnFireBrazierFixture({ 1.65f, 0.0f, -1.28f}, {1.0f, 0.32f, 0.04f}, 5400.0f);
    setBrazierBaseLightPower(6800.0f);

    // Single razor-tight cold silver-indigo oculus moonbeam piercing straight down onto the Ruby Altar (fire-vs-ice chiaroscuro!)
    addSpotLight({-0.65f, 13.8f, -0.06f}, glm::normalize(glm::vec3(-0.65f, 1.1f, -0.06f) - glm::vec3(-0.65f, 13.8f, -0.06f)),
                 {0.34f, 0.62f, 1.00f}, 620000.0f, 6.2f, 14.5f, 0.12f, 26.0f);

    m_env.cameraPresets = {
        {"Fire & Moon Sanctuary — 40mm",      {-7.35f, 1.34f, -0.06f}, {-0.65f, 1.18f, -0.06f}, 40.0f, 4.0f},
        {"Live 3D Brazier & Altar — 58mm",    {-5.45f, 1.28f,  0.48f}, {-1.05f, 1.34f, -0.06f}, 58.0f, 4.0f},
        {"Blood-Ruby Altar Macro — 75mm",     {-2.55f, 1.48f,  0.95f}, {-0.65f, 1.42f, -0.06f}, 75.0f, 4.5f},
        {"Puddle Fire Reflections Low — 35mm",{-6.25f, 0.56f, -0.65f}, {-0.65f, 1.24f,  0.10f}, 35.0f, 4.0f},
        {"Upper Cloister Chiaroscuro — 35mm", { 3.85f, 6.55f, -3.45f}, {-1.15f, 1.35f,  0.05f}, 35.0f, 4.0f},
    };
}


} // namespace aether
