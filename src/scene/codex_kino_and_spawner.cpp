#include "core/engine_config.hpp"
#include "scene/scene.hpp"
#include "scene/world_module.hpp"
#include "scene/gltf_loader.hpp"
#include "core/log.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtx/quaternion.hpp>

namespace aether {

namespace {

namespace fs = std::filesystem;

void decomposeMat4ToTf(const glm::mat4& m, Transform& tf) {
    tf.position = glm::vec3(m[3]);
    glm::vec3 sx(glm::length(glm::vec3(m[0])), glm::length(glm::vec3(m[1])), glm::length(glm::vec3(m[2])));
    if (glm::determinant(glm::mat3(m)) < 0.0f) sx.x = -sx.x;
    tf.scale = sx;
    glm::mat3 rm(
        glm::vec3(m[0]) / (std::abs(sx.x) > 1e-6f ? sx.x : 1.0f),
        glm::vec3(m[1]) / (std::abs(sx.y) > 1e-6f ? sx.y : 1.0f),
        glm::vec3(m[2]) / (std::abs(sx.z) > 1e-6f ? sx.z : 1.0f));
    tf.rotation = glm::normalize(glm::quat_cast(rm));
}

fs::path resolveFirstExisting(std::initializer_list<std::string> candidates) {
    const fs::path repoRoot = fs::path(AETHER_SHADER_DIR).parent_path();
    for (const auto& raw : candidates) {
        if (raw.empty()) continue;
        fs::path p(raw);
        if (fs::exists(p)) return p;
        if (p.is_relative()) {
            fs::path rp = repoRoot / p;
            if (fs::exists(rp)) return rp;
        }
    }
    return {};
}

MeshData buildSmoothLatheLocal(const std::string& name, const std::vector<glm::vec2>& prof, u32 segs = 56) {
    MeshData m{};
    m.name = name;
    const std::size_t nP = prof.size();
    std::vector<glm::vec2> profNrm(nP, glm::vec2(1.0f, 0.0f));
    for (std::size_t i = 0; i < nP; ++i) {
        glm::vec2 pPrev = prof[i > 0 ? i - 1 : i];
        glm::vec2 pNext = prof[i + 1 < nP ? i + 1 : i];
        glm::vec2 tang = pNext - pPrev;
        glm::vec2 n2(tang.y, -tang.x);
        f32 nl = glm::length(n2);
        profNrm[i] = (nl > 1e-5f) ? (n2 / nl) : glm::vec2(0.0f, 1.0f);
    }
    for (std::size_t i = 0; i < nP; ++i) {
        f32 v = static_cast<f32>(i) / static_cast<f32>(std::max<std::size_t>(1, nP - 1));
        for (u32 s = 0; s <= segs; ++s) {
            f32 u = static_cast<f32>(s) / static_cast<f32>(segs);
            f32 a = u * glm::two_pi<f32>();
            f32 ca = std::cos(a), sa = std::sin(a);
            VertexGPU vt{};
            vt.position = {prof[i].x * ca, prof[i].y, prof[i].x * sa};
            vt.normal   = glm::normalize(glm::vec3(profNrm[i].x * ca, profNrm[i].y, profNrm[i].x * sa));
            vt.tangent  = {-sa, 0.0f, ca, 1.0f};
            vt.u = u;
            vt.v = v;
            m.vertices.push_back(vt);
        }
    }
    u32 ring = segs + 1;
    for (u32 i = 0; i + 1 < static_cast<u32>(nP); ++i) {
        for (u32 s = 0; s < segs; ++s) {
            u32 a = i * ring + s;
            u32 b = a + 1;
            u32 c = (i + 1) * ring + s;
            u32 d = c + 1;
            m.indices.insert(m.indices.end(), {a, b, c, b, d, c});
        }
    }
    computeBounds(m);
    return m;
}

void addInvisibleFloorCollider(Registry& reg, f32 planeY = 0.0f) {
    Entity physFloor = reg.create();
    reg.emplace<Transform>(physFloor, Transform{});
    Collider col{};
    col.shape = ColliderShape::Plane;
    col.planeNormal = {0.0f, 1.0f, 0.0f};
    col.planeOffset = planeY;
    reg.emplace<Collider>(physFloor, col);
    RigidBody rb{};
    rb.isStatic = true;
    rb.invMass = 0.0f;
    rb.invInertia = glm::vec3(0.0f);
    reg.emplace<RigidBody>(physFloor, rb);
}

struct HumanAreaLightSpec {
    glm::vec3 pos;
    glm::vec3 dir;
    glm::vec3 color;
    f32 candela;
    f32 radius;
};

struct HumanKinoSpec {
    const char* title;
    const char* gltfRel;
    glm::vec3 camPos;
    glm::vec3 camTarget;
    f32 focalMm;
    f32 fStop;
    f32 focusDist;
    f32 rollDeg;
    f32 sensorHeightMm;
    HumanAreaLightSpec lights[3];
};

const HumanKinoSpec kHumanKinoSpecs[8] = {
    // 01 The Breach (Frame 871 — War Cry, 36mm horizontal gate @ 16:9 -> sensorH 20.25mm, roll -2 deg, focus 1.24903m)
    {
        "01 The Breach — Warehouse Skylight (78mm)",
        "assets/codex_kino/be_01_the_breach.gltf",
        {-0.45127f, 0.13489f, 1.31346f},
        { 0.07370f, 0.26545f, 0.18779f},
        78.0f, 3.9f, 1.24903f, -2.0f, 20.25f,
        {
            {{ 0.3980f, 0.5796f,  0.5954f}, {-0.5714f, -0.4359f, -0.6953f}, {0.63f, 0.80f, 1.00f}, 4297.2f, 0.238f},
            {{-0.4438f, 0.2584f,  0.4379f}, { 0.8114f,  0.0374f, -0.5832f}, {0.87f, 0.83f, 0.77f},  375.6f, 0.194f},
            {{-0.1946f, 0.5258f, -0.2621f}, { 0.4026f, -0.5003f,  0.7665f}, {1.00f, 0.62f, 0.34f}, 2132.7f, 0.119f}
        }
    },
    // 02 Night Train (Frame 901 — Passing Sodium, 36mm horizontal gate @ 16:9 -> sensorH 20.25mm, roll 0 deg, focus 1.05827m)
    {
        "02 Night Train — Passing Sodium (95mm)",
        "assets/codex_kino/be_02_night_train.gltf",
        { 0.44518f, 0.36450f, 1.11988f},
        {-0.01760f, 0.29067f, 0.17104f},
        95.0f, 3.6f, 1.05827f, 0.0f, 20.25f,
        {
            {{-0.3001f, 0.5040f,  0.5647f}, { 0.5181f, -0.3834f, -0.7646f}, {1.00f, 0.83f, 0.62f}, 3405.9f, 0.169f},
            {{ 0.1820f, 0.4240f, -0.2490f}, {-0.4129f, -0.3363f,  0.8464f}, {0.37f, 0.60f, 0.72f}, 1432.4f, 0.154f},
            {{ 0.3707f, 0.2740f,  0.5713f}, {-0.6272f,  0.0086f, -0.7788f}, {0.47f, 0.71f, 0.91f},  238.7f, 0.179f}
        }
    },
    // 03 After Hours (Frame 922 — Oak Bar & Amber Bottles, 36mm horizontal gate @ 16:9 -> sensorH 20.25mm, roll -2 deg, focus 1.20311m)
    {
        "03 After Hours — Amber Bar & Laugh (72mm)",
        "assets/codex_kino/be_03_after_hours.gltf",
        { 0.30735f, 0.16181f, 1.31489f},
        {-0.08285f, 0.26667f, 0.18166f},
        72.0f, 3.2f, 1.20311f, -2.0f, 20.25f,
        {
            {{-0.3540f, 0.4764f,  0.6111f}, { 0.5576f, -0.3074f, -0.7711f}, {1.00f, 0.90f, 0.76f}, 3342.3f, 0.241f},
            {{ 0.1703f, 0.5489f, -0.2912f}, {-0.3223f, -0.5230f,  0.7891f}, {1.00f, 0.48f, 0.18f}, 2323.7f, 0.115f},
            {{ 0.3487f, 0.1117f,  0.4726f}, {-0.6586f,  0.3196f, -0.6812f}, {0.58f, 0.76f, 0.93f},  356.5f, 0.189f}
        }
    },
    // 04 The Call (Frame 961 — North Window & Pleated Corridor, 36mm horizontal gate @ 16:9 -> sensorH 20.25mm, roll +1 deg, focus 1.29059m)
    {
        "04 The Call — North Window Corridor (100mm)",
        "assets/codex_kino/be_04_the_call.gltf",
        {-0.91756f, 0.64318f, 1.01743f},
        { 0.00439f, 0.28744f, 0.18731f},
        100.0f, 3.2f, 1.29059f, 1.0f, 20.25f,
        {
            {{ 0.2653f, 0.5276f,  0.5669f}, {-0.4525f, -0.4305f, -0.7810f}, {0.68f, 0.86f, 1.00f}, 4711.0f, 0.351f},
            {{-0.5063f, 0.2567f,  0.3871f}, { 0.8824f,  0.0386f, -0.4688f}, {1.00f, 0.81f, 0.64f},  184.6f, 0.189f},
            {{ 0.1168f, 0.3651f, -0.2950f}, {-0.2595f, -0.1981f,  0.9452f}, {1.00f, 0.53f, 0.25f},  477.5f, 0.121f}
        }
    },
    // 05 Underpass (Frame 1002 — Razor Sun-Slit & Fluorescents, 36mm horizontal gate @ 16:9 -> sensorH 20.25mm, roll +3 deg, focus 0.89661m)
    {
        "05 Underpass — Last Sun Slit (60mm)",
        "assets/codex_kino/be_05_underpass.gltf",
        { 0.20037f, 0.32665f, 1.03009f},
        {-0.04617f, 0.26410f, 0.17031f},
        60.0f, 4.1f, 0.89661f, 3.0f, 20.25f,
        {
            {{-0.3828f, 0.4903f,  0.7596f}, { 0.5122f, -0.2605f, -0.8184f}, {1.00f, 0.82f, 0.59f}, 5093.0f, 0.032f},
            {{ 0.2885f, 0.5288f, -0.2687f}, {-0.5270f, -0.4629f,  0.7127f}, {0.49f, 0.75f, 0.91f}, 1687.0f, 0.175f},
            {{ 0.2924f, 0.3184f,  0.4696f}, {-0.6297f, -0.0860f, -0.7720f}, {0.70f, 0.78f, 0.89f},  429.7f, 0.175f}
        }
    },
    // 06 Below Deck (Frame 1010 — Overhead Hatch & Red Bounce, 36mm horizontal gate @ 16:9 -> sensorH 20.25mm, roll -8 deg, focus 0.70148m)
    {
        "06 Below Deck — Steel Hatch & Stairs (58mm)",
        "assets/codex_kino/be_06_below_deck.gltf",
        {-0.24722f, 0.50877f, 0.78068f},
        { 0.02413f, 0.29200f, 0.17121f},
        58.0f, 4.1f, 0.70148f, -8.0f, 20.25f,
        {
            {{ 0.1792f, 0.8019f,  0.4042f}, {-0.2815f, -0.8404f, -0.4632f}, {0.68f, 0.92f, 1.00f}, 3978.9f, 0.200f},
            {{-0.2148f, 0.3314f, -0.1716f}, { 0.5992f, -0.1434f,  0.7877f}, {1.00f, 0.38f, 0.19f},  748.0f, 0.162f},
            {{-0.2326f, 0.2503f,  0.6232f}, { 0.4223f,  0.0512f, -0.9050f}, {0.64f, 0.77f, 0.85f},  553.9f, 0.200f}
        }
    },
    // 07 Challenge (Frame 892 — Warm Amber Shutters & Cold Neon Rim, 36mm horizontal gate @ 16:9 -> sensorH 20.25mm, roll 0 deg, focus 1.09338m)
    {
        "07 Challenge — Amber Shutters & Rim (84mm)",
        "assets/codex_kino/be_07_challenge.gltf",
        {-0.78484f, 0.26301f, 0.93781f},
        { 0.02757f, 0.28209f, 0.20630f},
        84.0f, 3.5f, 1.09338f, 0.0f, 20.25f,
        {
            {{ 0.1246f, 0.4390f,  0.7879f}, {-0.1720f, -0.2282f, -0.9583f}, {1.00f, 0.76f, 0.54f}, 4679.2f, 0.191f},
            {{ 0.0500f, 0.4690f, -0.3560f}, {-0.0900f, -0.3719f,  0.9239f}, {0.55f, 0.71f, 0.85f}, 1400.6f, 0.101f},
            {{-0.4836f, 0.3790f,  0.2321f}, { 0.9540f, -0.1957f, -0.2271f}, {1.00f, 0.917f,0.78f},  267.4f, 0.203f}
        }
    },
    // 08 First Light (Frame 1101 — Morning Sun, Open Shade & Pine Window, 36mm horizontal gate @ 16:9 -> sensorH 20.25mm, roll +1 deg, focus 1.57255m)
    {
        "08 First Light — Morning Pine & Sun (96mm)",
        "assets/codex_kino/be_08_first_light.gltf",
        { 0.94862f, 0.35839f, 1.42744f},
        {-0.03966f, 0.27608f, 0.20701f},
        96.0f, 3.9f, 1.57255f, 1.0f, 20.25f,
        {
            {{-0.4041f, 0.5646f,  0.0093f}, { 0.8011f, -0.5607f,  0.2095f}, {1.00f, 0.77f, 0.54f}, 4138.0f, 0.148f},
            {{-0.0674f, 0.5920f,  0.6633f}, { 0.1126f, -0.4933f, -0.8625f}, {0.63f, 0.82f, 1.00f}, 2005.4f, 0.356f},
            {{ 0.4198f, 0.0935f,  0.2164f}, {-0.8918f,  0.3978f, -0.2154f}, {0.66f, 0.79f, 0.58f},  152.8f, 0.214f}
        }
    }
};

} // namespace

void Scene::buildKinoHumanPortrait(u32 humanSceneIdx) {
    const u32 idx = std::min<u32>(humanSceneIdx, 7u);
    const HumanKinoSpec& sp = kHumanKinoSpecs[idx];

    m_env.defaultRenderScale = 1.00f; // Full 1:1 native DLAA primary ray density for sub-mm pores, iris fibres & eyelashes
    m_env.interactiveRenderScale = 0.75f; // DLSS-RR Ultra Quality (2.25x primary ray density @ 70+ FPS in live Studio)
    m_env.envMapPath.clear();
    m_env.envMapIntensity = 0.0f;
    m_env.sunDir = glm::normalize(glm::vec3(0.0f, 1.0f, 0.2f));
    m_env.sunIntensity = 0.0f;
    // kino42.py World Background = Color(0.05088) * Strength(0.017) = 0.000865 (~0.86 nits dark studio ambient, NOT 120-nit daylight sky!)
    m_env.skyExposure = 0.0002f;
    m_env.fogDensity = 0.0f;
    m_env.godRayStrength = 0.0f;
    m_env.neutralAuthoredRadiance = true;

    // Exact Cycles linear radiance -> CYBRVYBE 1000-nit calibration:
    // 1.2 * 2^EV100 = 1000.0 => EV100 = log2(833.3333) = 9.70275f, keeping exact physical lens fStop for Bokeh DoF!
    const f32 kCalibF2Shutter = 833.3333f;
    m_env.defaultCamPos = sp.camPos;
    m_env.defaultOrbitTarget = sp.camTarget;
    glm::vec3 fwd = glm::normalize(sp.camTarget - sp.camPos);
    m_env.defaultYawDeg = glm::degrees(std::atan2(fwd.z, fwd.x));
    m_env.defaultPitchDeg = glm::degrees(std::asin(std::clamp(fwd.y, -0.99f, 0.99f)));
    m_env.defaultRollDeg = sp.rollDeg;
    m_env.defaultFocalMm = sp.focalMm;
    m_env.defaultSensorHeightMm = sp.sensorHeightMm;
    m_env.defaultFStop = sp.fStop;
    m_env.defaultISO = 100.0f;
    m_env.defaultShutterInv = kCalibF2Shutter / std::max(1.0f, sp.fStop * sp.fStop);
    m_env.defaultExpComp = -0.16f; // exact Blender view_settings.exposure = -0.16 EV
    m_env.defaultFocusDist = sp.focusDist;
    m_env.exposureEV100 = std::log2(kCalibF2Shutter);

    m_env.defaultDofEnabled = true;
    m_env.defaultBloomStrength = 0.008f;
    m_env.defaultColorGrading = true;
    m_env.defaultColorContrast = 1.28f;   // Matches Blender 4.5 OCIO 'AgX - Medium High Contrast' look slope
    m_env.defaultColorSaturation = 1.18f; // Matches per-channel AgX Medium-High Contrast chroma saturation
    m_env.defaultVignette = false;
    m_env.defaultFilmGrain = false;

    fs::path gltfP = resolveFirstExisting({
        sp.gltfRel,
        "C:/Users/alexf/Documents/ChatGPT/cybr/output/sculta-human-study/performance-pass/Gameplay 2K.glb"
    });
    if (!gltfP.empty()) {
        GltfImportOptions opt{};
        opt.authoredMaterialsOnly = true;
        loadGltfScene(gltfP.string(), *this, {0.0f, 0.0f, 0.0f}, 1.0f, opt);
        // Match kino42.py:84-85 & sets53.py:22 ray-visibility flags:
        // - All ShaderNodeEmission backdrop/practical cards (lit(): baseColor == 0, emissive > 0) are camera-only
        //   (emission_sampling='NONE', visible_shadow=visible_diffuse=visible_glossy=False -> secondaryVisible=false, castShadows=false)
        // - Venetian blind flags are shadow-only gobos (primaryVisible=false, secondaryVisible=false, castShadows=true)
        m_registry.each<MeshRenderer>([&](Entity /*e*/, MeshRenderer& mr) {
            if (mr.materialId >= m_materials.size() || mr.meshId >= m_meshes.size()) return;
            const auto& matEntry = m_materials[mr.materialId];
            const auto& gpu = matEntry.gpu;
            if (matEntry.name.find("Flag") != std::string::npos) {
                mr.primaryVisible = false;
                mr.secondaryVisible = false;
                mr.castShadows = true;
            } else if (gpu.emissive.w > 0.5f && glm::length(glm::vec3(gpu.baseColor)) < 0.005f) {
                mr.secondaryVisible = false;
                mr.castShadows = false;
            }
        });
        rebuildEmissiveLights();
    } else {
        AETHER_WARN("Scene", "Sculta Human Kino glTF not found at %s", sp.gltfRel);
    }

    for (u32 li = 0; li < 3u; ++li) {
        const auto& L = sp.lights[li];
        addSpotLight(L.pos, glm::normalize(L.dir), L.color, L.candela, 26.0f, 84.0f, L.radius, 8.5f);
    }

    m_env.cameraPresets = {
        {sp.title,                       sp.camPos,               sp.camTarget,              sp.focalMm, sp.fStop, sp.focusDist, sp.rollDeg, sp.sensorHeightMm},
        {"Eye & Tear-Film Macro — 105mm",{ 0.08f, 0.305f, 0.72f}, { 0.025f, 0.298f, 0.140f}, 105.0f,     sp.fStop, 0.583f,       0.0f,       20.25f},
        {"Front Study — 85mm",           { 0.00f, 0.285f, 1.18f}, { 0.005f, 0.275f, 0.145f},  85.0f,     sp.fStop, 1.036f,       0.0f,       20.25f},
        {"Three-Quarter Close — 65mm",   {-0.42f, 0.295f, 0.92f}, { 0.010f, 0.278f, 0.145f},  65.0f,     sp.fStop, 0.885f,       0.0f,       20.25f},
    };

    addInvisibleFloorCollider(m_registry, 0.0f);
}

void Scene::buildKinoCodexVehicleScene(ShowcaseSceneId id) {
    const std::string ravBase = "C:/Users/alexf/Documents/ChatGPT/cybr/output/rav4-engine/checkpoints/47/";
    const std::string wilBase = "C:/Users/alexf/Documents/ChatGPT/cybr/output/willys-mb/stills/";

    std::string gltfPath;
    std::string hdrPath;
    f32 exposureScale = 1.0f;
    std::vector<CameraPreset> presets;

    switch (id) {
    case ShowcaseSceneId::KinoRav4Feature:
        gltfPath = ravBase + "stackbatch/feature.gltf";
        hdrPath  = ravBase + "feature/light.hdr";
        exposureScale = 1.0f;
        presets = {
            {"29 Eventide — Amber Sun Disc (61mm)",    {  0.00f,  0.02f,  -8.72f}, { -0.57f, 0.57f, 0.0f}, 61.0f, 1.0f},
            {"38 Orbit — Sunset Backlight (63mm)",     { -2.90f,  0.08f, -10.00f}, { -0.08f, 0.50f, 0.0f}, 63.0f, 1.0f},
            {"30 Surge — Light-Bar Tunnel (39mm)",     { 39.74f, -0.04f,  -5.68f}, { 40.40f, 0.49f, 0.0f}, 39.0f, 1.0f},
            {"37 Anodized — Tunnel Low (39mm)",        { 40.05f,  0.39f,  -3.04f}, { 40.90f, 0.53f, 0.0f}, 39.0f, 1.0f},
            {"31 Carbon — Dark Monolith (62mm)",       { 80.82f,  0.16f,  -8.74f}, { 79.89f, 0.57f, 0.0f}, 62.0f, 1.0f},
            {"32 Transit — Night Corridor (89mm)",     {120.00f,  0.55f, -11.80f}, {120.00f, 0.59f, 0.0f}, 89.0f, 1.0f},
            {"39 Apex — Corridor Overhead (45mm)",     {121.70f,  4.10f,  -6.34f}, {120.00f, 0.52f, 0.0f}, 45.0f, 1.0f},
            {"33 Breakaway — Exploded Chassis (44mm)", {159.00f,  3.24f, -11.83f}, {160.00f, 1.15f, 0.0f}, 44.0f, 1.0f},
            {"34 Cinder — Red Horizon (57mm)",         {200.00f,  0.10f,  -7.80f}, {200.00f, 0.60f, 0.0f}, 57.0f, 1.0f},
            {"40 Fragment — Red Horizon Close (53mm)", {201.20f,  0.61f,  -3.82f}, {201.14f, 0.77f, 0.0f}, 53.0f, 1.0f},
            {"35 Pit — Overhead Bay (43mm)",           {240.70f,  2.86f,  -8.24f}, {240.00f, 0.77f, 0.0f}, 43.0f, 1.0f},
            {"36 Fade — Silhouette (50mm)",            {280.19f,  0.12f,  -7.30f}, {280.22f, 0.56f, 0.0f}, 50.0f, 1.0f},
        };
        break;

    case ShowcaseSceneId::KinoRav4Noir:
        gltfPath = ravBase + "stackbatch/noir.gltf";
        hdrPath  = ravBase + "noir/prism.hdr";
        exposureScale = 1.18f;
        presets = {
            {"02 Solstice — Low Side Blade (66mm)",       {-122.31f, 0.87f, -1.85f}, {-114.00f, 0.560f,  1.52f}, 65.72f, 1.0f},
            {"03 Afterglow — Rear Taillights (59mm)",     {-109.05f, 0.67f,  7.60f}, {-114.00f, 0.570f,  1.64f}, 59.16f, 1.0f},
            {"17 Nightfall — Front 3/4 Beam (57mm)",      {-120.42f, 0.91f,  6.05f}, {-114.00f, 0.520f,  1.61f}, 56.68f, 1.0f},
            {"20 Overrun — Rear Corridor (69mm)",         {-112.54f, 0.37f, 10.90f}, {-114.00f, 0.620f,  2.60f}, 69.00f, 1.0f},
            {"11 Slipstream — Taillight Corner (51mm)",   {-115.60f, 0.89f,  4.30f}, {-114.73f, 0.776f,  3.41f}, 51.48f, 1.0f},
            {"28 Ember — Rear Lamp Macro (61mm)",         {-115.56f, 1.20f,  3.91f}, {-114.79f, 0.860f,  3.40f}, 61.00f, 1.0f},
            {"07 Assembly — Commercial Explosion (44mm)", { -45.70f, 5.80f, -7.10f}, { -38.00f, 0.970f,  1.45f}, 44.46f, 1.0f},
            {"08 Components — Exploded Rear (48mm)",      { -27.15f, 4.92f,  4.17f}, { -38.00f, 1.040f,  1.42f}, 47.88f, 1.0f},
            {"09 Headlights — Open Hood Bay (36mm)",      {  33.54f, 2.39f, -4.50f}, {  38.00f, 1.120f, -0.60f}, 36.40f, 1.0f},
            {"10 Prisms — Tail Optics Macro (62mm)",      {  73.33f, 1.87f,  5.99f}, {  74.78f, 0.995f,  3.49f}, 61.60f, 1.0f},
            {"13 Threshold — Open Doors Cabin (59mm)",    { 106.78f, 1.81f,  6.72f}, { 114.10f, 0.720f,  1.75f}, 59.40f, 1.0f},
            {"15 Backstage — Rear Swing Gate (55mm)",     { 146.30f, 2.29f,  8.09f}, { 152.30f, 0.850f,  2.10f}, 55.37f, 1.0f},
            {"21 Refraction — Projector Lens (70mm)",     { 192.09f, 1.06f,  0.08f}, { 190.00f, 0.770f,  1.45f}, 70.00f, 1.0f},
            {"24 Focus — Headlamp Cutaway (68mm)",        { 191.38f, 1.17f, -0.05f}, { 189.95f, 0.780f,  1.45f}, 68.00f, 1.0f},
            {"22 Elements — Exploded Optics (65mm)",      { 225.78f, 1.14f,  0.72f}, { 228.00f, 0.780f,  1.45f}, 65.00f, 1.0f},
            {"25 Stop — Taillight Stack (66mm)",          { 227.18f, 1.02f, -0.49f}, { 228.00f, 0.790f,  1.45f}, 66.00f, 1.0f},
            {"23 Rotating — Wheel & Brake Caliper (72mm)",{ 264.69f, 1.21f, -1.93f}, { 266.05f, 0.780f,  1.45f}, 72.00f, 1.0f},
            {"26 Spindle — Hub & Rotor Assembly (69mm)",  { 263.12f, 1.43f, -0.12f}, { 265.83f, 0.790f,  1.45f}, 69.00f, 1.0f},
        };
        break;

    case ShowcaseSceneId::KinoRav4Premiere:
        gltfPath = ravBase + "nightbatch/premiere.gltf";
        hdrPath  = ravBase + "premiere/prism.hdr";
        exposureScale = 1.18f;
        presets = {
            {"01 Nocturne — Dark Stage 3/4 (66mm)",       {-119.46f, 0.400f, -5.60f}, {-113.940f, 0.580f,  1.340f}, 65.52f, 1.0f},
            {"19 Ignition — Low Front Beam (75mm)",       {-114.31f, 0.210f, -8.23f}, {-114.000f, 0.560f,  0.610f}, 75.00f, 1.0f},
            {"16 Sundown — Quarter Glaze (67mm)",         {-108.45f, 1.250f, -5.29f}, {-114.000f, 0.550f,  1.260f}, 67.32f, 1.0f},
            {"04 Overlook — High Three-Quarter (48mm)",   {-109.30f, 5.500f, -4.78f}, {-114.000f, 0.520f,  1.320f}, 48.40f, 1.0f},
            {"12 Glass — Headlamp Housing Macro (53mm)",  {-115.49f, 0.592f, -1.51f}, {-114.590f, 0.605f, -0.513f}, 52.90f, 1.0f},
            {"27 Glint — Projector Bezel Macro (63mm)",   {-115.25f, 0.460f, -1.48f}, {-114.684f, 0.615f, -0.560f}, 63.00f, 1.0f},
            {"05 Unlatched — Open Doors & Hood (49mm)",   { -81.25f, 3.080f, -5.15f}, { -76.000f, 0.860f,  1.320f}, 48.59f, 1.0f},
            {"06 Workshop — Bare 2AZ-FE Plinth (52mm)",   {  -1.77f, 2.460f, -2.72f}, {   0.000f, 0.702f,  0.040f}, 51.50f, 1.0f},
            {"18 Driver — Interior Dash & Wheel (43mm)",  { 111.78f, 1.530f,  2.07f}, { 113.650f, 0.840f,  1.050f}, 42.84f, 1.0f},
        };
        break;

    case ShowcaseSceneId::KinoRav4Loft:
        gltfPath = ravBase + "stackbatch/loft.gltf";
        hdrPath  = ravBase + "loft/prism.hdr";
        exposureScale = 1.18f;
        presets = {
            {"14 Flight — Overhead Exploded Architecture (51mm)", {-78.70f, 12.60f,  1.60f}, {-76.00f, 0.99f, 1.53f}, 51.1f, 1.0f},
            {"Loft Side Perspective (45mm)",                      {-83.50f,  4.80f, -6.20f}, {-76.00f, 1.10f, 1.53f}, 45.0f, 1.0f},
        };
        break;

    case ShowcaseSceneId::KinoRav4Atlas:
        gltfPath = ravBase + "stackbatch/atlas.gltf";
        hdrPath  = ravBase + "atlas/light.hdr";
        exposureScale = 1.0f;
        presets = {
            {"41 Arcade — Sunlit Concrete (60mm)",        {  0.54f, 0.64f,  -9.60f}, {  0.00f, 0.610f,  0.00f}, 60.0f, 1.0f},
            {"45 Courtyard — Architectural High (49mm)",  {  3.68f, 3.02f,  -9.48f}, {  0.12f, 0.520f,  0.00f}, 49.0f, 1.0f},
            {"42 Pearl — Daylight Gallery (56mm)",        { 40.44f, 0.12f,  -8.60f}, { 40.00f, 0.580f,  0.00f}, 56.0f, 1.0f},
            {"46 Gallery — Pearl Three-Quarter (52mm)",   { 36.60f, 1.55f,  -8.40f}, { 40.00f, 0.580f,  0.00f}, 52.0f, 1.0f},
            {"43 Timber — Warm Cedar Pavilion (64mm)",    { 80.10f, 0.12f, -10.25f}, { 79.66f, 0.540f,  0.00f}, 64.0f, 1.0f},
            {"44 Silver — Monochrome Stage (58mm)",       {119.58f, 0.38f,  -8.82f}, {120.00f, 0.660f,  0.00f}, 58.0f, 1.0f},
            {"49 Longblock — 2AZ-FE Complete (65mm)",     {165.08f, 3.72f,   7.16f}, {160.00f, 1.130f,  0.00f}, 65.0f, 1.0f},
            {"52 Stripdown — Exploded 2AZ-FE (48mm)",     {205.80f, 4.70f,  11.10f}, {200.00f, 2.210f,  0.00f}, 48.0f, 1.0f},
            {"53 Reciprocation — Crank & Pistons (65mm)", {238.82f, 1.77f,   4.80f}, {240.00f, 0.880f,  0.00f}, 65.0f, 1.0f},
            {"56 Lobes — DOHC Camshafts & Valves (52mm)", {281.25f, 2.15f,   1.59f}, {280.04f, 1.735f, -0.03f}, 52.0f, 1.0f},
            {"57 Intake — Manifold & Runners (69mm)",     {322.70f, 2.83f,   5.96f}, {319.83f, 1.520f,  0.39f}, 69.0f, 1.0f},
            {"59 Oil Circuit & Balance Shafts (46mm)",    {362.11f, 2.96f,  -2.74f}, {360.32f, 0.570f, -0.15f}, 46.0f, 1.0f},
            {"62 Sprockets — Dual Timing Chains (65mm)",  {403.06f, 2.50f,  -0.66f}, {400.83f, 1.750f,  0.03f}, 65.0f, 1.0f},
            {"64 Cross-Section — Cutaway Block (59mm)",   {442.50f, 2.80f,   6.00f}, {440.00f, 1.180f,  0.00f}, 59.0f, 1.0f},
        };
        break;

    case ShowcaseSceneId::KinoRav4Fine:
        gltfPath = ravBase + "stackbatch/atlasfine2.gltf";
        hdrPath  = ravBase + "atlasfine2/light.hdr";
        exposureScale = 1.0f;
        presets = {
            {"65 Garnet — Deep Crimson Horizon (71mm)",   {479.64f, 0.16f, -10.10f}, {480.24f, 0.60f,  0.00f}, 71.0f, 1.0f},
            {"69 Arc — Garnet Fender & Lamp (62mm)",      {480.68f, 0.55f,  -4.06f}, {481.14f, 0.68f, -1.20f}, 62.0f, 1.0f},
            {"66 Tide — Coastal Dusk Set (67mm)",         {519.57f, 0.18f, -10.00f}, {519.83f, 0.58f,  0.00f}, 67.0f, 1.0f},
            {"70 Hush — Tide Three-Quarter Close (65mm)", {518.44f, 0.75f,  -4.13f}, {521.38f, 0.73f, -0.21f}, 65.0f, 1.0f},
            {"67 Sirocco — Warm Desert Haze (72mm)",      {560.29f, 0.37f, -10.30f}, {559.42f, 0.57f,  0.00f}, 72.0f, 1.0f},
            {"68 Still — Telephoto Symmetry (96mm)",      {600.00f, 0.55f, -11.80f}, {600.00f, 0.59f,  0.00f}, 96.0f, 1.0f},
            {"71 Foundry — Cast Aluminum Block (53mm)",   {642.22f, 2.96f,  -3.40f}, {640.22f, 1.48f,  0.33f}, 53.0f, 1.0f},
            {"74 Stack — Cylinder Head & Cover (58mm)",   {644.66f, 2.53f,  -6.48f}, {640.00f, 1.12f,  0.00f}, 58.0f, 1.0f},
            {"72 Satin — Forged Pistons & Pins (49mm)",   {681.31f, 2.32f,  -2.40f}, {680.00f, 1.61f,  0.00f}, 49.0f, 1.0f},
            {"73 Throw — Crank Counterweights (45mm)",    {678.67f, 0.81f,  -2.30f}, {680.00f, 0.80f,  0.00f}, 45.0f, 1.0f},
            {"75 Lift — Open Service Lift Bay (57mm)",    {719.30f, 2.12f,  -9.14f}, {720.02f, 0.92f,  0.00f}, 57.0f, 1.0f},
            {"76 Latch — Open Hood Engine Bay (49mm)",    {761.70f, 2.95f,  -5.80f}, {760.60f, 0.72f, -1.12f}, 49.0f, 1.0f},
        };
        break;

    case ShowcaseSceneId::KinoRav4Bench:
        gltfPath = ravBase + "stackbatch/atlasbench.gltf";
        hdrPath  = ravBase + "atlasbench/light.hdr";
        exposureScale = 1.0f;
        presets = {
            {"77 After Hours — Service Bay Wide (49mm)",  { -5.05f, 1.09f, -6.40f}, {  0.03f, 0.80f, -0.40f}, 49.0f, 1.0f},
            {"78 Over The Latch — 2AZ-FE Bay (38mm)",     {  0.04f, 1.72f, -2.93f}, {  0.00f, 0.62f, -1.52f}, 38.0f, 1.0f},
            {"79 Work Light — Bay Inspection (39mm)",     { -1.89f, 1.25f, -3.44f}, { -0.08f, 0.86f, -1.46f}, 39.0f, 1.0f},
            {"82 Bay Three — Front Corridor (41mm)",      {  0.00f, 0.72f, -7.05f}, {  0.00f, 0.82f, -1.65f}, 41.0f, 1.0f},
            {"83 Intake — Manifold Close-Up (51mm)",      {  0.63f, 1.23f, -2.27f}, {  0.05f, 0.60f, -1.46f}, 51.0f, 1.0f},
            {"80 First Light — Morning Shop Bay (47mm)",  { 44.79f, 0.28f, -6.16f}, { 39.85f, 0.80f, -0.27f}, 47.0f, 1.0f},
            {"81 Fender — Strut Tower & Belt (41mm)",     { 38.88f, 1.51f, -2.15f}, { 39.88f, 0.61f, -1.43f}, 41.0f, 1.0f},
            {"84 Shift Change — Shop Overview (45mm)",    { 35.55f, 1.94f, -5.41f}, { 40.24f, 0.71f, -0.52f}, 45.0f, 1.0f},
        };
        break;

    case ShowcaseSceneId::KinoRav4Garage:
        gltfPath = ravBase + "stackbatch/atlaswork.gltf";
        hdrPath  = ravBase + "atlaswork/light.hdr";
        exposureScale = 1.0f;
        presets = {
            {"88 Midnight Service — Wide Garage (40mm)",  { -2.16f, 1.85f, -4.440f}, {  0.15f, 0.860f, -1.51f}, 40.0f, 1.0f},
            {"85 Toolbox — Mechanic Standpoint (37mm)",   {  2.04f, 1.48f, -2.440f}, {  0.75f, 0.720f, -1.60f}, 37.0f, 1.0f},
            {"87 Shop Floor — Low Underbody (36mm)",      { 37.06f, 0.28f, -4.720f}, { 40.07f, 0.818f, -1.00f}, 36.0f, 1.0f},
            {"86 Under Glass — 2AZ-FE Close-Up (45mm)",   { 39.72f, 1.16f, -2.015f}, { 40.00f, 0.540f, -1.50f}, 45.0f, 1.0f},
        };
        break;

    case ShowcaseSceneId::KinoWillysVigil:
        gltfPath = wilBase + "blue/scene.gltf";
        hdrPath  = wilBase + "blue/rig.hdr";
        exposureScale = 1.0f;
        presets = {
            {"Vigil — Night Hangar 3/4 (61mm)",           {-5.300f, 0.330f,  3.740f}, {-0.260f, 0.735f, 0.020f},  61.0f, 1.0f},
            {"Chrome — 9-Slot Grille & Lamp (86mm)",      {-2.409f, 0.326f,  1.576f}, {-1.025f, 0.416f, 0.731f},  86.0f, 1.0f},
            {"Ignition — Split Windshield & Dash (102mm)",{-2.570f, 1.068f,  1.480f}, {-1.358f, 0.956f, 0.360f}, 102.0f, 1.0f},
            {"Crossing — Hangar Side Profile (64mm)",     {-5.890f, 0.410f,  0.000f}, {-0.810f, 0.752f, 0.000f},  64.0f, 1.0f},
            {"Wake — Rear Jerrycan & Spare (63mm)",       { 4.300f, 0.560f, -4.650f}, { 0.070f, 0.760f, 0.000f},  63.0f, 1.0f},
        };
        break;

    case ShowcaseSceneId::KinoWillysHorizon:
        gltfPath = wilBase + "salt/scene.gltf";
        hdrPath  = wilBase + "salt/rig.hdr";
        exposureScale = 1.0f;
        presets = {
            {"Horizon — Desert Salt Sun Disc (71mm)",     {-2.310f, 1.060f, 13.480f}, {-1.890f, 1.510f, 0.000f}, 71.0f, 1.0f},
            {"West — Telephoto Salt Flat (95mm)",         {-2.260f, 0.470f, 11.900f}, {-0.460f, 1.040f, 0.000f}, 95.0f, 1.0f},
            {"Outpost — Front 3/4 Desert (68mm)",         {-5.250f, 0.830f,  4.560f}, { 0.195f, 0.809f, 0.010f}, 68.0f, 1.0f},
            {"Home — Rear 3/4 Golden Dust (78mm)",        { 6.200f, 0.650f,  4.880f}, { 0.050f, 0.805f, 0.000f}, 78.0f, 1.0f},
            {"Spoke — Steering Wheel & Gauges (78mm)",    { 1.410f, 1.330f, -0.560f}, { 0.061f, 1.098f, 0.320f}, 78.0f, 1.0f},
            {"Zenith — Overhead Plan View (43mm)",        { 0.372f, 6.450f,  0.878f}, { 0.099f, 0.000f, 0.000f}, 43.0f, 1.0f},
        };
        break;

    case ShowcaseSceneId::KinoWillysTimber:
        gltfPath = wilBase + "pine/scene.gltf";
        hdrPath  = wilBase + "pine/rig.hdr";
        exposureScale = 1.0f;
        presets = {
            {"Timber — Pine Forest Clearing (57mm)",      {-4.680f, 0.650f,  3.540f}, {-0.113f, 0.760f, 0.000f}, 57.0f, 1.0f},
            {"Watch — Through the Pine Trunks (68mm)",    {-6.530f, 0.892f, -0.824f}, {-0.420f, 0.930f, 0.000f}, 68.0f, 1.0f},
            {"Glass — Canopy Windshield Glaze (86mm)",    {-2.190f, 1.430f,  1.920f}, {-0.235f, 1.160f, 0.418f}, 86.0f, 1.0f},
            {"Return — Forest Trail Rear 3/4 (62mm)",     { 4.890f, 0.780f,  4.080f}, { 0.105f, 0.787f, 0.000f}, 62.0f, 1.0f},
        };
        break;

    case ShowcaseSceneId::KinoWillysChassis:
        gltfPath = wilBase + "machinery/rolling/scene.gltf";
        hdrPath  = wilBase + "machinery/rolling/rig.hdr";
        exposureScale = 1.0f;
        presets = {
            {"Chassis — Rolling Drivetrain 3/4 (66mm)",   {-3.620f,  2.590f,  4.690f}, { 0.019f, 0.389f,  0.000f}, 66.0f, 1.0f},
            {"Below — Full Undercarriage Upward (57mm)",  {-0.280f, -4.720f, -1.568f}, { 0.045f, 0.423f,  0.000f}, 57.0f, 1.0f},
            {"Axle — Dana Front Differential & Leaf (82mm)",{-1.870f,-0.170f, 1.072f}, {-1.018f, 0.339f,  0.337f}, 82.0f, 1.0f},
            {"Joint — Spicer U-Joint & Transfer Case (71mm)",{0.605f,-0.391f, 0.261f}, { 0.803f, 0.361f, -0.168f}, 71.0f, 1.0f},
        };
        break;

    case ShowcaseSceneId::KinoWillysMotor:
        gltfPath = wilBase + "machinery/motor/scene.gltf";
        hdrPath  = wilBase + "machinery/motor/rig.hdr";
        exposureScale = 1.0f;
        presets = {
            {"Dynamo — Generator & Distributor Side (65mm)", {-2.360f, 1.360f, -1.240f}, {-0.936f, 0.728f, -0.060f}, 65.0f, 1.0f},
            {"Flathead — Exposed L134 Valves & Head (72mm)", {-0.450f, 1.350f, -0.720f}, {-0.893f, 0.916f, -0.057f}, 72.0f, 1.0f},
            {"Induction — Carter Carburetor & Manifold (49mm)",{-0.449f,1.216f, 1.280f}, {-0.868f, 0.765f,  0.039f}, 49.0f, 1.0f},
            {"Belt — V-Belt Pulley & Cooling Fan (64mm)",    {-1.876f, 0.939f, -0.442f}, {-1.112f, 0.728f, -0.099f}, 64.0f, 1.0f},
        };
        break;

    case ShowcaseSceneId::KinoWillysRods:
        gltfPath = wilBase + "machinery/rods/scene.gltf";
        hdrPath  = wilBase + "machinery/rods/rig.hdr";
        exposureScale = 1.0f;
        presets = {
            {"Stroke — Crankshaft, Rods & Pistons (72mm)",   {-1.340f, 0.889f,  1.222f}, {-0.887f, 0.710f, 0.017f}, 72.0f, 1.0f},
            {"Spring — Tappets & Valve Springs Macro (93mm)",{-0.495f, 0.931f,  0.682f}, {-0.823f, 0.788f, 0.046f}, 93.0f, 1.0f},
            {"Throw — Forged Crank Journals & Gear (84mm)",  {-1.197f, 0.446f, -0.700f}, {-0.924f, 0.660f, 0.000f}, 84.0f, 1.0f},
        };
        break;

    case ShowcaseSceneId::KinoWillysRails:
    default:
        gltfPath = wilBase + "machinery/rails/scene.gltf";
        hdrPath  = wilBase + "machinery/rails/rig.hdr";
        exposureScale = 1.0f;
        presets = {
            {"Spine — Boxed Double-Drop Ladder Frame (51mm)",{-2.194f, 3.280f, 3.013f}, { 0.000f, 0.454f, 0.000f}, 51.0f, 1.0f},
            {"Rivets — Front Crossmember & Gussets (81mm)",  {-1.819f, 0.930f, 1.310f}, {-1.331f, 0.486f, 0.323f}, 81.0f, 1.0f},
        };
        break;
    }

    // Configure exact neutral-glTF + sole authored HDRI radiance environment matching Codex 01a261e9
    m_env.defaultRenderScale = 0.75f;
    m_env.interactiveRenderScale = 0.75f; // DLSS-RR Ultra-Quality (2.25x primary ray density for grilles, clearcoat & engine bolts)
    m_env.neutralAuthoredRadiance = true;
    m_env.sunDir = glm::normalize(glm::vec3(-0.34f, 0.80f, -0.48f));
    m_env.sunIntensity = 0.0f;
    m_env.skyExposure = 0.0f;
    m_env.fogDensity = 0.0f;
    m_env.godRayStrength = 0.0f;

    if (fs::exists(hdrPath)) {
        m_env.envMapPath = hdrPath;
        m_env.envMapRotationDeg = 0.0f;
        m_env.envMapIntensity = 1.0f;
        m_env.envMapPreserveRadiance = true;
        m_env.envMapAutoPeakDir = true;
    }

    m_env.defaultFStop = 1.0f;
    m_env.defaultShutterInv = 1.0f;
    m_env.defaultISO = 100.0f;
    m_env.exposureEV100 = 0.0f;
    m_env.defaultExpComp = std::log2(1.2f * exposureScale);
    m_env.defaultDofEnabled = false;
    m_env.defaultBloomStrength = 0.010f;

    if (!presets.empty()) {
        m_env.defaultCamPos = presets[0].position;
        m_env.defaultOrbitTarget = presets[0].target;
        m_env.defaultFocalMm = presets[0].focalMm;
        glm::vec3 fwd = glm::normalize(m_env.defaultOrbitTarget - m_env.defaultCamPos);
        m_env.defaultYawDeg = glm::degrees(std::atan2(fwd.z, fwd.x));
        m_env.defaultPitchDeg = glm::degrees(std::asin(std::clamp(fwd.y, -0.99f, 0.99f)));
        m_env.defaultFocusDist = glm::length(m_env.defaultOrbitTarget - m_env.defaultCamPos);
    }
    m_env.cameraPresets = std::move(presets);

    if (fs::exists(gltfPath)) {
        loadGltfScene(gltfPath, *this, {0.0f, 0.0f, 0.0f}, 1.0f, GltfImportOptions{true});
    } else {
        AETHER_WARN("Scene", "Codex 01a261e9 authored glTF missing on disk: %s", gltfPath.c_str());
    }

    addInvisibleFloorCollider(m_registry, 0.0f);
}

// =================================================================================================
// Categorized Asset Spawner & Interactive 3D Placement System
// =================================================================================================

const std::vector<AssetCatalogEntry>& Scene::assetCatalog() {
    ensureBuiltInWorldsRegistered();
    static const std::vector<AssetCatalogEntry> kBaseCatalog = {
        // 1. Humans (Codex 01a26228 Sculta Human Performance Study + Rigged Engine Characters)
        {"human_be_neutral",     "Humans (Codex 01a26228 & Rigged)", "Human: Sculta Portrait Bust — Neutral (Codex 01a26228)",     1.0f},
        {"human_be_night_train", "Humans (Codex 01a26228 & Rigged)", "Human: Sculta Portrait — Night Train Gaze (Codex 01a26228)", 1.0f},
        {"human_be_war_cry",     "Humans (Codex 01a26228 & Rigged)", "Human: Sculta Portrait — War Cry Snarl (Codex 01a26228)",    1.0f},
        {"human_be_laugh",       "Humans (Codex 01a26228 & Rigged)", "Human: Sculta Portrait — After Hours Laugh (Codex 01a26228)",1.0f},
        {"human_gameplay_2k",    "Humans (Codex 01a26228 & Rigged)", "Human: Sculta Portrait — 2K Performance GLB (Codex 01a26228)",1.0f},
        {"human_vitruvian",      "Humans (Codex 01a26228 & Rigged)", "Human: Vitruvian Full-Body PBR (Rigged Animated)",           1.0f},
        {"human_sentinel",       "Humans (Codex 01a26228 & Rigged)", "Human: Cyber-Knight Sentinel (15-Bone Animated)",            1.0f},

        // 2. Cars & Engines (Codex 01a261e9 RAV4 / 2AZ-FE / 1944 Willys MB + Vehicle Workshop)
        {"car_rav4",             "Cars & Engines (Codex 01a261e9)",  "Car: 2007 Toyota RAV4 XA30 (Codex 01a261e9)",                1.0f},
        {"car_rav4_exploded",    "Cars & Engines (Codex 01a261e9)",  "Car: 2007 Toyota RAV4 — Commercial Exploded (Codex 01a261e9)",1.0f},
        {"engine_2az_fe",        "Cars & Engines (Codex 01a261e9)",  "Engine: Toyota 2AZ-FE 2.4L DOHC Complete (Codex 01a261e9)",  1.0f},
        {"engine_2az_internals", "Cars & Engines (Codex 01a261e9)",  "Engine: Toyota 2AZ-FE — Crank, Pistons & Chains",            1.0f},
        {"car_willys_mb",        "Cars & Engines (Codex 01a261e9)",  "Car: 1944 Willys MB Jeep (Codex 01a261e9)",                  1.0f},
        {"chassis_willys_mb",    "Cars & Engines (Codex 01a261e9)",  "Chassis: 1944 Willys MB Rolling Drivetrain (Codex 01a261e9)",1.0f},
        {"car_charger_69",       "Cars & Engines (Codex 01a261e9)",  "Car: 1969 Dodge Charger R/T",                                1.0f},
        {"car_stratos",          "Cars & Engines (Codex 01a261e9)",  "Car: Lancia Stratos HF",                                     1.0f},
        {"car_seven",            "Cars & Engines (Codex 01a261e9)",  "Car: Lotus Seven Series 2",                                  1.0f},
        {"car_hvan",             "Cars & Engines (Codex 01a261e9)",  "Car: Citroen Type H Van",                                    1.0f},

        // 3. Firearms & Optics
        {"gun_2011",             "Firearms & Optics",                "Firearm: CYBR-2011 Competition Pistol",                      1.0f},
        {"gun_mk18",             "Firearms & Optics",                "Firearm: CYBR-MK18 Tactical Carbine",                        1.0f},
        {"gun_m4",               "Firearms & Optics",                "Firearm: CYBR-M4 Combat Shotgun",                            1.0f},
        {"optic_holo",           "Firearms & Optics",                "Optic: CYBR-Holo Reflex Sight",                              1.0f},
        {"optic_mk4",            "Firearms & Optics",                "Optic: CYBR-Optic Mk4 Scope",                                1.0f},

        // 4. Props, Relics & Gemstones
        {"prop_whiskey",         "Props, Relics & Gemstones",        "Prop: Cut-Crystal Bourbon Whiskey Tumbler",                  1.0f},
        {"prop_banker_lamp",     "Props, Relics & Gemstones",        "Prop: Cased-Emerald Brass Banker's Lamp (Lit)",              1.0f},
        {"prop_torus_relic",     "Props, Relics & Gemstones",        "Prop: Forged-Bronze Torus-Knot & Topaz Relic",               1.0f},
        {"gem_diamond",          "Props, Relics & Gemstones",        "Gem: Brilliant-Cut Dispersive Diamond",                      1.0f},
        {"gem_ruby",             "Props, Relics & Gemstones",        "Gem: Cushion-Cut Blood Ruby",                                1.0f},
        {"gem_emerald",          "Props, Relics & Gemstones",        "Gem: Step-Cut Colombian Emerald",                            1.0f},

        // 5. Live Volumetric FX & Cinema Fixtures
        {"fx_fire_brazier",      "Live Volumetric FX & Lighting",    "Live FX: 3D Volumetric Navier-Stokes Fire Brazier",          1.0f},
        {"fx_neon_magenta",      "Live Volumetric FX & Lighting",    "Live FX: Cyberpunk Neon Tube Fixture (Magenta)",             1.0f},
        {"fx_neon_cyan",         "Live Volumetric FX & Lighting",    "Live FX: Cyberpunk Neon Tube Fixture (Electric Cyan)",       1.0f},
    };
    static std::vector<AssetCatalogEntry> sCatalog;
    static std::size_t sCachedWorldCount = static_cast<std::size_t>(-1);
    const auto& worlds = WorldRegistry::instance().modules();
    if (sCachedWorldCount != worlds.size()) {
        sCatalog = kBaseCatalog;
        for (const auto& wm : worlds) {
            if (wm) wm->registerCatalogEntries(sCatalog);
        }
        sCachedWorldCount = worlds.size();
    }
    return sCatalog;
}

int Scene::findCatalogAssetBySlug(const std::string& slug) {
    const auto& cat = assetCatalog();
    for (int i = 0; i < static_cast<int>(cat.size()); ++i) {
        if (cat[i].slug == slug) return i;
    }
    return -1;
}

int Scene::finalizeCapturedAsset(const std::string& label, int catalogIdx, const std::string& customPath,
                                 std::size_t prevMrCount, std::size_t prevSkelCount,
                                 std::size_t prevBrazierCount, std::size_t prevBaseEmitterCount, std::size_t prevLightCount,
                                 glm::vec3 targetPos, f32 yawDeg, f32 uniformScale) {
    const auto& mrView = m_registry.view<MeshRenderer>();
    if (mrView.size() <= prevMrCount) {
        AETHER_WARN("Spawner", "Asset '%s' produced zero MeshRenderer entities.", label.c_str());
        return -1;
    }

    PlacedAssetGroup grp{};
    grp.uid = m_nextPlacedAssetUid++;
    grp.catalogIdx = catalogIdx;
    grp.label = label + " #" + std::to_string(grp.uid);
    grp.customPath = customPath;
    grp.position = targetPos;
    grp.rotationDeg = glm::vec3(0.0f, yawDeg, 0.0f);
    grp.userYawDeg = yawDeg;
    grp.scale = std::max(0.01f, uniformScale);

    if (m_skeletons.size() > prevSkelCount) {
        grp.skeletonId = static_cast<u32>(prevSkelCount);
        stepAnimations(0.0f);
    }

    glm::vec3 bMin( std::numeric_limits<f32>::max());
    glm::vec3 bMax(-std::numeric_limits<f32>::max());
    std::vector<glm::mat4> rawWorldMats;
    rawWorldMats.reserve(mrView.size() - prevMrCount);

    for (std::size_t i = prevMrCount; i < mrView.size(); ++i) {
        Entity e = mrView[i];
        if (!m_registry.has<MeshRenderer>(e)) continue;
        const auto& mr = m_registry.get<MeshRenderer>(e);
        if (mr.meshId >= m_meshes.size()) continue;
        if (mr.materialId < m_materials.size()) {
            const auto& em = m_materials[mr.materialId].gpu.emissive;
            if (em.w * (em.x + em.y + em.z) > 1e-3f) grp.hasEmissive = true;
        }

        glm::mat4 wMat = m_registry.has<Transform>(e) ? m_registry.get<Transform>(e).matrix() : glm::mat4(1.0f);
        const MeshData& mesh = m_meshes[mr.meshId];
        for (int c = 0; c < 8; ++c) {
            glm::vec3 corner(
                (c & 1) ? mesh.aabbMax.x : mesh.aabbMin.x,
                (c & 2) ? mesh.aabbMax.y : mesh.aabbMin.y,
                (c & 4) ? mesh.aabbMax.z : mesh.aabbMin.z
            );
            glm::vec3 wc = glm::vec3(wMat * glm::vec4(corner, 1.0f));
            bMin = glm::min(bMin, wc);
            bMax = glm::max(bMax, wc);
        }
        grp.entities.push_back(e);
        rawWorldMats.push_back(wMat);
    }

    if (grp.entities.empty() || !(bMin.x <= bMax.x)) {
        return -1;
    }

    // Normalize all child transforms relative to the asset's exact base-center ground-contact pivot {centerX, minY, centerZ}!
    const glm::vec3 baseCenter((bMin.x + bMax.x) * 0.5f, bMin.y, (bMin.z + bMax.z) * 0.5f);
    const glm::mat4 invPivot = glm::translate(glm::mat4(1.0f), -baseCenter);

    grp.localBoundsMin = bMin - baseCenter;
    grp.localBoundsMax = bMax - baseCenter;
    grp.localChildMatrices.resize(rawWorldMats.size());
    for (std::size_t i = 0; i < rawWorldMats.size(); ++i) {
        grp.localChildMatrices[i] = invPivot * rawWorldMats[i];
    }

    if (grp.skeletonId != UINT32_MAX) {
        grp.skeletonLocalMatrix = invPivot;
    }

    for (std::size_t bi = prevBrazierCount; bi < m_fireBraziers.size(); ++bi) {
        grp.brazierLocalOffsets.emplace_back(static_cast<u32>(bi), m_fireBraziers[bi].floorPos - baseCenter);
    }
    for (std::size_t ei = prevBaseEmitterCount; ei < m_baseParticleEmitters.size(); ++ei) {
        grp.emitterLocalOffsets.emplace_back(static_cast<u32>(ei), glm::vec3(m_baseParticleEmitters[ei].posRadius) - baseCenter);
    }
    for (std::size_t li = prevLightCount; li < m_manualDynamicLights.size(); ++li) {
        grp.lightLocalOffsets.emplace_back(static_cast<u32>(li), glm::vec3(m_manualDynamicLights[li].posRadius) - baseCenter);
    }

    // Cache reusable static BLAS/material template so subsequent spawns of the same asset share VRAM meshes & textures in <0.05 ms!
    if (grp.skeletonId == UINT32_MAX && grp.brazierLocalOffsets.empty() && grp.emitterLocalOffsets.empty() && grp.lightLocalOffsets.empty()) {
        const std::string tplKey = (catalogIdx >= 0) ? ("cat:" + std::to_string(catalogIdx))
                                                     : (!customPath.empty() ? ("path:" + customPath) : std::string());
        if (!tplKey.empty() && m_spawnerTemplates.find(tplKey) == m_spawnerTemplates.end()) {
            SpawnerTemplate tpl{};
            tpl.localChildMatrices = grp.localChildMatrices;
            tpl.localBoundsMin = grp.localBoundsMin;
            tpl.localBoundsMax = grp.localBoundsMax;
            tpl.hasEmissive = grp.hasEmissive;
            tpl.meshIds.reserve(grp.entities.size());
            tpl.matIds.reserve(grp.entities.size());
            tpl.castShadows.reserve(grp.entities.size());
            tpl.primVis.reserve(grp.entities.size());
            tpl.secVis.reserve(grp.entities.size());
            for (Entity e : grp.entities) {
                const auto& mr = m_registry.get<MeshRenderer>(e);
                tpl.meshIds.push_back(mr.meshId);
                tpl.matIds.push_back(mr.materialId);
                tpl.castShadows.push_back(mr.castShadows);
                tpl.primVis.push_back(mr.primaryVisible);
                tpl.secVis.push_back(mr.secondaryVisible);
            }
            m_spawnerTemplates.emplace(tplKey, std::move(tpl));
        }
    }

    const int newIdx = static_cast<int>(m_placedAssets.size());
    m_placedAssets.push_back(std::move(grp));
    updatePlacedAssetTransform(newIdx, true);
    ++m_topologyVersion;
    ++m_transformVersion;

    AETHER_INFO("Spawner", "Placed '%s' (%zu parts, bounds [%.2f..%.2f, %.2f..%.2f, %.2f..%.2f] m) at (%.2f, %.2f, %.2f)",
        m_placedAssets[newIdx].label.c_str(), m_placedAssets[newIdx].entities.size(),
        m_placedAssets[newIdx].localBoundsMin.x, m_placedAssets[newIdx].localBoundsMax.x,
        m_placedAssets[newIdx].localBoundsMin.y, m_placedAssets[newIdx].localBoundsMax.y,
        m_placedAssets[newIdx].localBoundsMin.z, m_placedAssets[newIdx].localBoundsMax.z,
        targetPos.x, targetPos.y, targetPos.z);
    return newIdx;
}

void Scene::updatePlacedAssetTransform(int groupIdx, bool rebuildEmissives) {
    if (groupIdx < 0 || groupIdx >= static_cast<int>(m_placedAssets.size())) return;
    PlacedAssetGroup& grp = m_placedAssets[groupIdx];

    const glm::quat rotQ = glm::quat(glm::radians(glm::vec3(grp.rotationDeg.x, grp.rotationDeg.y, grp.rotationDeg.z)));
    const glm::mat4 groupWorld = glm::translate(glm::mat4(1.0f), grp.position)
                               * glm::mat4_cast(rotQ)
                               * glm::scale(glm::mat4(1.0f), glm::vec3(std::max(0.01f, grp.scale)));

    if (grp.skeletonId != UINT32_MAX && grp.skeletonId < m_skeletons.size()) {
        setCharacterRootTransform(grp.skeletonId, groupWorld * grp.skeletonLocalMatrix, false);
        stepAnimations(0.0f);
    }
    for (std::size_t i = 0; i < grp.entities.size(); ++i) {
        Entity e = grp.entities[i];
        if (m_registry.has<SkinnedMesh>(e) || m_registry.has<AnimatedNode>(e)) continue;
        if (!m_registry.has<Transform>(e)) continue;
        auto& tf = m_registry.get<Transform>(e);
        glm::mat4 wMat = groupWorld * grp.localChildMatrices[i];
        decomposeMat4ToTf(wMat, tf);
        if (m_registry.has<PrevTransform>(e)) {
            m_registry.get<PrevTransform>(e).matrix = wMat;
        }
    }

    for (const auto& [bi, localOff] : grp.brazierLocalOffsets) {
        if (bi < m_fireBraziers.size()) {
            m_fireBraziers[bi].floorPos = glm::vec3(groupWorld * glm::vec4(localOff, 1.0f));
        }
    }
    for (const auto& [ei, localOff] : grp.emitterLocalOffsets) {
        glm::vec3 wp = glm::vec3(groupWorld * glm::vec4(localOff, 1.0f));
        if (ei < m_baseParticleEmitters.size()) {
            m_baseParticleEmitters[ei].posRadius = glm::vec4(wp, m_baseParticleEmitters[ei].posRadius.w);
        }
        if (ei < m_particleEmitters.size()) {
            m_particleEmitters[ei].posRadius = glm::vec4(wp, m_particleEmitters[ei].posRadius.w);
        }
    }
    for (const auto& [li, localOff] : grp.lightLocalOffsets) {
        glm::vec3 wp = glm::vec3(groupWorld * glm::vec4(localOff, 1.0f));
        if (li < m_manualDynamicLights.size()) {
            m_manualDynamicLights[li].posRadius = glm::vec4(wp, m_manualDynamicLights[li].posRadius.w);
        }
        if (li < m_dynamicLights.size()) {
            m_dynamicLights[li].posRadius = glm::vec4(wp, m_dynamicLights[li].posRadius.w);
        }
    }

    ++m_transformVersion;
    if (rebuildEmissives && grp.hasEmissive) {
        rebuildEmissiveLights();
    }
}

int Scene::instantiateSpawnerTemplate(const std::string& label, int catalogIdx, const std::string& customPath,
                                      const SpawnerTemplate& tpl, glm::vec3 worldPos, f32 yawDeg, f32 uniformScale) {
    PlacedAssetGroup grp{};
    grp.uid = m_nextPlacedAssetUid++;
    grp.catalogIdx = catalogIdx;
    grp.label = label + " #" + std::to_string(grp.uid);
    grp.customPath = customPath;
    grp.localChildMatrices = tpl.localChildMatrices;
    grp.localBoundsMin = tpl.localBoundsMin;
    grp.localBoundsMax = tpl.localBoundsMax;
    grp.position = worldPos;
    grp.rotationDeg = glm::vec3(0.0f, yawDeg, 0.0f);
    grp.userYawDeg = yawDeg;
    grp.scale = std::max(0.01f, uniformScale);
    grp.hasEmissive = tpl.hasEmissive;
    grp.visible = true;
    grp.entities.reserve(tpl.meshIds.size());

    for (std::size_t i = 0; i < tpl.meshIds.size(); ++i) {
        Entity ne = m_registry.create();
        Transform tf{};
        m_registry.emplace<Transform>(ne, tf);
        m_registry.emplace<PrevTransform>(ne, PrevTransform{glm::mat4(1.0f)});
        m_registry.emplace<MeshRenderer>(ne, MeshRenderer{
            tpl.meshIds[i], tpl.matIds[i], true, tpl.castShadows[i], tpl.primVis[i], tpl.secVis[i]
        });
        grp.entities.push_back(ne);
    }

    const int newIdx = static_cast<int>(m_placedAssets.size());
    m_placedAssets.push_back(std::move(grp));
    updatePlacedAssetTransform(newIdx, true);
    ++m_topologyVersion;
    ++m_transformVersion;
    return newIdx;
}

void Scene::setPlacedAssetVisible(int groupIdx, bool vis) {
    if (groupIdx < 0 || groupIdx >= static_cast<int>(m_placedAssets.size())) return;
    PlacedAssetGroup& grp = m_placedAssets[groupIdx];
    grp.visible = vis;
    for (Entity e : grp.entities) {
        if (m_registry.has<MeshRenderer>(e)) {
            m_registry.get<MeshRenderer>(e).visible = vis;
        }
    }
    if (grp.hasEmissive) rebuildEmissiveLights();
    ++m_topologyVersion;
    ++m_transformVersion;
}

int Scene::duplicatePlacedAsset(int groupIdx, glm::vec3 worldOffset) {
    if (groupIdx < 0 || groupIdx >= static_cast<int>(m_placedAssets.size())) return -1;
    const PlacedAssetGroup src = m_placedAssets[groupIdx];

    // If skeletal or live volumetric FX, spawn a fresh instance so skeleton/emitter slots stay independent
    if (src.skeletonId != UINT32_MAX || !src.brazierLocalOffsets.empty() || !src.emitterLocalOffsets.empty() || !src.lightLocalOffsets.empty()) {
        int dupIdx = -1;
        if (src.catalogIdx >= 0) {
            dupIdx = spawnCatalogAsset(src.catalogIdx, src.position + worldOffset, src.rotationDeg.y, src.scale);
        } else if (!src.customPath.empty()) {
            dupIdx = spawnCustomGltfAsset(src.customPath, src.position + worldOffset, src.rotationDeg.y, src.scale, true);
        }
        if (dupIdx >= 0) {
            m_placedAssets[dupIdx].rotationDeg = src.rotationDeg;
            updatePlacedAssetTransform(dupIdx, true);
        }
        return dupIdx;
    }

    // Instant <0.05 ms mesh-instance clone (zero disk reload, shares existing BLASes!)
    PlacedAssetGroup dup{};
    dup.uid = m_nextPlacedAssetUid++;
    dup.catalogIdx = src.catalogIdx;
    std::string baseLabel = src.label;
    if (auto hashPos = baseLabel.rfind(" #"); hashPos != std::string::npos) {
        baseLabel = baseLabel.substr(0, hashPos);
    }
    dup.label = baseLabel + " #" + std::to_string(dup.uid);
    dup.customPath = src.customPath;
    dup.localChildMatrices = src.localChildMatrices;
    dup.localBoundsMin = src.localBoundsMin;
    dup.localBoundsMax = src.localBoundsMax;
    dup.position = src.position + worldOffset;
    dup.rotationDeg = src.rotationDeg;
    dup.userYawDeg = src.userYawDeg;
    dup.scale = src.scale;
    dup.hasEmissive = src.hasEmissive;
    dup.visible = src.visible;
    dup.entities.reserve(src.entities.size());

    for (Entity se : src.entities) {
        if (!m_registry.has<MeshRenderer>(se)) continue;
        Entity ne = m_registry.create();
        Transform tf = m_registry.has<Transform>(se) ? m_registry.get<Transform>(se) : Transform{};
        m_registry.emplace<Transform>(ne, tf);
        m_registry.emplace<PrevTransform>(ne, PrevTransform{tf.matrix()});
        m_registry.emplace<MeshRenderer>(ne, m_registry.get<MeshRenderer>(se));
        dup.entities.push_back(ne);
    }

    const int newIdx = static_cast<int>(m_placedAssets.size());
    m_placedAssets.push_back(std::move(dup));
    updatePlacedAssetTransform(newIdx, true);
    ++m_topologyVersion;
    return newIdx;
}

void Scene::removePlacedAsset(int groupIdx) {
    if (groupIdx < 0 || groupIdx >= static_cast<int>(m_placedAssets.size())) return;
    PlacedAssetGroup grp = std::move(m_placedAssets[groupIdx]);
    m_placedAssets.erase(m_placedAssets.begin() + groupIdx);
    const bool hadEmissive = grp.hasEmissive;

    for (Entity e : grp.entities) {
        if (m_registry.has<MeshRenderer>(e)) {
            m_registry.get<MeshRenderer>(e).visible = false;
        }
        m_registry.destroy(e);
    }

    // Compact removed particle emitters in descending index order & patch remaining group/brazier indices
    std::vector<u32> remEm;
    for (const auto& [ei, _] : grp.emitterLocalOffsets) remEm.push_back(ei);
    std::sort(remEm.rbegin(), remEm.rend());
    remEm.erase(std::unique(remEm.begin(), remEm.end()), remEm.end());
    for (u32 ei : remEm) {
        if (ei < m_baseParticleEmitters.size()) m_baseParticleEmitters.erase(m_baseParticleEmitters.begin() + ei);
        if (ei < m_particleEmitters.size())     m_particleEmitters.erase(m_particleEmitters.begin() + ei);
        for (auto& bz : m_fireBraziers) {
            if (bz.baseEmitterIdx > ei) --bz.baseEmitterIdx;
        }
        for (auto& other : m_placedAssets) {
            for (auto& [oei, _] : other.emitterLocalOffsets) {
                if (oei > ei) --oei;
            }
        }
    }

    // Compact removed fire braziers in descending index order & patch remaining group indices
    std::vector<u32> remBz;
    for (const auto& [bi, _] : grp.brazierLocalOffsets) remBz.push_back(bi);
    std::sort(remBz.rbegin(), remBz.rend());
    remBz.erase(std::unique(remBz.begin(), remBz.end()), remBz.end());
    for (u32 bi : remBz) {
        if (bi < m_fireBraziers.size()) m_fireBraziers.erase(m_fireBraziers.begin() + bi);
        for (auto& other : m_placedAssets) {
            for (auto& [obi, _] : other.brazierLocalOffsets) {
                if (obi > bi) --obi;
            }
        }
    }

    // Compact removed manual dynamic lights in descending index order & patch remaining group indices
    std::vector<u32> remLt;
    for (const auto& [li, _] : grp.lightLocalOffsets) remLt.push_back(li);
    std::sort(remLt.rbegin(), remLt.rend());
    remLt.erase(std::unique(remLt.begin(), remLt.end()), remLt.end());
    for (u32 li : remLt) {
        if (li < m_manualDynamicLights.size()) m_manualDynamicLights.erase(m_manualDynamicLights.begin() + li);
        if (li < m_dynamicLights.size())       m_dynamicLights.erase(m_dynamicLights.begin() + li);
        for (auto& other : m_placedAssets) {
            for (auto& [oli, _] : other.lightLocalOffsets) {
                if (oli > li) --oli;
            }
        }
    }

    if (!remBz.empty() || !remLt.empty()) {
        m_dynamicLights = m_manualDynamicLights;
    }
    if (hadEmissive) rebuildEmissiveLights();
    ++m_topologyVersion;
    ++m_transformVersion;
}

void Scene::clearPlacedAssets() {
    while (!m_placedAssets.empty()) {
        removePlacedAsset(static_cast<int>(m_placedAssets.size()) - 1);
    }
}

int Scene::pickPlacedAsset(glm::vec3 rayOrigin, glm::vec3 rayDir, f32 maxDist, f32* outDist) const {
    if (m_placedAssets.empty()) return -1;
    const glm::vec3 d = glm::normalize(rayDir);
    f32 bestT = maxDist;
    int bestIdx = -1;

    auto slabHit = [](const glm::vec3& ro, const glm::vec3& rd, const glm::vec3& bmin, const glm::vec3& bmax, f32 tLimit, f32& outT) -> bool {
        f32 t0 = 0.01f, t1 = tLimit;
        for (int a = 0; a < 3; ++a) {
            if (std::abs(rd[a]) < 1e-7f) {
                if (ro[a] < bmin[a] || ro[a] > bmax[a]) return false;
            } else {
                f32 inv = 1.0f / rd[a];
                f32 s0 = (bmin[a] - ro[a]) * inv;
                f32 s1 = (bmax[a] - ro[a]) * inv;
                if (s0 > s1) std::swap(s0, s1);
                t0 = std::max(t0, s0);
                t1 = std::min(t1, s1);
                if (t0 > t1) return false;
            }
        }
        outT = t0;
        return true;
    };

    for (int gi = 0; gi < static_cast<int>(m_placedAssets.size()); ++gi) {
        const PlacedAssetGroup& grp = m_placedAssets[gi];
        if (!grp.visible) continue;

        // 1. Coarse group OBB test
        const glm::quat rotQ = glm::quat(glm::radians(glm::vec3(grp.rotationDeg.x, grp.rotationDeg.y, grp.rotationDeg.z)));
        const glm::mat4 groupWorld = glm::translate(glm::mat4(1.0f), grp.position)
                                   * glm::mat4_cast(rotQ)
                                   * glm::scale(glm::mat4(1.0f), glm::vec3(std::max(0.01f, grp.scale)));
        const glm::mat4 invGroup = glm::inverse(groupWorld);
        const glm::vec3 roG = glm::vec3(invGroup * glm::vec4(rayOrigin, 1.0f));
        const glm::vec3 rdG = glm::vec3(invGroup * glm::vec4(d, 0.0f));
        f32 tGroupLocal = 0.0f;
        if (!slabHit(roG, rdG, grp.localBoundsMin - glm::vec3(0.04f), grp.localBoundsMax + glm::vec3(0.04f), 1e6f, tGroupLocal)) {
            continue;
        }

        // 2. Per-child mesh local AABB hit test for tight selection accuracy
        bool hitChild = false;
        for (Entity e : grp.entities) {
            if (!m_registry.has<MeshRenderer>(e) || !m_registry.has<Transform>(e)) continue;
            const auto& mr = m_registry.get<MeshRenderer>(e);
            if (!mr.visible || mr.meshId >= m_meshes.size()) continue;
            const MeshData& mesh = m_meshes[mr.meshId];
            glm::mat4 wMat = m_registry.get<Transform>(e).matrix();
            glm::mat4 invW = glm::inverse(wMat);
            glm::vec3 roL = glm::vec3(invW * glm::vec4(rayOrigin, 1.0f));
            glm::vec3 rdL = glm::vec3(invW * glm::vec4(d, 0.0f));
            f32 tL = 0.0f;
            if (slabHit(roL, rdL, mesh.aabbMin - glm::vec3(0.015f), mesh.aabbMax + glm::vec3(0.015f), 1e6f, tL)) {
                glm::vec3 pW = glm::vec3(wMat * glm::vec4(roL + rdL * tL, 1.0f));
                f32 distW = glm::length(pW - rayOrigin);
                if (distW < bestT) {
                    bestT = distW;
                    bestIdx = gi;
                    hitChild = true;
                }
            }
        }
        if (!hitChild && grp.skeletonId != UINT32_MAX) {
            glm::vec3 pW = glm::vec3(groupWorld * glm::vec4(roG + rdG * tGroupLocal, 1.0f));
            f32 distW = glm::length(pW - rayOrigin);
            if (distW < bestT) {
                bestT = distW;
                bestIdx = gi;
            }
        }
    }

    if (outDist && bestIdx >= 0) *outDist = bestT;
    return bestIdx;
}

int Scene::spawnCustomGltfAsset(const std::string& path, glm::vec3 worldPos, f32 yawDeg, f32 uniformScale, bool authoredMaterials) {
    fs::path p = resolveFirstExisting({path});
    if (p.empty()) {
        AETHER_ERROR("Spawner", "Custom glTF/GLB asset not found: %s", path.c_str());
        return -1;
    }
    const std::string pStr = p.string();
    const std::string stem = p.stem().string();
    auto tplIt = m_spawnerTemplates.find("path:" + pStr);
    if (tplIt != m_spawnerTemplates.end()) {
        return instantiateSpawnerTemplate(stem, -1, pStr, tplIt->second, worldPos, yawDeg, uniformScale);
    }
    const std::size_t prevMr = m_registry.view<MeshRenderer>().size();
    const std::size_t prevSk = m_skeletons.size();
    const std::size_t prevBr = m_fireBraziers.size();
    const std::size_t prevEm = m_baseParticleEmitters.size();
    const std::size_t prevLt = m_manualDynamicLights.size();

    GltfImportOptions opt{};
    opt.authoredMaterialsOnly = authoredMaterials;
    if (!loadGltfScene(pStr, *this, {0.0f, 0.0f, 0.0f}, 1.0f, opt)) {
        return -1;
    }
    return finalizeCapturedAsset(stem, -1, pStr, prevMr, prevSk, prevBr, prevEm, prevLt, worldPos, yawDeg, uniformScale);
}

int Scene::spawnCatalogAsset(int catalogIdx, glm::vec3 worldPos, f32 yawDeg, f32 uniformScale) {
    const auto& cat = assetCatalog();
    if (catalogIdx < 0 || catalogIdx >= static_cast<int>(cat.size())) return -1;
    const AssetCatalogEntry& item = cat[catalogIdx];
    const std::string& slug = item.slug;

    auto tplIt = m_spawnerTemplates.find("cat:" + std::to_string(catalogIdx));
    if (tplIt != m_spawnerTemplates.end()) {
        return instantiateSpawnerTemplate(item.label, catalogIdx, "", tplIt->second, worldPos, yawDeg, uniformScale * item.defaultScale);
    }

    const std::size_t prevMr = m_registry.view<MeshRenderer>().size();
    const std::size_t prevSk = m_skeletons.size();
    const std::size_t prevBr = m_fireBraziers.size();
    const std::size_t prevEm = m_baseParticleEmitters.size();
    const std::size_t prevLt = m_manualDynamicLights.size();

    auto spawnGltfCands = [&](std::initializer_list<std::string> cands, bool authored = true, const std::string& clip = "", bool autoPlay = true) -> bool {
        fs::path p = resolveFirstExisting(cands);
        if (p.empty()) {
            AETHER_WARN("Spawner", "Asset file not found for '%s'", item.label.c_str());
            return false;
        }
        GltfImportOptions opt{};
        opt.authoredMaterialsOnly = authored;
        opt.autoPlayAnimations = autoPlay;
        opt.initialClipName = clip;
        return loadGltfScene(p.string(), *this, {0.0f, 0.0f, 0.0f}, 1.0f, opt);
    };

    auto placePart = [&](u32 meshId, u32 matId, glm::vec3 pos, glm::vec3 rotDeg = {0,0,0}, glm::vec3 sc = {1,1,1}) {
        Entity e = m_registry.create();
        Transform tf{pos, glm::quat(glm::radians(rotDeg)), sc};
        m_registry.emplace<Transform>(e, tf);
        m_registry.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
        m_registry.emplace<MeshRenderer>(e, MeshRenderer{meshId, matId, true, true});
    };

    bool ok = false;

    if (!item.gltfRelPath.empty()) {
        fs::path resolved;
        for (const auto& wm : WorldRegistry::instance().modules()) {
            if (!wm) continue;
            if (const fs::path p = wm->resolveWorldAsset(item.gltfRelPath); !p.empty() && fs::is_regular_file(p)) {
                resolved = p;
                break;
            }
        }
        if (resolved.empty()) {
            resolved = resolveFirstExisting({item.gltfRelPath});
        }
        if (resolved.empty()) {
            AETHER_WARN("Spawner", "Asset file not found for '%s'", item.label.c_str());
        } else {
            GltfImportOptions opt{};
            opt.authoredMaterialsOnly = item.authoredMaterials;
            opt.autoPlayAnimations = item.autoPlayAnimations;
            ok = loadGltfScene(resolved.string(), *this, {0.0f, 0.0f, 0.0f}, 1.0f, opt);
        }
    } else if (slug == "human_be_neutral") {
        ok = spawnGltfCands({"assets/codex_kino/human_be_neutral.gltf"});
    } else if (slug == "human_be_night_train") {
        ok = spawnGltfCands({"assets/codex_kino/human_be_night_train.gltf"});
    } else if (slug == "human_be_war_cry") {
        ok = spawnGltfCands({"assets/codex_kino/human_be_war_cry.gltf"});
    } else if (slug == "human_be_laugh") {
        ok = spawnGltfCands({"assets/codex_kino/human_be_laugh.gltf"});
    } else if (slug == "human_gameplay_2k") {
        ok = spawnGltfCands({"C:/Users/alexf/Documents/ChatGPT/cybr/output/sculta-human-study/performance-pass/Gameplay 2K.glb",
                             "C:/Users/alexf/Documents/ChatGPT/cybr/output/sculta-human-study/performance-pass/Master.glb"});
    } else if (slug == "human_vitruvian") {
        std::string usr = aether::envCStr("USERPROFILE") ? aether::envCStr("USERPROFILE") : "C:/Users/alexf";
        ok = spawnGltfCands({"assets/characters/vitruvian_complete_pbr.gltf",
                             usr + "/.gemini/antigravity/brain/a85ae531-3b0d-45ab-8927-9425a309846a/scratch/vitruvian/vitruvian_complete_pbr.gltf"},
                            false, "Idle");
    } else if (slug == "human_sentinel") {
        spawnSkinnedSentinel({0.0f, 0.0f, 0.0f}, 0.0f);
        ok = true;
    }
    // 2. Cars & Engines (Codex 01a261e9 + Workshop)
    else if (slug == "car_rav4") {
        ok = spawnGltfCands({"C:/Users/alexf/Documents/ChatGPT/cybr/output/rav4-engine/checkpoints/47/RAV4-47.glb",
                             "assets/vehicles/rav4.glb",
                             "C:/Users/alexf/Documents/ChatGPT/cybr/vehicle-workshop/rav4/fitted.glb"});
    } else if (slug == "car_rav4_exploded") {
        ok = spawnGltfCands({"C:/Users/alexf/Documents/ChatGPT/cybr/output/rav4-engine/checkpoints/47/Exploded-47.glb"});
    } else if (slug == "engine_2az_fe") {
        ok = spawnGltfCands({"C:/Users/alexf/Documents/ChatGPT/cybr/output/rav4-engine/delivery/2AZ-FE-installed.glb"});
    } else if (slug == "engine_2az_internals") {
        ok = spawnGltfCands({"C:/Users/alexf/Documents/ChatGPT/cybr/output/rav4-engine/delivery/2AZ-FE-running-internals.glb"});
    } else if (slug == "car_willys_mb") {
        ok = spawnGltfCands({"C:/Users/alexf/Documents/ChatGPT/cybr/output/willys-mb/Willys-MB.glb"});
    } else if (slug == "chassis_willys_mb") {
        ok = spawnGltfCands({"C:/Users/alexf/Documents/ChatGPT/cybr/output/willys-mb/stills/machinery/rolling.glb"});
    } else if (slug == "car_charger_69") {
        ok = spawnGltfCands({"assets/vehicles/charger.glb",
                             "C:/Users/alexf/Documents/ChatGPT/cybr/vehicle-workshop/charger/fitted.glb"});
    } else if (slug == "car_stratos") {
        ok = spawnGltfCands({"assets/vehicles/stratos.glb",
                             "C:/Users/alexf/Documents/ChatGPT/cybr/stratos-master/whole-body/Stratos.glb",
                             "C:/Users/alexf/Documents/ChatGPT/cybr/vehicle-workshop/stratos/fitted.glb"});
    } else if (slug == "car_seven") {
        ok = spawnGltfCands({"assets/vehicles/seven.glb",
                             "C:/Users/alexf/Documents/ChatGPT/cybr/vehicle-workshop/seven/fitted.glb"});
    } else if (slug == "car_hvan") {
        ok = spawnGltfCands({"assets/vehicles/hvan.glb",
                             "C:/Users/alexf/Documents/ChatGPT/cybr/vehicle-workshop/hvan/fitted.glb"});
    }
    // 3. Firearms & Optics (spawn in crisp static rest pose; clips remain available on skeleton)
    else if (slug == "gun_2011") {
        ok = spawnGltfCands({"assets/firearms/cybr_2011_game_lod0.glb",
                             "C:/Users/alexf/.gemini/antigravity/scratch/cybr-geo/demo_outputs/cybr_2011_pistol/cybr_2011_game_lod0.glb",
                             "C:/Users/alexf/Documents/ChatGPT/cybr/cybr_2011_pistol/cybr_2011_game_lod0.glb"}, true, "", false);
    } else if (slug == "gun_mk18") {
        ok = spawnGltfCands({"assets/firearms/cybr_mk18_game_lod0.glb",
                             "C:/Users/alexf/.gemini/antigravity/scratch/cybr-geo/demo_outputs/cybr_mk18_carbine/cybr_mk18_game_lod0.glb",
                             "C:/Users/alexf/Documents/ChatGPT/cybr/cybr_mk18_carbine/cybr_mk18_game_lod0.glb"}, true, "", false);
    } else if (slug == "gun_m4") {
        ok = spawnGltfCands({"assets/firearms/cybr_m4_game_lod0.glb",
                             "C:/Users/alexf/.gemini/antigravity/scratch/cybr-geo/demo_outputs/cybr_m4_shotgun/cybr_m4_game_lod0.glb",
                             "C:/Users/alexf/Documents/ChatGPT/cybr/cybr_m4_shotgun/cybr_m4_game_lod0.glb"}, true, "", false);
    } else if (slug == "optic_holo") {
        ok = spawnGltfCands({"assets/firearms/cybr_holo_game_lod0.glb",
                             "C:/Users/alexf/.gemini/antigravity/scratch/cybr-geo/demo_outputs/cybr_holo_optic/cybr_holo_game_lod0.glb",
                             "C:/Users/alexf/Documents/ChatGPT/cybr/cybr_holo_optic/cybr_holo_game_lod0.glb"}, true, "", false);
    } else if (slug == "optic_mk4") {
        ok = spawnGltfCands({"assets/firearms/cybr_optic_game_lod0.glb",
                             "C:/Users/alexf/.gemini/antigravity/scratch/cybr-geo/demo_outputs/cybr_optic_mk4/cybr_optic_game_lod0.glb",
                             "C:/Users/alexf/Documents/ChatGPT/cybr/cybr_optic_mk4/cybr_optic_game_lod0.glb"}, true, "", false);
    }
    // 4. Props, Relics & Gemstones
    else if (slug == "prop_whiskey") {
        u32 crystalMat = addMaterial(materials::makeGlass("SpawnCrystalGlass", {0.99f, 0.99f, 1.00f}, 0.008f, 1.54f, {0.06f, 0.05f, 0.04f}, 0.022f));
        u32 bourbonMat = addMaterial(materials::makeGlass("SpawnAmberBourbon", {0.99f, 0.84f, 0.56f}, 0.010f, 1.36f, {0.42f, 2.85f, 8.60f}, 0.015f));
        std::vector<glm::vec2> tumblerProf = {
            {0.000f, 0.000f}, {0.039f, 0.000f}, {0.041f, 0.004f}, {0.042f, 0.018f}, {0.045f, 0.096f},
            {0.044f, 0.098f}, {0.042f, 0.096f}, {0.038f, 0.020f}, {0.000f, 0.018f}
        };
        std::vector<glm::vec2> liqProf = {
            {0.000f, 0.019f}, {0.0365f, 0.019f}, {0.0385f, 0.054f}, {0.000f, 0.054f}
        };
        placePart(addMesh(buildSmoothLatheLocal("SpawnWhiskeyTumbler", tumblerProf, 56)), crystalMat, {0.0f, 0.0f, 0.0f});
        placePart(addMesh(buildSmoothLatheLocal("SpawnBourbonLiquid",  liqProf,     48)), bourbonMat, {0.0f, 0.0f, 0.0f});
        placePart(addMesh(procedural::createBeveledBox({0.017f, 0.017f, 0.017f}, 0.004f, 3)), crystalMat, {0.0f, 0.038f, 0.0f}, {14.0f, 28.0f, 9.0f});
        ok = true;
    } else if (slug == "prop_banker_lamp") {
        u32 brassMat   = addMaterial(materials::makeMetal("SpawnAntiqueBrass", {0.82f, 0.61f, 0.28f}, 0.16f, ProceduralMaterialType::BrushedMetal, 4.0f, 0.30f));
        u32 emeraldMat = addMaterial(materials::makeSubsurface("SpawnBankerEmerald", {0.04f, 0.42f, 0.16f}, {0.10f, 0.92f, 0.34f}, 0.84f, 0.12f));
        m_materials[emeraldMat].gpu.clearcoat = 0.90f;
        m_materials[emeraldMat].gpu.clearcoatRoughness = 0.03f;
        std::vector<glm::vec2> shadeProf = {
            {0.000f, 0.000f}, {0.058f, 0.000f}, {0.064f, 0.005f}, {0.066f, 0.018f},
            {0.066f, 0.110f}, {0.066f, 0.202f}, {0.064f, 0.215f}, {0.058f, 0.220f}, {0.000f, 0.220f}
        };
        std::vector<glm::vec2> capProf = {
            {0.000f, 0.000f}, {0.065f, 0.000f}, {0.068f, 0.004f}, {0.068f, 0.011f}, {0.065f, 0.014f}, {0.000f, 0.014f}
        };
        placePart(addMesh(procedural::createSculptureStand(0.095f, 0.28f)), brassMat, {0.0f, 0.0f, 0.0f});
        u32 shadeMesh = addMesh(buildSmoothLatheLocal("SpawnBankerShade", shadeProf, 56));
        u32 capMesh   = addMesh(buildSmoothLatheLocal("SpawnBankerCap",   capProf,   48));
        placePart(shadeMesh, emeraldMat, {0.02f, 0.315f, -0.110f}, {90.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 0.74f});
        placePart(capMesh,   brassMat,   {0.02f, 0.315f, -0.118f}, {90.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 0.74f});
        placePart(capMesh,   brassMat,   {0.02f, 0.315f,  0.106f}, {90.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 0.74f});
        addPointLight({0.02f, 0.295f, 0.0f}, {1.00f, 0.68f, 0.28f}, 420.0f, 0.05f, 4.5f);
        ok = true;
    } else if (slug == "prop_torus_relic") {
        u32 bronzeMat = addMaterial(materials::makeMetal("SpawnForgedBronze", {0.72f, 0.49f, 0.23f}, 0.18f, ProceduralMaterialType::BrushedMetal, 3.2f, 0.30f));
        u32 topazMat  = addMaterial(materials::makeGlass("SpawnTopazCore", {1.00f, 0.88f, 0.68f}, 0.006f, 1.82f, {0.12f, 1.35f, 5.20f}, 0.042f));
        placePart(addMesh(procedural::createSculptureStand(0.34f, 0.28f)), bronzeMat, {0.0f, 0.0f, 0.0f});
        placePart(addMesh(procedural::createTorusKnot(2, 3, 0.44f, 0.15f, 0.08f, 144, 24)), bronzeMat, {0.0f, 0.62f, 0.0f}, {18.0f, 32.0f, 0.0f});
        placePart(addMesh(procedural::createBrilliantCutGem(0.20f)), topazMat, {0.0f, 0.64f, 0.0f}, {22.0f, -24.0f, 0.0f});
        ok = true;
    } else if (slug == "gem_diamond") {
        u32 diaMat = addMaterial(materials::makeGlass("SpawnDiamond", {0.995f, 0.998f, 1.0f}, 0.003f, 2.417f, {0.01f, 0.01f, 0.01f}, 0.044f));
        placePart(addMesh(procedural::createBrilliantCutGem(0.24f)), diaMat, {0.0f, 0.16f, 0.0f});
        ok = true;
    } else if (slug == "gem_ruby") {
        u32 rubMat = addMaterial(materials::makeGlass("SpawnBloodRuby", {1.00f, 0.82f, 0.86f}, 0.005f, 1.77f, {0.22f, 6.80f, 5.10f}, 0.024f));
        placePart(addMesh(procedural::createCushionCutGem(0.24f)), rubMat, {0.0f, 0.16f, 0.0f});
        ok = true;
    } else if (slug == "gem_emerald") {
        u32 emMat = addMaterial(materials::makeGlass("SpawnEmeraldGem", {0.86f, 1.00f, 0.90f}, 0.005f, 1.58f, {4.80f, 0.28f, 3.60f}, 0.020f));
        placePart(addMesh(procedural::createEmeraldCutGem(0.24f)), emMat, {0.0f, 0.16f, 0.0f});
        ok = true;
    }
    // 5. Live Volumetric FX & Cinema Fixtures
    else if (slug == "fx_fire_brazier") {
        spawnFireBrazierFixture({0.0f, 0.0f, 0.0f}, {1.0f, 0.34f, 0.05f}, 6800.0f);
        ok = true;
    } else if (slug == "fx_neon_magenta") {
        spawnNeonTubeFixture({0.0f, 0.85f, 0.0f}, {0.0f, 1.0f, 0.0f}, 1.55f, 0.032f, {1.00f, 0.08f, 0.56f}, 16000.0f);
        addPointLight({0.0f, 0.85f, 0.0f}, {1.00f, 0.10f, 0.58f}, 1800.0f, 0.18f, 9.5f);
        ok = true;
    } else if (slug == "fx_neon_cyan") {
        spawnNeonTubeFixture({0.0f, 0.85f, 0.0f}, {0.0f, 1.0f, 0.0f}, 1.55f, 0.032f, {0.06f, 0.86f, 1.00f}, 16000.0f);
        addPointLight({0.0f, 0.85f, 0.0f}, {0.08f, 0.88f, 1.00f}, 1800.0f, 0.18f, 9.5f);
        ok = true;
    }

    if (!ok) return -1;
    return finalizeCapturedAsset(item.label, catalogIdx, "", prevMr, prevSk, prevBr, prevEm, prevLt,
                                 worldPos, yawDeg, uniformScale * item.defaultScale);
}

} // namespace aether
