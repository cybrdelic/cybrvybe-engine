#include "scene/scene_pack.hpp"

#include "core/log.hpp"
#include "scene/gltf_loader.hpp"
#include "scene/material.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <glm/gtc/constants.hpp>
#include <map>
#include <sstream>
#include <variant>

namespace aether {

SceneRegistry& SceneRegistry::instance() {
    static SceneRegistry reg;
    return reg;
}

void SceneRegistry::registerModule(std::string slug, std::string displayName, std::function<void(Scene&)> loader) {
    for (auto& e : m_entries) {
        if (e.slug == slug) {
            e.displayName = std::move(displayName);
            e.loader = std::move(loader);
            return;
        }
    }
    m_entries.push_back({std::move(slug), std::move(displayName), std::move(loader)});
}

bool SceneRegistry::loadBySlug(const std::string& slug, Scene& scene) const {
    for (const auto& e : m_entries) {
        if (e.slug == slug && e.loader) {
            e.loader(scene);
            return true;
        }
    }
    return false;
}

const std::string* SceneRegistry::findDisplayName(const std::string& slug) const {
    for (const auto& e : m_entries) {
        if (e.slug == slug) return &e.displayName;
    }
    return nullptr;
}

const char* applyOutdoorTimeOfDayPreset(SceneEnvironment& env, int presetIdx) {
    const int idx = ((presetIdx % 4) + 4) % 4;
    switch (idx) {
    case 0: // Golden Morning (sculptural 3/4 raking golden sun matching Cycles Nishita + silky diagonal forest mist!)
        env.sunDir = glm::normalize(glm::vec3(0.76f, 0.34f, 0.55f));
        env.sunIntensity = 210000.0f;
        env.sunColor = glm::vec3(1.00f, 0.87f, 0.66f);
        env.skyTurbidity = 1.45f;
        env.skyExposure = 0.86f;
        env.cloudCover = 0.24f;
        env.cloudScale = 1.35f;
        env.cloudOpacity = 0.68f;
        env.fogDensity = 0.0056f;
        env.fogHeightFalloff = 0.078f;
        env.godRayStrength = 1.32f;
        env.hgG = 0.74f;
        env.exposureEV100 = 13.70f;
        env.defaultExpComp = 1.22f;
        return "01 Golden Morning (Raking Sun)";
    case 1: // High Sierra Alpine Noon (crystal-clear blue alpine sky + shimmering creek reflections!)
        env.sunDir = glm::normalize(glm::vec3(0.45f, 0.76f, 0.46f));
        env.sunIntensity = 225000.0f;
        env.sunColor = glm::vec3(1.00f, 0.96f, 0.90f);
        env.skyTurbidity = 1.32f;
        env.skyExposure = 0.95f;
        env.cloudCover = 0.20f;
        env.cloudScale = 1.40f;
        env.cloudOpacity = 0.64f;
        env.fogDensity = 0.0022f;
        env.fogHeightFalloff = 0.085f;
        env.godRayStrength = 0.55f;
        env.hgG = 0.70f;
        env.exposureEV100 = 14.55f;
        env.defaultExpComp = 1.25f;
        return "02 High Sierra Alpine Noon";
    case 2: // Yosemite Alpenglow Sunset (low west-southwest blazing amber sun lighting Half Dome cliffs + slicing across cathedral trunks!)
        env.sunDir = glm::normalize(glm::vec3(-0.88f, 0.22f, 0.42f));
        env.sunIntensity = 225000.0f;
        env.sunColor = glm::vec3(1.00f, 0.56f, 0.24f);
        env.skyTurbidity = 2.15f;
        env.skyExposure = 0.82f;
        env.cloudCover = 0.36f;
        env.cloudScale = 1.20f;
        env.cloudOpacity = 0.74f;
        env.fogDensity = 0.0052f;
        env.fogHeightFalloff = 0.072f;
        env.godRayStrength = 1.25f;
        env.hgG = 0.76f;
        env.exposureEV100 = 13.40f;
        env.defaultExpComp = 1.75f;
        return "03 Yosemite Alpenglow Sunset";
    default: // Starry Blue-Hour Twilight (sun genuinely below horizon -> ZERO sun flare, rich blue-hour + headlights + campfire!)
        env.sunDir = glm::normalize(glm::vec3(-0.62f, -0.05f, -0.78f));
        env.sunIntensity = 0.0f;
        env.sunColor = glm::vec3(0.35f, 0.48f, 1.00f);
        env.skyTurbidity = 1.38f;
        env.skyExposure = 0.78f;
        env.cloudCover = 0.24f;
        env.cloudScale = 1.25f;
        env.cloudOpacity = 0.55f;
        env.fogDensity = 0.0058f;
        env.fogHeightFalloff = 0.085f;
        env.godRayStrength = 1.25f;
        env.hgG = 0.72f;
        env.exposureEV100 = 11.20f;
        env.defaultExpComp = 3.60f;
        return "04 Blue-Hour Twilight (Headlights + Campfire)";
    }
}

namespace {

// Compact zero-dependency JSON parser for declarative Scene Pack manifests.
struct JsonVal {
    using Arr = std::vector<JsonVal>;
    using Obj = std::map<std::string, JsonVal>;
    std::variant<std::monostate, bool, double, std::string, Arr, Obj> v;

    bool isObj() const { return std::holds_alternative<Obj>(v); }
    bool isArr() const { return std::holds_alternative<Arr>(v); }
    bool isStr() const { return std::holds_alternative<std::string>(v); }
    bool isNum() const { return std::holds_alternative<double>(v); }
    bool isBool() const { return std::holds_alternative<bool>(v); }

    const Obj& obj() const { return std::get<Obj>(v); }
    const Arr& arr() const { return std::get<Arr>(v); }
    const std::string& str() const { return std::get<std::string>(v); }
    double num(double fb = 0.0) const { return isNum() ? std::get<double>(v) : fb; }
    bool boolean(bool fb = false) const { return isBool() ? std::get<bool>(v) : fb; }

    const JsonVal* get(const std::string& k) const {
        if (!isObj()) return nullptr;
        auto it = obj().find(k);
        return (it != obj().end()) ? &it->second : nullptr;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& src) : s(src) {}
    bool parse(JsonVal& out) {
        skip();
        if (!parseVal(out)) return false;
        skip();
        return i == s.size();
    }

private:
    const std::string& s;
    std::size_t i = 0;

    void skip() {
        while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    }
    bool parseVal(JsonVal& out) {
        skip();
        if (i >= s.size()) return false;
        char c = s[i];
        if (c == '{') return parseObj(out);
        if (c == '[') return parseArr(out);
        if (c == '"') {
            std::string st;
            if (!parseStr(st)) return false;
            out.v = std::move(st);
            return true;
        }
        if (c == 't' && s.compare(i, 4, "true") == 0) { i += 4; out.v = true; return true; }
        if (c == 'f' && s.compare(i, 5, "false") == 0) { i += 5; out.v = false; return true; }
        if (c == 'n' && s.compare(i, 4, "null") == 0) { i += 4; out.v = std::monostate{}; return true; }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            char* end = nullptr;
            double d = std::strtod(s.c_str() + i, &end);
            if (end == s.c_str() + i) return false;
            i = static_cast<std::size_t>(end - s.c_str());
            out.v = d;
            return true;
        }
        return false;
    }
    bool parseStr(std::string& out) {
        if (i >= s.size() || s[i] != '"') return false;
        ++i;
        out.clear();
        while (i < s.size()) {
            char c = s[i++];
            if (c == '"') return true;
            if (c == '\\' && i < s.size()) {
                char e = s[i++];
                if (e == 'n') out.push_back('\n');
                else if (e == 't') out.push_back('\t');
                else out.push_back(e);
            } else {
                out.push_back(c);
            }
        }
        return false;
    }
    bool parseArr(JsonVal& out) {
        ++i;
        JsonVal::Arr a;
        skip();
        if (i < s.size() && s[i] == ']') { ++i; out.v = std::move(a); return true; }
        while (i < s.size()) {
            JsonVal elem;
            if (!parseVal(elem)) return false;
            a.push_back(std::move(elem));
            skip();
            if (i < s.size() && s[i] == ',') { ++i; continue; }
            if (i < s.size() && s[i] == ']') { ++i; out.v = std::move(a); return true; }
            return false;
        }
        return false;
    }
    bool parseObj(JsonVal& out) {
        ++i;
        JsonVal::Obj o;
        skip();
        if (i < s.size() && s[i] == '}') { ++i; out.v = std::move(o); return true; }
        while (i < s.size()) {
            skip();
            std::string k;
            if (!parseStr(k)) return false;
            skip();
            if (i >= s.size() || s[i] != ':') return false;
            ++i;
            JsonVal val;
            if (!parseVal(val)) return false;
            o[std::move(k)] = std::move(val);
            skip();
            if (i < s.size() && s[i] == ',') { ++i; continue; }
            if (i < s.size() && s[i] == '}') { ++i; out.v = std::move(o); return true; }
            return false;
        }
        return false;
    }
};

glm::vec3 readVec3(const JsonVal* j, glm::vec3 fb) {
    if (!j || !j->isArr() || j->arr().size() < 3) return fb;
    return glm::vec3(static_cast<f32>(j->arr()[0].num(fb.x)),
                     static_cast<f32>(j->arr()[1].num(fb.y)),
                     static_cast<f32>(j->arr()[2].num(fb.z)));
}

u8 parseVehicleKind(const JsonVal* j) {
    if (!j) return 2u;
    if (j->isNum()) return static_cast<u8>(j->num(2.0));
    if (j->isStr()) {
        std::string s = j->str();
        for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (s == "supra" || s == "supra27") return 0u;
        if (s == "rav4") return 1u;
        if (s == "willys" || s == "jeep" || s == "willys_mb") return 2u;
        if (s == "nova" || s == "nova80") return 4u;
    }
    return 2u;
}

} // namespace

bool loadScenePackFromJson(const std::filesystem::path& manifestPath, Scene& scene, std::string* outTitle) {
    namespace fs = std::filesystem;
    fs::path resolved = manifestPath;
    if (fs::is_directory(resolved)) resolved /= "scene.json";
    if (!fs::is_regular_file(resolved)) {
        const fs::path repoRoot = fs::path(AETHER_SHADER_DIR).parent_path();
        fs::path alt = repoRoot / manifestPath;
        if (fs::is_directory(alt)) alt /= "scene.json";
        if (fs::is_regular_file(alt)) resolved = alt;
    }
    if (!fs::is_regular_file(resolved)) {
        AETHER_ERROR("ScenePack", "Scene pack manifest not found: %s", manifestPath.string().c_str());
        return false;
    }
    std::ifstream ifs(resolved);
    if (!ifs) return false;
    std::ostringstream ss;
    ss << ifs.rdbuf();
    JsonVal root;
    if (!JsonParser(ss.str()).parse(root) || !root.isObj()) {
        AETHER_ERROR("ScenePack", "Invalid JSON in scene pack: %s", resolved.string().c_str());
        return false;
    }

    const fs::path packDir = resolved.parent_path();
    scene.clear();
    scene.ensureProjectileAssets();

    if (outTitle) {
        if (const auto* t = root.get("title"); t && t->isStr()) *outTitle = t->str();
        else *outTitle = packDir.filename().string();
    }

    // Load one or more GLB/glTF geometry layers listed in "glb" or "glbs"
    GltfImportOptions opt{};
    opt.authoredMaterialsOnly = true;
    opt.autoPlayAnimations = false;
    auto loadOne = [&](const std::string& rel) -> bool {
        fs::path p = fs::path(rel).is_absolute() ? fs::path(rel) : (packDir / rel);
        if (!fs::is_regular_file(p)) {
            AETHER_ERROR("ScenePack", "Missing geometry file: %s", p.string().c_str());
            return false;
        }
        return loadGltfScene(p.string(), scene, glm::vec3(0.0f), 1.0f, opt);
    };
    if (const auto* g = root.get("glb"); g && g->isStr()) {
        if (!loadOne(g->str())) return false;
    }
    if (const auto* gs = root.get("glbs"); gs && gs->isArr()) {
        for (const auto& item : gs->arr()) {
            if (item.isStr() && !loadOne(item.str())) return false;
        }
    }

    // Apply declarative water & backlit foliage material bindings by material name
    auto setDetailTag = [](MaterialGPU& gpu, u32 tag) {
        gpu.gltfAuthored = (gpu.gltfAuthored & 0xFFFF00FFu) | ((tag & 0xFFu) << 8u);
    };
    if (const auto* wm = root.get("waterMaterials"); wm && wm->isArr()) {
        for (const auto& mName : wm->arr()) {
            if (!mName.isStr()) continue;
            for (auto& entry : scene.materials()) {
                if (entry.name == mName.str()) {
                    MaterialEntry w = materials::makeWater(entry.name);
                    w.gpu.absorptionSigma = glm::vec4(0.55f, 0.20f, 0.14f, 0.0f);
                    w.gpu.proceduralScale = 2.6f;
                    w.gpu.normalStrength = 0.16f;
                    entry.gpu = w.gpu;
                }
            }
        }
    }
    if (const auto* bm = root.get("backlitMaterials"); bm && bm->isObj()) {
        for (const auto& [mName, val] : bm->obj()) {
            const f32 back = static_cast<f32>(val.num(0.25));
            for (auto& entry : scene.materials()) {
                if (entry.name == mName) {
                    entry.gpu.flags = back;
                    entry.gpu.transmission = 0.0f;
                    entry.gpu.metallic = 0.0f;
                    setDetailTag(entry.gpu, 7u);
                }
            }
        }
    }

    SceneEnvironment env{};
    if (const auto* tod = root.get("timeOfDayPreset"); tod && tod->isNum()) {
        applyOutdoorTimeOfDayPreset(env, static_cast<int>(tod->num(0.0)));
    }
    if (const auto* v = root.get("sunDir")) env.sunDir = glm::normalize(readVec3(v, env.sunDir));
    if (const auto* v = root.get("sunIntensity")) env.sunIntensity = static_cast<f32>(v->num(env.sunIntensity));
    if (const auto* v = root.get("sunColor")) env.sunColor = readVec3(v, env.sunColor);
    if (const auto* v = root.get("skyTurbidity")) env.skyTurbidity = static_cast<f32>(v->num(env.skyTurbidity));
    if (const auto* v = root.get("skyExposure")) env.skyExposure = static_cast<f32>(v->num(env.skyExposure));
    if (const auto* v = root.get("cloudCover")) env.cloudCover = static_cast<f32>(v->num(env.cloudCover));
    if (const auto* v = root.get("cloudScale")) env.cloudScale = static_cast<f32>(v->num(env.cloudScale));
    if (const auto* v = root.get("cloudOpacity")) env.cloudOpacity = static_cast<f32>(v->num(env.cloudOpacity));
    if (const auto* v = root.get("fogDensity")) env.fogDensity = static_cast<f32>(v->num(env.fogDensity));
    if (const auto* v = root.get("fogHeightFalloff")) env.fogHeightFalloff = static_cast<f32>(v->num(env.fogHeightFalloff));
    if (const auto* v = root.get("godRayStrength")) env.godRayStrength = static_cast<f32>(v->num(env.godRayStrength));
    if (const auto* v = root.get("hgG")) env.hgG = static_cast<f32>(v->num(env.hgG));
    if (const auto* v = root.get("exposureEV100")) env.exposureEV100 = static_cast<f32>(v->num(env.exposureEV100));
    if (const auto* v = root.get("expComp")) env.defaultExpComp = static_cast<f32>(v->num(env.defaultExpComp));
    if (const auto* v = root.get("interactiveRenderScale")) env.interactiveRenderScale = static_cast<f32>(v->num(0.67));
    if (const auto* v = root.get("allowTimeOfDayCycle")) env.allowTimeOfDayCycle = v->boolean(false);
    env.defaultColorGrading = true;
    env.defaultColorContrast = 1.05f;
    env.defaultColorSaturation = 1.08f;
    env.defaultBloomStrength = 0.014f;

    if (const auto* cams = root.get("cameraPresets"); cams && cams->isArr()) {
        for (const auto& c : cams->arr()) {
            if (!c.isObj()) continue;
            CameraPreset p{};
            if (const auto* n = c.get("name"); n && n->isStr()) p.name = n->str();
            p.position = readVec3(c.get("pos"), {0.0f, 2.0f, 10.0f});
            p.target = readVec3(c.get("target"), {0.0f, 2.0f, 0.0f});
            p.focalMm = c.get("focalMm") ? static_cast<f32>(c.get("focalMm")->num(24.0)) : 24.0f;
            p.fStop = c.get("fStop") ? static_cast<f32>(c.get("fStop")->num(8.0)) : 8.0f;
            p.sensorHeightMm = 20.25f;
            env.cameraPresets.push_back(std::move(p));
        }
    }
    if (!env.cameraPresets.empty()) {
        const auto& first = env.cameraPresets.front();
        const glm::vec3 dir = glm::normalize(first.target - first.position);
        env.defaultCamPos = first.position;
        env.defaultOrbitTarget = first.target;
        env.defaultYawDeg = glm::degrees(std::atan2(dir.z, dir.x));
        env.defaultPitchDeg = glm::degrees(std::asin(std::clamp(dir.y, -0.99f, 0.99f)));
        env.defaultFocalMm = first.focalMm;
        env.defaultSensorHeightMm = first.sensorHeightMm;
        env.defaultFocusDist = glm::length(first.target - first.position);
    }

    if (const auto* ps = root.get("playerSpawn"); ps && ps->isObj()) {
        env.hasPlayerSpawn = true;
        env.playerSpawnPos = readVec3(ps->get("pos"), {0.0f, 0.2f, 2.0f});
        const f32 yawDeg = ps->get("yawDeg") ? static_cast<f32>(ps->get("yawDeg")->num(180.0)) : 180.0f;
        env.playerSpawnYawRad = glm::radians(yawDeg);
    }

    if (const auto* vs = root.get("vehicles"); vs && vs->isArr()) {
        for (const auto& item : vs->arr()) {
            if (!item.isObj()) continue;
            SceneVehicleSpawn sp{};
            sp.kind = parseVehicleKind(item.get("kind"));
            sp.pos = readVec3(item.get("pos"), {0.0f, 0.0f, 0.0f});
            const f32 yawDeg = item.get("yawDeg") ? static_cast<f32>(item.get("yawDeg")->num(180.0)) : 180.0f;
            sp.yawRad = glm::radians(yawDeg);
            env.vehicleSpawns.push_back(sp);
        }
    }

    if (const auto* cfs = root.get("campfires"); cfs && cfs->isArr()) {
        for (const auto& item : cfs->arr()) {
            if (!item.isObj()) continue;
            SceneCampfireSpawn cf{};
            cf.pos = readVec3(item.get("pos"), {0.0f, 0.0f, 0.0f});
            cf.powerNits = item.get("powerNits") ? static_cast<f32>(item.get("powerNits")->num(7800.0)) : 7800.0f;
            env.campfireSpawns.push_back(cf);
            scene.spawnCampfireRingFixture(cf.pos, cf.powerNits);
        }
    }

    scene.environment() = std::move(env);
    scene.rebuildEmissiveLights();
    AETHER_INFO("ScenePack", "Loaded zero-recompile scene pack '%s' (%zu meshes, %zu vehicles, %zu campfires, %zu cameras)",
                resolved.string().c_str(), scene.meshes().size(),
                scene.environment().vehicleSpawns.size(), scene.environment().campfireSpawns.size(),
                scene.environment().cameraPresets.size());
    return true;
}

} // namespace aether
