#pragma once

#include "scene/scene.hpp"

#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace aether {

// Plug-in interface for compiled Scene Modules (e.g. Isla Vista, Simulature Forest, future worlds).
// New worlds register themselves into SceneRegistry instead of adding hardcoded if/else branches to engine files.
struct ISceneModule {
    virtual ~ISceneModule() = default;
    virtual std::string slug() const = 0;
    virtual std::string displayName() const = 0;
    virtual void load(Scene& scene) const = 0;
};

class SceneRegistry {
public:
    static SceneRegistry& instance();
    void registerModule(std::string slug, std::string displayName, std::function<void(Scene&)> loader);
    bool loadBySlug(const std::string& slug, Scene& scene) const;
    const std::string* findDisplayName(const std::string& slug) const;

private:
    struct Entry {
        std::string slug;
        std::string displayName;
        std::function<void(Scene&)> loader;
    };
    std::vector<Entry> m_entries;
};

// Zero-recompile data-driven Scene Pack loader:
// Reads a JSON manifest (<packDir>/scene.json) describing GLB geometry, PBR/water/foliage overrides,
// sun/sky/clouds/god-rays, camera presets, player spawn, drivable vehicle fleet, and campfires!
bool loadScenePackFromJson(const std::filesystem::path& manifestPath, Scene& scene, std::string* outTitle = nullptr);

// Built-in outdoor Yosemite / Alpine atmosphere presets for live Time-of-Day cycling (F9 / daemon `tod 0..3`):
//   0 = Golden Morning God Rays
//   1 = High Sierra Alpine Noon
//   2 = Alpenglow Sunset
//   3 = Starry Blue-Hour Twilight (auto-activates vehicle headlights + warm campfire bounce!)
const char* applyOutdoorTimeOfDayPreset(SceneEnvironment& env, int presetIdx);

} // namespace aether
