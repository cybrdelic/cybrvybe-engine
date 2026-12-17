#include "scene/world_module.hpp"

namespace aether {

// Standalone cybrvybe-engine ships world-free; external world repos register their
// IWorldModule plugins via WorldRegistry::instance().registerModule(...) before runAetherApp().
void ensureBuiltInWorldsRegistered() {}

} // namespace aether
