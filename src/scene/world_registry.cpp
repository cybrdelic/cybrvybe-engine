#include "scene/world_module.hpp"

namespace aether {

#ifdef AETHER_WITH_ISLA_VISTA
namespace isla_vista { void registerWorldModule(); }
#endif
#ifdef AETHER_WITH_YOSEMITE_FOREST
namespace simulature_forest { void registerWorldModule(); }
#endif

void ensureBuiltInWorldsRegistered() {
    static bool s_done = false;
    if (s_done) return;
    s_done = true;
#ifdef AETHER_WITH_ISLA_VISTA
    isla_vista::registerWorldModule();
#endif
#ifdef AETHER_WITH_YOSEMITE_FOREST
    simulature_forest::registerWorldModule();
#endif
}

} // namespace aether
