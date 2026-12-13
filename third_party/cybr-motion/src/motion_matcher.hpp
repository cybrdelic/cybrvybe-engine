#pragma once

#include "motion_internal.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace cybr::motion::detail {

constexpr int kMmFeatDim = 27;

#pragma pack(push, 1)
struct MotionMatchDbHeader {
    char     magic[4];      // "CMM1"
    uint32_t version;       // 1
    uint32_t numFrames;     // total 50 Hz frames
    uint32_t numClips;      // total clips (incl. L/R mirrors)
    uint32_t featDim;       // 27
    uint32_t block16Count;  // ceil(N / 16)
    uint32_t block64Count;  // ceil(N / 64)
    float    dt;            // 0.02f (50 Hz)
};

struct MotionMatchFrame {
    float    q[kNDof];      // 39 MuJoCo joint angles (rad)
    float    qd[kNDof];     // 39 MuJoCo joint velocities (rad/s)
    float    rz;            // pelvis height above ground (m)
    float    pitch;         // pelvis pitch (rad, +forward lean)
    float    roll;          // pelvis roll (rad, +left up / right down)
    float    vFwd;          // local root forward velocity (m/s)
    float    vLat;          // local root lateral velocity (m/s)
    float    wz;            // root yaw angular velocity (rad/s)
    uint16_t clipId;        // clip index
    uint16_t clipEndDist;   // remaining frames to end of clip (>= 18 -> searchable)
    uint8_t  footContact;   // bit0 = L planted, bit1 = R planted
    uint8_t  flags;         // bit0=idle, bit1=run, bit2=strafe, bit3=back, bit4=turn, bit5=novacheck
    uint16_t pad;
};
#pragma pack(pop)

static_assert(sizeof(MotionMatchDbHeader) == 32, "MotionMatchDbHeader ABI mismatch");
static_assert(sizeof(MotionMatchFrame) == 344, "MotionMatchFrame ABI mismatch");

struct MotionMatchQuery {
    // Current character locomotion velocities in current facing frame
    double curVFwd   = 0.0;
    double curVLat   = 0.0;
    double curWz     = 0.0;

    // Desired player/AI command velocities in current facing frame
    double desVFwd   = 0.0;
    double desVLat   = 0.0;
    double desWz     = 0.0;

    // If true (ADS / strafe lock), desired facing stays aligned with desWz rather than velocity vector
    bool   strafeFacingLock = false;

    // Live MuJoCo foot positions & velocities in current pelvis-facing ground frame
    double lfPos[3]  = {0.0, +0.10, 0.0};
    double rfPos[3]  = {0.0, -0.10, 0.0};
    double lfVel[3]  = {0.0, 0.0, 0.0};
    double rfVel[3]  = {0.0, 0.0, 0.0};

    // Force an immediate database search (e.g. re-entering Loco after parkour/jump/slide)
    bool   forceSearch = false;
};

struct MotionMatchResult {
    bool     valid          = false;
    bool     didTransition  = false;
    uint32_t frameIdx       = 0;
    uint32_t transitionId   = 0;
    const MotionMatchFrame* frame = nullptr;
    float    matchCost      = 0.0f;
    double   searchUs       = 0.0;
    float    prunedPct      = 0.0f;
};

class MotionMatcher {
public:
    MotionMatcher() = default;

    bool load(const std::filesystem::path& dbPath, std::string& errOut);
    void unload();
    void reset();

    bool isLoaded() const { return m_loaded && !m_frames.empty(); }
    uint32_t numFrames() const { return static_cast<uint32_t>(m_frames.size()); }
    uint32_t numClips() const { return m_header.numClips; }
    uint32_t transitionCount() const { return m_transitionId; }

    // Advance playback by 1 frame (dt = 0.02s @ 50Hz), searching the DB via Holden 2-level AABB pruning
    // whenever cadence ticks, sharp input change occurs, or clip nears its end.
    MotionMatchResult step(const MotionMatchQuery& q);

private:
    void buildRawFeatureQuery(const MotionMatchQuery& q, float outRaw[kMmFeatDim]) const;
    uint32_t searchExactAabb(
        const float qNorm[kMmFeatDim],
        uint32_t curCandidate,
        bool hasCurCandidate,
        float& outBestCost,
        float& outPrunedPct) const;

    bool                            m_loaded = false;
    MotionMatchDbHeader             m_header{};
    std::array<float, kMmFeatDim>   m_featMean{};
    std::array<float, kMmFeatDim>   m_featInvStd{};
    std::vector<float>              m_features;   // N * 27 (normalized & weighted)
    std::vector<float>              m_b16Min;     // nb16 * 27
    std::vector<float>              m_b16Max;     // nb16 * 27
    std::vector<float>              m_b64Min;     // nb64 * 27
    std::vector<float>              m_b64Max;     // nb64 * 27
    std::vector<MotionMatchFrame>   m_frames;     // N

    // Playback state
    bool     m_hasCur        = false;
    uint32_t m_curIdx        = 0;
    int      m_framesSinceSearch = 0;
    uint32_t m_transitionId  = 0;
    double   m_prevDesVFwd   = 0.0;
    double   m_prevDesVLat   = 0.0;
    double   m_prevDesWz     = 0.0;
    bool     m_prevHardStop  = false;
    bool     m_prevHardStart = false;
};

} // namespace cybr::motion::detail
