#include "motion_matcher.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>

namespace cybr::motion::detail {

namespace {

inline double halflifeToDamping(double halflife) {
    return (4.0 * 0.69314718056) / std::max(halflife, 1e-4);
}

// Critically-damped spring step for smooth, natural velocity/angle trajectory prediction
inline void springDamperScalar(double& x, double& v, double xGoal, double halflife, double dt) {
    const double y  = halflifeToDamping(halflife) * 0.5;
    const double j0 = x - xGoal;
    const double j1 = v + j0 * y;
    const double e  = std::exp(-y * dt);
    x = e * (j0 + j1 * dt) + xGoal;
    v = e * (v - j1 * y * dt);
}

inline float aabbLowerBoundSq(const float* q, const float* bmin, const float* bmax, float bestDist) {
    float acc = 0.0f;
    for (int k = 0; k < kMmFeatDim; ++k) {
        const float v = q[k];
        float d = 0.0f;
        if (v < bmin[k])      d = bmin[k] - v;
        else if (v > bmax[k]) d = v - bmax[k];
        acc += d * d;
        if (acc >= bestDist) return acc;
    }
    return acc;
}

inline float l2DistSq(const float* a, const float* b, float bestDist) {
    float acc = 0.0f;
    for (int k = 0; k < kMmFeatDim; ++k) {
        const float d = a[k] - b[k];
        acc += d * d;
        if (acc >= bestDist) return acc;
    }
    return acc;
}

} // namespace

bool MotionMatcher::load(const std::filesystem::path& dbPath, std::string& errOut) {
    unload();
    std::ifstream ifs(dbPath, std::ios::binary);
    if (!ifs) {
        errOut = "MotionMatcher: failed to open " + dbPath.string();
        return false;
    }

    MotionMatchDbHeader hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs || std::memcmp(hdr.magic, "CMM1", 4) != 0 || hdr.version != 1 || hdr.featDim != kMmFeatDim) {
        errOut = "MotionMatcher: invalid header in " + dbPath.string();
        return false;
    }
    if (hdr.numFrames == 0 || hdr.numFrames > 2000000u) {
        errOut = "MotionMatcher: invalid frame count in " + dbPath.string();
        return false;
    }

    m_header = hdr;
    const std::size_t n    = hdr.numFrames;
    const std::size_t nb16 = hdr.block16Count;
    const std::size_t nb64 = hdr.block64Count;

    m_features.resize(n * kMmFeatDim);
    m_b16Min.resize(nb16 * kMmFeatDim);
    m_b16Max.resize(nb16 * kMmFeatDim);
    m_b64Min.resize(nb64 * kMmFeatDim);
    m_b64Max.resize(nb64 * kMmFeatDim);
    m_frames.resize(n);

    ifs.read(reinterpret_cast<char*>(m_featMean.data()), sizeof(float) * kMmFeatDim);
    ifs.read(reinterpret_cast<char*>(m_featInvStd.data()), sizeof(float) * kMmFeatDim);
    ifs.read(reinterpret_cast<char*>(m_features.data()), sizeof(float) * m_features.size());
    ifs.read(reinterpret_cast<char*>(m_b16Min.data()), sizeof(float) * m_b16Min.size());
    ifs.read(reinterpret_cast<char*>(m_b16Max.data()), sizeof(float) * m_b16Max.size());
    ifs.read(reinterpret_cast<char*>(m_b64Min.data()), sizeof(float) * m_b64Min.size());
    ifs.read(reinterpret_cast<char*>(m_b64Max.data()), sizeof(float) * m_b64Max.size());
    ifs.read(reinterpret_cast<char*>(m_frames.data()), sizeof(MotionMatchFrame) * m_frames.size());

    if (!ifs) {
        unload();
        errOut = "MotionMatcher: truncated binary payload in " + dbPath.string();
        return false;
    }

    m_loaded = true;
    reset();
    return true;
}

void MotionMatcher::unload() {
    m_loaded = false;
    m_header = {};
    m_features.clear();
    m_b16Min.clear();
    m_b16Max.clear();
    m_b64Min.clear();
    m_b64Max.clear();
    m_frames.clear();
    reset();
}

void MotionMatcher::reset() {
    m_hasCur            = false;
    m_curIdx            = 0;
    m_framesSinceSearch = 999;
    m_prevDesVFwd       = 0.0;
    m_prevDesVLat       = 0.0;
    m_prevDesWz         = 0.0;
    m_prevHardStop      = false;
    m_prevHardStart     = false;
}

void MotionMatcher::buildRawFeatureQuery(const MotionMatchQuery& q, float outRaw[kMmFeatDim]) const {
    // Integrate critically-damped future trajectory out to +0.20s (10f), +0.40s (20f), +0.60s (30f)
    // in the character's CURRENT horizontal facing frame (origin = (0,0), yaw = 0).
    constexpr double kStepDt  = 0.02;
    constexpr double kVelHL   = 0.22;  // snappy yet authentic human momentum response
    constexpr double kAngHL   = 0.16;

    double px  = 0.0, py  = 0.0, yaw = 0.0;
    double vx  = q.curVFwd, vy  = q.curVLat;
    double ax  = 0.0,       ay  = 0.0;
    double wz  = q.curWz,   awz = 0.0;

    // Desired world-relative velocity in current facing frame (rotates gradually with desWz if turning)
    const double desSpd = std::hypot(q.desVFwd, q.desVLat);
    double desYawAcc = 0.0;

    for (int step = 1; step <= 30; ++step) {
        // Rotate desired local velocity along predicted turning arc so curves & 90/180 cuts match curved DB clips!
        springDamperScalar(wz, awz, q.desWz, kAngHL, kStepDt);
        desYawAcc += wz * kStepDt;
        const double cd = std::cos(desYawAcc);
        const double sd = std::sin(desYawAcc);
        const double vGoalX = cd * q.desVFwd - sd * q.desVLat;
        const double vGoalY = sd * q.desVFwd + cd * q.desVLat;

        springDamperScalar(vx, ax, vGoalX, kVelHL, kStepDt);
        springDamperScalar(vy, ay, vGoalY, kVelHL, kStepDt);
        px += vx * kStepDt;
        py += vy * kStepDt;

        // Facing direction along predicted path:
        // - Keep yaw aligned smoothly with commanded turning arc `desYawAcc` during strafe/ADS/diagonal or zero-turn motion
        // - Smoothly blend toward velocity heading only when turning & moving forward cleanly (zero hard switch at 0.35 m/s!)
        const double curSpd = std::hypot(vx, vy);
        if (q.strafeFacingLock || desSpd < 0.25 || q.desVFwd < -0.25 || std::abs(q.desWz) < 0.08) {
            yaw = desYawAcc;
        } else {
            const double velBlend = clampd((curSpd - 0.25) / 0.45, 0.0, 1.0);
            const double velYaw = std::atan2(vy, vx);
            const double targetYaw = wrapPi(desYawAcc + velBlend * wrapPi(velYaw - desYawAcc));
            yaw = wrapPi(yaw + 0.30 * wrapPi(targetYaw - yaw));
        }

        if (step == 10 || step == 20 || step == 30) {
            const int hi = (step / 10) - 1;
            outRaw[2 * hi + 0]     = static_cast<float>(px);
            outRaw[2 * hi + 1]     = static_cast<float>(py);
            outRaw[6 + 2 * hi + 0] = static_cast<float>(std::cos(yaw));
            outRaw[6 + 2 * hi + 1] = static_cast<float>(std::sin(yaw));
        }
    }

    // Current live foot positions (12..17) & velocities (18..23) in pelvis-facing ground frame
    for (int c = 0; c < 3; ++c) {
        outRaw[12 + c] = static_cast<float>(q.lfPos[c]);
        outRaw[15 + c] = static_cast<float>(q.rfPos[c]);
        outRaw[18 + c] = static_cast<float>(q.lfVel[c]);
        outRaw[21 + c] = static_cast<float>(q.rfVel[c]);
    }
    // Current local root velocity (24..26)
    outRaw[24] = static_cast<float>(q.curVFwd);
    outRaw[25] = static_cast<float>(q.curVLat);
    outRaw[26] = static_cast<float>(q.curWz);
}

uint32_t MotionMatcher::searchExactAabb(
    const float qNorm[kMmFeatDim],
    uint32_t curCandidate,
    bool hasCurCandidate,
    float& outBestCost,
    float& outPrunedPct) const
{
    const uint32_t n    = m_header.numFrames;
    const uint32_t nb64 = m_header.block64Count;
    const uint32_t nb16 = m_header.block16Count;

    uint32_t bestIdx  = 0;
    float    bestDist = std::numeric_limits<float>::max();

    // Evaluate advancing current clip first with 0.80x continuity bonus (prevents stride chatter!)
    if (hasCurCandidate && curCandidate < n && m_frames[curCandidate].clipEndDist >= 12) {
        const float* fPtr = m_features.data() + static_cast<std::size_t>(curCandidate) * kMmFeatDim;
        const float  d2   = l2DistSq(qNorm, fPtr, bestDist);
        bestIdx  = curCandidate;
        bestDist = d2 * 0.80f; // Strong continuity advantage so matched strides & cuts play out cleanly
    }

    uint32_t framesTested = 0;
    for (uint32_t b64 = 0; b64 < nb64; ++b64) {
        const std::size_t off64 = static_cast<std::size_t>(b64) * kMmFeatDim;
        if (aabbLowerBoundSq(qNorm, m_b64Min.data() + off64, m_b64Max.data() + off64, bestDist) >= bestDist) {
            continue;
        }
        const uint32_t b16Start = b64 * 4u;
        const uint32_t b16End   = std::min(nb16, b16Start + 4u);
        for (uint32_t b16 = b16Start; b16 < b16End; ++b16) {
            const std::size_t off16 = static_cast<std::size_t>(b16) * kMmFeatDim;
            if (aabbLowerBoundSq(qNorm, m_b16Min.data() + off16, m_b16Max.data() + off16, bestDist) >= bestDist) {
                continue;
            }
            const uint32_t fStart = b16 * 16u;
            const uint32_t fEnd   = std::min(n, fStart + 16u);
            for (uint32_t fi = fStart; fi < fEnd; ++fi) {
                if (m_frames[fi].clipEndDist < 18) continue;
                ++framesTested;
                const float* fPtr = m_features.data() + static_cast<std::size_t>(fi) * kMmFeatDim;
                // Nonnegative support penalties preserve the lower bound of
                // the pose search. Prefer transitions that retain the stance leg.
                float d2=l2DistSq(qNorm,fPtr,bestDist);
                if(hasCurCandidate && curCandidate<n){
                    auto from=m_frames[curCandidate].footContact&3;
                    auto to=m_frames[fi].footContact&3;
                    if(from && to && !(from&to)) d2+=2.25f;
                    if(from && !to) d2+=.65f;
                }
                if (d2 < bestDist) {
                    bestDist = d2;
                    bestIdx  = fi;
                }
            }
        }
    }

    outBestCost  = std::sqrt(std::max(0.0f, bestDist));
    outPrunedPct = (n > 0) ? (100.0f * (1.0f - static_cast<float>(framesTested) / static_cast<float>(n))) : 0.0f;
    return bestIdx;
}

MotionMatchResult MotionMatcher::step(const MotionMatchQuery& q) {
    MotionMatchResult res{};
    if (!isLoaded()) return res;

    // Detect sharp player input changes (hard stop, explosive start, sharp 90/180 cut!) for 0-frame search response
    const double dVelCmd = std::hypot(q.desVFwd - m_prevDesVFwd, q.desVLat - m_prevDesVLat);
    const double dWzCmd  = std::abs(q.desWz - m_prevDesWz);
    const double curSpd  = std::hypot(q.curVFwd, q.curVLat);
    const double desSpd  = std::hypot(q.desVFwd, q.desVLat);
    // Edge-triggered sharp input changes + cooldown so braking/starting NEVER thrashes clips at 50 Hz!
    const bool   hardStopNow   = (curSpd > 1.35 && desSpd < 0.25);
    const bool   hardStartNow  = (curSpd < 0.25 && desSpd > 1.25);
    const bool   hardStopEdge  = hardStopNow  && !m_prevHardStop;
    const bool   hardStartEdge = hardStartNow && !m_prevHardStart;
    const bool   sharpTurn     = (std::abs(q.desWz) > 1.35 || dWzCmd > 0.90);

    m_prevDesVFwd   = q.desVFwd;
    m_prevDesVLat   = q.desVLat;
    m_prevDesWz     = q.desWz;
    m_prevHardStop  = hardStopNow;
    m_prevHardStart = hardStartNow;

    const uint32_t nextNatural = m_hasCur ? (m_curIdx + 1u) : 0u;
    const bool nearClipEnd = !m_hasCur || (nextNatural >= m_header.numFrames) || (m_frames[nextNatural].clipEndDist < 12);
    const bool cooledDown  = (m_framesSinceSearch >= 5);
    const bool needSearch  = q.forceSearch || hardStopEdge || hardStartEdge || nearClipEnd || (m_framesSinceSearch >= 8)
                          || (cooledDown && (dVelCmd > 0.85 || hardStopEdge || hardStartEdge || sharpTurn));

    if (needSearch) {
        const auto t0 = std::chrono::steady_clock::now();
        float rawQ[kMmFeatDim]{};
        float normQ[kMmFeatDim]{};
        buildRawFeatureQuery(q, rawQ);
        for (int k = 0; k < kMmFeatDim; ++k) {
            normQ[k] = (rawQ[k] - m_featMean[k]) * m_featInvStd[k];
        }

        float bestCost = 0.0f, prunedPct = 0.0f;
        const bool canKeep = m_hasCur && !nearClipEnd && !q.forceSearch;
        const uint32_t bestIdx = searchExactAabb(normQ, nextNatural, canKeep, bestCost, prunedPct);
        const auto t1 = std::chrono::steady_clock::now();

        const bool jumped = !m_hasCur || (bestIdx != nextNatural);
        // Forbid same-clip micro-jumps & backward stutter loops [-20..+4] inside the currently playing stride!
        const int deltaFrame = static_cast<int>(bestIdx) - static_cast<int>(nextNatural);
        if (m_hasCur && !nearClipEnd && m_frames[bestIdx].clipId == m_frames[nextNatural].clipId &&
            deltaFrame >= -20 && deltaFrame <= 4) {
            m_curIdx = nextNatural;
            res.didTransition = false;
        } else {
            m_curIdx = bestIdx;
            if (jumped) {
                ++m_transitionId;
                res.didTransition = true;
            }
        }
        m_hasCur            = true;
        m_framesSinceSearch = 0;
        res.matchCost       = bestCost;
        res.prunedPct       = prunedPct;
        res.searchUs        = std::chrono::duration<double, std::micro>(t1 - t0).count();
    } else {
        m_curIdx = nextNatural;
        ++m_framesSinceSearch;
        res.didTransition = false;
    }

    res.valid        = true;
    res.frameIdx     = m_curIdx;
    res.transitionId = m_transitionId;
    res.frame        = &m_frames[m_curIdx];
    return res;
}

} // namespace cybr::motion::detail
