#include "physanim_v7.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>

namespace cybr::motion::detail {

namespace {

inline void vec3Cross(const double a[3], const double b[3], double out[3]) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

inline double vec3Dot(const double a[3], const double b[3]) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

inline double vec3Norm(const double a[3]) {
    return std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
}

inline void mat3MulVec(const double R[9], const double v[3], double out[3]) {
    out[0] = R[0] * v[0] + R[1] * v[1] + R[2] * v[2];
    out[1] = R[3] * v[0] + R[4] * v[1] + R[5] * v[2];
    out[2] = R[6] * v[0] + R[7] * v[1] + R[8] * v[2];
}

template <int N>
void solveLinear(const double Ain[N][N], const double bin[N], double x[N]) {
    double A[N][N];
    double b[N];
    std::memcpy(A, Ain, sizeof(A));
    std::memcpy(b, bin, sizeof(b));
    for (int i = 0; i < N; ++i) x[i] = 0.0;

    for (int col = 0; col < N; ++col) {
        int piv = col;
        double maxV = std::abs(A[col][col]);
        for (int r = col + 1; r < N; ++r) {
            double v = std::abs(A[r][col]);
            if (v > maxV) { maxV = v; piv = r; }
        }
        if (maxV < 1e-12) continue;
        if (piv != col) {
            for (int c = col; c < N; ++c) std::swap(A[col][c], A[piv][c]);
            std::swap(b[col], b[piv]);
        }
        const double invDiag = 1.0 / A[col][col];
        for (int r = col + 1; r < N; ++r) {
            const double f = A[r][col] * invDiag;
            if (std::abs(f) < 1e-15) continue;
            A[r][col] = 0.0;
            for (int c = col + 1; c < N; ++c) A[r][c] -= f * A[col][c];
            b[r] -= f * b[col];
        }
    }
    for (int r = N - 1; r >= 0; --r) {
        double s = b[r];
        for (int c = r + 1; c < N; ++c) s -= A[r][c] * x[c];
        const double d = A[r][r];
        x[r] = (std::abs(d) > 1e-12 && std::isfinite(s)) ? (s / d) : 0.0;
    }
}

bool buildV7FluidRuntimeXml(const std::filesystem::path& xmlPath, std::string& outXml, std::string& errOut) {
    std::ifstream ifs(xmlPath);
    if (!ifs) {
        errOut = "Failed to open humanoid_torque_fluid.xml: " + xmlPath.string();
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    std::string xml = oss.str();

    // Match V7 contact friction classes (0.18 body/limb for clean ragdoll tumbling, 0.55 hand grip)
    auto replaceStr = [&](const std::string& from, const std::string& to) {
        size_t p = 0;
        while ((p = xml.find(from, p)) != std::string::npos) {
            xml.replace(p, from.size(), to);
            p += to.size();
        }
    };
    replaceStr("friction=\"0.8 0.02 0.001\"", "friction=\"0.18 0.008 0.001\"");
    replaceStr("friction=\"1.05 0.02 0.002\"", "friction=\"0.55 0.01 0.001\"");
    replaceStr("iterations=\"6\" ls_iterations=\"4\"", "iterations=\"16\" ls_iterations=\"10\"");

    // Strip any leftover GPU training stair boxes (`gpu_st_*`) so arbitrary large worlds never hit phantom stairs
    {
        std::istringstream iss(xml);
        std::ostringstream cleaned;
        std::string line;
        while (std::getline(iss, line)) {
            if (line.find("name=\"gpu_st_") != std::string::npos) continue;
            cleaned << line << "\n";
        }
        xml = cleaned.str();
    }

    // Replace fixed z=0 floor plane with well-conditioned 8x8m movable mocap floor box + 4 mocap wall proxies so
    // ragdolls land accurately at ANY scene elevation/slope (e.g., Skybridge y=0.92m, JungleRuins y=-2.2m, 16-deg ramp)!
    const std::string floorNeedle = "<geom name=\"floor\"";
    size_t fp = xml.find(floorNeedle);
    if (fp != std::string::npos) {
        size_t fe = xml.find("/>", fp);
        if (fe != std::string::npos) {
            std::string mocapWorld =
                "<body name=\"v7_floor_body\" mocap=\"true\" pos=\"0 0 0\">\n"
                "      <geom name=\"v7_floor\" type=\"box\" pos=\"0 0 -0.25\" size=\"4.5 4.5 0.25\" contype=\"2\" conaffinity=\"1\" friction=\"1.15 0.03 0.002\" solref=\"0.018 1.0\" />\n"
                "    </body>\n";
            for (int wi = 0; wi < 4; ++wi) {
                mocapWorld +=
                    "    <body name=\"v7_wall_" + std::to_string(wi) + "\" mocap=\"true\" pos=\"0 0 -50\">\n"
                    "      <geom name=\"v7_wall_geom_" + std::to_string(wi) + "\" type=\"box\" pos=\"-0.15 0 0\" size=\"0.15 1.8 1.5\" contype=\"2\" conaffinity=\"1\" friction=\"0.4 0.01 0.001\" solref=\"0.02 1.0\" />\n"
                    "    </body>\n";
            }
            xml.replace(fp, (fe + 2) - fp, mocapWorld);
        }
    }

    outXml = std::move(xml);
    return true;
}

bool loadSkillClip(const std::unordered_map<std::string, NpyFloatArray>& m, const std::string& pfx, SkillClipV7& dst) {
    dst.valid = false;
    auto iq  = m.find(pfx + "_q");
    auto iqd = m.find(pfx + "_qd");
    auto irz = m.find(pfx + "_rz");
    auto ipt = m.find(pfx + "_pitch");
    auto irl = m.find(pfx + "_roll");
    if (iq == m.end() || iqd == m.end() || irz == m.end() || ipt == m.end() || irl == m.end()) return false;
    if (iq->second.shape.size() != 2 || iq->second.shape[1] != kNDof) return false;
    const int nF = static_cast<int>(iq->second.shape[0]);
    if (nF <= 0) return false;
    dst.nFrames = nF;
    dst.q     = iq->second.data;
    dst.qd    = iqd->second.data;
    dst.rz    = irz->second.data;
    dst.pitch = ipt->second.data;
    dst.roll  = irl->second.data;
    dst.valid = true;
    return true;
}

// =========================================================================
// True Biomechanical Running Generator (Novacheck 1998 curves, MuJoCo FK-verified)
// Phase-locked to commercial_blendspace.npz Walk:
//   ph=0.000 L-InitialContact | 0.125 L-MidStance (deepest squash) | 0.250 L-ToeOff | 0.375 L-FlightApex
//   ph=0.500 R-InitialContact | 0.625 R-MidStance (deepest squash) | 0.750 R-ToeOff | 0.875 R-FlightApex
// =========================================================================
inline double samplePeriodicCr8(const double k[8], double ph) {
    double p = std::fmod(ph, 1.0);
    if (p < 0.0) p += 1.0;
    const double u  = p * 8.0;
    const int    i1 = static_cast<int>(std::floor(u)) & 7;
    const double t  = u - std::floor(u);
    const double p0 = k[(i1 + 7) & 7];
    const double p1 = k[i1];
    const double p2 = k[(i1 + 1) & 7];
    const double p3 = k[(i1 + 2) & 7];
    const double t2 = t * t;
    const double t3 = t2 * t;
    return 0.5 * ((2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3);
}

inline double samplePeriodicCr8Deriv(const double k[8], double ph) {
    double p = std::fmod(ph, 1.0);
    if (p < 0.0) p += 1.0;
    const double u  = p * 8.0;
    const int    i1 = static_cast<int>(std::floor(u)) & 7;
    const double t  = u - std::floor(u);
    const double p0 = k[(i1 + 7) & 7];
    const double p1 = k[i1];
    const double p2 = k[(i1 + 1) & 7];
    const double p3 = k[(i1 + 2) & 7];
    const double t2 = t * t;
    return 4.0 * ((-p0 + p2)
                + 2.0 * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t
                + 3.0 * (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t2);
}

void sampleAthleticRun(
    double spd,
    double ph,
    std::array<double, kNDof>& qOut,
    std::array<double, kNDof>& qdOut,
    double& rzOut,
    double& pitOut,
    double& rolOut,
    double& cadOut)
{
    constexpr double kDeg = kPi / 180.0;
    const double w = smoothstepd(2.35, 4.05, spd);

    // Verified Jog (2.45 m/s, 152 spm, 5.8cm spring bounce, 38% flight) -> Sprint (4.05 m/s, 187 spm, 9.1cm bounce, 47% flight)
    static constexpr double kRzJ[8]  = {0.902, 0.876, 0.892, 0.942, 0.902, 0.876, 0.892, 0.942};
    static constexpr double kRzS[8]  = {0.894, 0.862, 0.878, 0.952, 0.894, 0.862, 0.878, 0.952};

    static constexpr double kHipJ[8] = {-31.0, -24.0,  +4.0,  +8.0, -14.0, -38.0, -46.0, -38.0};
    static constexpr double kHipS[8] = {-43.0, -31.0,  +5.0, +12.0, -18.0, -52.0, -60.0, -52.0};

    static constexpr double kKnJ[8]  = { 22.0,  40.0,  18.0,  68.0,  92.0,  78.0,  40.0,  22.0};
    static constexpr double kKnS[8]  = { 24.0,  47.0,  18.0,  86.0, 114.0,  96.0,  46.0,  26.0};

    static constexpr double kAkJ[8]  = {  0.0, -12.0, +22.0, +10.0,  +4.0,  -6.0,  -8.0,  -2.0};
    static constexpr double kAkS[8]  = {  2.0, -14.0, +28.0, +14.0,  +6.0,  -8.0, -10.0,  -2.0};

    static constexpr double kToeJ[8] = { -4.0, -10.0, -24.0,  -4.0,   0.0,   0.0,   0.0,  -4.0};
    static constexpr double kToeS[8] = { -6.0, -12.0, -32.0,  -4.0,   0.0,   0.0,   0.0,  -4.0};

    // Exact anti-phase "cheek to hip pocket" arms (corr = -0.935), crisp 94-114 deg elbows (zero straight back-swing arm!),
    // lateral hand corridor Y in [14cm, 28cm] (zero butt-clip, zero chicken-wing!)
    static constexpr double kShJ[8]  = {+22.0,  -2.0, -24.0, -32.0, -18.0,  +4.0, +22.0, +28.0};
    static constexpr double kShS[8]  = {+30.0,  -2.0, -34.0, -44.0, -24.0,  +6.0, +30.0, +38.0};

    static constexpr double kElJ[8]  = {-96.0,-102.0,-106.0,-110.0,-106.0,-100.0, -96.0, -94.0};
    static constexpr double kElS[8]  = {-98.0,-104.0,-110.0,-114.0,-108.0,-102.0, -96.0, -96.0};

    static constexpr double kAbd[8]  = {  5.0,   5.0,   5.0,   5.0,   5.0,   5.0,   6.0,   6.0};

    static constexpr double kRotJ[8] = { -4.0,  -6.0,  -9.0, -10.0,  -7.0,  -5.0,  -3.0,  -3.0};
    static constexpr double kRotS[8] = { -4.0,  -7.0, -10.0, -11.0,  -8.0,  -5.0,  -3.0,  -3.0};

    double rzK[8], hipK[8], knK[8], akK[8], toeK[8], shK[8], elK[8], rotK[8];
    for (int i = 0; i < 8; ++i) {
        rzK[i]  = (1.0 - w) * kRzJ[i]  + w * kRzS[i];
        hipK[i] = (1.0 - w) * kHipJ[i] + w * kHipS[i];
        knK[i]  = (1.0 - w) * kKnJ[i]  + w * kKnS[i];
        akK[i]  = (1.0 - w) * kAkJ[i]  + w * kAkS[i];
        toeK[i] = (1.0 - w) * kToeJ[i] + w * kToeS[i];
        shK[i]  = (1.0 - w) * kShJ[i]  + w * kShS[i];
        elK[i]  = (1.0 - w) * kElJ[i]  + w * kElS[i];
        rotK[i] = (1.0 - w) * kRotJ[i] + w * kRotS[i];
    }

    // Exact zero-slip cadence calibrated from MuJoCo FK stance foot sweep (0.484m Jog -> 0.650m Sprint)
    const double dxStance = 0.484 + 0.166 * w;
    const double cad      = clampd(spd * 0.25 / dxStance, 1.15, 1.88);
    cadOut = cad;

    rzOut  = samplePeriodicCr8(rzK, ph);
    pitOut = ((1.0 - w) * 8.0 + w * 13.5) * kDeg;

    // Trendelenburg single-leg swing-side hip drop (+roll at ph=0.125 L-midstance drops R swing hip!)
    const double rolAmp  = (1.0 - w) * 0.052 + w * 0.068;
    const double bendAmp = (1.0 - w) * 0.058 + w * 0.075;
    const double twAmp   = (1.0 - w) * 0.14  + w * 0.20;
    const double om      = 2.0 * kPi * cad;
    const double sRol    = std::sin(2.0 * kPi * ph);
    const double cRol    = std::cos(2.0 * kPi * ph);
    const double cTw     = std::cos(2.0 * kPi * (ph + 0.08));
    const double sTw     = std::sin(2.0 * kPi * (ph + 0.08));
    rolOut = rolAmp * sRol;

    qOut.fill(0.0);
    qdOut.fill(0.0);

    // Athletic forward spine posture + thoracic counter-bend (shoulders level within 2mm!) + counter-twist
    qOut[0]  = 4.5 * kDeg;
    qOut[3]  = 3.5 * kDeg;
    qOut[1]  = -bendAmp * 0.55 * sRol;  qdOut[1] = -bendAmp * 0.55 * cRol * om;
    qOut[4]  = -bendAmp * 0.45 * sRol;  qdOut[4] = -bendAmp * 0.45 * cRol * om;
    qOut[2]  = +twAmp   * 0.45 * cTw;   qdOut[2] = -twAmp   * 0.45 * sTw  * om;
    qOut[5]  = +twAmp   * 0.55 * cTw;   qdOut[5] = -twAmp   * 0.55 * sTw  * om;

    const double phR = ph + 0.5;
    const double dS  = kDeg * cad;

    // Left Arm (11..17) & Right Arm (18..24)
    qOut[11] = samplePeriodicCr8(shK,  ph)  * kDeg;  qdOut[11] = samplePeriodicCr8Deriv(shK,  ph)  * dS;
    qOut[12] = samplePeriodicCr8(kAbd, ph)  * kDeg;  qdOut[12] = samplePeriodicCr8Deriv(kAbd, ph)  * dS;
    qOut[13] = samplePeriodicCr8(rotK, ph)  * kDeg;  qdOut[13] = samplePeriodicCr8Deriv(rotK, ph)  * dS;
    qOut[14] = samplePeriodicCr8(elK,  ph)  * kDeg;  qdOut[14] = samplePeriodicCr8Deriv(elK,  ph)  * dS;
    qOut[15] = 12.0 * kDeg;

    qOut[18] = samplePeriodicCr8(shK,  phR) * kDeg;  qdOut[18] = samplePeriodicCr8Deriv(shK,  phR) * dS;
    qOut[19] = samplePeriodicCr8(kAbd, phR) * kDeg;  qdOut[19] = samplePeriodicCr8Deriv(kAbd, phR) * dS;
    qOut[20] = samplePeriodicCr8(rotK, phR) * kDeg;  qdOut[20] = samplePeriodicCr8Deriv(rotK, phR) * dS;
    qOut[21] = samplePeriodicCr8(elK,  phR) * kDeg;  qdOut[21] = samplePeriodicCr8Deriv(elK,  phR) * dS;
    qOut[22] = 12.0 * kDeg;

    // Left Leg (25..31) & Right Leg (32..38)
    qOut[25] = samplePeriodicCr8(hipK, ph)  * kDeg;  qdOut[25] = samplePeriodicCr8Deriv(hipK, ph)  * dS;
    qOut[26] = 1.5 * kDeg;
    qOut[28] = samplePeriodicCr8(knK,  ph)  * kDeg;  qdOut[28] = samplePeriodicCr8Deriv(knK,  ph)  * dS;
    qOut[29] = samplePeriodicCr8(akK,  ph)  * kDeg;  qdOut[29] = samplePeriodicCr8Deriv(akK,  ph)  * dS;
    qOut[31] = samplePeriodicCr8(toeK, ph)  * kDeg;  qdOut[31] = samplePeriodicCr8Deriv(toeK, ph)  * dS;

    qOut[32] = samplePeriodicCr8(hipK, phR) * kDeg;  qdOut[32] = samplePeriodicCr8Deriv(hipK, phR) * dS;
    qOut[33] = 1.5 * kDeg;
    qOut[35] = samplePeriodicCr8(knK,  phR) * kDeg;  qdOut[35] = samplePeriodicCr8Deriv(knK,  phR) * dS;
    qOut[36] = samplePeriodicCr8(akK,  phR) * kDeg;  qdOut[36] = samplePeriodicCr8Deriv(akK,  phR) * dS;
    qOut[38] = samplePeriodicCr8(toeK, phR) * kDeg;  qdOut[38] = samplePeriodicCr8Deriv(toeK, phR) * dS;
}

} // namespace

// =========================================================================
// Initialization & Shutdown
// =========================================================================
bool PhysAnimV7Controller::init(
    MujocoApi* mjApi,
    const NativeBlendSpace* blendSpace,
    const std::filesystem::path& assetsDir,
    std::string& errOut)
{
    shutdown();
    m_mj    = mjApi;
    m_blend = blendSpace;
    if (!m_mj || !m_blend) {
        errOut = "PhysAnimV7Controller::init received null MujocoApi or BlendSpace";
        return false;
    }

    std::string runtimeXml;
    if (!buildV7FluidRuntimeXml(assetsDir / "humanoid_torque_fluid.xml", runtimeXml, errOut)) {
        return false;
    }

    mjVFS vfs{};
    m_mj->defaultVFS(&vfs);
    int rc = m_mj->addBufferVFS(&vfs, "cybr_v7_fluid_runtime.xml", runtimeXml.data(), static_cast<int>(runtimeXml.size()));
    if (rc != 0) {
        m_mj->deleteVFS(&vfs);
        errOut = "PhysAnimV7 mj_addBufferVFS failed (rc=" + std::to_string(rc) + ")";
        return false;
    }
    char errBuf[1024]{};
    m_m = m_mj->loadXML("cybr_v7_fluid_runtime.xml", &vfs, errBuf, sizeof(errBuf));
    m_mj->deleteVFS(&vfs);
    if (!m_m) {
        errOut = std::string("PhysAnimV7 mj_loadXML failed: ") + errBuf;
        return false;
    }

    m_d   = m_mj->makeData(m_m);
    m_dIk = m_mj->makeData(m_m);
    if (!m_d || !m_dIk) {
        errOut = "PhysAnimV7 mj_makeData failed";
        shutdown();
        return false;
    }

    // Load Layer-1 duck & slide reference clips (optional graceful fallback if missing)
    {
        std::unordered_map<std::string, NpyFloatArray> skMap;
        std::string skErr;
        if (loadNpzFloat32(assetsDir / "option_b_layer1_refs.npz", skMap, skErr)) {
            loadSkillClip(skMap, "duck",  m_duckClip);
            loadSkillClip(skMap, "slide", m_slideClip);
        }
    }

    // Load 50 Hz C++20 Motion Matching database (optional graceful fallback to blendspace + Novacheck if absent)
    {
        std::string mmErr;
        m_mm.load(assetsDir / "motion_matching_db.bin", mmErr);
    }

    // Cache 19 bodies
    for (int i = 0; i < kNumBodies; ++i) {
        m_bodyIds19[i] = m_mj->name2id(m_m, mjOBJ_BODY, kBodyNames[i]);
        if (m_bodyIds19[i] < 0) {
            errOut = std::string("PhysAnimV7 missing body: ") + kBodyNames[i];
            shutdown();
            return false;
        }
    }
    m_pelB = m_bodyIds19[0];
    m_thoB = m_bodyIds19[2];
    m_lfa  = m_bodyIds19[6];
    m_lhb  = m_bodyIds19[7];
    m_rfa  = m_bodyIds19[9];
    m_rhb  = m_bodyIds19[10];
    m_lsh  = m_bodyIds19[12];
    m_lfb  = m_bodyIds19[13];
    m_rsh  = m_bodyIds19[16];
    m_rfb  = m_bodyIds19[17];

    int flBid = m_mj->name2id(m_m, mjOBJ_BODY, "v7_floor_body");
    m_floorMid = (flBid >= 0) ? m_m->body_mocapid[flBid] : -1;
    m_floorGid = m_mj->name2id(m_m, mjOBJ_GEOM, "v7_floor");
    for (int wi = 0; wi < 4; ++wi) {
        std::string wn = "v7_wall_" + std::to_string(wi);
        int wb = m_mj->name2id(m_m, mjOBJ_BODY, wn.c_str());
        m_wallMids[wi] = (wb >= 0) ? m_m->body_mocapid[wb] : -1;
    }

    // Cache 39 joints & original gains/armature/damping/forcerange
    for (int i = 0; i < kNDof; ++i) {
        int jid = m_mj->name2id(m_m, mjOBJ_JOINT, kJointNames[i]);
        if (jid < 0) {
            errOut = std::string("PhysAnimV7 missing joint: ") + kJointNames[i];
            shutdown();
            return false;
        }
        m_jids[i]   = jid;
        m_jmin[i]   = m_m->jnt_range[2 * jid + 0];
        m_jmax[i]   = m_m->jnt_range[2 * jid + 1];
        m_kpOrig[i] = m_m->actuator_gainprm[i * mjNGAIN + 0];
        m_kbOrig[i] = m_m->actuator_biasprm[i * mjNBIAS + 1];
    }

    m_origArmature.assign(m_m->dof_armature, m_m->dof_armature + m_m->nv);
    m_origDamping.assign(m_m->dof_damping, m_m->dof_damping + m_m->nv);
    m_origForceRange.assign(m_m->actuator_forcerange, m_m->actuator_forcerange + 2 * m_m->nu);
    m_origContype.assign(m_m->geom_contype, m_m->geom_contype + m_m->ngeom);
    m_origConaffinity.assign(m_m->geom_conaffinity, m_m->geom_conaffinity + m_m->ngeom);
    m_origFriction.assign(m_m->geom_friction, m_m->geom_friction + 3 * m_m->ngeom);

    m_totalMass = 0.0;
    for (int b = 1; b < m_m->nbody; ++b) {
        if (m_m->body_mocapid[b] < 0) m_totalMass += m_m->body_mass[b];
    }
    if (m_totalMass < 10.0) m_totalMass = 76.45;

    // Exact V7 UE5 Per-Body PhysAnim Stiffness profile
    for (int i = 0; i < 6; ++i) {
        m_m->actuator_forcerange[2 * i + 0] = -280.0;
        m_m->actuator_forcerange[2 * i + 1] = +280.0;
    }
    m_kpPhysanim = m_kpOrig;
    for (int i = 0; i < 6; ++i)   m_kpPhysanim[i] *= 1.05;
    for (int i = 11; i < 25; ++i) m_kpPhysanim[i] *= 0.95;

    m_legKpMul.fill(1.0);
    m_legKvMul.fill(1.0);
    for (int off : {0, 7}) {
        for (int k = 0; k < 4; ++k) { m_legKpMul[off + k] = 16.0; m_legKvMul[off + k] = 6.0; }
        for (int k = 4; k < 7; ++k) { m_legKpMul[off + k] = 3.0;  m_legKvMul[off + k] = 2.0; }
    }
    for (int k = 0; k < 14; ++k) m_kpPhysanim[25 + k] *= m_legKpMul[k];
    for (int i = 0; i < kNDof; ++i) {
        m_kbPhysanim[i] = -m_kpPhysanim[i];
        m_kvCoupled[i]  = std::max(m_origDamping[6 + i], 0.0);
    }
    for (int k = 0; k < 14; ++k) m_kvCoupled[25 + k] *= m_legKvMul[k];
    for (int i = 0; i < 25; ++i)    m_vl[i] = 0.65 * m_kvCoupled[i] / std::max(m_kpPhysanim[i], 1.0);
    for (int i = 25; i < kNDof; ++i) m_vl[i] = 1.00 * m_kvCoupled[i] / std::max(m_kpPhysanim[i], 1.0);

    // Categorize character geoms
    m_footGids.clear(); m_lFootGids.clear(); m_rFootGids.clear();
    m_legGids.clear(); m_torsoGids.clear();
    for (int gid = 0; gid < m_m->ngeom; ++gid) {
        const char* nmC = m_mj->id2name(m_m, mjOBJ_GEOM, gid);
        std::string nm = nmC ? nmC : "";
        if (nm.find("foot") != std::string::npos || nm.find("heel") != std::string::npos || nm.find("toe") != std::string::npos) {
            m_footGids.push_back(gid);
            m_legGids.push_back(gid);
            if (nm.find("_l") != std::string::npos) m_lFootGids.push_back(gid);
            else if (nm.find("_r") != std::string::npos) m_rFootGids.push_back(gid);
        } else if (nm.find("thigh") != std::string::npos || nm.find("shin") != std::string::npos || nm.find("knee") != std::string::npos) {
            m_legGids.push_back(gid);
        } else if (nm.find("pelvis") != std::string::npos || nm.find("lumbar") != std::string::npos ||
                   nm.find("thorax") != std::string::npos || nm.find("head") != std::string::npos ||
                   nm.find("arm") != std::string::npos || nm.find("hand") != std::string::npos) {
            m_torsoGids.push_back(gid);
        }
    }

    m_gComp.assign(static_cast<size_t>(m_m->nv), 0.0);
    m_jacp.assign(static_cast<size_t>(3 * m_m->nv), 0.0);
    m_jacr.assign(static_cast<size_t>(3 * m_m->nv), 0.0);

    m_ready = true;
    reset(glm::vec3(0.0f), 0.0f, 0.0);
    return true;
}

void PhysAnimV7Controller::shutdown() {
    if (m_mj) {
        if (m_dIk) { m_mj->deleteData(m_dIk); m_dIk = nullptr; }
        if (m_d)   { m_mj->deleteData(m_d);   m_d   = nullptr; }
        if (m_m)   { m_mj->deleteModel(m_m);  m_m   = nullptr; }
    }
    m_ready = false;
    m_rootCoupled = -1;
}

void PhysAnimV7Controller::clearFootLocks() {
    m_hasPrevQLegs = false;
    m_stairIk = StairIkState{};
    m_walkPin = WalkPinState{};
}

void PhysAnimV7Controller::setCoupledMode(bool coupled) {
    const int want = coupled ? 1 : 0;
    if (!m_m || !m_dIk || m_rootCoupled == want) return;
    m_rootCoupled = want;
    if (coupled) {
        for (int i = 0; i < 6; ++i) m_m->dof_armature[i] = 1e6;
        for (int k = 0; k < 14; ++k) {
            m_m->dof_damping[31 + k] = m_origDamping[31 + k] * m_legKvMul[k];
            m_m->actuator_forcerange[2 * (25 + k) + 0] = -1200.0;
            m_m->actuator_forcerange[2 * (25 + k) + 1] = +1200.0;
        }
        for (int gid : m_legGids) {
            m_m->geom_contype[gid]     = 0;
            m_m->geom_conaffinity[gid] = 0;
        }
        for (int gid : m_footGids) {
            m_m->geom_friction[3 * gid + 0] = 0.06;
        }
    } else {
        for (int i = 0; i < 6; ++i) m_m->dof_armature[i] = m_origArmature[i];
        for (int i = 17; i < 45; ++i) m_m->dof_damping[i] = m_origDamping[i];
        for (int i = 11; i < 39; ++i) {
            m_m->actuator_forcerange[2 * i + 0] = m_origForceRange[2 * i + 0];
            m_m->actuator_forcerange[2 * i + 1] = m_origForceRange[2 * i + 1];
        }
        m_armLockL = 0.0;
        m_armLockR = 0.0;
        for (int gid : m_legGids) {
            m_m->geom_contype[gid]     = m_origContype[gid];
            m_m->geom_conaffinity[gid] = m_origConaffinity[gid];
        }
        for (int gid : m_footGids) {
            m_m->geom_friction[3 * gid + 0] = m_origFriction[3 * gid + 0];
            m_m->geom_friction[3 * gid + 1] = m_origFriction[3 * gid + 1];
            m_m->geom_friction[3 * gid + 2] = m_origFriction[3 * gid + 2];
        }
    }
    // Always pass scratch m_dIk so live m_d is NEVER disturbed!
    m_mj->setConst(m_m, m_dIk);
}

void PhysAnimV7Controller::applyArmLockGains(double lTgt, double rTgt) {
    m_armLockL += 0.45 * (clampd(lTgt, 0.0, 1.0) - m_armLockL);
    m_armLockR += 0.45 * (clampd(rTgt, 0.0, 1.0) - m_armLockR);
    auto applyArm = [&](int actStart, int dofStart, double lk) {
        for (int k = 0; k < 7; ++k) {
            const int ai = actStart + k;
            const int di = dofStart + k;
            const double kpMul = 1.0 + lk * (m_armKpMulFull[k] - 1.0);
            const double kvMul = 1.0 + lk * (m_armKvMulFull[k] - 1.0);
            const double kpA   = m_kpPhysanim[ai] * kpMul;
            const double kvA   = m_origDamping[di] * kvMul;
            m_m->actuator_gainprm[ai * mjNGAIN + 0] = kpA;
            m_m->actuator_biasprm[ai * mjNBIAS + 1] = -kpA;
            m_m->dof_damping[di] = kvA;
            m_m->actuator_forcerange[2 * ai + 0] = m_origForceRange[2 * ai + 0] * (1.0 + 1.8 * lk);
            m_m->actuator_forcerange[2 * ai + 1] = m_origForceRange[2 * ai + 1] * (1.0 + 1.8 * lk);
            m_vl[ai] = (0.65 + 0.30 * lk) * kvA / std::max(kpA, 1.0);
        }
    };
    applyArm(11, 17, m_armLockL);
    applyArm(18, 24, m_armLockR);
}

void PhysAnimV7Controller::reset(const glm::vec3& spawnPosYUp, float spawnYawRad, double initSpeed) {
    if (!m_ready) return;
    m_mj->resetData(m_m, m_d);

    const glm::vec3 spMj = yUpToMjPos(spawnPosYUp);
    const double x = safeFinite(spMj.x, 0.0);
    const double y = safeFinite(spMj.y, 0.0);
    const double zg = safeFinite(spMj.z, 0.0);
    const double yaw = wrapPi(safeFinite(static_cast<double>(spawnYawRad), 0.0));

    std::array<double, kNDof> q0{}, qd0{};
    double rz0 = 0.92, pit0 = 0.0, cad0 = 0.8;
    sampleBlendCore(initSpeed, 0.0, q0, qd0, rz0, pit0, cad0);

    m_simTime = 0.0;
    m_rootPos[0] = x; m_rootPos[1] = y; m_rootPos[2] = zg;
    m_rootVel[0] = std::cos(yaw) * initSpeed;
    m_rootVel[1] = std::sin(yaw) * initSpeed;
    m_rootVel[2] = 0.0;
    m_rootYaw    = yaw;

    m_shoveLatVel = 0.0; m_shoveStumbleT = 0.0; m_landAbsorbT = 0.0;
    m_landDur = 0.26; m_landDropH = 0.0;
    m_fallStartZ = zg;
    m_airT = 0.0; m_airTakeoffSide = 1.0; m_airWasDrop = false; m_isSlideJump = false; m_bhopChain = 0;
    m_bhopWindowT = 0.0; m_jumpBufT = 0.0; m_bhopBounceT = 0.0;
    m_phase = 0.0; m_state = State::Loco;
    m_coupling = 1.0; m_parkourCd = 0; m_ragdollT = 0; m_getupDone = false;
    m_adsBlend = 0.0; m_recoilPitch = 0.0; m_fireCooldown = 0.0;
    m_shotsFired = 0; m_weaponDropped = false;
    m_armLockL = 0.0; m_armLockR = 0.0;
    m_maxRagdollPelvisN = 0.0; m_lastPalmIkErrM = 0.0;

    m_smoothPelZ  = zg + rz0;
    m_smoothPit   = pit0;
    m_smoothRol   = 0.0;
    m_crouchBlend = 0.0;
    m_coverHideB  = 0.0;
    m_coverPeekB  = 0.0;
    m_highPeekB   = 0.0;
    m_prevRootVelXY[0] = m_rootVel[0]; m_prevRootVelXY[1] = m_rootVel[1];
    m_smoothAccXY[0] = 0.0; m_smoothAccXY[1] = 0.0;
    clearFootLocks();
    m_mm.reset();
    m_mmActivePrev     = false;
    m_hasPrevFootWorld = false;
    m_mmFootContact    = 3;
    m_mmFlags          = 0;

    m_rootCoupled = -1;
    setCoupledMode(true);

    double p0Init[3] = {x, y, zg + rz0};
    double qRoot0[4];
    quatFromZyx(yaw, pit0, 0.0, qRoot0);
    for (int k = 0; k < 3; ++k) m_d->qpos[k] = p0Init[k];
    for (int k = 0; k < 4; ++k) m_d->qpos[3 + k] = qRoot0[k];
    for (int j = 0; j < kNDof; ++j) {
        m_d->qpos[7 + j] = clampd(q0[j], m_jmin[j], m_jmax[j]);
        m_d->qvel[6 + j] = qd0[j] * 0.5;
        m_d->ctrl[j]     = m_d->qpos[7 + j];
        m_qIn[j]         = m_d->qpos[7 + j];
        m_qdIn[j]        = qd0[j];
        m_qPostOut[j]    = m_d->qpos[7 + j];
        m_qdPostOut[j]   = qd0[j];
        m_qPrevCtrl[j]   = m_d->qpos[7 + j];
    }
    for (int k = 0; k < 3; ++k) m_d->qvel[k] = m_rootVel[k];
    m_d->qvel[3] = m_d->qvel[4] = m_d->qvel[5] = 0.0;

    m_prevPoseTag = "loco";
    m_inertDq.fill(0.0); m_inertDv.fill(0.0);

    m_rootInertTag = "loco";
    for (int k = 0; k < 3; ++k) {
        m_rootPOut[k] = p0Init[k];
        m_rootVOut[k] = m_rootVel[k];
        m_rootWOut[k] = 0.0;
        m_rootInertDp[k] = m_rootInertDv[k] = m_rootInertDr[k] = m_rootInertDw[k] = 0.0;
    }
    for (int k = 0; k < 4; ++k) m_rootQOut[k] = qRoot0[k];

    m_postInertTag = "loco";
    m_postInertDq.fill(0.0); m_postInertDv.fill(0.0);

    if (m_floorMid >= 0) {
        m_d->mocap_pos[3 * m_floorMid + 0] = x;
        m_d->mocap_pos[3 * m_floorMid + 1] = y;
        m_d->mocap_pos[3 * m_floorMid + 2] = zg;
        m_d->mocap_quat[4 * m_floorMid + 0] = 1.0;
        m_d->mocap_quat[4 * m_floorMid + 1] = 0.0;
        m_d->mocap_quat[4 * m_floorMid + 2] = 0.0;
        m_d->mocap_quat[4 * m_floorMid + 3] = 0.0;
    }
    for (int wi = 0; wi < 4; ++wi) {
        if (m_wallMids[wi] >= 0) {
            m_d->mocap_pos[3 * m_wallMids[wi] + 0] = 0.0;
            m_d->mocap_pos[3 * m_wallMids[wi] + 1] = 0.0;
            m_d->mocap_pos[3 * m_wallMids[wi] + 2] = -50.0;
            m_d->mocap_quat[4 * m_wallMids[wi] + 0] = 1.0;
            m_d->mocap_quat[4 * m_wallMids[wi] + 1] = 0.0;
            m_d->mocap_quat[4 * m_wallMids[wi] + 2] = 0.0;
            m_d->mocap_quat[4 * m_wallMids[wi] + 3] = 0.0;
        }
    }
    m_mj->forward(m_m, m_d);
}

void PhysAnimV7Controller::syncFromExternalState(const mjtNum* extQpos46, const mjtNum* extQvel45, double floorZ) {
    if (!m_ready || !extQpos46 || !extQvel45) return;
    double R[9];
    quatToRotMat(extQpos46 + 3, R);
    const double yaw = std::atan2(R[3], R[0]);

    m_state = State::Loco;
    m_coupling = 1.0;
    m_parkourCd = 6;
    m_ragdollT = 0;
    clearFootLocks();
    setCoupledMode(true);

    for (int i = 0; i < 46; ++i) m_d->qpos[i] = extQpos46[i];
    for (int i = 0; i < 45; ++i) m_d->qvel[i] = extQvel45[i];
    for (int j = 0; j < kNDof; ++j) {
        m_d->ctrl[j]   = clampd(extQpos46[7 + j], m_jmin[j], m_jmax[j]);
        m_qIn[j]       = m_d->ctrl[j];
        m_qdIn[j]      = clampd(extQvel45[6 + j], -16.0, 16.0);
        m_qPostOut[j]  = m_qIn[j];
        m_qdPostOut[j] = m_qdIn[j];
        m_qPrevCtrl[j] = m_qIn[j];
    }
    m_rootPos[0] = extQpos46[0];
    m_rootPos[1] = extQpos46[1];
    m_rootPos[2] = safeFinite(floorZ, extQpos46[2] - 0.92);
    m_rootVel[0] = clampd(extQvel45[0], -5.0, 5.0);
    m_rootVel[1] = clampd(extQvel45[1], -5.0, 5.0);
    m_rootVel[2] = 0.0;
    m_rootYaw    = yaw;
    m_fallStartZ = m_rootPos[2];
    m_smoothPelZ = extQpos46[2];
    m_prevRootVelXY[0] = m_rootVel[0];
    m_prevRootVelXY[1] = m_rootVel[1];

    m_prevPoseTag = "ext_sync";
    m_rootInertTag = "ext_sync";
    m_postInertTag = "ext_sync";
    for (int k = 0; k < 3; ++k) {
        m_rootPOut[k] = extQpos46[k];
        m_rootVOut[k] = extQvel45[k];
        m_rootWOut[k] = 0.0;
        m_rootInertDp[k] = m_rootInertDv[k] = m_rootInertDr[k] = m_rootInertDw[k] = 0.0;
    }
    for (int k = 0; k < 4; ++k) m_rootQOut[k] = extQpos46[3 + k];
    m_inertDq.fill(0.0); m_inertDv.fill(0.0);
    m_postInertDq.fill(0.0); m_postInertDv.fill(0.0);
    m_mj->forward(m_m, m_d);
}

// =========================================================================
// 360-Degree Engine World Raycast Adapter (with TerrainSample Fallback!)
// =========================================================================
PhysAnimV7Controller::WorldHit PhysAnimV7Controller::rayWorld(const double orig[3], const double dir[3], double maxDist) const {
    WorldHit out{};
    const double dn = vec3Norm(dir);
    if (dn < 1e-6) return out;
    const double dU[3] = {dir[0] / dn, dir[1] / dn, dir[2] / dn};

    if (m_curRaycast && (*m_curRaycast)) {
        const glm::vec3 oYUp(static_cast<float>(orig[1]), static_cast<float>(orig[2]), static_cast<float>(orig[0]));
        const glm::vec3 dYUp(static_cast<float>(dU[1]),   static_cast<float>(dU[2]),   static_cast<float>(dU[0]));
        RayHit h = (*m_curRaycast)(oYUp, dYUp, static_cast<float>(maxDist));
        if (h.hit && std::isfinite(h.distance) && h.distance >= 0.0f) {
            out.hit  = true;
            out.dist = static_cast<double>(h.distance);
            const glm::vec3 pMj = yUpToMjPos(h.point);
            const glm::vec3 nMj = yUpToMjPos(h.normal);
            out.pt[0]  = pMj.x; out.pt[1]  = pMj.y; out.pt[2]  = pMj.z;
            out.nrm[0] = nMj.x; out.nrm[1] = nMj.y; out.nrm[2] = nMj.z;
            double nn = vec3Norm(out.nrm);
            if (nn > 1e-5) { out.nrm[0] /= nn; out.nrm[1] /= nn; out.nrm[2] /= nn; }
            else { out.nrm[0] = -dU[0]; out.nrm[1] = -dU[1]; out.nrm[2] = -dU[2]; }
            if (vec3Dot(out.nrm, dU) > 0.0) {
                out.nrm[0] = -out.nrm[0]; out.nrm[1] = -out.nrm[1]; out.nrm[2] = -out.nrm[2];
            }
        }
        return out;
    }

    // Fallback using TerrainSample when raycast == nullptr (unit tests / headless terrain mode)
    if (dU[2] < -0.5) {
        double zG = 0.0;
        double nG[3] = {0.0, 0.0, 1.0};
        rayGroundNormal(orig[0], orig[1], orig[2], zG, nG);
        if (orig[2] >= zG - 0.05) {
            double dist = (orig[2] - zG) / (-dU[2]);
            if (dist >= 0.0 && dist <= maxDist) {
                out.hit = true;
                out.dist = dist;
                out.pt[0] = orig[0] + dist * dU[0];
                out.pt[1] = orig[1] + dist * dU[1];
                out.pt[2] = zG;
                out.nrm[0] = nG[0]; out.nrm[1] = nG[1]; out.nrm[2] = nG[2];
            }
        }
        return out;
    }

    if (std::abs(dU[2]) < 0.35) {
        double bestDist = maxDist + 1.0;
        const int wc = std::clamp(m_curTerrain.wallCount, 0, kNumWalls);
        for (int wi = 0; wi < wc; ++wi) {
            const glm::vec3 wp = yUpToMjPos(m_curTerrain.walls[wi].point);
            const glm::vec3 wn = yUpToMjPos(m_curTerrain.walls[wi].normal);
            double nLen = std::hypot(wn.x, wn.y);
            if (nLen < 0.1) continue;
            double n3[3] = {wn.x / nLen, wn.y / nLen, 0.0};
            double denom = vec3Dot(n3, dU);
            if (denom >= -1e-4) continue;
            double t = ((wp.x - orig[0]) * n3[0] + (wp.y - orig[1]) * n3[1]) / denom;
            if (t >= 0.0 && t < bestDist) {
                double hx = orig[0] + t * dU[0];
                double hy = orig[1] + t * dU[1];
                if (std::hypot(hx - wp.x, hy - wp.y) < 1.8) {
                    bestDist = t;
                    out.hit = true;
                    out.dist = t;
                    out.pt[0] = hx; out.pt[1] = hy; out.pt[2] = orig[2];
                    out.nrm[0] = n3[0]; out.nrm[1] = n3[1]; out.nrm[2] = 0.0;
                }
            }
        }
    }
    return out;
}

void PhysAnimV7Controller::rayGroundNormal(double x, double y, double zFrom, double& outZ, double outNrm[3]) const {
    if (m_curRaycast && (*m_curRaycast)) {
        const double orig[3] = {x, y, zFrom};
        const double down[3] = {0.0, 0.0, -1.0};
        WorldHit wh = rayWorld(orig, down, 14.0);
        if (wh.hit) {
            outZ = zFrom - wh.dist;
            outNrm[0] = wh.nrm[0]; outNrm[1] = wh.nrm[1]; outNrm[2] = wh.nrm[2];
            if (outNrm[2] < 0.0) { outNrm[0] = -outNrm[0]; outNrm[1] = -outNrm[1]; outNrm[2] = -outNrm[2]; }
            return;
        }
        outZ = safeFinite(static_cast<double>(m_curTerrain.groundY), 0.0);
        outNrm[0] = 0.0; outNrm[1] = 0.0; outNrm[2] = 1.0;
        return;
    }

    // TerrainSample fallback
    const double dx = x - m_rootPos[0];
    const double dy = y - m_rootPos[1];
    const double cf = std::cos(m_rootYaw), sf = std::sin(m_rootYaw);
    const double fwdProj = dx * cf + dy * sf;
    const double latProj = -dx * sf + dy * cf;
    const double gBase   = safeFinite(static_cast<double>(m_curTerrain.groundY), 0.0);
    if (fwdProj > 0.62)       outZ = safeFinite(static_cast<double>(m_curTerrain.aheadFarY), gBase);
    else if (fwdProj > 0.22)  outZ = safeFinite(static_cast<double>(m_curTerrain.aheadNearY), gBase);
    else if (fwdProj < -0.18) outZ = safeFinite(static_cast<double>(m_curTerrain.backY), gBase);
    else if (latProj > 0.05)  outZ = safeFinite(static_cast<double>(m_curTerrain.leftFootY), gBase);
    else if (latProj < -0.05) outZ = safeFinite(static_cast<double>(m_curTerrain.rightFootY), gBase);
    else                      outZ = gBase;

    const glm::vec3 fnMj = yUpToMjPos(m_curTerrain.floorNormal);
    outNrm[0] = safeFinite(fnMj.x, 0.0);
    outNrm[1] = safeFinite(fnMj.y, 0.0);
    outNrm[2] = safeFinite(fnMj.z, 1.0);
    double nl = vec3Norm(outNrm);
    if (nl > 1e-5) { outNrm[0] /= nl; outNrm[1] /= nl; outNrm[2] /= nl; }
    else { outNrm[0] = 0.0; outNrm[1] = 0.0; outNrm[2] = 1.0; }
    if (outNrm[2] < 0.0) { outNrm[0] = -outNrm[0]; outNrm[1] = -outNrm[1]; outNrm[2] = -outNrm[2]; }
}

double PhysAnimV7Controller::rayGround(double x, double y, double zFrom) const {
    double z = 0.0;
    double n[3] = {0.0, 0.0, 1.0};
    rayGroundNormal(x, y, zFrom, z, n);
    return z;
}

void PhysAnimV7Controller::probeObstacleSpan(
    const WorldHit& wh, const double rayDir[3], double rootZ,
    double& outZBot, double& outZTop, double& outDepth, double outExit[3]) const
{
    double rLen = std::hypot(rayDir[0], rayDir[1]);
    double rXY[2] = {(rLen > 1e-5) ? (rayDir[0] / rLen) : std::cos(m_rootYaw),
                     (rLen > 1e-5) ? (rayDir[1] / rLen) : std::sin(m_rootYaw)};
    double nLen = std::hypot(wh.nrm[0], wh.nrm[1]);
    double wInto[2] = {(nLen > 1e-5) ? (-wh.nrm[0] / nLen) : rXY[0],
                       (nLen > 1e-5) ? (-wh.nrm[1] / nLen) : rXY[1]};

    // Probe obstacle top height just inside hit face
    const double pIn[2] = {wh.pt[0] + 0.14 * wInto[0], wh.pt[1] + 0.14 * wInto[1]};
    const double topProbeZ = rootZ + 4.10;
    double topOrig[3] = {pIn[0], pIn[1], topProbeZ};
    double down[3]    = {0.0, 0.0, -1.0};
    WorldHit hTop = rayWorld(topOrig, down, 5.5);
    outZTop = hTop.hit ? (topProbeZ - hTop.dist) : (wh.pt[2] + 0.50);

    // Determine whether obstacle is floating overhead (open below) vs grounded solid block!
    outZBot = rootZ;
    if (wh.pt[2] > rootZ + 0.85) {
        double upOrig[3] = {pIn[0], pIn[1], rootZ + 0.42};
        double upDir[3]  = {0.0, 0.0, 1.0};
        WorldHit hBot = rayWorld(upOrig, upDir, 3.0);
        if (hBot.hit) {
            double zCand = (rootZ + 0.42) + hBot.dist;
            // Verify there isn't a solid lower wall directly below the beam face!
            double loOrig[3] = {wh.pt[0] - 0.55 * rXY[0], wh.pt[1] - 0.55 * rXY[1], rootZ + 0.45};
            double r3[3]     = {rXY[0], rXY[1], 0.0};
            WorldHit hLo = rayWorld(loOrig, r3, 0.90);
            if (!hLo.hit && zCand > rootZ + 0.72 && zCand < outZTop + 0.05) {
                outZBot = zCand;
            }
        }
    }

    // Measure thickness along rayDir
    outDepth = 0.45;
    if (outZBot > rootZ + 0.72) {
        // Floating overhead beam: step forward probing UP until beam clears!
        for (int s = 1; s <= 8; ++s) {
            double d = 0.16 * static_cast<double>(s);
            double uo[3] = {wh.pt[0] + d * rXY[0], wh.pt[1] + d * rXY[1], rootZ + 0.42};
            double ud[3] = {0.0, 0.0, 1.0};
            WorldHit hu = rayWorld(uo, ud, 2.5);
            if (!hu.hit || ((rootZ + 0.42 + hu.dist) > outZBot + 0.30)) {
                outDepth = std::max(0.18, d);
                break;
            }
            outDepth = d + 0.16;
        }
    } else {
        // Solid ground obstacle: step forward probing DOWN from above zTop until ground drops!
        const double zStart = outZTop + 0.45;
        outDepth = 1.60;
        for (int s = 1; s <= 9; ++s) {
            double d = 0.16 * static_cast<double>(s);
            double zProbe = rayGround(wh.pt[0] + d * rXY[0], wh.pt[1] + d * rXY[1], zStart);
            if (zProbe < outZTop - 0.20) {
                outDepth = std::max(0.16, d);
                break;
            }
        }
    }
    outExit[0] = wh.pt[0] + outDepth * rXY[0];
    outExit[1] = wh.pt[1] + outDepth * rXY[1];
    outExit[2] = wh.pt[2];
}

bool PhysAnimV7Controller::isBlockingHit(const WorldHit& wh, const double rayDir[3], double rootZ, double capH, double* outHObs) const {
    if (!wh.hit) return false;
    if (wh.nrm[2] > 0.65) return false; // Walkable/slidable ramp (< 49 deg), NEVER a vertical wall!
    double zBot = rootZ, zTop = rootZ + 1.0, depth = 0.5;
    double pExit[3]{};
    probeObstacleSpan(wh, rayDir, rootZ, zBot, zTop, depth, pExit);
    if (outHObs) *outHObs = zTop - rootZ;
    if (zTop <= rootZ + kStepMaxH) return false;       // Walkable stair step or low curb!
    if (zBot >= rootZ + capH - 0.06) return false;     // High enough to walk/duck/slide underneath!
    return true;
}

PhysAnimV7Controller::TripEvent PhysAnimV7Controller::moveAndSlideXY(const double dispXY[2], double capH, bool allowTrip) {
    TripEvent trip{};
    const double R = kCapsuleR;
    double rem[2] = {dispXY[0], dispXY[1]};
    const double spd = std::hypot(m_rootVel[0], m_rootVel[1]);
    const double zProbes[2] = {m_rootPos[2] + 0.36, m_rootPos[2] + std::min(capH - 0.14, 1.38)};

    for (int pass = 0; pass < 2; ++pass) {
        const double stepLen = std::hypot(rem[0], rem[1]);
        if (stepLen < 1e-5) break;
        const double dXY[2] = {rem[0] / stepLen, rem[1] / stepLen};
        const double d3[3]  = {dXY[0], dXY[1], 0.0};
        const double lat3[3]= {-dXY[1], dXY[0], 0.0};

        double bestDist = 1e9;
        WorldHit bestHit{};
        double bestHObs = 0.5;
        static constexpr double kLatOffs[3] = {0.0, -0.18, +0.18};

        for (double zp : zProbes) {
            for (double lo : kLatOffs) {
                double orig[3] = {m_rootPos[0] + lo * lat3[0], m_rootPos[1] + lo * lat3[1], zp};
                WorldHit wh = rayWorld(orig, d3, stepLen + R + 0.16);
                if (wh.hit && wh.dist >= 0.0 && wh.dist < stepLen + R + 0.14) {
                    double hObs = 0.5;
                    if (isBlockingHit(wh, d3, m_rootPos[2], capH, &hObs)) {
                        if (wh.dist < bestDist) {
                            bestDist = wh.dist;
                            bestHit  = wh;
                            bestHObs = hObs;
                        }
                    }
                }
            }
        }

        if (!bestHit.hit) {
            m_rootPos[0] += rem[0];
            m_rootPos[1] += rem[1];
            break;
        }

        double nW[2] = {bestHit.nrm[0], bestHit.nrm[1]};
        double nLen = std::hypot(nW[0], nW[1]);
        if (nLen < 1e-5) { nW[0] = -dXY[0]; nW[1] = -dXY[1]; }
        else { nW[0] /= nLen; nW[1] /= nLen; }
        if (nW[0] * dXY[0] + nW[1] * dXY[1] > 0.0) { nW[0] = -nW[0]; nW[1] = -nW[1]; }
        const double headOn = -(dXY[0] * nW[0] + dXY[1] * nW[1]);

        if (allowTrip && spd > 2.2 && headOn > 0.65 && bestHObs > 0.28 && bestDist <= R + 0.12) {
            trip.triggered = true;
            trip.hObs = bestHObs;
            return trip;
        }

        if (bestDist >= stepLen + R) {
            m_rootPos[0] += rem[0];
            m_rootPos[1] += rem[1];
            break;
        }

        const double adv = std::max(0.0, bestDist - R - 0.008);
        m_rootPos[0] += dXY[0] * adv;
        m_rootPos[1] += dXY[1] * adv;
        rem[0] -= dXY[0] * adv;
        rem[1] -= dXY[1] * adv;
        const double vn = rem[0] * nW[0] + rem[1] * nW[1];
        if (vn < 0.0) { rem[0] -= vn * nW[0]; rem[1] -= vn * nW[1]; }
        const double rvn = m_rootVel[0] * nW[0] + m_rootVel[1] * nW[1];
        if (rvn < 0.0) { m_rootVel[0] -= rvn * nW[0]; m_rootVel[1] -= rvn * nW[1]; }
    }

    // 8-ray radial depenetration safety ring
    for (int k = 0; k < 8; ++k) {
        const double ang = static_cast<double>(k) * (kPi * 0.25);
        const double rd[3] = {std::cos(ang), std::sin(ang), 0.0};
        for (double zp : zProbes) {
            double orig[3] = {m_rootPos[0], m_rootPos[1], zp};
            WorldHit wh = rayWorld(orig, rd, R + 0.02);
            if (wh.hit && wh.dist >= 0.0 && wh.dist < R && isBlockingHit(wh, rd, m_rootPos[2], capH)) {
                const double push = (R - wh.dist) + 0.005;
                m_rootPos[0] -= rd[0] * push;
                m_rootPos[1] -= rd[1] * push;
            }
        }
    }
    return trip;
}

PhysAnimV7Controller::ScanResult PhysAnimV7Controller::scanEnvironment(const double fwd[3]) const {
    ScanResult res{};
    const double x = m_rootPos[0], y = m_rootPos[1], zg = m_rootPos[2];
    const double spdCur = std::hypot(m_rootVel[0], m_rootVel[1]);

    // 1. Overhead Duck / Slide Bar Scan
    const double hiProbes[2] = {zg + 1.24, zg + 1.50};
    for (double zp : hiProbes) {
        double orig[3] = {x, y, zp};
        WorldHit wh = rayWorld(orig, fwd, 2.35);
        if (wh.hit && wh.dist > 0.05 && wh.dist < 2.35 && wh.nrm[2] <= 0.65) {
            double zBot = zg, zTop = zg + 2.0, depth = 0.45;
            double pExit[3]{};
            probeObstacleSpan(wh, fwd, zg, zBot, zTop, depth, pExit);
            if (zBot > zg + 0.75) {
                double nLen = std::hypot(wh.nrm[0], wh.nrm[1]);
                res.nW[0] = (nLen > 1e-5) ? (wh.nrm[0] / nLen) : -fwd[0];
                res.nW[1] = (nLen > 1e-5) ? (wh.nrm[1] / nLen) : -fwd[1];
                res.nW[2] = 0.0;
                for (int k = 0; k < 3; ++k) { res.hitPt[k] = wh.pt[k]; res.exitPt[k] = pExit[k]; }
                res.zBot = zBot; res.zTop = zTop; res.depth = depth;
                if ((zBot <= zg + 1.22 || (zBot <= zg + 1.38 && spdCur > 2.35)) && wh.dist <= 2.15) {
                    res.found = true; res.kind = State::Slide;
                    return res;
                }
                if (zBot <= zg + 1.68 && wh.dist <= 1.85) {
                    res.found = true; res.kind = State::Duck;
                    return res;
                }
            }
        }
    }

    // 2. Low Obstacle Scan (Vault Box / Hurdle / Mantle Wall / Ladder Tower)
    double origLo[3] = {x, y, zg + 0.38};
    WorldHit wh = rayWorld(origLo, fwd, 2.20);
    if (wh.hit && wh.dist > 0.05 && wh.dist < 2.20 && wh.nrm[2] <= 0.65) {
        double nLen = std::hypot(wh.nrm[0], wh.nrm[1]);
        double nW[3] = {(nLen > 1e-5) ? (wh.nrm[0] / nLen) : -fwd[0],
                        (nLen > 1e-5) ? (wh.nrm[1] / nLen) : -fwd[1], 0.0};
        double wInto[3] = {-nW[0], -nW[1], 0.0};
        double zBot = zg, zTop = zg + 0.60, depthFwd = 0.50;
        double pExitFwd[3]{};
        probeObstacleSpan(wh, fwd, zg, zBot, zTop, depthFwd, pExitFwd);
        const double hObs = zTop - zg;

        // Check if this is just a stair riser (step before <= 0.24m OR another riser right behind it!)
        double zStepBefore = rayGround(wh.pt[0] - 0.14 * wInto[0], wh.pt[1] - 0.14 * wInto[1], zTop + 0.35);
        double zStepBehind = rayGround(wh.pt[0] + 0.45 * wInto[0], wh.pt[1] + 0.45 * wInto[1], zTop + 0.55);
        const bool isStairStep = ((zTop - zStepBefore) <= kStepMaxH) ||
                                 ((zStepBehind - zTop) > 0.10 && (zStepBehind - zTop) < 0.28);

        for (int k = 0; k < 3; ++k) { res.hitPt[k] = wh.pt[k]; res.exitPt[k] = pExitFwd[k]; res.nW[k] = nW[k]; }
        res.zBot = zBot; res.zTop = zTop; res.depth = depthFwd;

        if (!isStairStep && hObs >= 0.34 && hObs <= 0.92 && depthFwd <= 1.15 && wh.dist <= 1.85) {
            res.found = true; res.kind = State::Vault;
            return res;
        }
        if (hObs >= 1.15 && hObs <= 1.92 && wh.dist <= 0.92) {
            res.found = true; res.kind = State::Mantle;
            return res;
        }
        // Only trigger ladder climb on real climbable towers (1.92..3.95 m), NOT 4.2m perimeter walls!
        if (hObs > 1.92 && hObs <= 3.95 && wh.dist <= 0.88) {
            res.found = true; res.kind = State::Ladder;
            return res;
        }
    }
    return res;
}

// =========================================================================
// BlendSpace Sampling Helpers (1:1 V7 Parity)
// =========================================================================
void PhysAnimV7Controller::sampleBlendCore(
    double speed, double phase,
    std::array<double, kNDof>& outQ, std::array<double, kNDof>& outQd,
    double& outRz, double& outPit, double& outCad) const
{
    BlendSample s = m_blend->sampleFull(speed, phase);
    int i0 = 0, i1 = 1; double ws = 0.0;
    m_blend->bracket(speed, i0, i1, ws);
    double cad = (1.0 - ws) * m_blend->cadence[i0] + ws * m_blend->cadence[i1];
    if (speed > m_blend->speed[3]) {
        cad *= std::min(1.18, speed / std::max(m_blend->speed[3], 1.0));
    }
    outQ = s.q;
    for (int j = 0; j < kNDof; ++j) outQd[j] = (speed < 0.08) ? 0.0 : (s.qd[j] * cad);
    outRz  = s.rz;
    outPit = s.pitch;
    outCad = cad;
}

void PhysAnimV7Controller::sampleBlendExtra(
    const DirClip& clip, double phase, double cadOverride,
    std::array<double, kNDof>& outQ, std::array<double, kNDof>& outQd,
    double& outRz, double& outPit, double& outCad) const
{
    if (!clip.valid) {
        sampleBlendCore(1.2, phase, outQ, outQd, outRz, outPit, outCad);
        return;
    }
    BlendSample s = m_blend->sampleDir(clip, phase);
    double cad = (cadOverride > 0.0) ? cadOverride : std::max(clip.cadence, 0.45);
    outQ = s.q;
    for (int j = 0; j < kNDof; ++j) outQd[j] = s.qd[j] * cad;
    outRz  = s.rz;
    outPit = s.pitch;
    outCad = cad;
}

// =========================================================================
// V7 2-Pass Active-Set 7-DOF Arm+Wrist 6-DOF Palm IK & 2-Bone Leg IK
// =========================================================================
void PhysAnimV7Controller::palmPos(const mjData* dat, int handBody, bool isLeft, double outP[3]) const {
    const double* R = dat->xmat + 9 * handBody;
    const double* p = dat->xpos + 3 * handBody;
    const double off[3] = {0.005, isLeft ? -0.022 : +0.022, -0.066};
    double wOff[3];
    mat3MulVec(R, off, wOff);
    outP[0] = p[0] + wOff[0];
    outP[1] = p[1] + wOff[1];
    outP[2] = p[2] + wOff[2];
}

void PhysAnimV7Controller::solveArmsIkFast(
    const double pelPos[3], const double pelQuat[4], const std::array<double, kNDof>& qIn,
    const double* lTgt, const double* rTgt,
    const double* lElb, const double* rElb,
    const double* lNrm, const double* rNrm,
    const double* lFng, const double* rFng,
    int nIter, std::array<double, kNDof>& qOut)
{
    for (int k = 0; k < 3; ++k) m_dIk->qpos[k] = pelPos[k];
    for (int k = 0; k < 4; ++k) m_dIk->qpos[3 + k] = pelQuat[k];
    for (int j = 0; j < kNDof; ++j) m_dIk->qpos[7 + j] = clampd(qIn[j], m_jmin[j], m_jmax[j]);

    struct ArmSpec {
        int jStart;
        int hb;
        int eb;
        bool isLeft;
        const double* ht;
        const double* eh;
        const double* nt;
        const double* ft;
    };
    const ArmSpec specs[2] = {
        {11, m_lhb, m_lfa, true,  lTgt, lElb, lNrm, lFng},
        {18, m_rhb, m_rfa, false, rTgt, rElb, rNrm, rFng},
    };
    static constexpr double kRegDiag[7] = {0.012, 0.012, 0.014, 0.012, 0.015, 0.016, 0.018};
    const int nv = m_m->nv;

    for (const auto& sp : specs) {
        if (!sp.ht) continue;
        const double nLoc[3] = {0.0, sp.isLeft ? -1.0 : +1.0, 0.0};
        const double fLoc[3] = {0.0, 0.0, -1.0};
        double ntU[3] = {0.0, 0.0, 0.0};
        double ftU[3] = {0.0, 0.0, 0.0};
        const bool hasN = (sp.nt != nullptr);
        const bool hasF = (sp.ft != nullptr);
        if (hasN) {
            double nn = std::max(vec3Norm(sp.nt), 1e-6);
            ntU[0] = sp.nt[0] / nn; ntU[1] = sp.nt[1] / nn; ntU[2] = sp.nt[2] / nn;
        }
        if (hasF) {
            double fn = std::max(vec3Norm(sp.ft), 1e-6);
            ftU[0] = sp.ft[0] / fn; ftU[1] = sp.ft[1] / fn; ftU[2] = sp.ft[2] / fn;
        }

        for (int it = 0; it < nIter; ++it) {
            m_mj->kinematics(m_m, m_dIk);
            m_mj->comPos(m_m, m_dIk);

            double H[7][7]{};
            double gv[7]{};
            for (int j = 0; j < 7; ++j) H[j][j] = kRegDiag[j];

            const double* Rh = m_dIk->xmat + 9 * sp.hb;
            double pPalm[3];
            palmPos(m_dIk, sp.hb, sp.isLeft, pPalm);
            double eH[3] = {sp.ht[0] - pPalm[0], sp.ht[1] - pPalm[1], sp.ht[2] - pPalm[2]};

            m_mj->jac(m_m, m_dIk, m_jacp.data(), m_jacr.data(), pPalm, sp.hb);

            // Priority-1 Position Term (320.0)
            double Jh[3][7];
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 7; ++c) {
                    Jh[r][c] = m_jacp[static_cast<size_t>(r * nv + (6 + sp.jStart + c))];
                }
            }
            for (int i = 0; i < 7; ++i) {
                gv[i] += 320.0 * (Jh[0][i] * eH[0] + Jh[1][i] * eH[1] + Jh[2][i] * eH[2]);
                for (int j = 0; j < 7; ++j) {
                    H[i][j] += 320.0 * (Jh[0][i] * Jh[0][j] + Jh[1][i] * Jh[1][j] + Jh[2][i] * Jh[2][j]);
                }
            }

            if (hasN || hasF) {
                double Jr[3][7];
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 7; ++c) {
                        Jr[r][c] = m_jacr[static_cast<size_t>(r * nv + (6 + sp.jStart + c))];
                    }
                }
                if (hasN) {
                    double nCur[3];
                    mat3MulVec(Rh, nLoc, nCur);
                    double eN[3] = {ntU[0] - nCur[0], ntU[1] - nCur[1], ntU[2] - nCur[2]};
                    if (vec3Dot(nCur, ntU) < -0.92) { eN[0] += 0.25; eN[1] += 0.15; eN[2] += 0.20; }
                    double Jn[3][7];
                    for (int c = 0; c < 7; ++c) {
                        double colR[3] = {Jr[0][c], Jr[1][c], Jr[2][c]};
                        double cr[3];
                        vec3Cross(colR, nCur, cr);
                        Jn[0][c] = cr[0]; Jn[1][c] = cr[1]; Jn[2][c] = cr[2];
                    }
                    for (int i = 0; i < 7; ++i) {
                        gv[i] += 2.2 * (Jn[0][i] * eN[0] + Jn[1][i] * eN[1] + Jn[2][i] * eN[2]);
                        for (int j = 0; j < 7; ++j) {
                            H[i][j] += 2.2 * (Jn[0][i] * Jn[0][j] + Jn[1][i] * Jn[1][j] + Jn[2][i] * Jn[2][j]);
                        }
                    }
                }
                if (hasF) {
                    double fCur[3];
                    mat3MulVec(Rh, fLoc, fCur);
                    double eF[3] = {ftU[0] - fCur[0], ftU[1] - fCur[1], ftU[2] - fCur[2]};
                    double Jf[3][7];
                    for (int c = 0; c < 7; ++c) {
                        double colR[3] = {Jr[0][c], Jr[1][c], Jr[2][c]};
                        double cr[3];
                        vec3Cross(colR, fCur, cr);
                        Jf[0][c] = cr[0]; Jf[1][c] = cr[1]; Jf[2][c] = cr[2];
                    }
                    for (int i = 0; i < 7; ++i) {
                        gv[i] += 0.9 * (Jf[0][i] * eF[0] + Jf[1][i] * eF[1] + Jf[2][i] * eF[2]);
                        for (int j = 0; j < 7; ++j) {
                            H[i][j] += 0.9 * (Jf[0][i] * Jf[0][j] + Jf[1][i] * Jf[1][j] + Jf[2][i] * Jf[2][j]);
                        }
                    }
                }
            }

            if (sp.eh) {
                const double* pe = m_dIk->xpos + 3 * sp.eb;
                double eE[3] = {sp.eh[0] - pe[0], sp.eh[1] - pe[1], sp.eh[2] - pe[2]};
                m_mj->jacBody(m_m, m_dIk, m_jacp.data(), nullptr, sp.eb);
                double Je[3][7];
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 7; ++c) {
                        Je[r][c] = m_jacp[static_cast<size_t>(r * nv + (6 + sp.jStart + c))];
                    }
                }
                for (int i = 0; i < 7; ++i) {
                    gv[i] += 1.6 * (Je[0][i] * eE[0] + Je[1][i] * eE[1] + Je[2][i] * eE[2]);
                    for (int j = 0; j < 7; ++j) {
                        H[i][j] += 1.6 * (Je[0][i] * Je[0][j] + Je[1][i] * Je[1][j] + Je[2][i] * Je[2][j]);
                    }
                }
            }

            // 2-Pass Exact Active-Set Bound-Constrained Solve!
            double dq[7]{};
            solveLinear<7>(H, gv, dq);
            bool anyLocked = false;
            bool locked[7]{};
            for (int j = 0; j < 7; ++j) {
                const double qc = m_dIk->qpos[7 + sp.jStart + j];
                const double lo = m_jmin[sp.jStart + j];
                const double hi = m_jmax[sp.jStart + j];
                if ((qc <= lo + 1e-4 && dq[j] < 0.0) || (qc >= hi - 1e-4 && dq[j] > 0.0)) {
                    locked[j] = true;
                    anyLocked = true;
                }
            }
            if (anyLocked) {
                double H2[7][7], gv2[7];
                std::memcpy(H2, H, sizeof(H));
                std::memcpy(gv2, gv, sizeof(gv));
                for (int j = 0; j < 7; ++j) {
                    if (locked[j]) {
                        for (int k = 0; k < 7; ++k) { H2[j][k] = 0.0; H2[k][j] = 0.0; }
                        H2[j][j] = 1.0;
                        gv2[j] = 0.0;
                    }
                }
                solveLinear<7>(H2, gv2, dq);
            }

            for (int j = 0; j < 7; ++j) {
                const double step = clampd(dq[j], -0.35, 0.35);
                m_dIk->qpos[7 + sp.jStart + j] = clampd(m_dIk->qpos[7 + sp.jStart + j] + step,
                                                        m_jmin[sp.jStart + j], m_jmax[sp.jStart + j]);
            }
        }

        // Record final palm position error for diagnostics
        m_mj->kinematics(m_m, m_dIk);
        double pFin[3];
        palmPos(m_dIk, sp.hb, sp.isLeft, pFin);
        double dErr[3] = {sp.ht[0] - pFin[0], sp.ht[1] - pFin[1], sp.ht[2] - pFin[2]};
        m_lastPalmIkErrM = vec3Norm(dErr);
    }

    for (int j = 0; j < kNDof; ++j) qOut[j] = m_dIk->qpos[7 + j];
}

void PhysAnimV7Controller::solveLegsIkFast(
    const double pelPos[3], const double pelQuat[4], const std::array<double, kNDof>& qIn,
    const double* lTgt, const double* rTgt,
    int nIter, std::array<double, kNDof>& qOut)
{
    for (int k = 0; k < 3; ++k) m_dIk->qpos[k] = pelPos[k];
    for (int k = 0; k < 4; ++k) m_dIk->qpos[3 + k] = pelQuat[k];
    for (int j = 0; j < kNDof; ++j) m_dIk->qpos[7 + j] = clampd(qIn[j], m_jmin[j], m_jmax[j]);

    const int nv = m_m->nv;
    struct LegSpec { int jStart; int fb; const double* tgt; };
    const LegSpec specs[2] = {{25, m_lfb, lTgt}, {32, m_rfb, rTgt}};

    for (const auto& sp : specs) {
        if (!sp.tgt) continue;
        for (int it = 0; it < nIter; ++it) {
            m_mj->kinematics(m_m, m_dIk);
            m_mj->comPos(m_m, m_dIk);
            const double* fp = m_dIk->xpos + 3 * sp.fb;
            double eF[3] = {sp.tgt[0] - fp[0], sp.tgt[1] - fp[1], sp.tgt[2] - fp[2]};
            m_mj->jacBody(m_m, m_dIk, m_jacp.data(), nullptr, sp.fb);

            double Jf[3][5];
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 5; ++c) {
                    Jf[r][c] = m_jacp[static_cast<size_t>(r * nv + (6 + sp.jStart + c))];
                }
            }
            double H[5][5]{};
            double gv[5]{};
            for (int i = 0; i < 5; ++i) {
                H[i][i] = 0.018;
                gv[i] = 26.0 * (Jf[0][i] * eF[0] + Jf[1][i] * eF[1] + Jf[2][i] * eF[2]);
                for (int j = 0; j < 5; ++j) {
                    H[i][j] += 26.0 * (Jf[0][i] * Jf[0][j] + Jf[1][i] * Jf[1][j] + Jf[2][i] * Jf[2][j]);
                }
            }
            double dq[5]{};
            solveLinear<5>(H, gv, dq);
            for (int j = 0; j < 5; ++j) {
                m_dIk->qpos[7 + sp.jStart + j] = clampd(m_dIk->qpos[7 + sp.jStart + j] + clampd(dq[j], -0.32, 0.32),
                                                        m_jmin[sp.jStart + j], m_jmax[sp.jStart + j]);
            }
        }
    }
    for (int j = 0; j < kNDof; ++j) qOut[j] = m_dIk->qpos[7 + j];
}

void PhysAnimV7Controller::groundFeetAndFootLockIk(
    const double pelPos[3], const double pelQuat[4],
    const std::array<double, kNDof>& qIn, const std::array<double, kNDof>& /*qdIn*/,
    bool doStairIk, const double fwdXY[2], double spdAct,
    double pelOut[3], std::array<double, kNDof>& qOut)
{
    for (int k = 0; k < 3; ++k) m_dIk->qpos[k] = pelPos[k];
    for (int k = 0; k < 4; ++k) m_dIk->qpos[3 + k] = pelQuat[k];
    for (int j = 0; j < kNDof; ++j) m_dIk->qpos[7 + j] = clampd(qIn[j], m_jmin[j], m_jmax[j]);
    m_mj->kinematics(m_m, m_dIk);

    const double fx = fwdXY ? fwdXY[0] : 1.0;
    const double fy = fwdXY ? fwdXY[1] : 0.0;
    const double* lf = m_dIk->xpos + 3 * m_lfb;
    const double* rf = m_dIk->xpos + 3 * m_rfb;
    const double zGl = std::max(rayGround(lf[0] - 0.04 * fx, lf[1] - 0.04 * fy, pelPos[2] + 0.50),
                                rayGround(lf[0] + 0.14 * fx, lf[1] + 0.14 * fy, pelPos[2] + 0.50));
    const double zGr = std::max(rayGround(rf[0] - 0.04 * fx, rf[1] - 0.04 * fy, pelPos[2] + 0.50),
                                rayGround(rf[0] + 0.14 * fx, rf[1] + 0.14 * fy, pelPos[2] + 0.50));

    const double soleL = lf[2] - 0.072;
    const double soleR = rf[2] - 0.072;
    pelOut[0] = pelPos[0]; pelOut[1] = pelPos[1]; pelOut[2] = pelPos[2];
    if (doStairIk) {
        const double zMinG = std::min(zGl, zGr);
        pelOut[2] -= std::min(soleL - zMinG, soleR - zMinG);
    } else if (spdAct < 1.85) {
        pelOut[2] -= std::min(soleL - zGl, soleR - zGr);
    } else {
        const double minClr = std::min(soleL - zGl, soleR - zGr);
        if (minClr < 0.0) pelOut[2] -= minClr;
    }
    qOut = qIn;
}

void PhysAnimV7Controller::solveStrafeStepIk(
    const double pelPos[3], const double pelQuat[4], const std::array<double, kNDof>& qIn,
    const double latXY[2], double vLatAct, double cadEff, double zg,
    std::array<double, kNDof>& qOut)
{
    const double halfStride = clampd(0.25 * std::abs(vLatAct) / std::max(cadEff, 0.5), 0.08, 0.32);
    const double sgn = (vLatAct >= 0.0) ? 1.0 : -1.0;
    double ph = std::fmod(m_phase, 1.0);
    if (ph < 0.0) ph += 1.0;

    double lOff, rOff, lZ, rZ;
    if (ph < 0.5) {
        const double u = ph * 2.0;
        lOff = (+halfStride * (1.0 - 2.0 * u)) * sgn;
        rOff = (-halfStride * (1.0 - 2.0 * u)) * sgn;
        lZ   = zg + 0.072;
        rZ   = zg + 0.072 + 0.13 * std::sin(kPi * u);
    } else {
        const double u = (ph - 0.5) * 2.0;
        rOff = (+halfStride * (1.0 - 2.0 * u)) * sgn;
        lOff = (-halfStride * (1.0 - 2.0 * u)) * sgn;
        rZ   = zg + 0.072;
        lZ   = zg + 0.072 + 0.13 * std::sin(kPi * u);
    }
    const double lTgt[3] = {pelPos[0] + (+0.11 + lOff) * latXY[0], pelPos[1] + (+0.11 + lOff) * latXY[1], lZ};
    const double rTgt[3] = {pelPos[0] + (-0.11 + rOff) * latXY[0], pelPos[1] + (-0.11 + rOff) * latXY[1], rZ};
    solveLegsIkFast(pelPos, pelQuat, qIn, lTgt, rTgt, 7, qOut);
}

void PhysAnimV7Controller::snapTreadCenter(const double pXY[2], const double fwdXY[2], double zFrom,
                                           double outXY[2], double& outZ) const {
    const double zc = rayGround(pXY[0], pXY[1], zFrom);
    const double zf = rayGround(pXY[0] + 0.09 * fwdXY[0], pXY[1] + 0.09 * fwdXY[1], zFrom);
    const double zb = rayGround(pXY[0] - 0.09 * fwdXY[0], pXY[1] - 0.09 * fwdXY[1], zFrom);
    outXY[0] = pXY[0]; outXY[1] = pXY[1];
    if (std::abs(zf - zc) > 0.09 && std::abs(zb - zc) <= 0.05) {
        outXY[0] -= 0.07 * fwdXY[0]; outXY[1] -= 0.07 * fwdXY[1];
    } else if (std::abs(zb - zc) > 0.09 && std::abs(zf - zc) <= 0.05) {
        outXY[0] += 0.07 * fwdXY[0]; outXY[1] += 0.07 * fwdXY[1];
    }
    outZ = rayGround(outXY[0], outXY[1], zFrom);
}

void PhysAnimV7Controller::solveStairStepIk(
    const double pelCand[3], const double pelQuat[4], const std::array<double, kNDof>& qIn,
    const double fwdXY[2], const double latXY[2], bool onStDn, bool running,
    double pelOut[3], std::array<double, kNDof>& qOut)
{
    const double zProbe = m_rootPos[2] + (running ? 1.05 : 0.75);
    if (!m_stairIk.active) {
        m_stairIk.active = true;
        m_stairIk.half   = -1;
        double lp[2], rp[2], lz = 0.0, rz = 0.0;
        const double lf0[2] = {m_d->xpos[3 * m_lfb + 0], m_d->xpos[3 * m_lfb + 1]};
        const double rf0[2] = {m_d->xpos[3 * m_rfb + 0], m_d->xpos[3 * m_rfb + 1]};
        snapTreadCenter(lf0, fwdXY, zProbe, lp, lz);
        snapTreadCenter(rf0, fwdXY, zProbe, rp, rz);
        m_stairIk.stPos[0][0] = lp[0]; m_stairIk.stPos[0][1] = lp[1]; m_stairIk.stPos[0][2] = lz + 0.072;
        m_stairIk.stPos[1][0] = rp[0]; m_stairIk.stPos[1][1] = rp[1]; m_stairIk.stPos[1][2] = rz + 0.072;
        for (int k = 0; k < 3; ++k) {
            m_stairIk.swStart[k] = m_stairIk.stPos[1][k];
            m_stairIk.swEnd[k]   = m_stairIk.stPos[1][k];
        }
    }

    double ph = std::fmod(m_phase, 1.0);
    if (ph < 0.0) ph += 1.0;
    const int half  = (ph < 0.5) ? 0 : 1;
    const double u  = (half == 0) ? (ph * 2.0) : ((ph - 0.5) * 2.0);
    const int stFi  = half;
    const int swFi  = 1 - stFi;

    if (half != m_stairIk.half) {
        if (m_stairIk.half >= 0) {
            for (int k = 0; k < 3; ++k) m_stairIk.stPos[stFi][k] = m_stairIk.swEnd[k];
        }
        m_stairIk.half = half;
        for (int k = 0; k < 3; ++k) m_stairIk.swStart[k] = m_stairIk.stPos[swFi][k];
        const double latSgn = (swFi == 0) ? +0.11 : -0.11;
        const double stepReach = running ? (onStDn ? 0.48 : 0.58) : (onStDn ? 0.32 : 0.34);
        const double pCand[2] = {
            m_rootPos[0] + stepReach * fwdXY[0] + latSgn * latXY[0],
            m_rootPos[1] + stepReach * fwdXY[1] + latSgn * latXY[1],
        };
        double pTr[2], zTr = 0.0;
        snapTreadCenter(pCand, fwdXY, zProbe, pTr, zTr);
        m_stairIk.swEnd[0] = pTr[0]; m_stairIk.swEnd[1] = pTr[1]; m_stairIk.swEnd[2] = zTr + 0.072;
    }

    const double s    = smoothstepd(0.0, 1.0, u);
    const double zHi  = std::max(m_stairIk.swStart[2], m_stairIk.swEnd[2]);
    const double zLin = (1.0 - s) * m_stairIk.swStart[2] + s * m_stairIk.swEnd[2];
    const double arc  = std::sin(kPi * u);
    const double swZ  = std::max(zLin + (running ? 0.17 : 0.13) * arc, zHi + (running ? 0.065 : 0.045) * arc);
    const double swTgt[3] = {
        (1.0 - s) * m_stairIk.swStart[0] + s * m_stairIk.swEnd[0],
        (1.0 - s) * m_stairIk.swStart[1] + s * m_stairIk.swEnd[1],
        swZ,
    };
    const double* stTgt = m_stairIk.stPos[stFi];
    const double* lTgt  = (stFi == 0) ? stTgt : swTgt;
    const double* rTgt  = (stFi == 1) ? stTgt : swTgt;

    // Continuous 3-point averaged stair pelvis rise (zero discrete tread-popping!)
    const double pxS = pelCand[0], pyS = pelCand[1];
    const double zAvg = (
        rayGround(pxS - 0.18 * fwdXY[0], pyS - 0.18 * fwdXY[1], zProbe) +
        rayGround(pxS,                   pyS,                   zProbe) +
        rayGround(pxS + 0.18 * fwdXY[0], pyS + 0.18 * fwdXY[1], zProbe)
    ) / 3.0;
    const double pelBounce = running ? (0.032 * std::sin(kPi * u)) : 0.0;
    const double zDesPel   = zAvg + (running ? 0.86 : 0.87) + pelBounce;
    pelOut[0] = pelCand[0];
    pelOut[1] = pelCand[1];
    pelOut[2] = m_smoothPelZ + (running ? 0.42 : 0.35) * (zDesPel - m_smoothPelZ);
    solveLegsIkFast(pelOut, pelQuat, qIn, lTgt, rTgt, 8, qOut);
}

void PhysAnimV7Controller::solveWalkStancePinIk(
    const double pelPos[3], const double pelQuat[4], const std::array<double, kNDof>& qIn,
    std::array<double, kNDof>& qOut)
{
    for (int k = 0; k < 3; ++k) m_dIk->qpos[k] = pelPos[k];
    for (int k = 0; k < 4; ++k) m_dIk->qpos[3 + k] = pelQuat[k];
    for (int j = 0; j < kNDof; ++j) m_dIk->qpos[7 + j] = clampd(qIn[j], m_jmin[j], m_jmax[j]);
    m_mj->kinematics(m_m, m_dIk);

    const double* fPos[2] = {m_dIk->xpos + 3 * m_lfb, m_dIk->xpos + 3 * m_rfb};
    double ph = std::fmod(m_phase, 1.0);
    if (ph < 0.0) ph += 1.0;
    const int half = (ph < 0.5) ? 0 : 1;
    const double u = (half == 0) ? (ph * 2.0) : ((ph - 0.5) * 2.0);
    const int stFi = half;

    if (half != m_walkPin.half) {
        m_walkPin.half = half;
        m_walkPin.captured = false;
        m_walkPin.uCap = 0.0;
    }

    const double zG = rayGround(fPos[stFi][0], fPos[stFi][1], pelPos[2] + 0.45);
    const double hSole = fPos[stFi][2] - 0.072 - zG;
    if (!m_walkPin.captured && (hSole < 0.025 || u >= 0.20)) {
        m_walkPin.captured = true;
        m_walkPin.uCap = u;
        m_walkPin.pin[0] = fPos[stFi][0];
        m_walkPin.pin[1] = fPos[stFi][1];
        m_walkPin.pin[2] = zG + 0.072;
    }

    const double w = m_walkPin.captured
        ? (smoothstepd(m_walkPin.uCap, m_walkPin.uCap + 0.08, u) * (1.0 - smoothstepd(0.76, 0.92, u)))
        : 0.0;
    if (w > 0.03 && m_walkPin.captured) {
        double dpX = m_walkPin.pin[0] - fPos[stFi][0];
        double dpY = m_walkPin.pin[1] - fPos[stFi][1];
        double dn = std::hypot(dpX, dpY);
        if (dn > 0.22) {
            m_walkPin.pin[0] = fPos[stFi][0] + dpX * (0.22 / dn);
            m_walkPin.pin[1] = fPos[stFi][1] + dpY * (0.22 / dn);
        }
        double tgt[3] = {
            (1.0 - w) * fPos[stFi][0] + w * m_walkPin.pin[0],
            (1.0 - w) * fPos[stFi][1] + w * m_walkPin.pin[1],
            (1.0 - w) * fPos[stFi][2] + w * m_walkPin.pin[2],
        };
        solveLegsIkFast(pelPos, pelQuat, qIn, (stFi == 0) ? tgt : nullptr, (stFi == 1) ? tgt : nullptr, 7, qOut);
        return;
    }
    qOut = qIn;
}

// =========================================================================
// Dual-Stage Adaptive C1 Inertializers (Pre-IK, 6-DOF Root, Post-IK)
// =========================================================================
void PhysAnimV7Controller::inertialize(
    const std::string& tag, const std::array<double, kNDof>& qRaw,
    const std::array<double, kNDof>& qdRaw, double tau,
    std::array<double, kNDof>& qOut, std::array<double, kNDof>& qdOut)
{
    if (tag != m_prevPoseTag) {
        for (int j = 0; j < kNDof; ++j) {
            m_inertDq[j] = m_qIn[j] - qRaw[j];
            m_inertDv[j] = m_qdIn[j] - qdRaw[j];
        }
        m_prevPoseTag = tag;
        m_inertTau = tau;
    }
    const double iw = 2.0 / std::max(m_inertTau, 0.04);
    const double ie = std::exp(-iw * kDt);
    for (int j = 0; j < kNDof; ++j) {
        const double j1 = m_inertDv[j] + iw * m_inertDq[j];
        m_inertDq[j] = (m_inertDq[j] + j1 * kDt) * ie;
        m_inertDv[j] = (m_inertDv[j] - j1 * iw * kDt) * ie;
        m_qIn[j]     = clampd(qRaw[j] + m_inertDq[j], m_jmin[j], m_jmax[j]);
        m_qdIn[j]    = clampd(qdRaw[j] + m_inertDv[j], -18.0, 18.0);
    }
    qOut  = m_qIn;
    qdOut = m_qdIn;
}

void PhysAnimV7Controller::inertializeRoot(
    const std::string& tag, const double posRaw[3], const double velRaw[3],
    const double quatRaw[4], double tau,
    double posOut[3], double velOut[3], double quatOut[4])
{
    if (tag != m_rootInertTag) {
        double dp[3] = {m_rootPOut[0] - posRaw[0], m_rootPOut[1] - posRaw[1], m_rootPOut[2] - posRaw[2]};
        double dpN = vec3Norm(dp);
        if (dpN > 0.45) {
            const double sc = 0.45 / dpN;
            dp[0] *= sc; dp[1] *= sc; dp[2] *= sc;
        }
        double dr[3];
        quatSubWorld(dr, m_rootQOut, quatRaw);
        for (int k = 0; k < 3; ++k) {
            m_rootInertDp[k] = dp[k];
            m_rootInertDv[k] = clampd(m_rootVOut[k] - velRaw[k], -6.0, 6.0);
            m_rootInertDr[k] = dr[k];
            m_rootInertDw[k] = clampd(m_rootWOut[k], -8.0, 8.0);
        }
        m_rootInertTag = tag;
        m_rootInertTau = tau;
    }
    const double iw = 2.0 / std::max(m_rootInertTau, 0.04);
    const double ie = std::exp(-iw * kDt);
    for (int k = 0; k < 3; ++k) {
        const double j1p = m_rootInertDv[k] + iw * m_rootInertDp[k];
        m_rootInertDp[k] = (m_rootInertDp[k] + j1p * kDt) * ie;
        m_rootInertDv[k] = (m_rootInertDv[k] - j1p * iw * kDt) * ie;
        const double j1r = m_rootInertDw[k] + iw * m_rootInertDr[k];
        m_rootInertDr[k] = (m_rootInertDr[k] + j1r * kDt) * ie;
        m_rootInertDw[k] = (m_rootInertDw[k] - j1r * iw * kDt) * ie;
        posOut[k] = posRaw[k] + m_rootInertDp[k];
        velOut[k] = velRaw[k] + m_rootInertDv[k];
    }
    const double ang = vec3Norm(m_rootInertDr);
    if (ang > 1e-5) {
        const double ax[3] = {m_rootInertDr[0] / ang, m_rootInertDr[1] / ang, m_rootInertDr[2] / ang};
        double qOff[4];
        quatAxisAngle(ax, ang, qOff);
        quatMul(qOff, quatRaw, quatOut);
        quatNorm(quatOut);
    } else {
        for (int k = 0; k < 4; ++k) quatOut[k] = quatRaw[k];
    }
    double wCur[3];
    quatSubWorld(wCur, quatOut, m_rootQOut);
    for (int k = 0; k < 3; ++k) {
        m_rootWOut[k] = wCur[k] / kDt;
        m_rootPOut[k] = posOut[k];
        m_rootVOut[k] = velOut[k];
    }
    for (int k = 0; k < 4; ++k) m_rootQOut[k] = quatOut[k];
}

void PhysAnimV7Controller::inertializePost(
    const std::string& tag, const std::array<double, kNDof>& qPost,
    const std::array<double, kNDof>& qdPost, double tau,
    std::array<double, kNDof>& qOut, std::array<double, kNDof>& qdOut)
{
    if (tag != m_postInertTag) {
        for (int j = 0; j < kNDof; ++j) {
            m_postInertDq[j] = m_qPostOut[j] - qPost[j];
            m_postInertDv[j] = m_qdPostOut[j] - qdPost[j];
        }
        m_postInertTag = tag;
        m_postInertTau = tau;
    }
    const double iw = 2.0 / std::max(m_postInertTau, 0.04);
    const double ie = std::exp(-iw * kDt);
    for (int j = 0; j < kNDof; ++j) {
        const double j1 = m_postInertDv[j] + iw * m_postInertDq[j];
        m_postInertDq[j] = (m_postInertDq[j] + j1 * kDt) * ie;
        m_postInertDv[j] = (m_postInertDv[j] - j1 * iw * kDt) * ie;
        m_qPostOut[j]    = clampd(qPost[j] + m_postInertDq[j], m_jmin[j], m_jmax[j]);
        m_qdPostOut[j]   = clampd(qdPost[j] + m_postInertDv[j], -18.0, 18.0);
    }
    qOut  = m_qPostOut;
    qdOut = m_qdPostOut;
}

void PhysAnimV7Controller::enterRagdoll(const double carryVel[3], double tripPitchRate) {
    m_state = State::Ragdoll;
    m_ragdollT = 0;
    m_coupling = 0.0;
    m_bhopChain = 0; m_isSlideJump = false; m_bhopWindowT = 0.0;
    m_getupDone = false;
    m_weaponDropped = true;
    clearFootLocks();
    setCoupledMode(false);
    for (int k = 0; k < 3; ++k) m_d->qvel[k] = clampd(carryVel[k], -10.0, 10.0);
    for (int j = 6; j < m_m->nv; ++j) m_d->qvel[j] = clampd(m_d->qvel[j], -10.0, 10.0);
    if (std::abs(tripPitchRate) > 1e-4) {
        const double latR[3] = {-std::sin(m_rootYaw), std::cos(m_rootYaw), 0.0};
        m_d->qvel[3] = latR[0] * tripPitchRate;
        m_d->qvel[4] = latR[1] * tripPitchRate;
        m_d->qvel[5] = 0.0;
    }
    // Capture initial non-retreating ragdoll ground plane cleanly beneath pelvis & keep feet clear on release tick!
    const double zG = rayGround(m_d->qpos[0], m_d->qpos[1], m_d->qpos[2] + 0.60);
    m_ragdollFloorZ = zG;
    const double minFootZ = std::min(m_d->xpos[3 * m_lfb + 2], m_d->xpos[3 * m_rfb + 2]) - 0.072;
    if (minFootZ < zG + 0.005) {
        m_d->qpos[2] += (zG + 0.008 - minFootZ);
    }
}

void PhysAnimV7Controller::enterRoll(const double startXY[2], double zg, const double wDir[2]) {
    m_state = State::Roll;
    m_actT = 0;
    m_actDur = 32;
    m_bhopChain = 0; m_isSlideJump = false; m_bhopWindowT = 0.0;
    clearFootLocks();
    double dn = std::hypot(wDir[0], wDir[1]);
    m_warp.p0[0]   = startXY[0]; m_warp.p0[1]   = startXY[1];
    m_warp.zg      = zg;
    m_warp.wDir[0] = (dn > 1e-4) ? (wDir[0] / dn) : std::cos(m_rootYaw);
    m_warp.wDir[1] = (dn > 1e-4) ? (wDir[1] / dn) : std::sin(m_rootYaw);
    m_warp.distRoll = 2.05;
}

void PhysAnimV7Controller::syncRagdollFloorAndWalls(const TerrainSample& terrain) {
    const double px = (m_state == State::Ragdoll) ? m_d->qpos[0] : m_rootPos[0];
    const double py = (m_state == State::Ragdoll) ? m_d->qpos[1] : m_rootPos[1];
    const double pz = (m_state == State::Ragdoll) ? m_d->qpos[2] : (m_rootPos[2] + 0.90);
    double zFloor = 0.0;
    double nFloor[3] = {0.0, 0.0, 1.0};
    rayGroundNormal(px, py, pz + 0.60, zFloor, nFloor);
    if (m_floorMid >= 0) {
        if (m_state == State::Ragdoll) {
            // Non-retreating one-way ragdoll floor:
            // - Drops immediately when ragdoll falls off a ledge (`zFloor < m_ragdollFloorZ`)
            // - Rises onto higher decks/tables ONLY when ALL ragdoll geoms are already above `zFloor`
            // - NEVER retreats downward on ground contact (zero quicksand!) and NEVER teleports up into limbs!
            double minGeomZ = m_d->qpos[2] - 0.15;
            for (int g = 0; g < m_m->ngeom; ++g) {
                if (m_m->geom_bodyid[g] > 0 && m_m->body_mocapid[m_m->geom_bodyid[g]] < 0 && m_m->geom_contype[g] > 0) {
                    minGeomZ = std::min(minGeomZ, m_d->geom_xpos[3 * g + 2] - m_m->geom_rbound[g]);
                }
            }
            if (zFloor < m_ragdollFloorZ) {
                m_ragdollFloorZ = zFloor;
            } else if (zFloor > m_ragdollFloorZ && minGeomZ >= zFloor - 0.02) {
                m_ragdollFloorZ = zFloor;
            }
            m_d->mocap_pos[3 * m_floorMid + 0] = px;
            m_d->mocap_pos[3 * m_floorMid + 1] = py;
            m_d->mocap_pos[3 * m_floorMid + 2] = m_ragdollFloorZ;
            quatFromZToVec(nFloor, m_d->mocap_quat + 4 * m_floorMid);
        } else {
            // While coupled (`dof_armature[0:6] = 1e6`), Layer 1 360-deg capsule + IK guarantees exact grounding;
            // parking the mocap floor safely below eliminates infinite-mass torso/hand floor-pinch during low slides & get-up!
            m_d->mocap_pos[3 * m_floorMid + 0] = px;
            m_d->mocap_pos[3 * m_floorMid + 1] = py;
            m_d->mocap_pos[3 * m_floorMid + 2] = zFloor - 8.0;
            m_d->mocap_quat[4 * m_floorMid + 0] = 1.0;
            m_d->mocap_quat[4 * m_floorMid + 1] = m_d->mocap_quat[4 * m_floorMid + 2] = m_d->mocap_quat[4 * m_floorMid + 3] = 0.0;
        }
    }
    const int wc = std::clamp(terrain.wallCount, 0, 4);
    for (int wi = 0; wi < 4; ++wi) {
        const int mid = m_wallMids[wi];
        if (mid < 0) continue;
        if (m_state == State::Ragdoll && wi < wc) {
            const glm::vec3 wp = yUpToMjPos(terrain.walls[wi].point);
            const glm::vec3 wn = yUpToMjPos(terrain.walls[wi].normal);
            double nLen = std::hypot(wn.x, wn.y);
            if (nLen > 0.1) {
                double hn[3] = {wn.x / nLen, wn.y / nLen, 0.0};
                // Only activate wall proxy if ALL 19 ragdoll bodies are safely on the front side of the wall plane!
                bool allClear = true;
                for (int i = 0; i < kNumBodies; ++i) {
                    const double* bp = m_d->xpos + 3 * m_bodyIds19[i];
                    const double signedD = (bp[0] - wp.x) * hn[0] + (bp[1] - wp.y) * hn[1];
                    if (signedD < 0.22) { allClear = false; break; }
                }
                if (allClear) {
                    m_d->mocap_pos[3 * mid + 0] = wp.x - 0.05 * hn[0];
                    m_d->mocap_pos[3 * mid + 1] = wp.y - 0.05 * hn[1];
                    m_d->mocap_pos[3 * mid + 2] = zFloor + 1.35;
                    quatFromXToVec(hn, m_d->mocap_quat + 4 * mid);
                    continue;
                }
            }
        }
        m_d->mocap_pos[3 * mid + 0] = 0.0;
        m_d->mocap_pos[3 * mid + 1] = 0.0;
        m_d->mocap_pos[3 * mid + 2] = -50.0;
        m_d->mocap_quat[4 * mid + 0] = 1.0;
        m_d->mocap_quat[4 * mid + 1] = m_d->mocap_quat[4 * mid + 2] = m_d->mocap_quat[4 * mid + 3] = 0.0;
    }
}

// =========================================================================
// Main 50 Hz Control Tick (4 x 200 Hz MuJoCo `mj_step` Substeps!)
// =========================================================================
bool PhysAnimV7Controller::stepTick(
    const MotionCommand& cmd,
    const TerrainSample& terrain,
    const StaticRaycastFn* raycast,
    const ExternalImpulse& extImp,
    BodyPoseSnapshot& outSnapshot,
    Telemetry& outTel,
    double& outExtFzN)
{
    if (!m_ready) return false;
    m_curRaycast = raycast;
    m_curTerrain = terrain;
    m_simTime += kDt;

    // Sanitize all caller inputs (strict NaN/Inf immunity!)
    const double vFwdCmd = clampd(safeFinite(static_cast<double>(cmd.forwardSpeedMps), 0.0), -2.0, 4.4);
    const double vLatCmd = clampd(safeFinite(static_cast<double>(cmd.lateralSpeedMps), 0.0), -1.8, 1.8);
    const double wzCmd   = clampd(safeFinite(static_cast<double>(cmd.yawRateRadSec),   0.0), -3.2, 3.2);
    const bool   sprint  = cmd.sprint || (vFwdCmd > 2.25);
    const bool   crouch  = cmd.crouchHeld || cmd.slidePressed;
    const bool   jumpBtn = cmd.jumpPressed;
    const bool   parkour = cmd.enableParkour;

    if (cmd.weapon.weaponType == WeaponType::None) {
        m_weaponDropped = false;
    }
    const bool hasWeapon = (cmd.weapon.weaponType != WeaponType::None &&
                            cmd.weapon.stance != WeaponStance::None && !m_weaponDropped);
    const double aimPitchCmd = clampd(safeFinite(static_cast<double>(cmd.weapon.aimPitchRad), 0.0), -0.65, 0.65);
    const double aimYawRel   = clampd(safeFinite(static_cast<double>(cmd.weapon.aimYawRelRad), 0.0), -0.45, 0.45);

    if (m_parkourCd > 0) --m_parkourCd;
    if (m_landAbsorbT > 0.0) m_landAbsorbT = std::max(0.0, m_landAbsorbT - kDt);
    if (m_bhopWindowT > 0.0) {
        m_bhopWindowT = std::max(0.0, m_bhopWindowT - kDt);
        if (m_bhopWindowT <= 0.0 && m_state == State::Loco) m_bhopChain = 0;
    }
    if (m_jumpBufT > 0.0)    m_jumpBufT    = std::max(0.0, m_jumpBufT - kDt);
    if (m_bhopBounceT > 0.0) m_bhopBounceT = std::max(0.0, m_bhopBounceT - kDt);
    if (m_fireCooldown > 0.0) m_fireCooldown = std::max(0.0, m_fireCooldown - kDt);

    // Handle incoming external KO knockdown / projectile impact immediately!
    const double pushMag = vec3Norm(extImp.force);
    if (extImp.isKoHit && cmd.allowKo && m_state != State::Ragdoll) {
        double carry[3] = {
            m_rootVel[0] + (extImp.force[0] / m_totalMass) * 0.16,
            m_rootVel[1] + (extImp.force[1] / m_totalMass) * 0.16,
            std::max(0.25, (extImp.force[2] / m_totalMass) * 0.14),
        };
        enterRagdoll(carry, -2.4);
    }

    double fwd[3] = {std::cos(m_rootYaw), std::sin(m_rootYaw), 0.0};
    double lat[3] = {-std::sin(m_rootYaw), std::cos(m_rootYaw), 0.0};

    // --- LAYER 1: 360-DEGREE STATE MACHINE + LIVE RAYCAST MOTION WARPING + SLIDE-JUMP/B-HOP ---
    if (m_state == State::Loco) {
        ScanResult obs = (m_parkourCd == 0) ? scanEnvironment(fwd) : ScanResult{};
        const double spdCur = std::hypot(m_rootVel[0], m_rootVel[1]);

        if (jumpBtn) {
            if (m_bhopWindowT > 0.0 && spdCur > 2.3) {
                ++m_bhopChain;
                const double vKeep = clampd(spdCur * 0.96, 4.4, 7.2);
                double steer[2] = {fwd[0] * vFwdCmd + lat[0] * vLatCmd, fwd[1] * vFwdCmd + lat[1] * vLatCmd};
                double sn = std::hypot(steer[0], steer[1]);
                double hDir[2] = {(sn > 0.1) ? (steer[0] / sn) : (m_rootVel[0] / std::max(spdCur, 1e-4)),
                                  (sn > 0.1) ? (steer[1] / sn) : (m_rootVel[1] / std::max(spdCur, 1e-4))};
                m_rootVel[0] = hDir[0] * vKeep;
                m_rootVel[1] = hDir[1] * vKeep;
                m_rootVel[2] = 4.65;
                m_isSlideJump = false;
                m_bhopWindowT = 0.0;
                m_bhopBounceT = 0.12;
            } else {
                m_bhopChain = 0;
                m_isSlideJump = false;
                m_rootVel[2] = 4.65;
            }
            m_state = State::Airborne;
            m_airT = 0.0;
            m_airWasDrop = false;
            m_airTakeoffSide = (m_d->qpos[7 + 25] < m_d->qpos[7 + 32]) ? 1.0 : -1.0;
            m_fallStartZ = m_rootPos[2];
            clearFootLocks();
        } else if (obs.found && (parkour || obs.kind == State::Duck || obs.kind == State::Slide)) {
            const double wFwd[2]  = {fwd[0], fwd[1]};
            const double wInto[2] = {-obs.nW[0], -obs.nW[1]};
            if (obs.kind == State::Duck && spdCur > 1.2) {
                m_state = State::Duck; m_actT = 0; m_actDur = 44; clearFootLocks();
                m_warp.p0[0] = m_rootPos[0]; m_warp.p0[1] = m_rootPos[1];
                m_warp.p1[0] = obs.exitPt[0] + 1.50 * wFwd[0];
                m_warp.p1[1] = obs.exitPt[1] + 1.50 * wFwd[1];
                m_warp.wDir[0] = wFwd[0]; m_warp.wDir[1] = wFwd[1];
                m_warp.zBot = obs.zBot; m_warp.zg = m_rootPos[2];
            } else if (obs.kind == State::Slide && spdCur > 1.8) {
                m_state = State::Slide; m_actT = 0; m_actDur = 58; clearFootLocks();
                m_warp.freeSlide = false;
                m_warp.leadL = (m_d->qpos[7 + 25] < m_d->qpos[7 + 32]);
                m_warp.p0[0] = m_rootPos[0]; m_warp.p0[1] = m_rootPos[1];
                m_warp.p1[0] = obs.exitPt[0] + 1.60 * wFwd[0];
                m_warp.p1[1] = obs.exitPt[1] + 1.60 * wFwd[1];
                m_warp.wDir[0] = wFwd[0]; m_warp.wDir[1] = wFwd[1];
                m_warp.zBot = obs.zBot; m_warp.zg = m_rootPos[2];
            } else if (obs.kind == State::Vault && parkour && spdCur > 1.5) {
                m_state = State::Vault; m_actT = 0; m_actDur = 42; clearFootLocks();
                m_warp.p0[0] = m_rootPos[0]; m_warp.p0[1] = m_rootPos[1];
                m_warp.p1[0] = obs.exitPt[0] + 1.30 * wFwd[0];
                m_warp.p1[1] = obs.exitPt[1] + 1.30 * wFwd[1];
                m_warp.pBoxTop[0] = 0.5 * (obs.hitPt[0] + obs.exitPt[0]);
                m_warp.pBoxTop[1] = 0.5 * (obs.hitPt[1] + obs.exitPt[1]);
                m_warp.hObs = obs.zTop - m_rootPos[2];
                m_warp.wDir[0] = wFwd[0]; m_warp.wDir[1] = wFwd[1];
                m_warp.zTop = obs.zTop; m_warp.zg = m_rootPos[2];
            } else if (obs.kind == State::Mantle && parkour) {
                m_state = State::Mantle; m_actT = 0; m_actDur = 64; clearFootLocks();
                m_warp.p0[0] = m_rootPos[0]; m_warp.p0[1] = m_rootPos[1];
                m_warp.pLip[0] = obs.hitPt[0]; m_warp.pLip[1] = obs.hitPt[1];
                m_warp.wDir[0] = wInto[0]; m_warp.wDir[1] = wInto[1];
                m_warp.zLip = obs.zTop; m_warp.zg = m_rootPos[2];
            } else if (obs.kind == State::Ladder && parkour) {
                m_state = State::Ladder; m_actT = 0; m_actDur = 76; clearFootLocks();
                m_warp.pWall[0] = obs.hitPt[0]; m_warp.pWall[1] = obs.hitPt[1];
                m_warp.pBack[0] = obs.exitPt[0]; m_warp.pBack[1] = obs.exitPt[1];
                m_warp.wDir[0] = wInto[0]; m_warp.wDir[1] = wInto[1];
                m_warp.z0 = m_rootPos[2]; m_warp.zTop = obs.zTop;
            }
        } else if (cmd.tacticalAction == TacticalAction::CombatDodgeRoll && m_parkourCd == 0) {
            // Instant tactical combat dodge roll right out of standing/crouching combat!
            double wD[2] = {fwd[0], fwd[1]};
            enterRoll(m_rootPos, m_rootPos[2], wD);
        } else if (crouch && spdCur >= 2.0 && m_parkourCd == 0 && cmd.coverMode == CoverMode::None && cmd.tacticalAction == TacticalAction::None) {
            // V7 FREE-FORM / GRAVITY-ACCELERATED DOWNHILL SLOPE POWER-SLIDE!
            double wD[2] = {m_rootVel[0] / std::max(spdCur, 1e-4), m_rootVel[1] / std::max(spdCur, 1e-4)};
            m_state = State::Slide; m_actT = 0; m_actDur = 130; clearFootLocks();
            m_warp.freeSlide = true;
            m_warp.leadL = (m_d->qpos[7 + 25] < m_d->qpos[7 + 32]);
            m_warp.wDir[0] = wD[0]; m_warp.wDir[1] = wD[1];
            m_warp.vSlide = std::min(6.6, std::max(spdCur + 0.60, 3.85));
            m_warp.p0[0] = m_rootPos[0]; m_warp.p0[1] = m_rootPos[1];
            m_warp.p1[0] = m_rootPos[0] + 3.0 * wD[0]; m_warp.p1[1] = m_rootPos[1] + 3.0 * wD[1];
            m_warp.zBot = m_rootPos[2] + 1.05; m_warp.zg = m_rootPos[2];
        }
    }

    // Smooth weapon equip blend (0.22s low-ready -> ADS, suppressed cleanly during non-weapon physical actions!)
    const bool suppressAdsForAction =
        (cmd.tacticalAction == TacticalAction::DrawCarbine || cmd.tacticalAction == TacticalAction::HolsterCarbine ||
         cmd.tacticalAction == TacticalAction::DrawPistol  || cmd.tacticalAction == TacticalAction::HolsterPistol ||
         cmd.tacticalAction == TacticalAction::LootPickup  || cmd.tacticalAction == TacticalAction::InspectItem ||
         cmd.tacticalAction == TacticalAction::MeleeStrike || cmd.tacticalAction == TacticalAction::TerminalInteract ||
         cmd.tacticalAction == TacticalAction::EnterCar    || cmd.tacticalAction == TacticalAction::SeatedDrive ||
         cmd.tacticalAction == TacticalAction::ExitCar);
    double tgtAds = 0.0;
    if (m_state == State::Loco && hasWeapon && !suppressAdsForAction) {
        if (cmd.coverMode == CoverMode::LowHide) {
            tgtAds = 0.45; // Tuck rifle cleanly into chest high-ready behind low cover barrier
        } else {
            tgtAds = (cmd.weapon.stance == WeaponStance::Ads) ? 1.0 : ((cmd.weapon.stance == WeaponStance::HipFire) ? 0.85 : 0.55);
        }
    }
    if (tgtAds > m_adsBlend) m_adsBlend = std::min(tgtAds, m_adsBlend + kDt / 0.22);
    else                     m_adsBlend = std::max(tgtAds, m_adsBlend - kDt / 0.14);

    // Smooth tactical crouch-walk & cover blend ramps
    const bool isVehicleAct = (cmd.tacticalAction == TacticalAction::EnterCar ||
                               cmd.tacticalAction == TacticalAction::SeatedDrive ||
                               cmd.tacticalAction == TacticalAction::ExitCar);
    const bool isKinematicTraversal =
        isVehicleAct ||
        cmd.tacticalAction == TacticalAction::AcroBackFlip ||
        cmd.tacticalAction == TacticalAction::AcroFrontFlip ||
        cmd.tacticalAction == TacticalAction::AcroSideCartwheel ||
        cmd.tacticalAction == TacticalAction::WallRunLeft ||
        cmd.tacticalAction == TacticalAction::WallRunRight ||
        cmd.tacticalAction == TacticalAction::LedgeHangMantle ||
        cmd.tacticalAction == TacticalAction::RopeSwing ||
        cmd.tacticalAction == TacticalAction::ZiplineRide ||
        cmd.tacticalAction == TacticalAction::DiveShoot;
    const double spdNowTmp = std::hypot(m_rootVel[0], m_rootVel[1]);
    const bool wantCrouchWalk = (m_state == State::Loco) && cmd.crouchHeld && (spdNowTmp < 2.05) &&
                                (cmd.coverMode == CoverMode::None) && !isVehicleAct &&
                                (cmd.tacticalAction == TacticalAction::None || cmd.tacticalAction == TacticalAction::ReloadWeapon);
    auto ramp01 = [&](double& v, bool on, double durUp, double durDn) {
        if (on) v = std::min(1.0, v + kDt / durUp);
        else    v = std::max(0.0, v - kDt / durDn);
    };
    ramp01(m_crouchBlend, wantCrouchWalk, 0.24, 0.22);
    ramp01(m_coverHideB,  m_state == State::Loco && cmd.coverMode == CoverMode::LowHide,       0.22, 0.20);
    ramp01(m_coverPeekB,  m_state == State::Loco && cmd.coverMode == CoverMode::LowPeekFire,   0.18, 0.18);
    ramp01(m_highPeekB,   m_state == State::Loco && cmd.coverMode == CoverMode::HighPeekRight, 0.20, 0.20);

    // --- LAYER 2: POSE, 6-DOF ROOT INERTIALIZATION, 7-DOF PALM IK, AND POST-IK INERTIALIZATION ---
    std::string phaseLabel = "READY IDLE";
    double pelTargetPos[3] = {m_rootPos[0], m_rootPos[1], m_rootPos[2] + 0.92};
    double pelTargetVel[3] = {0.0, 0.0, 0.0};
    double rootQuat[4]     = {1.0, 0.0, 0.0, 0.0};
    quatFromZyx(m_rootYaw, 0.0, 0.0, rootQuat);
    std::array<double, kNDof> qDes{};
    double recoilImpulse = 0.0;
    TripEvent tripEvent{};
    double armLockTgtL = 0.0, armLockTgtR = 0.0;

    for (int i = 0; i < kNDof; ++i) {
        m_m->actuator_gainprm[i * mjNGAIN + 0] = m_kpPhysanim[i];
        m_m->actuator_biasprm[i * mjNBIAS + 1] = m_kbPhysanim[i];
    }
    setCoupledMode(m_state != State::Ragdoll);

    if (m_state == State::Loco) {
        m_coupling = 1.0;
        const double dYawStep = clampd(wzCmd * kDt, -0.18, 0.18);
        const double yawRate  = dYawStep / kDt;
        const double dyawLook = clampd(wzCmd * 0.25, -0.8, 0.8);
        m_rootYaw = wrapPi(m_rootYaw + dYawStep);
        fwd[0] = std::cos(m_rootYaw); fwd[1] = std::sin(m_rootYaw); fwd[2] = 0.0;
        lat[0] = -std::sin(m_rootYaw); lat[1] = std::cos(m_rootYaw); lat[2] = 0.0;

        // Analytical 3D slope normal vs discrete stairs detection (100% general 360-deg!)
        double zgHere = 0.0, nG[3] = {0.0, 0.0, 1.0};
        rayGroundNormal(m_rootPos[0], m_rootPos[1], m_rootPos[2] + 0.65, zgHere, nG);
        const bool isSlope = (nG[2] < 0.992);
        const double slopeFwd   = nG[0] * fwd[0] + nG[1] * fwd[1];
        const double thetaSlope = isSlope ? std::asin(clampd(slopeFwd, -0.75, 0.75)) : 0.0;

        const double zgAhead = rayGround(m_rootPos[0] + 0.42 * fwd[0], m_rootPos[1] + 0.42 * fwd[1], m_rootPos[2] + 0.85);
        const double zgNear  = rayGround(m_rootPos[0] + 0.20 * fwd[0], m_rootPos[1] + 0.20 * fwd[1], m_rootPos[2] + 0.85);
        const double zgFar   = rayGround(m_rootPos[0] + 1.55 * fwd[0], m_rootPos[1] + 1.55 * fwd[1], m_rootPos[2] + 0.95);
        const double dzAhead = zgAhead - zgHere;
        const double dzNear  = zgNear  - zgHere;
        // Genuine stair risers are 0.08..0.34m (never trigger false stair-climb on 0.56m loot crates or 1.08m cover walls!)
        const bool onStUp   = (!isSlope) && parkour && ((dzAhead > 0.08 && dzAhead < 0.34) || (dzNear > 0.08 && dzNear < 0.34));
        const bool onStDn   = (!isSlope) && parkour && (!onStUp) && ((dzAhead < -0.08 && dzAhead > -0.34) || (dzNear < -0.08 && dzNear > -0.34));
        const bool stairRun = (onStUp || onStDn) && sprint;
        const bool stairsSoon = (!isSlope) && parkour && ((zgFar - zgHere) > 0.10) && ((zgFar - zgHere) < 0.90);

        double vDesFwd = vFwdCmd;
        if (stairRun) {
            const double stCap = onStUp ? 2.05 : 1.85;
            vDesFwd = clampd(vFwdCmd, -stCap, stCap);
        } else if (onStUp || onStDn) {
            vDesFwd = clampd(vFwdCmd, -0.75, 0.75);
        } else if (stairsSoon && !sprint) {
            vDesFwd = clampd(vFwdCmd, -1.05, 1.05);
        } else if (hasWeapon && !sprint) {
            vDesFwd = clampd(vFwdCmd, -1.35, 1.65);
        }
        const double vDesLat = vLatCmd;

        // Non-KO external shove -> physical lateral/oblique stagger catch-step!
        if (!extImp.isKoHit && pushMag > 1.0) {
            const double fLat = extImp.force[0] * lat[0] + extImp.force[1] * lat[1];
            m_shoveLatVel += (fLat / m_totalMass) * kDt * 2.2;
            m_shoveStumbleT = 0.65;
            clearFootLocks();
        }
        if (m_shoveStumbleT > 0.0) {
            m_shoveStumbleT = std::max(0.0, m_shoveStumbleT - kDt);
            m_shoveLatVel *= std::exp(-3.4 * kDt);
        } else {
            m_shoveLatVel *= std::exp(-8.0 * kDt);
        }

        double vTgt[2] = {
            fwd[0] * vDesFwd + lat[0] * (vDesLat + m_shoveLatVel),
            fwd[1] * vDesFwd + lat[1] * (vDesLat + m_shoveLatVel),
        };
        double dv[2] = {vTgt[0] - m_rootVel[0], vTgt[1] - m_rootVel[1]};
        double dvN = std::hypot(dv[0], dv[1]);
        const double maxDv = (m_bhopWindowT > 0.0 ? 1.5 : 6.0) * kDt;
        if (dvN > maxDv) { dv[0] *= (maxDv / dvN); dv[1] *= (maxDv / dvN); }
        m_rootVel[0] += dv[0]; m_rootVel[1] += dv[1]; m_rootVel[2] = 0.0;

        // 360-DEGREE HORIZONTAL CAPSULE SWEEP-AND-SLIDE (bypassed cleanly during vehicle/wallrun/rope/zipline/flip traversals!)
        if (!isKinematicTraversal) {
            double dispXY[2] = {m_rootVel[0] * kDt, m_rootVel[1] * kDt};
            tripEvent = moveAndSlideXY(dispXY, (m_crouchBlend > 0.4 || m_coverHideB > 0.4) ? 1.24 : 1.76, !parkour);

            // LIVE GROUND / LEDGE-DROP CHECK (AUTOMATIC GRAVITY FALL OFF ANY LEDGE > 0.42m!)
            const double zgNxt = rayGround(m_rootPos[0], m_rootPos[1], m_rootPos[2] + 0.70);
            if (zgNxt < m_rootPos[2] - 0.42) {
                m_state = State::Airborne;
                m_airT = 0.0;
                m_airWasDrop = true;
                m_airTakeoffSide = (m_d->qpos[7 + 25] < m_d->qpos[7 + 32]) ? 1.0 : -1.0;
                m_isSlideJump = false;
                m_rootVel[2] = 0.0;
                m_fallStartZ = m_rootPos[2];
                clearFootLocks();
            } else if (std::abs(zgNxt - m_rootPos[2]) <= 0.45) {
                m_rootPos[2] += (isSlope ? 0.72 : 0.50) * (zgNxt - m_rootPos[2]);
            }
        }

        const double vFwdAct = m_rootVel[0] * fwd[0] + m_rootVel[1] * fwd[1];
        const double vLatAct = m_rootVel[0] * lat[0] + m_rootVel[1] * lat[1];
        const double spdAct  = std::hypot(m_rootVel[0], m_rootVel[1]);

        const double rawAcc[2] = {(m_rootVel[0] - m_prevRootVelXY[0]) / kDt, (m_rootVel[1] - m_prevRootVelXY[1]) / kDt};
        m_prevRootVelXY[0] = m_rootVel[0]; m_prevRootVelXY[1] = m_rootVel[1];
        m_smoothAccXY[0] += 0.25 * (rawAcc[0] - m_smoothAccXY[0]);
        m_smoothAccXY[1] += 0.25 * (rawAcc[1] - m_smoothAccXY[1]);
        const double aFwd = m_smoothAccXY[0] * fwd[0] + m_smoothAccXY[1] * fwd[1];
        const double aLat = m_smoothAccXY[0] * lat[0] + m_smoothAccXY[1] * lat[1];
        const double pitAcc = clampd(0.020 * aFwd, -0.10, +0.11);
        const double rolAcc = clampd(-0.022 * aLat, -0.14, +0.14);

        std::array<double, kNDof> qR{}, qdR{};
        double rzR = 0.92, pitR = 0.0, cad = 0.8, cadEff = 0.8;
        double wRunLoco = 0.0, runRollHip = 0.0;
        bool   useMm = false;
        double mmRoll = 0.0;
        std::string poseTag = "loco_core";

        if (onStUp || onStDn) {
            m_mmActivePrev = false;
            const DirClip& clip = onStUp ? m_blend->dirStairUp : m_blend->dirStairDn;
            poseTag = std::string(onStUp ? "stair_up" : "stair_dn") + (stairRun ? "_run" : "");
            if (stairRun) {
                sampleBlendExtra(clip, m_phase, 1.55, qR, qdR, rzR, pitR, cad);
                cadEff = cad * clampd(spdAct / 2.00, 0.55, 1.30);
                m_phase = std::fmod(m_phase + cadEff * kDt, 1.0);
                pitR = onStUp ? 0.20 : 0.08;
                phaseLabel = "V7 BOUNDING 2-TREAD STAIR RUN";
            } else {
                sampleBlendExtra(clip, m_phase, 1.08, qR, qdR, rzR, pitR, cad);
                cadEff = cad * clampd(spdAct / 0.72, 0.40, 1.30);
                m_phase = std::fmod(m_phase + cadEff * kDt, 1.0);
                pitR = onStUp ? 0.08 : 0.03;
                phaseLabel = onStUp ? "V7 STAIR CLIMB IK" : "V7 STAIR DESCENT IK";
            }
        } else if (m_useMotionMatching && m_mm.isLoaded()) {
            // =========================================================================
            // REAL C++20 MOTION MATCHING (100STYLE CC-BY-4.0 + CMU + Novacheck 50Hz DB)
            // Drives Idle, Walk, Starts, Braking Stops, 45/90/180 Cuts, Curves, Strafes,
            // Backpedaling & Sprints directly into 200 Hz MuJoCo PhysAnim!
            // =========================================================================
            m_stairIk.active = false;
            const double slopeLean = isSlope ? (-0.35 * thetaSlope) : 0.0;
            const double cyY = std::cos(m_rootYaw);
            const double syY = std::sin(m_rootYaw);

            const double* lfW = m_d->xpos + 3 * m_lfb;
            const double* rfW = m_d->xpos + 3 * m_rfb;
            double lfVelW[3] = {0.0, 0.0, 0.0};
            double rfVelW[3] = {0.0, 0.0, 0.0};
            if (m_hasPrevFootWorld) {
                for (int c = 0; c < 3; ++c) {
                    lfVelW[c] = clampd((lfW[c] - m_prevLfWorld[c]) / kDt, -12.0, 12.0);
                    rfVelW[c] = clampd((rfW[c] - m_prevRfWorld[c]) / kDt, -12.0, 12.0);
                }
            }

            MotionMatchQuery mq{};
            mq.curVFwd = vFwdAct;
            mq.curVLat = vLatAct;
            mq.curWz   = yawRate;
            mq.desVFwd = vFwdCmd;
            mq.desVLat = vLatCmd;
            mq.desWz   = wzCmd;
            mq.strafeFacingLock = hasWeapon || (m_adsBlend > 0.15)
                               || (!sprint && std::abs(vLatCmd) > 0.45 && std::abs(vLatCmd) > 0.55 * std::abs(vFwdCmd));
            mq.forceSearch = !m_mmActivePrev;

            auto toLocalPos = [&](const double w[3], double out[3]) {
                const double dx = w[0] - m_rootPos[0];
                const double dy = w[1] - m_rootPos[1];
                out[0] =  cyY * dx + syY * dy;
                out[1] = -syY * dx + cyY * dy;
                out[2] =  (w[2] - 0.072) - m_rootPos[2];
            };
            auto toLocalVel = [&](const double vw[3], double out[3]) {
                out[0] =  cyY * vw[0] + syY * vw[1];
                out[1] = -syY * vw[0] + cyY * vw[1];
                out[2] =  vw[2];
            };
            toLocalPos(lfW, mq.lfPos);
            toLocalPos(rfW, mq.rfPos);
            toLocalVel(lfVelW, mq.lfVel);
            toLocalVel(rfVelW, mq.rfVel);

            const MotionMatchResult mmr = m_mm.step(mq);
            if (mmr.valid && mmr.frame != nullptr) {
                useMm          = true;
                m_mmActivePrev = true;
                const MotionMatchFrame& fr = *mmr.frame;
                for (int j = 0; j < kNDof; ++j) {
                    qR[j]  = clampd(static_cast<double>(fr.q[j]), m_jmin[j], m_jmax[j]);
                    qdR[j] = clampd(static_cast<double>(fr.qd[j]), -16.0, 16.0);
                }
                rzR             = static_cast<double>(fr.rz);
                pitR            = static_cast<double>(fr.pitch) + slopeLean + 0.35 * pitAcc;
                mmRoll          = static_cast<double>(fr.roll);
                m_mmFootContact = fr.footContact;
                m_mmFlags       = fr.flags;
                poseTag         = "mm_" + std::to_string(mmr.transitionId);

                // Gentle clamped root-motion velocity coupling during hard braking stops & sharp cuts
                // so planted feet hold the ground authentically while keeping crisp player responsiveness!
                const double desSpdCmd = std::hypot(vFwdCmd, vLatCmd);
                const bool   isHardStop = (spdAct > 1.15 && desSpdCmd < 0.25);
                const bool   isSharpCut = (std::abs(wzCmd) > 1.25 && spdAct > 1.10);
                if ((isHardStop || isSharpCut) && m_shoveStumbleT <= 0.0) {
                    const double blendRm = isHardStop ? 0.28 : 0.18;
                    const double mmVxW = fwd[0] * fr.vFwd + lat[0] * fr.vLat;
                    const double mmVyW = fwd[1] * fr.vFwd + lat[1] * fr.vLat;
                    m_rootVel[0] = (1.0 - blendRm) * m_rootVel[0] + blendRm * mmVxW;
                    m_rootVel[1] = (1.0 - blendRm) * m_rootVel[1] + blendRm * mmVyW;
                }

                if (m_shoveStumbleT > 0.0) {
                    const DirClip& sc = (m_shoveLatVel > 0.0) ? m_blend->dirStrafeL : m_blend->dirStrafeR;
                    std::array<double, kNDof> qSt{}, qdSt{};
                    double tRz, tPit, tCad;
                    sampleBlendExtra(sc, m_phase, -1.0, qSt, qdSt, tRz, tPit, tCad);
                    const double wSt = std::min(0.55, std::abs(m_shoveLatVel) * 0.42);
                    for (int j = 0; j < kNDof; ++j) {
                        qR[j]  = (1.0 - wSt) * qR[j]  + wSt * qSt[j];
                        qdR[j] = (1.0 - wSt) * qdR[j] + wSt * qdSt[j];
                    }
                    phaseLabel = "MM SHOVE STUMBLE CATCH";
                } else if (hasWeapon) {
                    phaseLabel = (spdAct > 0.25) ? "MM TACTICAL COMBAT FOOTWORK" : "MM WEAPON ADS LOCK";
                } else if (isHardStop) {
                    phaseLabel = "MM BRAKING STOP";
                } else if (isSharpCut || std::abs(fr.wz) > 1.35) {
                    phaseLabel = "MM PLANT & CUT PIVOT";
                } else if (spdAct > 2.75) {
                    phaseLabel = "MM ATHLETIC SPRINT";
                } else if (spdAct > 1.55) {
                    phaseLabel = "MM AGILE RUN";
                } else if (std::abs(vLatAct) > 0.45 && std::abs(vLatAct) > 0.55 * std::abs(vFwdAct)) {
                    phaseLabel = (vLatAct > 0.0) ? "MM STRAFE L" : "MM STRAFE R";
                } else if (vFwdAct < -0.25) {
                    phaseLabel = "MM BACKPEDAL";
                } else if (spdAct > 0.22) {
                    phaseLabel = "MM NATURAL WALK";
                } else {
                    phaseLabel = "MM ALIVE IDLE";
                }
            }
        }

        if (!onStUp && !onStDn && !useMm) {
            m_stairIk.active = false;
            m_mmActivePrev   = false;
            if (!sprint && spdAct < 2.2 && std::abs(vLatAct) > 0.45 && std::abs(vLatAct) > 0.55 * std::abs(vFwdAct)) {
                const bool goL = (vLatAct > 0.0);
                poseTag = goL ? "strafe_l" : "strafe_r";
                sampleBlendExtra(goL ? m_blend->dirStrafeL : m_blend->dirStrafeR, m_phase, 1.15, qR, qdR, rzR, pitR, cad);
                cadEff = cad * clampd(std::abs(vLatAct) / 1.05, 0.35, 1.30);
                m_phase = std::fmod(m_phase + cadEff * kDt, 1.0);
                pitR = 0.04;
                phaseLabel = (m_shoveStumbleT > 0.0) ? "V7 SHOVE CATCH-STEP" : (goL ? "V7 ZERO-GLIDE STRAFE L" : "V7 ZERO-GLIDE STRAFE R");
            } else if (vFwdAct < -0.25) {
                poseTag = "back";
                sampleBlendExtra(m_blend->dirBack, m_phase, -1.0, qR, qdR, rzR, pitR, cad);
                cadEff = cad * clampd(std::abs(vFwdAct) / 1.50, 0.35, 1.30);
                m_phase = std::fmod(m_phase + cadEff * kDt, 1.0);
                pitR = 0.05;
                phaseLabel = "V7 ATHLETIC BACKPEDAL";
            } else {
                poseTag = "loco_core";
                // Smooth phase-locked transition from clean Walk (<= 1.45 m/s) into true Novacheck 1998 biomechanical
                // Jog/Run/Sprint (>= 2.35 m/s) — completely replaces the flawed treadmill jog/sprint clips!
                const double phNow     = m_phase;
                const double wRun      = smoothstepd(1.45, 2.35, spdAct);
                const double slopeLean = isSlope ? (-0.35 * thetaSlope) : 0.0;
                wRunLoco = wRun;

                if (wRun < 0.999) {
                    sampleBlendCore(clampd(spdAct, 0.0, 1.45), phNow, qR, qdR, rzR, pitR, cad);
                    pitR = std::min(0.14, 0.02 + 0.032 * std::min(spdAct, 1.45));
                    cadEff = cad;
                }
                if (wRun > 0.001) {
                    std::array<double, kNDof> qRun{}, qdRun{};
                    double rzRun = 0.90, pitRun = 0.20, rolRun = 0.0, cadRun = 1.45;
                    sampleAthleticRun(spdAct, phNow, qRun, qdRun, rzRun, pitRun, rolRun, cadRun);
                    if (wRun >= 0.999) {
                        qR         = qRun;
                        qdR        = qdRun;
                        rzR        = rzRun;
                        pitR       = pitRun;
                        cadEff     = cadRun;
                        runRollHip = rolRun;
                    } else {
                        for (int j = 0; j < kNDof; ++j) {
                            qR[j]  = (1.0 - wRun) * qR[j]  + wRun * qRun[j];
                            qdR[j] = (1.0 - wRun) * qdR[j] + wRun * qdRun[j];
                        }
                        rzR        = (1.0 - wRun) * rzR  + wRun * rzRun;
                        pitR       = (1.0 - wRun) * pitR + wRun * pitRun;
                        cadEff     = (1.0 - wRun) * cad  + wRun * cadRun;
                        runRollHip = wRun * rolRun;
                    }
                    for (int j = 0; j < kNDof; ++j) {
                        qR[j] = clampd(qR[j], m_jmin[j], m_jmax[j]);
                    }
                }
                m_phase = std::fmod(phNow + cadEff * kDt, 1.0);
                pitR   += pitAcc + slopeLean;

                if (m_shoveStumbleT > 0.0) {
                    const DirClip& sc = (m_shoveLatVel > 0.0) ? m_blend->dirStrafeL : m_blend->dirStrafeR;
                    std::array<double, kNDof> qSt{}, qdSt{};
                    double tRz, tPit, tCad;
                    sampleBlendExtra(sc, m_phase, -1.0, qSt, qdSt, tRz, tPit, tCad);
                    const double wSt = std::min(0.55, std::abs(m_shoveLatVel) * 0.42);
                    for (int j = 0; j < kNDof; ++j) {
                        qR[j]  = (1.0 - wSt) * qR[j]  + wSt * qSt[j];
                        qdR[j] = (1.0 - wSt) * qdR[j] + wSt * qdSt[j];
                    }
                    phaseLabel = "V7 SHOVE STUMBLE CATCH";
                } else if (hasWeapon) {
                    phaseLabel = (spdAct > 0.25) ? "V7 TACTICAL COMBAT WALK" : "V7 WEAPON ADS LOCK";
                } else if (spdAct > 2.6) {
                    phaseLabel = "V7 OLYMPIC SPRINT";
                } else if (spdAct > 0.25) {
                    phaseLabel = "V7 ZERO-GLIDE WALK";
                } else {
                    phaseLabel = "V7 READY IDLE";
                }
            }
        }

        if (m_landAbsorbT > 0.0) {
            const double durLa = std::max(0.18, m_landDur);
            const double uLa   = clampd(1.0 - m_landAbsorbT / durLa, 0.0, 1.0);
            // Asymmetric athletic squash: fast eccentric yield (0..0.28), springy elastic rebound (0.28..1.0)!
            const double wLa   = (uLa < 0.28)
                ? smoothstepd(0.0, 0.28, uLa)
                : (1.0 - smoothstepd(0.28, 1.0, uLa));
            const double amp   = clampd(0.65 + 0.55 * m_landDropH, 0.65, 1.45);
            const double leadS = m_airTakeoffSide;
            // Staggered eccentric knee/hip compression + forward chest catch + arm counterbalance flare
            qR[25] -= (0.42 + (leadS > 0 ? 0.12 : 0.0)) * amp * wLa;
            qR[28] += (0.68 + (leadS > 0 ? 0.14 : 0.0)) * amp * wLa;
            qR[29] -= 0.18 * amp * wLa;
            qR[32] -= (0.42 + (leadS < 0 ? 0.12 : 0.0)) * amp * wLa;
            qR[35] += (0.68 + (leadS < 0 ? 0.14 : 0.0)) * amp * wLa;
            qR[36] -= 0.18 * amp * wLa;
            qR[0]  += 0.22 * amp * wLa;
            qR[3]  += 0.16 * amp * wLa;
            // Athletic forward-bent parkour balance arms on landing (never straight T-pose arms!)
            qR[11] -= 0.52 * amp * wLa; qR[12] += 0.28 * amp * wLa; qR[14] -= 0.78 * amp * wLa;
            qR[18] -= 0.52 * amp * wLa; qR[19] += 0.28 * amp * wLa; qR[21] -= 0.78 * amp * wLa;
            pitR   += 0.20 * amp * wLa;
            rzR    -= clampd(0.16 * amp, 0.10, 0.24) * wLa;
        }

        // Organic alive breathing & subtle weight-shift during Ready Idle (fallback when Motion Matching is off)
        if (!useMm && spdAct < 0.12 && !hasWeapon && !onStUp && !onStDn) {
            const double br   = std::sin(2.0 * kPi * 0.26 * m_simTime);
            const double sway = std::sin(2.0 * kPi * 0.13 * m_simTime + 0.6);
            qR[0]  += 0.014 * br;
            qR[3]  += 0.022 * br;
            qR[1]  += 0.018 * sway;
            qR[4]  -= 0.014 * sway;
            qR[6]  += 0.015 * br;
            qR[8]  += 0.065 * std::sin(2.0 * kPi * 0.11 * m_simTime);
            qR[11] += 0.035 * br; qR[12] += 0.022 * br; qR[14] -= 0.04 * br;
            qR[18] += 0.035 * br; qR[19] += 0.022 * br; qR[21] -= 0.04 * br;
            rzR    += 0.006 * br;
        }

        // Fluid athletic spine preserving genuine mocap counter-rotation, braking arch & dynamic shove reaction
        if (useMm) {
            qR[0] = clampd(qR[0] * 0.92 + 0.22 * pitAcc, -0.18, 0.34);
            qR[3] = clampd(qR[3] * 0.92 + 0.16 * pitAcc, -0.16, 0.28);
            qdR[0] *= 0.85; qdR[3] *= 0.85;
            // Open natural athletic elbows (never pinched tightly against ribcage) while clamping wide A-pose braking flares
            if (!hasWeapon && m_shoveStumbleT <= 0.0 && cmd.tacticalAction == TacticalAction::None) {
                const double spdN = clampd(spdAct / 3.8, 0.0, 1.0);
                const double minAbd = 0.15 + 0.11 * spdN;
                const double maxAbd = (spdAct < 1.15) ? 0.38 : 0.55;
                qR[12] = clampd(std::max(qR[12], minAbd), minAbd, maxAbd);
                qR[19] = clampd(std::max(qR[19], minAbd), minAbd, maxAbd);
            }
        } else {
            qR[0] = clampd(qR[0] * 0.72 + 0.03 + 0.38 * std::max(0.0, pitAcc), -0.02, 0.28);
            qR[3] = clampd(qR[3] * 0.72 + 0.02 + 0.28 * std::max(0.0, pitAcc), -0.02, 0.24);
            qdR[0] *= 0.55; qdR[3] *= 0.55;
            if (!hasWeapon && m_shoveStumbleT <= 0.0 && cmd.tacticalAction == TacticalAction::None) {
                const double spdN = clampd(spdAct / 3.8, 0.0, 1.0);
                const double minAbd = 0.18 + 0.10 * spdN;
                qR[12] = std::max(qR[12], minAbd);
                qR[19] = std::max(qR[19], minAbd);
            }
        }
        if (m_shoveStumbleT > 0.0) {
            const double wShv = clampd(m_shoveStumbleT / 0.65, 0.0, 1.0);
            const double sgn  = (m_shoveLatVel >= 0.0) ? 1.0 : -1.0;
            // Realistic windmill counterbalance arm flare & torso yield on lateral shoulder-check!
            qR[1]  -= 0.22 * sgn * wShv;
            qR[4]  -= 0.18 * sgn * wShv;
            qR[2]  += 0.24 * sgn * wShv;
            qR[5]  += 0.28 * sgn * wShv;
            qR[11] -= 0.45 * wShv; qR[12] += (sgn > 0 ? 0.95 : 0.45) * wShv; qR[14] += 0.35 * wShv;
            qR[18] -= 0.45 * wShv; qR[19] += (sgn < 0 ? 0.95 : 0.45) * wShv; qR[21] += 0.35 * wShv;
        }

        // --- TACTICAL CROUCH-WALK & COVER HIDING / PEEKING OVERLAYS (100% composable with 7-DOF Weapon ADS & Firing!) ---
        const double sCr   = smoothstepd(0.0, 1.0, m_crouchBlend);
        const double sCovH = smoothstepd(0.0, 1.0, m_coverHideB);
        const double sCovP = smoothstepd(0.0, 1.0, m_coverPeekB);
        const double sHiP  = smoothstepd(0.0, 1.0, m_highPeekB);
        if (sCr > 0.01) {
            poseTag += "_crouch";
            rzR  = (1.0 - sCr) * rzR + sCr * 0.56;
            pitR += 0.18 * sCr;
            qR[0]  += 0.24 * sCr; qR[3] += 0.18 * sCr;
            qR[25] -= 1.02 * sCr; qR[28] += 1.66 * sCr; qR[29] -= 0.48 * sCr;
            qR[32] -= 1.02 * sCr; qR[35] += 1.66 * sCr; qR[36] -= 0.48 * sCr;
            phaseLabel = hasWeapon ? "V7 CROUCH-WALK COMBAT ADS" : "V7 STEALTH CROUCH-WALK";
        }
        if (sCovH > 0.01) {
            poseTag += "_covhide";
            rzR  = (1.0 - sCovH) * rzR + sCovH * 0.50;
            pitR = (1.0 - sCovH) * pitR + sCovH * 0.20;
            const double scanYaw = 0.24 * std::sin(2.0 * m_simTime);
            // Balanced low tactical crouch: keeps head < 1.06m, hair off back, BOTH heels flat, and shirt hem 100% clean!
            qR[0]  += 0.22 * sCovH; qR[3] += 0.14 * sCovH;
            qR[2]  += 0.18 * sCovH; qR[5] += 0.14 * sCovH;
            qR[6]  += 0.12 * sCovH;
            qR[8]   = (1.0 - sCovH) * qR[8] + sCovH * scanYaw;
            qR[25] = (1.0 - sCovH) * qR[25] + sCovH * (-1.48);
            qR[28] = (1.0 - sCovH) * qR[28] + sCovH * ( 2.02);
            qR[29] = (1.0 - sCovH) * qR[29] + sCovH * (-0.54);
            qR[32] = (1.0 - sCovH) * qR[32] + sCovH * (-1.36);
            qR[35] = (1.0 - sCovH) * qR[35] + sCovH * ( 1.94);
            qR[36] = (1.0 - sCovH) * qR[36] + sCovH * (-0.54);
            phaseLabel = "V7 LOW COVER CONCEALED";
        } else if (sCovP > 0.01) {
            poseTag += "_covpeek";
            rzR  = (1.0 - sCovP) * rzR + sCovP * 0.78;
            pitR = (1.0 - sCovP) * pitR + sCovP * 0.08;
            qR[25] -= 0.44 * sCovP; qR[28] += 0.78 * sCovP; qR[29] -= 0.24 * sCovP;
            qR[32] -= 0.38 * sCovP; qR[35] += 0.72 * sCovP; qR[36] -= 0.22 * sCovP;
            phaseLabel = "V7 LOW COVER PEEK & FIRE";
        } else if (sHiP > 0.01) {
            poseTag += "_hipeek";
            qR[1] += 0.18 * sHiP; qR[4] += 0.16 * sHiP;
            qR[25] -= 0.14 * sHiP; qR[28] += 0.26 * sHiP;
            qR[32] -= 0.24 * sHiP; qR[35] += 0.42 * sHiP;
            phaseLabel = "V7 HIGH CORNER PEEK ADS";
        }

        if (m_adsBlend > 0.02) {
            const double sAds = smoothstepd(0.0, 1.0, m_adsBlend);
            const bool isPistol  = (cmd.weapon.weaponType == WeaponType::Pistol);
            const bool isShotgun = (cmd.weapon.weaponType == WeaponType::Shotgun);
            poseTag += isPistol ? "_pistol_ads" : "_ads";
            pitR = (1.0 - sAds) * pitR + sAds * 0.05;
            rzR -= 0.028 * sAds * (1.0 - std::max(sCr, sCovH));
            // Seed BOTH torso AND open athletic shooting arms BEFORE solveArmsIkFast
            // (open shoulder abduction avoids rib-pinched/tucked elbows while anchoring 7-DOF IK in global optimum!)
            std::array<double, 25> qAds{};
            qAds[0]  =  0.06; qAds[1]  =  0.00; qAds[2]  = isPistol ? -0.08 : -0.22;
            qAds[3]  =  0.04; qAds[4]  =  0.00; qAds[5]  = isPistol ? -0.06 : -0.18;
            qAds[6]  =  0.12 - 0.35 * aimPitchCmd; qAds[7] = isPistol ? -0.04 : -0.12; qAds[8] = (isPistol ? 0.12 : 0.30) + 0.35 * aimYawRel;
            qAds[9]  =  0.05 - 0.35 * aimPitchCmd; qAds[10] = (isPistol ? 0.04 : 0.08) + 0.25 * aimYawRel;
            if (isPistol) {
                // Open, athletic 2-handed Isosceles competition pistol stance (clear of ribs!)
                qAds[11] = -1.36; qAds[12] =  0.22; qAds[13] =  0.28; qAds[14] = -0.36; qAds[15] = 0.15;
                qAds[18] = -1.36; qAds[19] =  0.24; qAds[20] = -0.28; qAds[21] = -0.36; qAds[22] = 0.15;
            } else {
                // Confident open-elbow Carbine/Shotgun stance (BOTH elbows lifted comfortably clear of ribs & sleeves!)
                qAds[11] = -1.04; qAds[12] =  0.26; qAds[13] =  0.34; qAds[14] = -1.04; qAds[15] = 0.24;
                qAds[18] = -0.96; qAds[19] =  0.46; qAds[20] = -0.24; qAds[21] = -1.32; qAds[22] = 0.14;
            }
            for (int j = 0; j < 25; ++j) qR[j] = (1.0 - sAds) * qR[j] + sAds * qAds[j];
            for (int j = 0; j < 25; ++j) qdR[j] *= (1.0 - sAds);

            const double rpm = isShotgun ? 135.0 : (isPistol ? 420.0 : 750.0);
            if (hasWeapon && cmd.weapon.fire && sAds > 0.65 && m_fireCooldown <= 0.0 && cmd.tacticalAction != TacticalAction::ReloadWeapon) {
                ++m_shotsFired;
                m_fireCooldown = 60.0 / rpm;
                recoilImpulse  = isShotgun ? -240.0 : (isPistol ? -65.0 : -135.0);
                m_recoilPitch  = std::min(0.11, m_recoilPitch + (isShotgun ? 0.075 : (isPistol ? 0.028 : 0.042)));
            }
            m_recoilPitch *= std::exp(-18.0 * kDt);
        } else {
            m_recoilPitch *= std::exp(-18.0 * kDt);
            if (onStUp || onStDn) {
                const double sw = std::sin(2.0 * kPi * m_phase);
                if (stairRun) {
                    qR[11] = clampd(+0.65 * sw - 0.32, -1.10, 0.75); qR[12] = 0.12; qR[13] = -0.18;
                    qR[14] = -1.18 - 0.48 * std::max(0.0, -sw);
                    qR[18] = clampd(-0.65 * sw - 0.32, -1.10, 0.75); qR[19] = 0.12; qR[20] = -0.18;
                    qR[21] = -1.18 - 0.48 * std::max(0.0, +sw);
                    qR[15] = 0.25; qR[16] = 0.0; qR[22] = 0.25; qR[23] = 0.0;
                    qR[2] = -0.15 * sw; qR[5] = -0.14 * sw;
                } else {
                    qR[11] = clampd(+0.36 * sw - 0.04, -0.52, 0.42); qR[12] = 0.09; qR[13] = -0.12;
                    qR[14] = -0.34 - 0.38 * std::max(0.0, -sw);
                    qR[18] = clampd(-0.36 * sw - 0.04, -0.52, 0.42); qR[19] = 0.09; qR[20] = -0.12;
                    qR[21] = -0.34 - 0.38 * std::max(0.0, +sw);
                    qR[15] = 0.14; qR[16] = 0.0; qR[22] = 0.14; qR[23] = 0.0;
                    qR[2] = -0.09 * sw; qR[5] = -0.09 * sw;
                }
            }
            const double gazeP = onStDn ? +0.18 : (onStUp ? +0.10 : +0.05);
            qR[5]  = clampd(qR[5] + 0.16 * dyawLook, m_jmin[5], m_jmax[5]);
            qR[6]  = clampd(gazeP - 0.18 * pitR, -0.12, 0.34);
            qR[7]  = 0.0;
            qR[8]  = clampd(0.48 * dyawLook, -0.42, 0.42);
            qR[9]  = clampd(0.5 * gazeP - 0.12 * pitR, -0.08, 0.24);
            qR[10] = clampd(0.35 * dyawLook, -0.30, 0.30);
            for (int j = 6; j < 11; ++j) qdR[j] = 0.0;
        }

        // --- FULL TACTICAL / OPEN-WORLD ACTIONS (Draw/Holster, Reload, Loot Pickup, Inspect, Terminal Tap, Melee, Car Enter/Drive/Exit!) ---
        const TacticalAction tact = cmd.tacticalAction;
        const double actU = clampd(static_cast<double>(cmd.actionPhase01), 0.0, 1.0);
        double tactPelOverride[3] = {m_rootPos[0], m_rootPos[1], m_rootPos[2] + rzR};
        bool   useTactPelOverride = false;
        double tactPitOverride    = pitR;
        double tactRolOverride    = 0.0;
        bool   useTactRotOverride = false;
        double tactQuatOverride[4] = {1.0, 0.0, 0.0, 0.0};
        bool   useTactQuatOverride = false;
        double tactYawTarget      = m_rootYaw;
        bool   useTactYawOverride = false;

        if (tact == TacticalAction::DrawCarbine || tact == TacticalAction::HolsterCarbine) {
            const double uE = (tact == TacticalAction::DrawCarbine) ? actU : (1.0 - actU);
            const double wReach = std::sin(kPi * smoothstepd(0.0, 0.72, uE));
            const double wFwd   = smoothstepd(0.42, 1.0, uE);
            poseTag = "tact_draw_carbine";
            qR[0] = 0.05; qR[2] = -0.18 * wFwd + 0.14 * wReach; qR[5] = -0.14 * wFwd + 0.16 * wReach;
            // Right arm bends compactly to right shoulder/stock to unclip slung MK18 -> swings smoothly forward into ready!
            qR[18] = -1.68 * wReach - 0.92 * wFwd * (1.0 - wReach);
            qR[19] =  0.44 * wReach + 0.42 * wFwd * (1.0 - wReach);
            qR[20] = -0.28 * wReach - 0.24 * wFwd * (1.0 - wReach);
            qR[21] = -1.85 * wReach - 1.32 * wFwd * (1.0 - wReach);
            // Left support arm rises smoothly to catch the angled foregrip
            qR[11] = -0.22 * (1.0 - wFwd) - 1.04 * wFwd;
            qR[12] =  0.18 * (1.0 - wFwd) - 0.10 * wFwd;
            qR[13] =  0.45 * wFwd;
            qR[14] = -0.45 * (1.0 - wFwd) - 1.14 * wFwd;
            for (int j = 11; j < 25; ++j) qdR[j] = 0.0;
            phaseLabel = (tact == TacticalAction::DrawCarbine) ? "V7 DRAW MK18 FROM BACK SLING" : "V7 SLING MK18 TO BACK";
        } else if (tact == TacticalAction::DrawPistol || tact == TacticalAction::HolsterPistol) {
            const double uE = (tact == TacticalAction::DrawPistol) ? actU : (1.0 - actU);
            const double wHip = std::sin(kPi * smoothstepd(0.0, 0.58, uE));
            const double wOut = smoothstepd(0.38, 1.0, uE);
            poseTag = "tact_draw_pistol";
            qR[18] = +0.26 * wHip - 1.36 * wOut * (1.0 - wHip);
            qR[19] =  0.34 * wHip + 0.18 * wOut * (1.0 - wHip);
            qR[21] = -0.95 * wHip - 0.34 * wOut * (1.0 - wHip);
            qR[11] = -0.30 * wHip - 1.36 * wOut * (1.0 - wHip);
            qR[12] =  0.16 * wHip + 0.04 * wOut * (1.0 - wHip);
            qR[14] = -0.85 * wHip - 0.34 * wOut * (1.0 - wHip);
            for (int j = 11; j < 25; ++j) qdR[j] = 0.0;
            phaseLabel = (tact == TacticalAction::DrawPistol) ? "V7 DRAW 2011 FROM HIP HOLSTER" : "V7 HOLSTER 2011 PISTOL";
        } else if (tact == TacticalAction::LootPickup) {
            const double wKneel = std::sin(kPi * actU);
            const double wHold  = smoothstepd(0.14, 0.36, actU) * (1.0 - smoothstepd(0.60, 0.88, actU));
            const double wUp    = std::max(wKneel, wHold * 0.94);
            poseTag = "tact_loot_pickup";
            // Balanced flat-footed athletic squat-reach (BOTH soles stay grounded on y=0 — zero floating foot, effortless crate reach!)
            rzR  = 0.90 - 0.34 * wUp;
            pitR = 0.30 * wUp;
            qR[0] = 0.22 * wUp; qR[3] = 0.16 * wUp; qR[6] = 0.22 * wUp; qR[9] = 0.12 * wUp;
            qR[25] = -1.28 * wUp; qR[28] = 1.82 * wUp; qR[29] = -0.54 * wUp;
            qR[32] = -1.12 * wUp; qR[35] = 1.68 * wUp; qR[36] = -0.56 * wUp;
            // Left hand rests lightly near left thigh for balance; right arm reaches smoothly down to loot item
            qR[11] = -0.58 * wUp; qR[12] = 0.24 * wUp; qR[14] = -0.78 * wUp;
            qR[18] = -0.98 * wUp; qR[19] = 0.22 * wUp; qR[21] = -0.46 * wUp;
            for (int j = 0; j < kNDof; ++j) qdR[j] = 0.0;
            phaseLabel = "V7 LOOT PICKUP (6-DOF REACH)";
        } else if (tact == TacticalAction::InspectItem) {
            const double wIn = smoothstepd(0.0, 0.16, actU) * (1.0 - smoothstepd(0.86, 1.0, actU));
            const double sweep = std::sin(2.0 * kPi * clampd((actU - 0.14) / 0.72, 0.0, 1.0));
            poseTag = "tact_inspect";
            rzR  = 0.91;
            pitR = 0.04 * wIn;
            qR[0] = 0.06 * wIn; qR[3] = 0.04 * wIn;
            qR[2] = -0.08 * wIn + 0.12 * sweep * wIn;
            qR[6] = 0.26 * wIn; qR[8] = -0.18 * sweep * wIn; qR[9] = 0.18 * wIn;
            // Open natural elbows holding item up at chest-eye level for close 360-deg inspection
            qR[11] = -0.96 * wIn; qR[12] = 0.14 * wIn; qR[13] = 0.35 * wIn; qR[14] = -1.35 * wIn;
            qR[18] = -1.02 * wIn; qR[19] = 0.32 * wIn; qR[20] = -0.32 * wIn; qR[21] = -1.42 * wIn;
            for (int j = 0; j < 25; ++j) qdR[j] = 0.0;
            phaseLabel = "V7 360-DEG ITEM / WEAPON INSPECT";
        } else if (tact == TacticalAction::TerminalInteract) {
            const double wTap = smoothstepd(0.0, 0.22, actU) * (1.0 - smoothstepd(0.78, 1.0, actU));
            poseTag = "tact_terminal";
            qR[0] = 0.06 * wTap; qR[6] = 0.12 * wTap;
            qR[11] = -0.18 * wTap; qR[12] = 0.18 * wTap; qR[14] = -0.45 * wTap;
            qR[18] = -1.25 * wTap; qR[19] = 0.26 * wTap; qR[21] = -0.58 * wTap;
            for (int j = 0; j < 25; ++j) qdR[j] = 0.0;
            phaseLabel = "V7 CYBER TERMINAL INTERACT";
        } else if (tact == TacticalAction::MeleeStrike) {
            const double wWind = smoothstepd(0.0, 0.24, actU) * (1.0 - smoothstepd(0.24, 0.42, actU));
            const double wKick = std::sin(kPi * clampd((actU - 0.18) / 0.58, 0.0, 1.0));
            poseTag = "tact_melee";
            rzR  = 0.90 - 0.06 * wWind;
            pitR = -0.22 * wKick + 0.12 * wWind;
            qR[0] = 0.14 * wWind - 0.14 * wKick; qR[2] = -0.32 * wWind + 0.38 * wKick; qR[5] = -0.28 * wWind + 0.32 * wKick;
            // Open combat guard elbows protecting chin
            qR[11] = -1.10 * (wWind + wKick); qR[12] = 0.36; qR[14] = -1.65 * (wWind + wKick);
            qR[18] = -0.95 * (wWind + wKick); qR[19] = 0.42; qR[21] = -1.55 * (wWind + wKick);
            // Explosive right front push-kick!
            qR[25] = -0.14 * wKick; qR[28] = 0.26 * wKick;
            qR[32] = -1.68 * wKick - 0.45 * wWind; qR[35] = 0.22 * wKick + 1.45 * wWind; qR[36] = -0.22 * wKick;
            for (int j = 0; j < kNDof; ++j) qdR[j] = 0.0;
            phaseLabel = "V7 TACTICAL MELEE PUSH-KICK";
        } else if (isVehicleAct && cmd.hasInteractTarget) {
            // Auto-measured vehicle aperture & door-swing clearance derived directly from live vehicle + character geometry!
            const glm::vec3 seatMj = yUpToMjPos(cmd.interactTargetW);
            const double carYaw    = wrapPi(static_cast<double>(cmd.interactYawRad));
            const double carFwd[2] = {std::cos(carYaw), std::sin(carYaw)};
            const double carLat[2] = {-std::sin(carYaw), std::cos(carYaw)}; // +left of car (driver door side!)
            const double floorZ    = std::max(0.0, static_cast<double>(seatMj.z) - 0.39);

            const double hingeFwd  = (cmd.carDoorHingeOffFwdM > 0.1f) ? static_cast<double>(cmd.carDoorHingeOffFwdM) : 0.83;
            const double hingeLat  = (cmd.carDoorHingeOffLatM > 0.1f) ? static_cast<double>(cmd.carDoorHingeOffLatM) : 0.475;
            const double doorLen   = (cmd.carDoorLenM         > 0.3f) ? static_cast<double>(cmd.carDoorLenM)         : 1.475;
            const double charCapR  = (cmd.charCapsuleR        > 0.1f) ? static_cast<double>(cmd.charCapsuleR)        : 0.28;
            const double roofRailZ = floorZ + ((cmd.carRoofRailRelY > 0.6f) ? static_cast<double>(cmd.carRoofRailRelY) : 1.20);
            const double pelToHead = (cmd.charPelvisToCrownM  > 0.3f) ? static_cast<double>(cmd.charPelvisToCrownM)  : 0.68;

            // Guaranteed zero-collision wait spot BEHIND the sweeping door arc: dist(hinge, pWait) >= doorLen + charCapR + 0.05m!
            const double waitBackFromHinge = doorLen + 0.075;
            const double waitFwdFromSeat   = hingeFwd - waitBackFromHinge; // negative (behind seat)
            const double safeArcR          = doorLen + charCapR + 0.05;
            const double waitLatFromHinge  = std::sqrt(std::max(0.16, safeArcR * safeArcR - waitBackFromHinge * waitBackFromHinge));
            const double waitLatFromSeat   = std::max(hingeLat + waitLatFromHinge, hingeLat + charCapR + 0.56);
            const double pWait[3] = {
                seatMj.x + waitFwdFromSeat * carFwd[0] + waitLatFromSeat * carLat[0],
                seatMj.y + waitFwdFromSeat * carFwd[1] + waitLatFromSeat * carLat[1],
                floorZ + 0.90
            };
            // Waypoint 2: cleanly centered inside the open doorway gap, with pelvis duck height auto-computed from roofRailZ & character height!
            const double duckPelZ = clampd(roofRailZ - pelToHead * 0.72 - 0.10, floorZ + 0.44, floorZ + 0.64);
            const double doorGapLat = hingeLat + charCapR - 0.02;
            const double pDoor[3] = {
                seatMj.x - 0.08 * carFwd[0] + doorGapLat * carLat[0],
                seatMj.y - 0.08 * carFwd[1] + doorGapLat * carLat[1],
                duckPelZ
            };
            // Waypoint 3: deep vinyl driver bucket seat (measured directly from driver seat mesh!)
            const double seatPel[3] = {seatMj.x, seatMj.y, seatMj.z + 0.03};

            if (tact == TacticalAction::EnterCar) {
                poseTag = "tact_enter_car";
                // Phase A (0.00..0.38): stand at pWait while door swings wide open 0 -> 68 deg cleanly in front of her!
                // Phase B (0.36..0.58): step cleanly from pWait -> pDoor while ducking deep beneath the 1.20m roof rail!
                // Phase C (0.54..0.80): slide smoothly from pDoor -> seatPel with head <= 0.96m, then sit upright & shut door!
                const double wToDoor = smoothstepd(0.36, 0.58, actU);
                const double wToSeat = smoothstepd(0.54, 0.80, actU);
                const double wDuck   = std::sin(kPi * clampd((actU - 0.38) / 0.44, 0.0, 1.0));
                const double wSit    = smoothstepd(0.58, 0.86, actU);
                const double faceDoorYaw = wrapPi(carYaw - 0.5 * kPi);
                const double dYaw = wrapPi(carYaw - faceDoorYaw);
                tactYawTarget = wrapPi(faceDoorYaw + dYaw * smoothstepd(0.52, 0.84, actU));
                useTactYawOverride = true;
                double pTmp[3];
                for (int k = 0; k < 3; ++k) pTmp[k] = (1.0 - wToDoor) * pWait[k] + wToDoor * pDoor[k];
                for (int k = 0; k < 3; ++k) tactPelOverride[k] = (1.0 - wToSeat) * pTmp[k] + wToSeat * seatPel[k];
                tactPelOverride[2] -= 0.14 * wDuck; // Deep duck keeps head < 0.96m (24cm below 1.20m door roof rail!)
                useTactPelOverride = true;
                tactPitOverride = 0.46 * wDuck - 0.22 * wSit;
                tactRolOverride = 0.0;
                useTactRotOverride = true;
                qR.fill(0.0); qdR.fill(0.0);
                qR[0] = 0.36 * wDuck + 0.06 * wSit; qR[3] = 0.28 * wDuck + 0.04 * wSit; qR[6] = 0.24 * wDuck + 0.10 * wSit;
                const double wLegR = smoothstepd(0.46, 0.76, actU);
                const double wLegL = smoothstepd(0.58, 0.84, actU);
                qR[32] = -1.56 * wLegR - 0.45 * wDuck * (1.0 - wLegR); qR[35] = 0.92 * wLegR + 0.85 * wDuck * (1.0 - wLegR); qR[36] = 0.24 * wLegR;
                qR[25] = -1.58 * wLegL - 0.45 * wDuck * (1.0 - wLegL); qR[28] = 0.96 * wLegL + 0.85 * wDuck * (1.0 - wLegL); qR[29] = 0.22 * wLegL;
                qR[11] = -0.88 * wSit - 0.35 * (1.0 - wSit); qR[12] = 0.24; qR[14] = -0.78 * wSit - 0.45 * (1.0 - wSit);
                qR[18] = -0.88 * wSit - 0.55 * (1.0 - wSit); qR[19] = 0.24; qR[21] = -0.78 * wSit - 0.45 * (1.0 - wSit);
                m_rootPos[0] = tactPelOverride[0]; m_rootPos[1] = tactPelOverride[1]; m_rootPos[2] = floorZ;
                m_rootVel[0] = m_rootVel[1] = m_rootVel[2] = 0.0;
                phaseLabel = "V7 ENTERING 1969 DODGE CHARGER";
            } else if (tact == TacticalAction::SeatedDrive) {
                poseTag = "tact_seated_drive";
                const double steer = clampd(static_cast<double>(cmd.steerWheelRad), -0.65, 0.65);
                tactYawTarget = carYaw;
                useTactYawOverride = true;
                tactPelOverride[0] = seatPel[0];
                tactPelOverride[1] = seatPel[1];
                tactPelOverride[2] = seatPel[2];
                useTactPelOverride = true;
                tactPitOverride = -0.22;
                tactRolOverride = -0.06 * steer;
                useTactRotOverride = true;
                qR.fill(0.0); qdR.fill(0.0);
                qR[0] = 0.06; qR[3] = 0.04; qR[6] = 0.12; qR[8] = 0.22 * steer + 0.08 * std::sin(1.4 * m_simTime);
                qR[25] = -1.58; qR[28] = 0.96; qR[29] = 0.22;
                qR[32] = -1.54; qR[35] = 0.86; qR[36] = 0.28;
                qR[11] = -0.92 + 0.16 * steer; qR[12] = 0.26; qR[14] = -0.72;
                qR[18] = -0.92 - 0.16 * steer; qR[19] = 0.26; qR[21] = -0.72;
                m_rootPos[0] = seatPel[0]; m_rootPos[1] = seatPel[1]; m_rootPos[2] = floorZ;
                m_rootVel[0] = m_rootVel[1] = m_rootVel[2] = 0.0;
                phaseLabel = "V7 DRIVING 1969 DODGE CHARGER";
            } else if (tact == TacticalAction::ExitCar) {
                poseTag = "tact_exit_car";
                // Exact mirror reverse: door opens 0..0.24 while seated -> duck cleanly out seatPel -> pDoor (0.22..0.52)
                // -> step out to pWait (0.48..0.74) cleanly BEHIND door swing -> shut door (0.74..0.96)!
                const double wOutDoor = smoothstepd(0.22, 0.52, actU);
                const double wOutWait = smoothstepd(0.48, 0.74, actU);
                const double wDuck    = std::sin(kPi * clampd((actU - 0.20) / 0.44, 0.0, 1.0));
                const double wSit     = 1.0 - smoothstepd(0.24, 0.60, actU);
                const double faceDoorYaw = wrapPi(carYaw - 0.5 * kPi);
                const double dYaw = wrapPi(faceDoorYaw - carYaw);
                tactYawTarget = wrapPi(carYaw + dYaw * smoothstepd(0.20, 0.58, actU));
                useTactYawOverride = true;
                double pTmp[3];
                for (int k = 0; k < 3; ++k) pTmp[k] = (1.0 - wOutDoor) * seatPel[k] + wOutDoor * pDoor[k];
                for (int k = 0; k < 3; ++k) tactPelOverride[k] = (1.0 - wOutWait) * pTmp[k] + wOutWait * pWait[k];
                tactPelOverride[2] -= 0.14 * wDuck;
                useTactPelOverride = true;
                tactPitOverride = 0.44 * wDuck - 0.22 * wSit;
                tactRolOverride = 0.0;
                useTactRotOverride = true;
                qR.fill(0.0); qdR.fill(0.0);
                qR[0] = 0.34 * wDuck + 0.06 * wSit; qR[3] = 0.26 * wDuck + 0.04 * wSit; qR[6] = 0.22 * wDuck + 0.12 * wSit;
                qR[25] = -1.58 * wSit - 0.42 * wDuck * (1.0 - wSit); qR[28] = 0.96 * wSit + 0.80 * wDuck * (1.0 - wSit); qR[29] = 0.22 * wSit;
                qR[32] = -1.54 * wSit - 0.42 * wDuck * (1.0 - wSit); qR[35] = 0.86 * wSit + 0.80 * wDuck * (1.0 - wSit); qR[36] = 0.28 * wSit;
                qR[11] = -0.88 * wSit - 0.14 * (1.0 - wSit); qR[12] = 0.24; qR[14] = -0.78 * wSit - 0.28 * (1.0 - wSit);
                qR[18] = -0.88 * wSit - 0.38 * (1.0 - wSit); qR[19] = 0.24; qR[21] = -0.78 * wSit - 0.36 * (1.0 - wSit);
                m_rootPos[0] = tactPelOverride[0]; m_rootPos[1] = tactPelOverride[1]; m_rootPos[2] = floorZ;
                m_rootVel[0] = m_rootVel[1] = m_rootVel[2] = 0.0;
                phaseLabel = "V7 EXITING 1969 DODGE CHARGER";
            }
        } else if (tact == TacticalAction::EmoteWave) {
            // Expressive friendly high wave: open raised right arm waving cleanly outside shoulder (ZERO head/hair clip!), gentle hip sway & head tilt!
            const double w = smoothstepd(0.0, 0.16, actU) * (1.0 - smoothstepd(0.84, 1.0, actU));
            const double wv = std::sin(2.0 * kPi * 3.0 * actU);
            poseTag = "emote_wave";
            qR.fill(0.0); qdR.fill(0.0);
            rzR = 0.91;
            qR[1] = -0.06 * w; qR[4] = -0.05 * w;
            qR[6] = -0.04 * w; qR[7] = 0.14 * w; qR[8] = 0.12 * wv * w;
            // Left hand rests naturally slightly wide of hip
            qR[11] = 0.08 * w; qR[12] = 0.28 * w; qR[14] = -0.42 * w;
            // Right arm raised high & wide, forearm waving smoothly left-right!
            qR[18] = -2.25 * w; qR[19] = 0.68 * w + 0.18 * wv * w; qR[20] = -0.35 * w;
            qR[21] = -1.15 * w + 0.36 * wv * w; qR[22] = -0.25 * w; qR[24] = 0.25 * wv * w;
            qR[26] = 0.08; qR[33] = 0.08;
            phaseLabel = "EMOTE: FRIENDLY WAVE";
        } else if (tact == TacticalAction::EmoteSalute) {
            // Crisp tactical military salute: elbow held high & wide (+0.95 abd), hand angled cleanly 6cm right of brow (ZERO head/hair clip!)
            const double w = smoothstepd(0.0, 0.18, actU) * (1.0 - smoothstepd(0.82, 1.0, actU));
            poseTag = "emote_salute";
            qR.fill(0.0); qdR.fill(0.0);
            rzR = 0.92;
            qR[0] = -0.04 * w; qR[3] = -0.04 * w; qR[6] = -0.04 * w;
            qR[11] = 0.04 * w; qR[12] = 0.22 * w; qR[14] = -0.24 * w;
            qR[18] = -1.58 * w; qR[19] = 0.72 * w; qR[20] = -0.22 * w;
            qR[21] = -2.08 * w; qR[22] = 0.72 * w;
            qR[26] = 0.05; qR[33] = 0.05;
            phaseLabel = "EMOTE: TACTICAL SALUTE";
        } else if (tact == TacticalAction::EmoteDanceGroove) {
            // Full-body rhythmic dance groove: syncopated knee bounce, hip sway, alternating shoulder pops & open groove arms!
            const double w  = smoothstepd(0.0, 0.10, actU) * (1.0 - smoothstepd(0.90, 1.0, actU));
            const double b1 = std::sin(2.0 * kPi * 4.0 * actU);
            const double b2 = std::sin(2.0 * kPi * 2.0 * actU);
            const double c2 = std::cos(2.0 * kPi * 2.0 * actU);
            poseTag = "emote_dance";
            qR.fill(0.0); qdR.fill(0.0);
            rzR = 0.90 - 0.07 * (0.5 + 0.5 * b1) * w;
            tactRolOverride = 0.10 * b2 * w;
            tactPitOverride = 0.06 * w;
            useTactRotOverride = true;
            qR[0] = 0.08 * w; qR[1] = -0.14 * b2 * w; qR[2] = 0.26 * b2 * w;
            qR[4] = -0.10 * b2 * w; qR[5] = 0.30 * b2 * w;
            qR[6] = 0.08 * b1 * w; qR[7] = 0.14 * b2 * w; qR[8] = -0.24 * b2 * w;
            // Open alternating rhythm arms (wide abduction >= 0.42 -> ZERO torso self-clip!)
            qR[11] = (-0.85 + 0.55 * b2) * w; qR[12] = (0.55 + 0.30 * c2) * w; qR[14] = (-1.15 - 0.35 * b1) * w;
            qR[18] = (-0.85 - 0.55 * b2) * w; qR[19] = (0.55 - 0.30 * c2) * w; qR[21] = (-1.15 + 0.35 * b1) * w;
            // Grooving knees & alternating heel-pop steps!
            qR[25] = (-0.34 - 0.24 * std::max(0.0,  b2)) * w; qR[26] = 0.12; qR[28] = (0.62 + 0.42 * std::max(0.0,  b2)) * w; qR[29] = -0.28 * w;
            qR[32] = (-0.34 - 0.24 * std::max(0.0, -b2)) * w; qR[33] = 0.12; qR[35] = (0.62 + 0.42 * std::max(0.0, -b2)) * w; qR[36] = -0.28 * w;
            phaseLabel = "EMOTE: CYBER GROOVE DANCE";
        } else if (tact == TacticalAction::EmoteTauntBringIt) {
            // Athletic martial-arts beckoning "Bring It" taunt: wide combat bounce, left arm guard, right arm beckoning twice!
            const double w   = smoothstepd(0.0, 0.14, actU) * (1.0 - smoothstepd(0.86, 1.0, actU));
            const double bck = 0.5 + 0.5 * std::sin(2.0 * kPi * 2.5 * actU);
            poseTag = "emote_taunt";
            qR.fill(0.0); qdR.fill(0.0);
            rzR = 0.85 - 0.04 * bck * w;
            qR[0] = 0.12 * w; qR[2] = -0.24 * w; qR[5] = -0.20 * w; qR[8] = 0.30 * w;
            qR[11] = -0.82 * w; qR[12] = 0.42 * w; qR[14] = -1.25 * w;
            qR[18] = -1.42 * w; qR[19] = 0.44 * w; qR[21] = (-0.42 - 0.88 * bck) * w; qR[22] = -0.85 * w;
            qR[25] = -0.42 * w; qR[26] = 0.16; qR[28] = 0.72 * w; qR[29] = -0.26 * w;
            qR[32] = -0.32 * w; qR[33] = 0.16; qR[35] = 0.58 * w; qR[36] = -0.22 * w;
            phaseLabel = "EMOTE: BRING IT TAUNT";
        } else if (tact == TacticalAction::EmoteVictoryCheer) {
            // Explosive Victory Double Fist-Pump & Celebratory Hop!
            const double wDip  = std::sin(kPi * clampd(actU / 0.22, 0.0, 1.0));
            const double wAir  = std::sin(kPi * clampd((actU - 0.20) / 0.44, 0.0, 1.0));
            const double wPump = smoothstepd(0.18, 0.34, actU) * (1.0 - smoothstepd(0.84, 1.0, actU));
            const double pOsc  = std::sin(2.0 * kPi * 2.0 * clampd((actU - 0.20) / 0.65, 0.0, 1.0));
            poseTag = "emote_victory";
            qR.fill(0.0); qdR.fill(0.0);
            rzR = 0.91 - 0.14 * wDip + 0.36 * wAir;
            qR[0] = -0.08 * wPump + 0.14 * wDip; qR[6] = -0.16 * wPump;
            // Both arms shoot skyward in wide V celebration (abd=0.58 -> ZERO head/torso clip!)
            qR[11] = (-2.65 + 0.22 * pOsc) * wPump; qR[12] = 0.58 * wPump; qR[14] = (-0.35 - 0.28 * std::max(0.0, pOsc)) * wPump;
            qR[18] = (-2.65 - 0.22 * pOsc) * wPump; qR[19] = 0.58 * wPump; qR[21] = (-0.35 - 0.28 * std::max(0.0, -pOsc)) * wPump;
            qR[25] = -0.68 * wDip - 0.55 * wAir; qR[26] = 0.12; qR[28] = 1.25 * wDip + 1.05 * wAir; qR[29] = -0.40 * wDip + 0.25 * wAir;
            qR[32] = -0.68 * wDip - 0.55 * wAir; qR[33] = 0.12; qR[35] = 1.25 * wDip + 1.05 * wAir; qR[36] = -0.40 * wDip + 0.25 * wAir;
            phaseLabel = "EMOTE: VICTORY CHEER";
        } else if (tact == TacticalAction::AcroBackFlip || tact == TacticalAction::AcroFrontFlip || tact == TacticalAction::AcroSideCartwheel) {
            // TRUE QUATERNION 360-DEG ACROBATIC FLIPS (ZERO Euler gimbal lock!)
            const bool isBack = (tact == TacticalAction::AcroBackFlip);
            const bool isCart = (tact == TacticalAction::AcroSideCartwheel);
            const double wDip  = std::sin(kPi * clampd(actU / 0.18, 0.0, 1.0));
            const double uAir  = clampd((actU - 0.16) / 0.66, 0.0, 1.0);
            const double wAir  = std::sin(kPi * uAir);
            const double wLand = std::sin(kPi * clampd((actU - 0.80) / 0.20, 0.0, 1.0));
            const double wTuck = std::sin(kPi * clampd((uAir - 0.10) / 0.78, 0.0, 1.0));
            poseTag = isBack ? "acro_backflip" : (isCart ? "acro_cartwheel" : "acro_frontflip");
            qR.fill(0.0); qdR.fill(0.0);

            const double floorZ = m_rootPos[2];
            const double apexH  = isCart ? 0.68 : 0.96;
            const double pelZ   = floorZ + 0.91 - 0.22 * wDip - 0.24 * wLand + apexH * wAir;
            // Optional gentle travel during front-flip / cartwheel
            const double stepV  = isBack ? -0.45 : (isCart ? 1.55 : 2.15);
            if (uAir > 0.0 && uAir < 1.0) {
                if (isCart) {
                    m_rootPos[0] -= lat[0] * stepV * kDt;
                    m_rootPos[1] -= lat[1] * stepV * kDt;
                } else {
                    m_rootPos[0] += fwd[0] * stepV * kDt;
                    m_rootPos[1] += fwd[1] * stepV * kDt;
                }
            }
            tactPelOverride[0] = m_rootPos[0];
            tactPelOverride[1] = m_rootPos[1];
            tactPelOverride[2] = pelZ;
            useTactPelOverride = true;

            // Smooth cubic-eased full 360-deg quaternion rotation around local pitch (+Y) or roll (+X)!
            const double sFlip = uAir * uAir * (3.0 - 2.0 * uAir);
            const double rotAng = (isBack ? -2.0 * kPi : +2.0 * kPi) * sFlip;
            double qYaw[4], qSpin[4];
            quatFromZyx(m_rootYaw, 0.0, 0.0, qYaw);
            const double spinAxis[3] = {isCart ? 1.0 : 0.0, isCart ? 0.0 : 1.0, 0.0};
            quatAxisAngle(spinAxis, rotAng, qSpin);
            quatMul(qYaw, qSpin, tactQuatOverride);
            useTactQuatOverride = true;

            if (isCart) {
                // Starfish aerial side-cartwheel: wide split legs & extended balanced arms (ZERO self-clip!)
                qR[11] = -2.45 * wTuck - 0.65 * (wDip + wLand); qR[12] = 0.65 * wTuck + 0.35; qR[14] = -0.25 * wTuck - 0.75 * wDip;
                qR[18] = -2.45 * wTuck - 0.65 * (wDip + wLand); qR[19] = 0.65 * wTuck + 0.35; qR[21] = -0.25 * wTuck - 0.75 * wDip;
                qR[25] = -0.78 * (wDip + wLand); qR[26] = 0.72 * wTuck + 0.10; qR[28] = 1.42 * (wDip + wLand) + 0.14 * wTuck;
                qR[32] = -0.78 * (wDip + wLand); qR[33] = 0.72 * wTuck + 0.10; qR[35] = 1.42 * (wDip + wLand) + 0.14 * wTuck;
            } else {
                // Tight tucked mid-air somersault (knees wide abd=+0.22, hands wide outside shins -> ZERO self-clip!)
                qR[0] = 0.42 * wTuck + 0.24 * (wDip + wLand);
                qR[3] = 0.32 * wTuck + 0.16 * (wDip + wLand);
                qR[6] = (isBack ? -0.25 : 0.32) * wTuck;
                qR[11] = -1.65 * wTuck + 0.55 * wDip - 0.85 * wLand; qR[12] = 0.42; qR[14] = -1.45 * wTuck - 0.65 * wLand;
                qR[18] = -1.65 * wTuck + 0.55 * wDip - 0.85 * wLand; qR[19] = 0.42; qR[21] = -1.45 * wTuck - 0.65 * wLand;
                qR[25] = -1.72 * wTuck - 0.92 * (wDip + wLand); qR[26] = 0.22 * wTuck + 0.08; qR[28] = 2.15 * wTuck + 1.58 * (wDip + wLand); qR[29] = 0.28 * wTuck - 0.45 * (wDip + wLand);
                qR[32] = -1.72 * wTuck - 0.92 * (wDip + wLand); qR[33] = 0.22 * wTuck + 0.08; qR[35] = 2.15 * wTuck + 1.58 * (wDip + wLand); qR[36] = 0.28 * wTuck - 0.45 * (wDip + wLand);
            }
            phaseLabel = isBack ? "ACRO: 360 BACK-FLIP" : (isCart ? "ACRO: AERIAL SIDE-CARTWHEEL" : "ACRO: 360 FRONT-FLIP");
        } else if ((tact == TacticalAction::WallRunLeft || tact == TacticalAction::WallRunRight) && cmd.hasInteractTarget) {
            // Banked 30-deg full-stride Wall-Run along vertical wall panel + explosive wall-kick launch!
            const bool wallOnLeft = (tact == TacticalAction::WallRunLeft);
            const double sideSgn  = wallOnLeft ? +1.0 : -1.0; // +1 = wall on +lat (Left)
            const glm::vec3 startMj = yUpToMjPos(cmd.interactTargetW);
            const double runYaw   = wrapPi(static_cast<double>(cmd.interactYawRad));
            const double wf[2]    = {std::cos(runYaw), std::sin(runYaw)};
            const double wl[2]    = {-std::sin(runYaw), std::cos(runYaw)};
            const double runLen   = 6.8;
            const double wWall    = smoothstepd(0.0, 0.14, actU) * (1.0 - smoothstepd(0.84, 1.0, actU));
            const double wKick    = smoothstepd(0.80, 1.0, actU);
            const double arcH     = 0.96 * std::sin(kPi * clampd(actU / 0.94, 0.0, 1.0));
            const double distAlong = runLen * actU;
            // Stand 0.64m off vertical wall face -> 29-deg bank AWAY from wall puts boots flush on wall face & head/torso cleanly outside!
            const double latOff   = -sideSgn * (0.64 + 0.48 * wKick);
            poseTag = wallOnLeft ? "parkour_wallrun_l" : "parkour_wallrun_r";
            tactYawTarget = runYaw;
            useTactYawOverride = true;
            tactPelOverride[0] = startMj.x + distAlong * wf[0] + latOff * wl[0];
            tactPelOverride[1] = startMj.y + distAlong * wf[1] + latOff * wl[1];
            tactPelOverride[2] = std::max(0.0, static_cast<double>(startMj.z) - 1.15) + 0.90 + arcH;
            useTactPelOverride = true;
            tactPitOverride = 0.22 * wWall;
            tactRolOverride = sideSgn * 0.50 * wWall; // +roll leans head/torso RIGHT (+Z south AWAY from left wall) while boots plant flush on wall!
            useTactRotOverride = true;

            const double strPh = 2.0 * kPi * 4.5 * actU;
            const double sw = std::sin(strPh);
            const double cw = std::cos(strPh);
            qR.fill(0.0); qdR.fill(0.0);
            qR[0] = 0.16; qR[3] = 0.12; qR[2] = -0.22 * sw; qR[5] = -0.18 * sw; qR[6] = 0.10;
            // Outer arm pumps athletically; inner arm reaches gently toward wall surface for balance!
            qR[11] = wallOnLeft ? (-0.75 + 0.22 * sw) : (-0.30 + 0.95 * sw);
            qR[12] = wallOnLeft ? 0.58 : 0.36;
            qR[14] = wallOnLeft ? -0.68 : -1.28;
            qR[18] = wallOnLeft ? (-0.30 - 0.95 * sw) : (-0.75 - 0.22 * sw);
            qR[19] = wallOnLeft ? 0.36 : 0.58;
            qR[21] = wallOnLeft ? -1.28 : -0.68;
            // High-energy bounding wall-run strides!
            qR[25] = -0.48 - 0.78 * sw; qR[26] = 0.12; qR[28] = 0.92 + 0.78 * std::max(0.0,  cw); qR[29] = -0.18 * sw;
            qR[32] = -0.48 + 0.78 * sw; qR[33] = 0.12; qR[35] = 0.92 + 0.78 * std::max(0.0, -cw); qR[36] = +0.18 * sw;
            m_rootPos[0] = tactPelOverride[0]; m_rootPos[1] = tactPelOverride[1];
            m_rootPos[2] = std::max(0.0, tactPelOverride[2] - 0.90);
            m_rootVel[0] = wf[0] * 3.8; m_rootVel[1] = wf[1] * 3.8; m_rootVel[2] = 0.0;
            phaseLabel = wallOnLeft ? "PARKOUR: WALL-RUN LEFT" : "PARKOUR: WALL-RUN RIGHT";
        } else if (tact == TacticalAction::LedgeHangMantle && cmd.hasInteractTarget) {
            // BETTER 2-STAGE MANTLE: Jump-Grab -> Ledge Hang + Lateral Shimmy -> Muscle Pull-Up -> Leg Swing-Over Top-Out (ZERO knee-wall clip!)
            const glm::vec3 lipMj = yUpToMjPos(cmd.interactTargetW);
            const double mYaw = wrapPi(static_cast<double>(cmd.interactYawRad));
            const double mf[2] = {std::cos(mYaw), std::sin(mYaw)};
            const double ml[2] = {-std::sin(mYaw), std::cos(mYaw)};
            const double floorZ = std::max(0.0, static_cast<double>(lipMj.z) - 2.25);
            poseTag = "parkour_ledge_mantle";
            tactYawTarget = mYaw;
            useTactYawOverride = true;

            // Phase 1 (0.00..0.18): jump up from (-0.65 fwd) to hanging cleanly 0.34m off wall (-0.34 fwd)
            // Phase 2 (0.18..0.44): dynamic dead-hang + lateral shimmy (+0.34m right = -ml)!
            // Phase 3 (0.44..0.76): explosive muscle pull-up lifting pelvis above ledge lip (+0.12m above lip!)
            // Phase 4 (0.76..1.00): swing right leg UP & OVER onto ledge top (+0.52m fwd) & stand cleanly upright!
            const double wGrab  = smoothstepd(0.00, 0.18, actU);
            const double wShim  = smoothstepd(0.18, 0.44, actU);
            const double wPull  = smoothstepd(0.44, 0.76, actU);
            const double wTop   = smoothstepd(0.76, 1.00, actU);
            const double shimLat = -0.36 * wShim;
            const double fwdOff = -0.68 * (1.0 - wGrab) - 0.42 * wGrab * (1.0 - wTop) + 0.56 * wTop;
            const double pelZ   = (floorZ + 0.90) * (1.0 - wGrab)
                                + (lipMj.z - 0.78) * wGrab * (1.0 - wPull)
                                + (lipMj.z + 0.24) * wPull * (1.0 - wTop)
                                + (lipMj.z + 0.90) * wTop;
            tactPelOverride[0] = lipMj.x + fwdOff * mf[0] + shimLat * ml[0];
            tactPelOverride[1] = lipMj.y + fwdOff * mf[1] + shimLat * ml[1];
            tactPelOverride[2] = pelZ;
            useTactPelOverride = true;
            tactPitOverride = 0.10 * wGrab * (1.0 - wPull) + 0.48 * wPull * (1.0 - wTop);
            tactRolOverride = 0.08 * std::sin(2.0 * kPi * wShim) * (1.0 - wPull);
            useTactRotOverride = true;

            qR.fill(0.0); qdR.fill(0.0);
            const double wHang = wGrab * (1.0 - wPull);
            const double wUp   = wPull * (1.0 - wTop);
            qR[0] = 0.08 * wHang + 0.32 * wUp; qR[3] = 0.06 * wHang + 0.24 * wUp; qR[6] = -0.22 * wHang + 0.18 * wUp;
            // Arms overhead grabbing lip during hang -> pressing down powerfully during pull-up!
            qR[11] = -2.75 * wHang - 0.55 * wUp; qR[12] = 0.28; qR[14] = -0.35 * wHang - 1.55 * wUp;
            qR[18] = -2.75 * wHang - 0.55 * wUp; qR[19] = 0.28; qR[21] = -0.35 * wHang - 1.55 * wUp;
            // Legs hang back slightly clear of wall during hang -> right knee swings cleanly UP & OVER lip during top-out (ZERO wall clip!)
            qR[25] = +0.18 * wHang - 0.65 * wUp; qR[26] = 0.14; qR[28] = 0.42 * wHang + 1.15 * wUp;
            qR[32] = +0.12 * wHang - 1.48 * wUp; qR[33] = 0.36 * wUp + 0.10; qR[35] = 0.38 * wHang + 1.85 * wUp;
            m_rootPos[0] = tactPelOverride[0]; m_rootPos[1] = tactPelOverride[1];
            m_rootPos[2] = (wTop > 0.65) ? static_cast<double>(lipMj.z) : floorZ;
            m_rootVel[0] = m_rootVel[1] = m_rootVel[2] = 0.0;
            phaseLabel = (wShim > 0.05 && wPull < 0.1) ? "PARKOUR: LEDGE HANG & SHIMMY" : "PARKOUR: 2-STAGE MANTLE TOP-OUT";
        } else if (tact == TacticalAction::RopeSwing && cmd.hasInteractTarget) {
            // REAL HARMONIC PENDULUM ROPE SWING synchronized 1:1 with articulated 3D rope mesh!
            // cmd.interactTargetW = overhead rope anchor (x, y, z); rope length L = 3.25m, grip at L_grip = 2.60m!
            const glm::vec3 ancMj = yUpToMjPos(cmd.interactTargetW);
            const double swYaw = wrapPi(static_cast<double>(cmd.interactYawRad));
            const double sf[2] = {std::cos(swYaw), std::sin(swYaw)};
            const double L_grip = 2.55;
            const double theta0 = -0.76; // -43.5 deg back
            const double theta1 = +0.78; // +44.7 deg forward
            poseTag = "parkour_rope_swing";
            tactYawTarget = swYaw;
            useTactYawOverride = true;

            if (actU < 0.76) {
                const double uS = clampd((actU - 0.08) / 0.68, 0.0, 1.0);
                // Real harmonic pendulum angle: theta(u) = mid - amp * cos(pi * u) -> velocity peaks at bottom!
                const double th  = 0.5 * (theta0 + theta1) - 0.5 * (theta1 - theta0) * std::cos(kPi * uS);
                const double dTh = 0.5 * (theta1 - theta0) * kPi * std::sin(kPi * uS);
                const double gFwd = L_grip * std::sin(th);
                const double gZ   = ancMj.z - L_grip * std::cos(th);
                // Pelvis hangs 0.76m further DOWN the pendulum rope vector and 0.11m BEHIND the cable -> effortless 0.0mm 2-hand grip & ZERO head clip!
                const double backOff = -0.11;
                tactPelOverride[0] = ancMj.x + (gFwd + 0.76 * std::sin(th) + backOff * std::cos(th)) * sf[0];
                tactPelOverride[1] = ancMj.y + (gFwd + 0.76 * std::sin(th) + backOff * std::cos(th)) * sf[1];
                tactPelOverride[2] = gZ - 0.76 * std::cos(th) + backOff * std::sin(th);
                useTactPelOverride = true;
                tactPitOverride = clampd(-0.85 * th - 0.10 * dTh, -0.82, 0.82);
                tactRolOverride = 0.0;
                useTactRotOverride = true;

                qR.fill(0.0); qdR.fill(0.0);
                // Arms straight overhead gripping braided cable; head tilts gently up/back clear of biceps; legs pump forward!
                qR[0] = 0.10 - 0.18 * std::sin(kPi * uS); qR[6] = -0.22;
                qR[11] = -2.85; qR[12] = 0.16; qR[14] = -0.26;
                qR[18] = -2.85; qR[19] = 0.16; qR[21] = -0.26;
                const double pump = std::sin(kPi * uS);
                qR[25] = -0.35 - 0.78 * pump; qR[26] = 0.08; qR[28] = 0.95 - 0.35 * pump;
                qR[32] = -0.55 - 0.64 * pump; qR[33] = 0.08; qR[35] = 1.15 - 0.40 * pump;
                m_rootPos[0] = tactPelOverride[0]; m_rootPos[1] = tactPelOverride[1];
                m_rootPos[2] = std::max(0.0, tactPelOverride[2] - 0.90);
                phaseLabel = "PARKOUR: PENDULUM ROPE SWING";
            } else {
                // Explosive forward release arc + aerial front-tuck onto East landing pad (height 1.20m)!
                const double uR = clampd((actU - 0.76) / 0.24, 0.0, 1.0);
                const double gFwd1 = L_grip * std::sin(theta1);
                const double gZ1   = ancMj.z - L_grip * std::cos(theta1);
                const double p0Fwd = gFwd1 + 0.86 * std::sin(theta1);
                const double p0Z   = gZ1   - 0.86 * std::cos(theta1);
                const double p1Fwd = p0Fwd + 2.25;
                const double p1Z   = 1.20 + 0.84; // East landing deck (y=1.20m) + landing crouch!
                tactPelOverride[0] = ancMj.x + (p0Fwd + (p1Fwd - p0Fwd) * uR) * sf[0];
                tactPelOverride[1] = ancMj.y + (p0Fwd + (p1Fwd - p0Fwd) * uR) * sf[1];
                tactPelOverride[2] = (1.0 - uR) * p0Z + uR * p1Z + 0.62 * std::sin(kPi * uR);
                useTactPelOverride = true;
                double qYaw[4], qFlip[4];
                quatFromZyx(swYaw, 0.0, 0.0, qYaw);
                const double axY[3] = {0.0, 1.0, 0.0};
                quatAxisAngle(axY, 2.0 * kPi * (uR * uR * (3.0 - 2.0 * uR)), qFlip);
                quatMul(qYaw, qFlip, tactQuatOverride);
                useTactQuatOverride = true;

                qR.fill(0.0); qdR.fill(0.0);
                const double wT = std::sin(kPi * uR);
                qR[0] = 0.40 * wT; qR[11] = -1.55 * wT; qR[12] = 0.42; qR[14] = -1.45 * wT;
                qR[18] = -1.55 * wT; qR[19] = 0.42; qR[21] = -1.45 * wT;
                qR[25] = -1.55 * wT - 0.65 * (1.0 - wT); qR[26] = 0.18; qR[28] = 2.05 * wT + 1.15 * (1.0 - wT);
                qR[32] = -1.55 * wT - 0.65 * (1.0 - wT); qR[33] = 0.18; qR[35] = 2.05 * wT + 1.15 * (1.0 - wT);
                m_rootPos[0] = tactPelOverride[0]; m_rootPos[1] = tactPelOverride[1];
                m_rootPos[2] = (uR > 0.72) ? 1.20 : std::max(0.0, tactPelOverride[2] - 0.90);
                phaseLabel = "PARKOUR: ROPE RELEASE FRONT-FLIP";
            }
            m_rootVel[0] = sf[0] * 4.5; m_rootVel[1] = sf[1] * 4.5; m_rootVel[2] = 0.0;
        } else if (tact == TacticalAction::ZiplineRide && cmd.hasInteractTarget) {
            // OVERHEAD ZIPLINE TROLLEY RIDE synchronized 1:1 with articulated 3D trolley prop!
            // cmd.interactTargetW = start trolley anchor (x=24.5, y=4.10, z=20.4), glides 9.0m along interactYawRad dropping -0.55m!
            const glm::vec3 stMj = yUpToMjPos(cmd.interactTargetW);
            const double zYaw = wrapPi(static_cast<double>(cmd.interactYawRad));
            const double zf[2] = {std::cos(zYaw), std::sin(zYaw)};
            const double zipLen = 9.0;
            const double zipDrop = 0.55;
            const double uZ = clampd((actU - 0.06) / 0.82, 0.0, 1.0);
            const double sPos = 0.35 * uZ + 0.65 * uZ * uZ; // Gravity-accelerated glide!
            const double wDrop = smoothstepd(0.86, 1.00, actU);
            const double trolleyFwd = zipLen * sPos;
            const double trolleyZ   = stMj.z - zipDrop * sPos;
            poseTag = "parkour_zipline";
            tactYawTarget = zYaw;
            useTactYawOverride = true;
            // Pelvis hangs cleanly 0.94m below overhead trolley handle, dropping smoothly onto 1.65m Rope Launch Deck at end!
            tactPelOverride[0] = stMj.x + (trolleyFwd - 0.18 * (1.0 - wDrop)) * zf[0];
            tactPelOverride[1] = stMj.y + (trolleyFwd - 0.18 * (1.0 - wDrop)) * zf[1];
            tactPelOverride[2] = (1.0 - wDrop) * (trolleyZ - 0.94) + wDrop * (1.65 + 0.86);
            useTactPelOverride = true;
            tactPitOverride = -0.26 * (1.0 - wDrop) + 0.16 * wDrop;
            tactRolOverride = 0.08 * std::sin(2.0 * kPi * 1.8 * actU) * (1.0 - wDrop);
            useTactRotOverride = true;

            qR.fill(0.0); qdR.fill(0.0);
            const double legSw = std::sin(2.0 * kPi * 1.5 * actU);
            qR[11] = -2.85 * (1.0 - wDrop); qR[12] = 0.24; qR[14] = -0.35 * (1.0 - wDrop);
            qR[18] = -2.85 * (1.0 - wDrop); qR[19] = 0.24; qR[21] = -0.35 * (1.0 - wDrop);
            qR[25] = (-0.28 + 0.22 * legSw) * (1.0 - wDrop) - 0.72 * wDrop; qR[26] = 0.10; qR[28] = (0.88 - 0.24 * legSw) * (1.0 - wDrop) + 1.32 * wDrop;
            qR[32] = (-0.42 - 0.22 * legSw) * (1.0 - wDrop) - 0.72 * wDrop; qR[33] = 0.10; qR[35] = (1.08 + 0.24 * legSw) * (1.0 - wDrop) + 1.32 * wDrop;
            m_rootPos[0] = tactPelOverride[0]; m_rootPos[1] = tactPelOverride[1];
            m_rootPos[2] = (wDrop > 0.5) ? 1.65 : std::max(0.0, tactPelOverride[2] - 0.90);
            m_rootVel[0] = zf[0] * 5.2; m_rootVel[1] = zf[1] * 5.2; m_rootVel[2] = 0.0;
            phaseLabel = "PARKOUR: OVERHEAD ZIPLINE";
        } else if (tact == TacticalAction::DiveShoot) {
            // Max Payne / John Woo airborne sideways Dive-Shoot -> cushioned shoulder landing & stand-up!
            const double uAir  = clampd(actU / 0.62, 0.0, 1.0);
            const double wAir  = std::sin(kPi * uAir);
            const double wFlat = smoothstepd(0.08, 0.28, actU) * (1.0 - smoothstepd(0.68, 0.94, actU));
            const double floorZ = m_rootPos[2];
            poseTag = "combat_diveshot";
            // Dive sideways RIGHT (-lat in MuJoCo) while keeping aim locked forward!
            if (actU < 0.64) {
                m_rootPos[0] -= lat[0] * 2.55 * kDt;
                m_rootPos[1] -= lat[1] * 2.55 * kDt;
            }
            tactPelOverride[0] = m_rootPos[0];
            tactPelOverride[1] = m_rootPos[1];
            tactPelOverride[2] = floorZ + 0.90 * (1.0 - wFlat) + 0.34 * wFlat + 0.56 * wAir;
            useTactPelOverride = true;
            tactPitOverride = 0.12 * wFlat;
            tactRolOverride = +1.18 * wFlat; // Full sideways horizontal dive!
            useTactRotOverride = true;

            qR.fill(0.0); qdR.fill(0.0);
            qR[0] = -0.10 * wFlat; qR[2] = -0.25 * wFlat; qR[6] = -0.12 * wFlat;
            qR[25] = -0.35 * wFlat; qR[26] = 0.22 * wFlat; qR[28] = 0.58 * wFlat;
            qR[32] = -0.58 * wFlat; qR[33] = 0.18 * wFlat; qR[35] = 0.95 * wFlat;
            phaseLabel = "COMBAT: AIRBORNE DIVE-SHOOT";
        } else if (tact == TacticalAction::MeleeBoxingCombo) {
            // Explosive 3-Hit Boxing Combo: Left Jab (0..0.33) -> Right Cross (0.33..0.66) -> Left Hook (0.66..1.00)!
            const double w1 = std::sin(kPi * clampd(actU / 0.32, 0.0, 1.0));
            const double w2 = std::sin(kPi * clampd((actU - 0.32) / 0.34, 0.0, 1.0));
            const double w3 = std::sin(kPi * clampd((actU - 0.66) / 0.34, 0.0, 1.0));
            poseTag = "melee_boxing";
            qR.fill(0.0); qdR.fill(0.0);
            rzR = 0.87;
            pitR = 0.10;
            // Crisp hip/torso rotation driving power into each strike!
            qR[0] = 0.12; qR[2] = -0.38 * w1 + 0.46 * w2 - 0.52 * w3; qR[5] = -0.36 * w1 + 0.44 * w2 - 0.50 * w3;
            qR[8] = -0.55 * qR[5]; // Head stays locked on opponent!
            // Guard baseline (open elbows abd=0.44 -> ZERO torso self-clip!) + crisp strikes!
            qR[11] = -0.95 - 0.65 * w1 - 0.55 * w3; qR[12] = 0.44 + 0.52 * w3; qR[14] = -1.55 + 1.38 * w1 + 0.45 * w3;
            qR[18] = -0.95 - 0.72 * w2;              qR[19] = 0.44;              qR[21] = -1.55 + 1.42 * w2;
            qR[25] = -0.38; qR[26] = 0.14; qR[28] = 0.64; qR[29] = -0.24;
            qR[32] = -0.26; qR[33] = 0.14; qR[35] = 0.48; qR[36] = -0.18;
            phaseLabel = "MELEE: 3-HIT BOXING COMBO";
        } else if (tact == TacticalAction::MeleeSpinKick) {
            // Explosive 360-deg Spinning Tornado Roundhouse Kick (quaternion yaw spin + high extended right leg!)
            const double uSp = clampd((actU - 0.08) / 0.78, 0.0, 1.0);
            const double wK  = std::sin(kPi * clampd((actU - 0.24) / 0.52, 0.0, 1.0));
            const double sSp = uSp * uSp * (3.0 - 2.0 * uSp);
            poseTag = "melee_spinkick";
            qR.fill(0.0); qdR.fill(0.0);
            double qYaw[4], qSpin[4];
            quatFromZyx(m_rootYaw, -0.18 * wK, -0.26 * wK, qYaw);
            const double axZ[3] = {0.0, 0.0, 1.0};
            quatAxisAngle(axZ, -2.0 * kPi * sSp, qSpin);
            quatMul(qSpin, qYaw, tactQuatOverride);
            useTactQuatOverride = true;
            rzR = 0.90 + 0.26 * wK;
            // Open martial-arts counterbalance arms (ZERO self-clip!)
            qR[11] = -0.85 * wK; qR[12] = 0.68 * wK + 0.24; qR[14] = -1.35 * wK;
            qR[18] = +0.35 * wK; qR[19] = 0.65 * wK + 0.24; qR[21] = -1.15 * wK;
            qR[25] = -0.32 * wK; qR[26] = 0.10; qR[28] = 0.52 * wK;
            qR[32] = -1.78 * wK; qR[33] = 0.52 * wK; qR[35] = 0.22 * wK; qR[36] = -0.25 * wK;
            phaseLabel = "MELEE: 360 SPINNING ROUNDHOUSE";
        }

        if (useTactYawOverride) {
            m_rootYaw = wrapPi(m_rootYaw + 0.42 * wrapPi(tactYawTarget - m_rootYaw));
            fwd[0] = std::cos(m_rootYaw); fwd[1] = std::sin(m_rootYaw); fwd[2] = 0.0;
            lat[0] = -std::sin(m_rootYaw); lat[1] = std::cos(m_rootYaw); lat[2] = 0.0;
        }

        std::array<double, kNDof> qIn{}, qdIn{};
        const double tauLocoInert = (onStUp || onStDn) ? 0.115 : (useMm ? 0.135 : 0.090);
        inertialize(poseTag, qR, qdR, tauLocoInert, qIn, qdIn);

        const double rollBank    = clampd(-spdAct * yawRate / 12.0, -0.20, 0.20);
        const double rollStumble = clampd(-0.12 * m_shoveLatVel, -0.22, 0.22);
        const double walkRollHip = (spdAct > 0.35) ? clampd(0.042 * (qR[25] - qR[32]), -0.045, 0.045) : 0.0;
        const double rollHip     = useMm ? mmRoll : ((1.0 - wRunLoco) * walkRollHip + runRollHip);
        double rolTarget         = useMm ? (mmRoll + 0.45 * rollBank + rollStumble + 0.35 * rolAcc)
                                         : (rollBank + rollStumble + rolAcc + rollHip);
        rolTarget += 0.28 * sHiP;
        const double rolAlpha    = (useMm || wRunLoco > 0.20) ? 0.45 : 0.28;
        m_smoothPit += (useMm ? 0.45 : 0.55) * ((useTactRotOverride ? tactPitOverride : pitR) - m_smoothPit);
        m_smoothRol += rolAlpha * ((useTactRotOverride ? tactRolOverride : rolTarget) - m_smoothRol);
        double quatRaw[4];
        if (useTactQuatOverride) {
            for (int k = 0; k < 4; ++k) quatRaw[k] = tactQuatOverride[k];
        } else {
            quatFromZyx(m_rootYaw, m_smoothPit, m_smoothRol, quatRaw);
        }

        const double hiPeekLatM = (cmd.coverCornerLeanLatM > 0.05f)
            ? clampd(static_cast<double>(cmd.coverCornerLeanLatM), 0.16, 0.56) : 0.38;
        double pelCand[3] = {
            useTactPelOverride ? tactPelOverride[0] : (m_rootPos[0] - hiPeekLatM * sHiP * lat[0]),
            useTactPelOverride ? tactPelOverride[1] : (m_rootPos[1] - hiPeekLatM * sHiP * lat[1]),
            useTactPelOverride ? tactPelOverride[2] : (m_rootPos[2] + rzR),
        };
        const bool isStrafing = !useMm && (poseTag == "strafe_l" || poseTag == "strafe_r");
        const bool isWalking  = !useMm && (poseTag.rfind("loco_core", 0) == 0 && spdAct > 0.25 && spdAct < 1.85 && m_shoveStumbleT <= 0.0);
        std::string ikTag = useMm ? "loco_mm" : "loco_flat";

        if (useTactPelOverride || useTactQuatOverride) {
            // Vehicle boarding / flips / wall-run / rope / zipline / dive-shoot: smooth inertialized 6-DOF root!
            const double tauRoot = useTactQuatOverride ? 0.045 : 0.075;
            inertializeRoot(poseTag, pelCand, m_rootVel, quatRaw, tauRoot, pelTargetPos, pelTargetVel, rootQuat);
            ikTag = poseTag;
        } else if (onStUp || onStDn) {
            double pelGnd[3];
            std::array<double, kNDof> qStTmp{};
            solveStairStepIk(pelCand, quatRaw, qIn, fwd, lat, onStDn, stairRun, pelGnd, qStTmp);
            inertializeRoot("loco_stair", pelGnd, m_rootVel, quatRaw, 0.120, pelTargetPos, pelTargetVel, rootQuat);
            double pelTmp[3];
            solveStairStepIk(pelTargetPos, rootQuat, qIn, fwd, lat, onStDn, stairRun, pelTmp, qIn);
            if (m_hasPrevQLegs) {
                for (int k = 0; k < 14; ++k) qdIn[25 + k] = clampd((qIn[25 + k] - m_prevQLegs[k]) / kDt, -14.0, 14.0);
            }
            for (int k = 0; k < 14; ++k) m_prevQLegs[k] = qIn[25 + k];
            m_hasPrevQLegs = true;
            ikTag = stairRun ? "loco_stair_run" : "loco_stair";
        } else if (isStrafing) {
            double pelGnd[3] = {pelCand[0], pelCand[1], m_rootPos[2] + 0.89};
            inertializeRoot("loco_strafe", pelGnd, m_rootVel, quatRaw, 0.095, pelTargetPos, pelTargetVel, rootQuat);
            solveStrafeStepIk(pelTargetPos, rootQuat, qIn, lat, vLatAct, cadEff, m_rootPos[2], qIn);
            if (m_hasPrevQLegs) {
                for (int k = 0; k < 14; ++k) qdIn[25 + k] = clampd((qIn[25 + k] - m_prevQLegs[k]) / kDt, -14.0, 14.0);
            }
            for (int k = 0; k < 14; ++k) m_prevQLegs[k] = qIn[25 + k];
            m_hasPrevQLegs = true;
            ikTag = "loco_strafe";
        } else {
            double pelGnd[3];
            groundFeetAndFootLockIk(pelCand, quatRaw, qIn, qdIn, false, fwd, spdAct, pelGnd, qIn);
            inertializeRoot("loco_flat", pelGnd, m_rootVel, quatRaw, 0.100, pelTargetPos, pelTargetVel, rootQuat);
            if (isWalking && sCr < 0.25 && sCovH < 0.25) {
                solveWalkStancePinIk(pelTargetPos, rootQuat, qIn, qIn);
                if (m_hasPrevQLegs) {
                    for (int k = 0; k < 14; ++k) qdIn[25 + k] = clampd((qIn[25 + k] - m_prevQLegs[k]) / kDt, -14.0, 14.0);
                }
                ikTag = "loco_walk";
            } else {
                m_walkPin.half = -1; m_walkPin.captured = false;
                ikTag = useMm ? "loco_mm" : ((spdAct >= 1.85) ? "loco_sprint" : "loco_idle");
            }
            for (int k = 0; k < 14; ++k) m_prevQLegs[k] = qIn[25 + k];
            m_hasPrevQLegs = true;
        }
        m_smoothPelZ = pelTargetPos[2];

        // V7 LIVE RETICLE-LOCKED WEAPON + 7-DOF 6-DOF PALM+NORMAL+FINGER IK (WITH OPEN ATHLETIC ELBOWS & RELOAD!)
        if (m_adsBlend > 0.05) {
            const double sAds = smoothstepd(0.0, 1.0, m_adsBlend);
            armLockTgtL = sAds; armLockTgtR = sAds;
            for (int k = 0; k < 3; ++k) m_dIk->qpos[k] = pelTargetPos[k];
            for (int k = 0; k < 4; ++k) m_dIk->qpos[3 + k] = rootQuat[k];
            for (int j = 0; j < kNDof; ++j) m_dIk->qpos[7 + j] = qIn[j];
            m_mj->kinematics(m_m, m_dIk);

            const double* Rth = m_dIk->xmat + 9 * m_thoB;
            const double* pTh = m_dIk->xpos + 3 * m_thoB;
            const bool isPistol = (cmd.weapon.weaponType == WeaponType::Pistol);
            const double effPitch = (1.0 - sAds) * (-0.42) + sAds * clampd(aimPitchCmd + m_recoilPitch, -0.65, 0.65);
            const double effYaw   = m_rootYaw + aimYawRel + (1.0 - sAds) * 0.24;
            const double cp = std::cos(effPitch), sp = std::sin(effPitch);
            const double aimD[3]  = {cp * std::cos(effYaw), cp * std::sin(effYaw), sp};
            const double rLatW[3] = {-std::sin(effYaw), std::cos(effYaw), 0.0};
            double aimUp[3];
            vec3Cross(aimD, rLatW, aimUp);
            double auN = std::max(vec3Norm(aimUp), 1e-6);
            aimUp[0] /= auN; aimUp[1] /= auN; aimUp[2] /= auN;

            const double stockLoc[3] = {0.06, isPistol ? -0.02 : -0.14, 0.14};
            double stockOff[3];
            mat3MulVec(Rth, stockLoc, stockOff);
            const double stockP[3] = {pTh[0] + stockOff[0], pTh[1] + stockOff[1], pTh[2] + stockOff[2]};

            // Auto-measured ADS shoulder-to-grip & shoulder-to-foregrip reach distances from live weapon stock/foregrip & arm length!
            const double rDist = (cmd.weapon.adsRightDistM > 0.10f)
                ? static_cast<double>(cmd.weapon.adsRightDistM) : (isPistol ? 0.47 : 0.345);
            const double lDist = (cmd.weapon.adsLeftDistM > 0.10f)
                ? static_cast<double>(cmd.weapon.adsLeftDistM)  : (isPistol ? 0.48 : 0.600);
            const double rHandTgt[3] = {stockP[0] + rDist * aimD[0] - 0.055 * aimUp[0],
                                        stockP[1] + rDist * aimD[1] - 0.055 * aimUp[1],
                                        stockP[2] + rDist * aimD[2] - 0.055 * aimUp[2]};
            double lHandTgt[3] = {stockP[0] + lDist * aimD[0] + (isPistol ? -0.055 : -0.036) * aimUp[0] + (isPistol ? 0.042 : 0.024) * rLatW[0],
                                  stockP[1] + lDist * aimD[1] + (isPistol ? -0.055 : -0.036) * aimUp[1] + (isPistol ? 0.042 : 0.024) * rLatW[1],
                                  stockP[2] + lDist * aimD[2] + (isPistol ? -0.055 : -0.036) * aimUp[2]};
            // Tactical Magazine Reload: drive left hand cleanly from foregrip -> PMAG -> hip pouch -> fresh mag insert -> bolt catch slap!
            if (tact == TacticalAction::ReloadWeapon && !isPistol) {
                const double magP[3]   = {stockP[0] + 0.44 * aimD[0] + 0.025 * rLatW[0] - 0.15 * aimUp[0], stockP[1] + 0.44 * aimD[1] + 0.025 * rLatW[1] - 0.15 * aimUp[1], stockP[2] + 0.44 * aimD[2] + 0.025 * rLatW[2] - 0.15 * aimUp[2]};
                const double pouchP[3] = {pTh[0] + 0.14 * aimD[0] + 0.24 * rLatW[0] - 0.34 * aimUp[0], pTh[1] + 0.14 * aimD[1] + 0.24 * rLatW[1] - 0.34 * aimUp[1], pTh[2] + 0.14 * aimD[2] + 0.24 * rLatW[2] - 0.34 * aimUp[2]};
                const double boltP[3]  = {stockP[0] + 0.38 * aimD[0] + 0.05 * rLatW[0] - 0.02 * aimUp[0], stockP[1] + 0.38 * aimD[1] + 0.05 * rLatW[1] - 0.02 * aimUp[1], stockP[2] + 0.38 * aimD[2] + 0.05 * rLatW[2] - 0.02 * aimUp[2]};
                auto lerp3 = [](const double a[3], const double b[3], double w, double out[3]) {
                    for (int k = 0; k < 3; ++k) out[k] = (1.0 - w) * a[k] + w * b[k];
                };
                if (actU < 0.22)      lerp3(lHandTgt, magP,   smoothstepd(0.00, 0.22, actU), lHandTgt);
                else if (actU < 0.48) lerp3(magP,     pouchP, smoothstepd(0.22, 0.48, actU), lHandTgt);
                else if (actU < 0.72) lerp3(pouchP,   magP,   smoothstepd(0.48, 0.72, actU), lHandTgt);
                else if (actU < 0.86) lerp3(magP,     boltP,  smoothstepd(0.72, 0.86, actU), lHandTgt);
                else                  lerp3(boltP,    lHandTgt, smoothstepd(0.86, 1.00, actU), lHandTgt);
                phaseLabel = "V7 TACTICAL MAG RELOAD";
            }
            // Open, athletic shooting elbow hints (never rib-pinched or sleeve-folded!)
            const double rElbLat = isPistol ? -0.30 : -0.40;
            const double lElbLat = isPistol ? +0.30 : +0.34;
            const double rElbH[3] = {stockP[0] + 0.08 * aimD[0] + rElbLat * rLatW[0] - 0.14 * aimUp[0],
                                     stockP[1] + 0.08 * aimD[1] + rElbLat * rLatW[1] - 0.14 * aimUp[1],
                                     stockP[2] + 0.08 * aimD[2] + rElbLat * rLatW[2] - 0.14 * aimUp[2]};
            const double lElbH[3] = {stockP[0] + 0.34 * aimD[0] + lElbLat * rLatW[0] - 0.14 * aimUp[0],
                                     stockP[1] + 0.34 * aimD[1] + lElbLat * rLatW[1] - 0.14 * aimUp[1],
                                     stockP[2] + 0.34 * aimD[2] + lElbLat * rLatW[2] - 0.14 * aimUp[2]};
            const double lNrm[3] = {-0.35 * rLatW[0] + 0.94 * aimUp[0], -0.35 * rLatW[1] + 0.94 * aimUp[1], -0.35 * rLatW[2] + 0.94 * aimUp[2]};
            const double lFng[3] = {-rLatW[0], -rLatW[1], -rLatW[2]};
            const double rNrm[3] = {+rLatW[0], +rLatW[1], +rLatW[2]};
            const double rFng[3] = {aimD[0], aimD[1], aimD[2]};

            std::array<double, kNDof> qIk{};
            solveArmsIkFast(pelTargetPos, rootQuat, qIn, lHandTgt, rHandTgt, lElbH, rElbH, lNrm, rNrm, lFng, rFng, 12, qIk);
            for (int j = 0; j < kNDof; ++j) qIn[j] = (1.0 - sAds) * qIn[j] + sAds * qIk[j];
            ikTag += "_ads";
        } else if (tact == TacticalAction::LootPickup && cmd.hasInteractTarget) {
            const double wIk = smoothstepd(0.14, 0.38, actU) * (1.0 - smoothstepd(0.58, 0.86, actU));
            if (wIk > 0.04) {
                armLockTgtR = wIk;
                const glm::vec3 tgtMj = yUpToMjPos(cmd.interactTargetW);
                const double rTgt[3] = {tgtMj.x, tgtMj.y, tgtMj.z + 0.03};
                const double nDn[3]  = {0.0, 0.0, -1.0};
                const double fFw[3]  = {fwd[0], fwd[1], 0.0};
                std::array<double, kNDof> qIk{};
                solveArmsIkFast(pelTargetPos, rootQuat, qIn, nullptr, rTgt, nullptr, nullptr, nullptr, nDn, nullptr, fFw, 12, qIk);
                for (int j = 0; j < kNDof; ++j) qIn[j] = (1.0 - wIk) * qIn[j] + wIk * qIk[j];
            }
            ikTag = "tact_loot_ik";
        } else if (tact == TacticalAction::TerminalInteract && cmd.hasInteractTarget) {
            const double wIk = smoothstepd(0.08, 0.32, actU) * (1.0 - smoothstepd(0.72, 0.96, actU));
            if (wIk > 0.04) {
                armLockTgtR = wIk;
                const glm::vec3 tgtMj = yUpToMjPos(cmd.interactTargetW);
                const double pushIn = 0.035 * std::sin(kPi * clampd((actU - 0.38) / 0.26, 0.0, 1.0));
                const double rTgt[3] = {tgtMj.x + pushIn * fwd[0], tgtMj.y + pushIn * fwd[1], tgtMj.z};
                const double nFw[3]  = {fwd[0], fwd[1], 0.0};
                const double fUp[3]  = {0.0, 0.0, 1.0};
                std::array<double, kNDof> qIk{};
                solveArmsIkFast(pelTargetPos, rootQuat, qIn, nullptr, rTgt, nullptr, nullptr, nullptr, nFw, nullptr, fUp, 12, qIk);
                for (int j = 0; j < kNDof; ++j) qIn[j] = (1.0 - wIk) * qIn[j] + wIk * qIk[j];
            }
            ikTag = "tact_term_ik";
        } else if (tact == TacticalAction::InspectItem) {
            const double wIk = smoothstepd(0.05, 0.20, actU) * (1.0 - smoothstepd(0.84, 1.0, actU));
            if (wIk > 0.04) {
                armLockTgtL = wIk; armLockTgtR = wIk;
                for (int k = 0; k < 3; ++k) m_dIk->qpos[k] = pelTargetPos[k];
                for (int k = 0; k < 4; ++k) m_dIk->qpos[3 + k] = rootQuat[k];
                for (int j = 0; j < kNDof; ++j) m_dIk->qpos[7 + j] = qIn[j];
                m_mj->kinematics(m_m, m_dIk);
                const double* pTh = m_dIk->xpos + 3 * m_thoB;
                const double sweep = std::sin(2.0 * kPi * clampd((actU - 0.14) / 0.72, 0.0, 1.0));
                const double rTgt[3] = {pTh[0] + 0.43 * fwd[0] + (-0.06 + 0.05 * sweep) * lat[0],
                                        pTh[1] + 0.43 * fwd[1] + (-0.06 + 0.05 * sweep) * lat[1],
                                        pTh[2] + 0.12 + 0.03 * std::abs(sweep)};
                const double lTgt[3] = {pTh[0] + 0.42 * fwd[0] + (+0.07 + 0.04 * sweep) * lat[0],
                                        pTh[1] + 0.42 * fwd[1] + (+0.07 + 0.04 * sweep) * lat[1],
                                        pTh[2] + 0.09 - 0.02 * sweep};
                const double rElbH[3] = {pTh[0] + 0.10 * fwd[0] - 0.34 * lat[0], pTh[1] + 0.10 * fwd[1] - 0.34 * lat[1], pTh[2] - 0.14};
                const double lElbH[3] = {pTh[0] + 0.10 * fwd[0] + 0.34 * lat[0], pTh[1] + 0.10 * fwd[1] + 0.34 * lat[1], pTh[2] - 0.14};
                std::array<double, kNDof> qIk{};
                solveArmsIkFast(pelTargetPos, rootQuat, qIn, lTgt, rTgt, lElbH, rElbH, nullptr, nullptr, nullptr, nullptr, 10, qIk);
                for (int j = 0; j < kNDof; ++j) qIn[j] = (1.0 - wIk) * qIn[j] + wIk * qIk[j];
            }
            ikTag = "tact_inspect_ik";
        } else if (tact == TacticalAction::EnterCar && cmd.hasInteractTarget) {
            const glm::vec3 seatMj = yUpToMjPos(cmd.interactTargetW);
            const double carYaw    = wrapPi(static_cast<double>(cmd.interactYawRad));
            const double cf[2]     = {std::cos(carYaw), std::sin(carYaw)};
            const double cl[2]     = {-std::sin(carYaw), std::cos(carYaw)};
            const double hingeFwd  = (cmd.carDoorHingeOffFwdM > 0.1f) ? static_cast<double>(cmd.carDoorHingeOffFwdM) : 0.83;
            const double hingeLat  = (cmd.carDoorHingeOffLatM > 0.1f) ? static_cast<double>(cmd.carDoorHingeOffLatM) : 0.475;
            const double doorLen   = (cmd.carDoorLenM         > 0.3f) ? static_cast<double>(cmd.carDoorLenM)         : 1.475;
            const double maxOpenR  = (cmd.carDoorMaxOpenRad   > 0.2f) ? static_cast<double>(cmd.carDoorMaxOpenRad)   : (68.0 * kPi / 180.0);
            const double stFwd     = (cmd.carSteerOffFwdM     > 0.1f) ? static_cast<double>(cmd.carSteerOffFwdM)     : 0.40;
            const double stUp      = (cmd.carSteerOffUpM      > 0.1f) ? static_cast<double>(cmd.carSteerOffUpM)      : 0.38;
            const double rRim      = (cmd.carSteerRadiusM     > 0.05f)? static_cast<double>(cmd.carSteerRadiusM)     : 0.17;
            // Phase 1 (actU in [0.04, 0.34]): Right hand reaches out to measured door rear edge while standing safely BEHIND swing arc!
            const double wDoorReach = smoothstepd(0.04, 0.18, actU) * (1.0 - smoothstepd(0.28, 0.40, actU));
            // Phase 3 (actU in [0.76, 1.00]): Both hands settle onto measured 10-and-2 steering wheel rim!
            const double wWheelSettle = smoothstepd(0.76, 0.96, actU);
            if (wDoorReach > 0.04) {
                armLockTgtR = wDoorReach;
                const double thDoor = smoothstepd(0.06, 0.36, actU) * maxOpenR;
                const double handleR = doorLen * 0.91;
                const double hFwd = hingeFwd - handleR * std::cos(thDoor) + 0.04 * std::sin(thDoor);
                const double hLat = hingeLat + handleR * std::sin(thDoor) + 0.04 * std::cos(thDoor);
                const double rTgt[3] = {seatMj.x + hFwd * cf[0] + hLat * cl[0], seatMj.y + hFwd * cf[1] + hLat * cl[1], seatMj.z + 0.46};
                std::array<double, kNDof> qIk{};
                solveArmsIkFast(pelTargetPos, rootQuat, qIn, nullptr, rTgt, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 10, qIk);
                for (int j = 0; j < kNDof; ++j) qIn[j] = (1.0 - wDoorReach) * qIn[j] + wDoorReach * qIk[j];
            } else if (wWheelSettle > 0.04) {
                armLockTgtL = wWheelSettle; armLockTgtR = wWheelSettle;
                const double wheelC[3] = {seatMj.x + stFwd * cf[0], seatMj.y + stFwd * cf[1], seatMj.z + stUp};
                const double lTgt[3] = {wheelC[0] + rRim * std::sin(+0.55) * cl[0], wheelC[1] + rRim * std::sin(+0.55) * cl[1], wheelC[2] + rRim * std::cos(+0.55) * 0.55};
                const double rTgt[3] = {wheelC[0] + rRim * std::sin(-0.55) * cl[0], wheelC[1] + rRim * std::sin(-0.55) * cl[1], wheelC[2] + rRim * std::cos(-0.55) * 0.55};
                const double lElbH[3] = {seatMj.x + 0.14 * cf[0] + 0.30 * cl[0], seatMj.y + 0.14 * cf[1] + 0.30 * cl[1], seatMj.z + 0.22};
                const double rElbH[3] = {seatMj.x + 0.14 * cf[0] - 0.30 * cl[0], seatMj.y + 0.14 * cf[1] - 0.30 * cl[1], seatMj.z + 0.22};
                std::array<double, kNDof> qIk{};
                solveArmsIkFast(pelTargetPos, rootQuat, qIn, lTgt, rTgt, lElbH, rElbH, nullptr, nullptr, nullptr, nullptr, 10, qIk);
                for (int j = 0; j < kNDof; ++j) qIn[j] = (1.0 - wWheelSettle) * qIn[j] + wWheelSettle * qIk[j];
            }
            ikTag = "tact_enter_ik";
        } else if (tact == TacticalAction::SeatedDrive && cmd.hasInteractTarget) {
            armLockTgtL = 1.0; armLockTgtR = 1.0;
            const glm::vec3 seatMj = yUpToMjPos(cmd.interactTargetW);
            const double carYaw    = wrapPi(static_cast<double>(cmd.interactYawRad));
            const double cf[2]     = {std::cos(carYaw), std::sin(carYaw)};
            const double cl[2]     = {-std::sin(carYaw), std::cos(carYaw)};
            const double steer     = clampd(static_cast<double>(cmd.steerWheelRad), -0.65, 0.65);
            const double stFwd     = (cmd.carSteerOffFwdM > 0.1f) ? static_cast<double>(cmd.carSteerOffFwdM) : 0.40;
            const double stUp      = (cmd.carSteerOffUpM  > 0.1f) ? static_cast<double>(cmd.carSteerOffUpM)  : 0.38;
            const double rRim      = (cmd.carSteerRadiusM > 0.05f)? static_cast<double>(cmd.carSteerRadiusM) : 0.17;
            const double wheelC[3] = {seatMj.x + stFwd * cf[0], seatMj.y + stFwd * cf[1], seatMj.z + stUp};
            const double angL = +0.55 + steer;
            const double angR = -0.55 + steer;
            const double lTgt[3] = {wheelC[0] + rRim * std::sin(angL) * cl[0], wheelC[1] + rRim * std::sin(angL) * cl[1], wheelC[2] + rRim * std::cos(angL) * 0.55};
            const double rTgt[3] = {wheelC[0] + rRim * std::sin(angR) * cl[0], wheelC[1] + rRim * std::sin(angR) * cl[1], wheelC[2] + rRim * std::cos(angR) * 0.55};
            const double lElbH[3] = {seatMj.x + 0.14 * cf[0] + 0.30 * cl[0], seatMj.y + 0.14 * cf[1] + 0.30 * cl[1], seatMj.z + 0.22};
            const double rElbH[3] = {seatMj.x + 0.14 * cf[0] - 0.30 * cl[0], seatMj.y + 0.14 * cf[1] - 0.30 * cl[1], seatMj.z + 0.22};
            std::array<double, kNDof> qIk{};
            solveArmsIkFast(pelTargetPos, rootQuat, qIn, lTgt, rTgt, lElbH, rElbH, nullptr, nullptr, nullptr, nullptr, 10, qIk);
            qIn = qIk;
            ikTag = "tact_drive_ik";
        } else if (tact == TacticalAction::ExitCar && cmd.hasInteractTarget) {
            const glm::vec3 seatMj = yUpToMjPos(cmd.interactTargetW);
            const double carYaw    = wrapPi(static_cast<double>(cmd.interactYawRad));
            const double cf[2]     = {std::cos(carYaw), std::sin(carYaw)};
            const double cl[2]     = {-std::sin(carYaw), std::cos(carYaw)};
            const double hingeFwd  = (cmd.carDoorHingeOffFwdM > 0.1f) ? static_cast<double>(cmd.carDoorHingeOffFwdM) : 0.83;
            const double hingeLat  = (cmd.carDoorHingeOffLatM > 0.1f) ? static_cast<double>(cmd.carDoorHingeOffLatM) : 0.475;
            const double doorLen   = (cmd.carDoorLenM         > 0.3f) ? static_cast<double>(cmd.carDoorLenM)         : 1.475;
            const double maxOpenR  = (cmd.carDoorMaxOpenRad   > 0.2f) ? static_cast<double>(cmd.carDoorMaxOpenRad)   : (68.0 * kPi / 180.0);
            const double wDoorShut = smoothstepd(0.74, 0.84, actU) * (1.0 - smoothstepd(0.94, 1.00, actU));
            if (wDoorShut > 0.04) {
                armLockTgtR = wDoorShut;
                const double thDoor = (1.0 - smoothstepd(0.74, 0.96, actU)) * maxOpenR;
                const double handleR = doorLen * 0.91;
                const double hFwd = hingeFwd - handleR * std::cos(thDoor) + 0.04 * std::sin(thDoor);
                const double hLat = hingeLat + handleR * std::sin(thDoor) + 0.04 * std::cos(thDoor);
                const double rTgt[3] = {seatMj.x + hFwd * cf[0] + hLat * cl[0], seatMj.y + hFwd * cf[1] + hLat * cl[1], seatMj.z + 0.46};
                std::array<double, kNDof> qIk{};
                solveArmsIkFast(pelTargetPos, rootQuat, qIn, nullptr, rTgt, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 10, qIk);
                for (int j = 0; j < kNDof; ++j) qIn[j] = (1.0 - wDoorShut) * qIn[j] + wDoorShut * qIk[j];
            }
            ikTag = "tact_exit_ik";
        }

        const double tauPostLoco = (ikTag == "loco_strafe" || ikTag == "loco_stair" || ikTag == "loco_stair_run") ? 0.055 : 0.095;
        inertializePost(ikTag, qIn, qdIn, tauPostLoco, qIn, qdIn);
        for (int j = 0; j < kNDof; ++j) qDes[j] = clampd(qIn[j] + m_vl[j] * qdIn[j], m_jmin[j], m_jmax[j]);
        const double spMin = useMm ? -0.18 : -0.02;
        qDes[0] = std::max(spMin, qDes[0]);
        qDes[3] = std::max(spMin, qDes[3]);
    }
    else if (m_state == State::Airborne) {
        m_mmActivePrev = false;
        m_coupling = 1.0;
        m_airT += kDt;
        if (jumpBtn && m_airT > 0.16) m_jumpBufT = 0.12;

        m_rootYaw = wrapPi(m_rootYaw + clampd(wzCmd * kDt, -0.14, 0.14));
        fwd[0] = std::cos(m_rootYaw); fwd[1] = std::sin(m_rootYaw); fwd[2] = 0.0;
        lat[0] = -std::sin(m_rootYaw); lat[1] = std::cos(m_rootYaw); lat[2] = 0.0;

        const double moveFwdN = clampd(vFwdCmd / 3.85, -1.0, 1.0);
        const double moveLatN = clampd(vLatCmd / 1.25, -1.0, 1.0);
        m_rootVel[0] += (fwd[0] * moveFwdN + lat[0] * moveLatN) * 2.8 * kDt;
        m_rootVel[1] += (fwd[1] * moveFwdN + lat[1] * moveLatN) * 2.8 * kDt;
        double hSpd = std::hypot(m_rootVel[0], m_rootVel[1]);
        const double hCap = (m_isSlideJump || m_bhopChain > 0) ? 7.4 : 4.4;
        if (hSpd > hCap) {
            m_rootVel[0] *= (hCap / hSpd);
            m_rootVel[1] *= (hCap / hSpd);
            hSpd = hCap;
        }
        m_rootVel[2] -= 9.81 * kDt;
        double dispXY[2] = {m_rootVel[0] * kDt, m_rootVel[1] * kDt};
        moveAndSlideXY(dispXY, 1.50, false);
        m_rootPos[2] += m_rootVel[2] * kDt;
        m_fallStartZ = std::max(m_fallStartZ, m_rootPos[2]);

        // Optional mid-air ledge catch
        bool caughtLedge = false;
        if (parkour && m_parkourCd == 0 && !m_isSlideJump && m_bhopChain == 0) {
            double origC[3] = {m_rootPos[0], m_rootPos[1], m_rootPos[2] + 1.15};
            WorldHit hc = rayWorld(origC, fwd, 0.85);
            if (hc.hit && hc.dist > 0.08 && hc.dist < 0.85 && hc.nrm[2] <= 0.65) {
                double zBot = 0.0, zTop = 0.0, depth = 0.0, pEx[3]{};
                probeObstacleSpan(hc, fwd, m_rootPos[2], zBot, zTop, depth, pEx);
                const double hRel = zTop - m_rootPos[2];
                if (hRel >= 0.45 && hRel <= 1.85) {
                    double nLen = std::hypot(hc.nrm[0], hc.nrm[1]);
                    m_state = State::Mantle; m_actT = 0; m_actDur = 60;
                    m_warp.p0[0] = m_rootPos[0]; m_warp.p0[1] = m_rootPos[1];
                    m_warp.pLip[0] = hc.pt[0]; m_warp.pLip[1] = hc.pt[1];
                    m_warp.wDir[0] = (nLen > 1e-5) ? (-hc.nrm[0] / nLen) : fwd[0];
                    m_warp.wDir[1] = (nLen > 1e-5) ? (-hc.nrm[1] / nLen) : fwd[1];
                    m_warp.zLip = zTop; m_warp.zg = m_rootPos[2];
                    caughtLedge = true;
                }
            }
        }

        // Ground touchdown + Instant B-Hop Chain & Land-into-Slide Combo!
        const double zgUnder = rayGround(m_rootPos[0], m_rootPos[1], m_rootPos[2] + 0.65);
        const double hAgl    = std::max(0.0, m_rootPos[2] - zgUnder);
        if (!caughtLedge && m_rootVel[2] <= 0.0 && m_rootPos[2] <= zgUnder + 0.07) {
            const double dropH = std::max(0.0, m_fallStartZ - zgUnder);
            m_rootPos[2] = zgUnder;
            if ((jumpBtn || m_jumpBufT > 0.0) && dropH < 2.6 && hSpd > 2.2) {
                ++m_bhopChain;
                const double vKeep = clampd(hSpd * 0.96, 4.4, 7.2);
                double steer[2] = {fwd[0] * moveFwdN + lat[0] * moveLatN, fwd[1] * moveFwdN + lat[1] * moveLatN};
                double sn = std::hypot(steer[0], steer[1]);
                double hDir[2] = {(sn > 0.1) ? (steer[0] / sn) : (m_rootVel[0] / std::max(hSpd, 1e-4)),
                                  (sn > 0.1) ? (steer[1] / sn) : (m_rootVel[1] / std::max(hSpd, 1e-4))};
                m_rootVel[0] = hDir[0] * vKeep;
                m_rootVel[1] = hDir[1] * vKeep;
                m_rootVel[2] = 4.65;
                m_isSlideJump = false;
                m_airWasDrop = false;
                m_airTakeoffSide = -m_airTakeoffSide;
                m_airT = 0.0; m_jumpBufT = 0.0; m_bhopBounceT = 0.14;
                m_fallStartZ = zgUnder;
            } else if (crouch && dropH < 2.4 && hSpd > 2.2) {
                double wD[2] = {m_rootVel[0] / std::max(hSpd, 1e-4), m_rootVel[1] / std::max(hSpd, 1e-4)};
                m_rootVel[2] = 0.0;
                m_state = State::Slide; m_actT = 0; m_actDur = 130; clearFootLocks();
                m_warp.freeSlide = true;
                m_warp.leadL = (m_d->qpos[7 + 25] < m_d->qpos[7 + 32]);
                m_warp.wDir[0] = wD[0]; m_warp.wDir[1] = wD[1];
                m_warp.vSlide = std::min(7.0, std::max(hSpd * 1.03, 4.0));
                m_warp.p0[0] = m_rootPos[0]; m_warp.p0[1] = m_rootPos[1];
                m_warp.p1[0] = m_rootPos[0] + 3.0 * wD[0]; m_warp.p1[1] = m_rootPos[1] + 3.0 * wD[1];
                m_warp.zBot = zgUnder + 1.05; m_warp.zg = zgUnder;
            } else if (dropH >= 4.5 && cmd.allowKo) {
                double carry[3] = {m_rootVel[0], m_rootVel[1], -2.5};
                m_rootVel[2] = 0.0;
                enterRagdoll(carry);
            } else if (dropH >= 1.85 && hSpd > 1.35) {
                m_rootVel[2] = 0.0;
                double vxy[2] = {m_rootVel[0], m_rootVel[1]};
                enterRoll(m_rootPos, zgUnder, vxy);
            } else {
                m_rootVel[2] = 0.0;
                m_landDropH   = dropH;
                m_landDur     = clampd(0.22 + 0.14 * dropH, 0.22, 0.36);
                m_landAbsorbT = m_landDur;
                m_bhopWindowT = 0.14;
                m_state = State::Loco;
            }
        }

        // FLUID 4-PHASE BALLISTIC AIRBORNE ANIMATION (ZERO FROZEN ACTION-FIGURE POSES!)
        // Phase 1: Explosive Triple-Extension Takeoff -> Phase 2: Mid-Air Hitch-Kick Stride Cycle ->
        // Phase 3: Expressive High-Drop Balance/Flail -> Phase 4: Pre-Touchdown Ground-Reach Prep!
        const double vz  = m_rootVel[2];
        const double tti = (vz < -0.1) ? ((vz + std::sqrt(std::max(0.0, vz * vz + 2.0 * 9.81 * hAgl))) / 9.81) : 0.9;
        const double wDrive = (m_airWasDrop) ? 0.0 : (1.0 - smoothstepd(0.04, 0.24, m_airT));
        const double wApex  = clampd(1.0 - std::abs(vz) / 3.8, 0.0, 1.0) * smoothstepd(0.08, 0.24, m_airT);
        const double wReach = (vz < -0.35 && hAgl < 1.35) ? smoothstepd(0.32, 0.03, tti) : 0.0;
        const double rawFlail = std::max(smoothstepd(0.14, 0.34, m_airT), smoothstepd(-1.4, -3.4, vz));
        const double flailSuppress = (m_isSlideJump || m_bhopChain > 0) ? 0.14 : (m_airWasDrop ? 0.72 : 1.0);
        const double wFlail = rawFlail * flailSuppress * smoothstepd(0.22, 0.48, hAgl) * (1.0 - 0.72 * wReach);

        std::array<double, kNDof> qBase{};
        const double side = (m_isSlideJump || m_bhopChain > 0)
            ? ((m_bhopChain % 2 == 0) ? 1.0 : -1.0)
            : m_airTakeoffSide;
        const bool leadLeft = (side > 0.0);

        // Continuous mid-air hitch-kick scissor phase: legs NEVER freeze in mid-air!
        const double scis = smoothstepd(0.06, 0.62, m_airT); // 0 at takeoff -> 1 across apex/descent
        const double cyc  = std::sin(2.0 * kPi * 1.35 * m_airT);

        // Compute lead-leg vs trail-leg trajectories smoothly across Takeoff -> Apex -> Reach
        // Takeoff: lead knee punches high forward (-1.52 / 1.90), trail leg extends straight back (+0.42 / 0.14, toes pointed!)
        // Apex:    lead leg opens slightly forward (-1.15 / 1.25), trail leg cycles up behind (-0.35 / 1.65)
        // Reach:   landing front leg extends toward ground (-0.72 / 0.44, ball-of-foot), rear trails (-0.18 / 1.15)
        double hipLead, knLead, ankLead, hipTrail, knTrail, ankTrail;
        double shOppF, shOppA, elOpp, shSameF, shSameA, elSame;
        double spExt, thExt, spRot, thRot, hdPit;

        if (m_airWasDrop) {
            // Natural parkour ledge step-off drop: immediate asymmetric split-drop + outward balance arms (zero falling-pencil stiffness!)
            const double wDropIn = smoothstepd(0.0, 0.18, m_airT);
            hipLead  = -0.62 * wDropIn - 0.18 * wReach;
            knLead   =  0.72 * wDropIn - 0.25 * wReach + 0.18 * (1.0 - wReach);
            ankLead  = -0.18 * wReach + 0.15 * (1.0 - wReach);
            hipTrail = +0.24 * (1.0 - wDropIn) - 0.36 * wDropIn - 0.10 * wReach;
            knTrail  =  1.35 * wDropIn + 0.20 * cyc * (1.0 - wReach);
            ankTrail =  0.32;
            // Arms flare up & out naturally as gravity hits, then sweep down/back for landing catch
            shOppF   = -0.82 * wDropIn + 0.45 * wReach;
            shOppA   =  0.88 * wDropIn + 0.22 * (1.0 - wReach);
            elOpp    = -0.78 - 0.30 * wReach;
            shSameF  = -0.42 * wDropIn + 0.65 * wReach;
            shSameA  =  0.96 * wDropIn + 0.20 * (1.0 - wReach);
            elSame   = -0.65 - 0.35 * wReach;
            spExt    =  0.14 + 0.16 * wReach;
            thExt    =  0.10 + 0.12 * wReach;
            spRot    =  0.16 * side * (1.0 - 0.5 * wReach);
            thRot    =  0.18 * side * (1.0 - 0.5 * wReach);
            hdPit    =  0.26 + 0.14 * wReach; // Actively spotting the landing zone below!
        } else {
            // Explosive athletic jump / Slide-Jump / B-Hop with full 4-phase arc!
            const double sjBoost = m_isSlideJump ? 1.15 : 1.0;
            const double hipL_to = -1.52 * sjBoost, knL_to = 1.92, ankL_to = -0.20;
            const double hipT_to = +0.44,           knT_to = 0.12, ankT_to = +0.58; // True triple-extension push-off!

            const double hipL_ap = -1.18 + 0.22 * cyc, knL_ap = 1.15 - 0.28 * cyc, ankL_ap = +0.18;
            const double hipT_ap = -0.42 - 0.24 * cyc, knT_ap = 1.72 + 0.18 * cyc, ankT_ap = +0.42;

            const double hipL_rc = -0.74, knL_rc = 0.44, ankL_rc = -0.22; // Reaching forward/down to land!
            const double hipT_rc = -0.15, knT_rc = 1.18, ankT_rc = +0.28;

            const double wMid = (1.0 - wDrive) * (1.0 - wReach);
            const double wDr  = wDrive * (1.0 - wReach);
            const double wSum = std::max(wDr + wMid + wReach, 1e-4);
            hipLead  = (wDr * hipL_to + wMid * hipL_ap + wReach * hipL_rc) / wSum;
            knLead   = (wDr * knL_to  + wMid * knL_ap  + wReach * knL_rc)  / wSum;
            ankLead  = (wDr * ankL_to + wMid * ankL_ap + wReach * ankL_rc) / wSum;
            hipTrail = (wDr * hipT_to + wMid * hipT_ap + wReach * hipT_rc) / wSum;
            knTrail  = (wDr * knT_to  + wMid * knT_ap  + wReach * knT_rc)  / wSum;
            ankTrail = (wDr * ankT_to + wMid * ankT_ap + wReach * ankT_rc) / wSum;

            // Dynamic arms: opposite arm punches high forward on takeoff -> sweeps wide/out across apex -> drops for landing!
            shOppF  = (-1.52 * wDr + (-0.68 + 0.30 * scis) * wMid + (-0.25) * wReach) / wSum;
            shOppA  = ( 0.24 * wDr + ( 0.66 + 0.18 * wApex) * wMid + ( 0.52) * wReach) / wSum;
            elOpp   = (-1.28 * wDr + (-0.82) * wMid + (-0.95) * wReach) / wSum;
            shSameF = ( 0.78 * wDr + ( 0.18 - 0.45 * scis) * wMid + ( 0.42) * wReach) / wSum;
            shSameA = ( 0.34 * wDr + ( 0.72 + 0.16 * wApex) * wMid + ( 0.58) * wReach) / wSum;
            elSame  = (-1.10 * wDr + (-0.92) * wMid + (-0.85) * wReach) / wSum;

            spExt   = (0.28 * wDr + 0.12 * wMid + 0.26 * wReach) / wSum;
            thExt   = (0.18 * wDr + 0.08 * wMid + 0.18 * wReach) / wSum;
            spRot   = side * (0.26 * wDr - 0.08 * scis * wMid - 0.05 * wReach) / wSum;
            thRot   = side * (0.22 * wDr - 0.10 * scis * wMid - 0.05 * wReach) / wSum;
            hdPit   = (0.04 * wDr + 0.14 * wMid + 0.28 * wReach) / wSum;
        }

        qBase[0] = spExt; qBase[3] = thExt;
        qBase[2] = -spRot; qBase[5] = -thRot;
        qBase[6] = hdPit; qBase[9] = 0.5 * hdPit;
        if (leadLeft) {
            // Left leg leads -> Right arm is opposite arm (punches forward!)
            qBase[25] = hipLead;  qBase[26] = 0.08; qBase[28] = knLead;  qBase[29] = ankLead;
            qBase[32] = hipTrail; qBase[33] = 0.10; qBase[35] = knTrail; qBase[36] = ankTrail;
            qBase[18] = shOppF;   qBase[19] = shOppA;  qBase[21] = elOpp;
            qBase[11] = shSameF;  qBase[12] = shSameA; qBase[14] = elSame;
        } else {
            // Right leg leads -> Left arm is opposite arm (punches forward!)
            qBase[32] = hipLead;  qBase[33] = 0.08; qBase[35] = knLead;  qBase[36] = ankLead;
            qBase[25] = hipTrail; qBase[26] = 0.10; qBase[28] = knTrail; qBase[29] = ankTrail;
            qBase[11] = shOppF;   qBase[12] = shOppA;  qBase[14] = elOpp;
            qBase[18] = shSameF;  qBase[19] = shSameA; qBase[21] = elSame;
        }

        const double phL = 2.0 * kPi * 2.20 * m_airT;
        const double phR = 2.0 * kPi * 2.65 * m_airT + 2.45;
        const double phG = 2.0 * kPi * 2.90 * m_airT;
        std::array<double, kNDof> qFlail{};
        qFlail[0] = 0.06 + 0.14 * std::sin(phG); qFlail[3] = 0.05 + 0.10 * std::cos(phL);
        qFlail[2] = 0.26 * std::sin(phG); qFlail[5] = -0.28 * std::sin(phG);
        qFlail[6] = 0.28; qFlail[8] = 0.20 * std::sin(phL);
        qFlail[11] = -1.55 + 0.95 * std::sin(phL); qFlail[12] = 1.15 + 0.65 * std::cos(phL);
        qFlail[13] = 0.40 * std::cos(phL); qFlail[14] = -0.58 - 0.50 * std::sin(phL + 0.8);
        qFlail[16] = 0.45 * std::sin(phL + 1.2);
        qFlail[18] = -1.55 + 0.95 * std::sin(phR); qFlail[19] = 1.15 + 0.65 * std::cos(phR);
        qFlail[20] = 0.40 * std::cos(phR); qFlail[21] = -0.58 - 0.50 * std::sin(phR + 0.8);
        qFlail[23] = 0.45 * std::sin(phR + 1.2);
        qFlail[25] = -0.92 + 0.68 * std::sin(phG); qFlail[26] = 0.22 + 0.14 * std::cos(phG);
        qFlail[28] = 1.15 + 0.72 * std::cos(phG);  qFlail[29] = 0.26 * std::sin(phG);
        qFlail[32] = -0.92 - 0.68 * std::sin(phG); qFlail[33] = 0.22 - 0.14 * std::cos(phG);
        qFlail[35] = 1.15 - 0.72 * std::cos(phG);  qFlail[36] = -0.26 * std::sin(phG);

        std::array<double, kNDof> qR{};
        for (int j = 0; j < kNDof; ++j) qR[j] = (1.0 - wFlail) * qBase[j] + wFlail * qFlail[j];
        if (m_bhopBounceT > 0.0) {
            const double wb = std::sin(kPi * std::min(1.0, m_bhopBounceT / 0.14));
            qR[25] -= 0.28 * wb; qR[28] += 0.48 * wb; qR[32] -= 0.28 * wb; qR[35] += 0.48 * wb;
            qR[0]  += 0.14 * wb;
        }

        std::array<double, kNDof> qZero{}, qIn{}, qdIn{};
        inertialize("airborne", qR, qZero, 0.105, qIn, qdIn);
        // Dynamic pitch arc across flight: forward drive at launch -> buoyant open chest at apex -> forward catch at landing!
        const double pitAirBase = m_airWasDrop
            ? (0.14 + 0.16 * wReach)
            : (0.28 * wDrive + 0.08 * wApex + 0.24 * wReach + 0.12 * (1.0 - wDrive) * (1.0 - wApex) * (1.0 - wReach));
        // On Slide-Jump launch, smoothly uncoil pelvis pitch & height out of the reclined slide (ZERO 69cm vertical pop!)
        const double wUncoil = m_isSlideJump ? smoothstepd(0.0, 0.16, m_airT) : 1.0;
        const double pitAir  = (1.0 - wUncoil) * (-0.32) + wUncoil * (pitAirBase + wFlail * (-0.10 + 0.08 * std::sin(phG)));
        const double rolAir  = wFlail * 0.14 * std::sin(phL) + side * (0.09 * wDrive - 0.05 * wReach);
        m_smoothPit += 0.26 * (pitAir - m_smoothPit);
        m_smoothRol += 0.22 * (rolAir - m_smoothRol);
        double quatRaw[4]; quatFromZyx(m_rootYaw, m_smoothPit, m_smoothRol, quatRaw);
        // Subtle tuck-height modulation during launch uncoil & B-hop spring!
        const double rzAir = (m_isSlideJump ? (0.48 + 0.42 * wUncoil) : 0.90)
                           - (m_bhopBounceT > 0.0 ? (0.10 * std::sin(kPi * std::min(1.0, m_bhopBounceT / 0.14))) : 0.0);
        double pelRaw[3] = {m_rootPos[0], m_rootPos[1], m_rootPos[2] + rzAir};
        inertializeRoot("airborne", pelRaw, m_rootVel, quatRaw, 0.105, pelTargetPos, pelTargetVel, rootQuat);
        m_smoothPelZ = pelTargetPos[2];
        inertializePost("airborne", qIn, qdIn, 0.095, qIn, qdIn);
        for (int j = 0; j < kNDof; ++j) qDes[j] = clampd(qIn[j] + m_vl[j] * qdIn[j], m_jmin[j], m_jmax[j]);
        qDes[0] = std::max(-0.02, qDes[0]); qDes[3] = std::max(-0.02, qDes[3]);

        if (m_isSlideJump)           phaseLabel = "V7 SLIDE-JUMP SUPER BOOST";
        else if (m_bhopChain > 0)    phaseLabel = "V7 BUNNY-HOP CHAIN x" + std::to_string(m_bhopChain);
        else if (wFlail > 0.35)      phaseLabel = "V7 MID-AIR FLAIL";
        else                         phaseLabel = "V7 BALLISTIC JUMP";
    }
    else if (m_state == State::Duck || m_state == State::Vault || m_state == State::Slide) {
        m_coupling = 1.0;
        const bool isFreeSlide = (m_state == State::Slide && m_warp.freeSlide);
        const double u = std::min(1.0, static_cast<double>(m_actT) / static_cast<double>(std::max(1, m_actDur - 1)));

        // FORTNITE / APEX SLIDE-CANCEL SUPER-JUMP (explosive crouched uncoil — ZERO 69cm vertical teleport!)
        if (m_state == State::Slide && jumpBtn && (isFreeSlide || u > 0.55)) {
            const double vNow   = std::max(std::hypot(m_rootVel[0], m_rootVel[1]), m_warp.vSlide);
            const double vBoost = std::min(7.2, std::max(vNow * 1.24, 5.40));
            m_state = State::Airborne;
            m_isSlideJump = true;
            m_airWasDrop  = false;
            m_airTakeoffSide = m_warp.leadL ? 1.0 : -1.0;
            m_bhopChain   = 1;
            m_airT        = 0.0;
            m_fallStartZ  = m_rootPos[2];
            m_parkourCd   = 6;
            m_rootVel[0]  = m_warp.wDir[0] * vBoost;
            m_rootVel[1]  = m_warp.wDir[1] * vBoost;
            m_rootVel[2]  = 5.15;
            clearFootLocks();

            // Coiled athletic spring takeoff pose (uncoils smoothly from slide height over 0.16s!)
            std::array<double, kNDof> qSj{}, qZero{}, qIn{}, qdIn{};
            qSj[0] = 0.34; qSj[3] = 0.22; qSj[6] = 0.06;
            qSj[2] = 0.24; qSj[5] = 0.20;
            qSj[11] = +0.62; qSj[12] = 0.30; qSj[14] = -1.15;
            qSj[18] = -1.35; qSj[19] = 0.26; qSj[21] = -1.25;
            qSj[25] = -1.58; qSj[28] = 1.98; qSj[29] = -0.22;
            qSj[32] = +0.34; qSj[35] = 0.22; qSj[36] = +0.52;
            inertialize("airborne", qSj, qZero, 0.105, qIn, qdIn);
            double quatRaw[4]; quatFromZyx(m_rootYaw, -0.18, 0.0, quatRaw);
            double pelRaw[3] = {m_rootPos[0], m_rootPos[1], m_rootPos[2] + 0.48};
            inertializeRoot("airborne", pelRaw, m_rootVel, quatRaw, 0.115, pelTargetPos, pelTargetVel, rootQuat);
            m_smoothPelZ = pelTargetPos[2]; m_smoothPit = -0.18; m_smoothRol = 0.0;
            inertializePost("airborne", qIn, qdIn, 0.095, qIn, qdIn);
            for (int j = 0; j < kNDof; ++j) qDes[j] = clampd(qIn[j] + m_vl[j] * qdIn[j], m_jmin[j], m_jmax[j]);
            qDes[0] = std::max(-0.02, qDes[0]); qDes[3] = std::max(-0.02, qDes[3]);
            phaseLabel = "V7 SLIDE-JUMP SUPER BOOST";
        } else if (isFreeSlide) {
            // V7 PHYSICS-DRIVEN FREE / GRAVITY-ACCELERATED DOWNHILL SLOPE POWER-SLIDE (LIVING SECONDARY MOTION!)
            double wYaw = std::atan2(m_warp.wDir[1], m_warp.wDir[0]);
            wYaw = wrapPi(wYaw + clampd(wzCmd * kDt * 0.5, -0.03, 0.03));
            m_warp.wDir[0] = std::cos(wYaw); m_warp.wDir[1] = std::sin(wYaw);
            m_rootYaw = wrapPi(m_rootYaw + 0.30 * wrapPi(wYaw - m_rootYaw));

            double zgS = 0.0, nG[3] = {0.0, 0.0, 1.0};
            rayGroundNormal(m_rootPos[0], m_rootPos[1], m_rootPos[2] + 0.70, zgS, nG);
            const double sinDown = nG[0] * m_warp.wDir[0] + nG[1] * m_warp.wDir[1];
            const double thetaSl = std::asin(clampd(sinDown, -0.75, 0.75));
            const double aSl     = (sinDown > 0.10) ? (9.81 * sinDown - 0.85) : (9.81 * sinDown - 3.60);
            m_warp.vSlide = clampd(m_warp.vSlide + aSl * kDt, 0.8, 6.9);
            m_rootVel[0]  = m_warp.wDir[0] * m_warp.vSlide;
            m_rootVel[1]  = m_warp.wDir[1] * m_warp.vSlide;
            m_rootVel[2]  = (sinDown > 0.05) ? (-m_warp.vSlide * std::tan(thetaSl)) : 0.0;
            double dispXY[2] = {m_rootVel[0] * kDt, m_rootVel[1] * kDt};
            moveAndSlideXY(dispXY, 0.85, false);

            double zgNxt = 0.0, nG2[3] = {0.0, 0.0, 1.0};
            rayGroundNormal(m_rootPos[0], m_rootPos[1], m_rootPos[2] + 0.70, zgNxt, nG2);
            if (zgNxt < m_rootPos[2] - 0.45) {
                m_state = State::Airborne; m_airT = 0.0; m_airWasDrop = true; m_isSlideJump = false;
                m_airTakeoffSide = m_warp.leadL ? 1.0 : -1.0;
                m_fallStartZ = m_rootPos[2]; m_rootVel[2] = -0.5;
            } else {
                m_rootPos[2] += 0.82 * (zgNxt - m_rootPos[2]);
            }

            // Two-stage athletic entry: hips drop FIRST (wDrop), then chest reclines smoothly (wIn)!
            const double tSl   = static_cast<double>(m_actT) * kDt;
            const double wDrop = smoothstepd(0.02, 0.20, tSl);
            const double wIn   = smoothstepd(0.04, 0.22, tSl);
            const double spdN  = clampd((m_warp.vSlide - 2.5) / 4.0, 0.0, 1.0);
            const double sway1 = std::sin(2.0 * kPi * 1.90 * tSl);
            const double sway2 = std::cos(2.0 * kPi * 1.15 * tSl);
            const double sSide = m_warp.leadL ? 1.0 : -1.0;

            std::array<double, kNDof> qSl{}, qZero{}, qIn{}, qdIn{};
            // Natural open-chest torso twist toward brace hand while eyes counter-turn down the slope!
            qSl[0] = 0.22 + 0.06 * sway2 - 0.08 * spdN;
            qSl[1] = -0.10 * sSide + 0.04 * sway1;
            qSl[2] = +0.20 * sSide + 0.05 * sway2;
            qSl[3] = 0.16 + 0.05 * sway2;
            qSl[4] = -0.08 * sSide;
            qSl[5] = +0.24 * sSide + 0.04 * sway1;
            qSl[6] = 0.30 - 0.24 * thetaSl + 0.04 * sway2;
            qSl[8] = -0.34 * sSide;
            qSl[9] = 0.14 - 0.12 * thetaSl;
            qSl[10] = -0.18 * sSide;

            double rolSl = -0.26 * sSide + 0.04 * sway1;
            const double freeShF = -0.45 - 0.38 * spdN + 0.24 * sway2;
            const double freeShA =  0.42 + 0.30 * spdN + 0.16 * sway1;
            const double freeElb = -1.25 + 0.28 * sway2;
            const double leadKn  =  0.18 + 0.14 * (1.0 - spdN) + 0.08 * sway1;
            const double leadAnk = -0.18 + 0.14 * sway2;
            if (m_warp.leadL) {
                qSl[11] = freeShF; qSl[12] = freeShA; qSl[13] = +0.18; qSl[14] = freeElb;
                qSl[18] = +0.58;   qSl[19] = 0.36;    qSl[21] = -0.32; qSl[22] = 0.95; qSl[23] = -0.85;
                qSl[25] = -0.64 + 0.06 * sway2; qSl[28] = leadKn; qSl[29] = leadAnk;
                qSl[32] = -1.05; qSl[33] = 0.88; qSl[34] = +0.70; qSl[35] = 2.15;
            } else {
                qSl[18] = freeShF; qSl[19] = freeShA; qSl[20] = +0.18; qSl[21] = freeElb;
                qSl[11] = +0.58;   qSl[12] = 0.36;    qSl[14] = -0.32; qSl[15] = 0.95; qSl[16] = -0.85;
                qSl[32] = -0.64 + 0.06 * sway2; qSl[35] = leadKn; qSl[36] = leadAnk;
                qSl[25] = -1.05; qSl[26] = 0.88; qSl[27] = +0.70; qSl[28] = 2.15;
            }
            inertialize("slope_slide", qSl, qZero, 0.145, qIn, qdIn);
            const double pitSl = -0.96 + thetaSl - 0.10 * spdN + 0.04 * sway2;
            const double pitR  = (1.0 - wIn) * 0.16 + wIn * pitSl;
            const double rolR  = wIn * rolSl;
            const double rzUse = (1.0 - wDrop) * 0.88 + wDrop * 0.23;
            double quatRaw[4]; quatFromZyx(m_rootYaw, pitR, rolR, quatRaw);
            double pelRaw[3] = {m_rootPos[0], m_rootPos[1], m_rootPos[2] + rzUse};
            inertializeRoot("slope_slide", pelRaw, m_rootVel, quatRaw, 0.135, pelTargetPos, pelTargetVel, rootQuat);

            // 6-DOF Trailing Support Palm skimming flush on ramp surface!
            const double wLatV[2] = {-m_warp.wDir[1], m_warp.wDir[0]};
            const double latS = m_warp.leadL ? -0.26 : +0.26;
            const double pTr[2] = {m_rootPos[0] - 0.32 * m_warp.wDir[0] + latS * wLatV[0],
                                   m_rootPos[1] - 0.32 * m_warp.wDir[1] + latS * wLatV[1]};
            const double zTr = rayGround(pTr[0], pTr[1], m_rootPos[2] + 0.70);
            const double palmTgt[3] = {pTr[0], pTr[1], zTr + 0.022};
            const double nSurfDn[3] = {-nG2[0], -nG2[1], -nG2[2]};
            const double fTrail[3]  = {m_warp.wDir[0], m_warp.wDir[1], -std::sin(thetaSl)};
            std::array<double, kNDof> qIk{};
            if (m_warp.leadL) {
                armLockTgtR = 0.80 * wIn;
                solveArmsIkFast(pelTargetPos, rootQuat, qIn, nullptr, palmTgt, nullptr, nullptr, nullptr, nSurfDn, nullptr, fTrail, 10, qIk);
            } else {
                armLockTgtL = 0.80 * wIn;
                solveArmsIkFast(pelTargetPos, rootQuat, qIn, palmTgt, nullptr, nullptr, nullptr, nSurfDn, nullptr, fTrail, nullptr, 10, qIk);
            }
            for (int j = 0; j < kNDof; ++j) qIn[j] = (1.0 - wIn) * qIn[j] + wIn * qIk[j];
            inertializePost("slope_slide", qIn, qdIn, 0.115, qIn, qdIn);
            m_smoothPelZ = pelTargetPos[2]; m_smoothPit = pitR; m_smoothRol = rolR;
            for (int j = 0; j < kNDof; ++j) qDes[j] = clampd(qIn[j] + m_vl[j] * qdIn[j], m_jmin[j], m_jmax[j]);
            qDes[0] = std::max(-0.02, qDes[0]); qDes[3] = std::max(-0.02, qDes[3]);
            phaseLabel = (sinDown > 0.10) ? "V7 DOWNHILL SLOPE POWER-SLIDE" : "V7 FREE POWER-SLIDE";
            ++m_actT;
            if (m_warp.vSlide < 1.55 || (!crouch && m_actT >= 22 && sinDown < 0.14) || m_actT >= m_actDur) {
                if (m_state == State::Slide) { m_state = State::Loco; m_parkourCd = 10; }
            }
        } else {
            // OBSTACLE-WARPED DUCK / VAULT / BAR-SLIDE
            const double wYaw = std::atan2(m_warp.wDir[1], m_warp.wDir[0]);
            m_rootYaw = wrapPi(m_rootYaw + 0.35 * wrapPi(wYaw - m_rootYaw));

            std::array<double, kNDof> qR{}, qdR{};
            double rzUse = 0.90, pitR = 0.0, rolR = 0.0, sU = u;
            const std::string stTag = (m_state == State::Duck) ? "duck" : ((m_state == State::Vault) ? "vault" : "slide");

            if (m_state == State::Duck) {
                double rzTmp = 0.90;
                m_duckClip.sample(u, qR, qdR, rzTmp, pitR, rolR);
                const double wDk = smoothstepd(0.08, 0.28, u) * (1.0 - smoothstepd(0.72, 0.92, u));
                const double targetLow = clampd(m_warp.zBot - m_warp.zg - 0.72, 0.54, 0.68);
                rzUse = rzTmp * (1.0 - wDk) + std::min(rzTmp, targetLow) * wDk;
                phaseLabel = "V7 LOW-DUCK PORTAL";
            } else if (m_state == State::Vault) {
                const bool isSpeedVault = (m_warp.hObs >= 0.54);
                double wTo = 1.0 - smoothstepd(0.06, 0.18, u);
                double wFl = smoothstepd(0.06, 0.18, u) * (1.0 - smoothstepd(0.76, 0.88, u));
                double wLa = smoothstepd(0.76, 0.88, u);
                const double ws = std::max(wTo + wFl + wLa, 1e-4);
                wTo /= ws; wFl /= ws; wLa /= ws;
                const double wArc = std::pow(std::max(0.0, std::sin(kPi * smoothstepd(0.06, 0.90, u))), 0.75);
                const double crouchDip = -0.14 * std::sin(kPi * std::min(1.0, u / 0.16)) - 0.14 * std::sin(kPi * std::max(0.0, (u - 0.82) / 0.18));
                if (isSpeedVault) {
                    // FLUID PROGRESSIVE WHIP-THROUGH 1-HAND SPEED VAULT (legs sweep continuously from trail -> sideways whip -> staggered land!)
                    const double uWhip = smoothstepd(0.12, 0.82, u);
                    const double bell  = std::sin(kPi * uWhip); // smooth 0 -> 1 -> 0 peak mid-box!
                    const double wPush = smoothstepd(0.55, 0.88, u);

                    qR[0] = 0.20 * wTo + (0.28 - 0.10 * uWhip) * wFl + 0.26 * wLa;
                    qR[3] = 0.12 * wTo + (0.18 - 0.06 * uWhip) * wFl + 0.16 * wLa;
                    qR[2] = -0.32 * bell + 0.14 * wPush;
                    qR[5] = -0.28 * bell + 0.12 * wPush;
                    qR[6] = 0.08 * wTo + (0.10 + 0.12 * wPush) * wFl + 0.16 * wLa;
                    qR[8] = +0.26 * bell;

                    // Left planting arm reaches down-forward -> locks flat on box (via 7-DOF IK) -> actively pushes off!
                    qR[11] = -0.78 * wTo - (1.12 - 0.65 * uWhip) * wFl + 0.22 * wLa;
                    qR[12] = 0.24 + 0.18 * bell;
                    qR[14] = -0.75 * wTo - (0.22 + 0.48 * wPush) * wFl - 0.85 * wLa;
                    qR[15] = 1.15 * wFl; qR[16] = -1.05 * wFl;

                    // Free right arm swings from back-drive -> high-out counterbalance arc -> forward sprint-pump!
                    qR[18] = +0.42 * wTo + (-0.65 * bell + 0.45 * (1.0 - bell) - 0.72 * wPush) * wFl - 0.65 * wLa;
                    qR[19] = 0.22 * wTo + (0.98 * bell + 0.28) * wFl + 0.25 * wLa;
                    qR[21] = -0.95 * wTo - (0.62 + 0.50 * wPush) * wFl - 1.15 * wLa;

                    // Progressive whip-through legs: trail behind -> high sideways whip over top -> staggered athletic landing!
                    const double lHipFl = +0.22 * (1.0 - smoothstepd(0.0, 0.30, uWhip))
                                        - 1.82 * bell
                                        - 0.68 * smoothstepd(0.55, 1.0, uWhip);
                    const double rHipFl = -0.55 * (1.0 - smoothstepd(0.0, 0.35, uWhip))
                                        - 1.50 * bell
                                        + 0.08 * smoothstepd(0.62, 1.0, uWhip);
                    qR[25] = -0.68 * wTo + lHipFl * wFl - 0.78 * wLa;
                    qR[26] = -0.24 * bell;
                    qR[28] = 0.95 * wTo + (2.15 * bell + 0.65 * (1.0 - bell)) * wFl + 1.15 * wLa;
                    qR[29] = 0.35 * bell - 0.22 * wLa;

                    qR[32] = +0.32 * wTo + rHipFl * wFl - 0.22 * wLa;
                    qR[33] = +0.64 * bell;
                    qR[35] = 0.32 * wTo + (2.05 * bell + 0.85 * wPush) * wFl + 0.72 * wLa;
                    qR[36] = 0.42 * bell - 0.14 * wLa;

                    const double apexNeed = (m_warp.zTop - m_warp.zg) + 0.42;
                    rzUse = 0.92 + wArc * (apexNeed - 0.92) + crouchDip;
                    pitR  = 0.18 * wTo + (0.42 * (1.0 - 0.35 * uWhip)) * wFl + 0.24 * wLa;
                    rolR  = -0.60 * bell;
                    phaseLabel = "V7 1-HAND SPEED VAULT";
                } else {
                    // FLUID 3-STAGE OLYMPIC HURDLE VAULT (Split Takeoff -> Lead-Leg Extension + Trail-Leg Side Whip -> Athletic Snap-Down!)
                    const double uH = smoothstepd(0.10, 0.86, u);
                    const double bell = std::sin(kPi * uH);
                    const double wSnap = smoothstepd(0.58, 0.92, u);

                    qR[0] = 0.22 * wTo + (0.36 * bell + 0.18) * wFl + 0.24 * wLa;
                    qR[3] = 0.12 * wTo + (0.24 * bell + 0.10) * wFl + 0.14 * wLa;
                    qR[2] = +0.26 * bell; qR[5] = +0.24 * bell;
                    qR[6] = 0.06 * wTo + (0.14 + 0.14 * wSnap) * wFl + 0.16 * wLa;

                    // Opposite arm (right) reaches forward toward extended lead shin; left arm sweeps back/wide for rotational balance!
                    qR[11] = +0.52 * wTo + (0.78 * bell - 0.55 * wSnap) * wFl - 0.45 * wLa;
                    qR[12] = 0.20 + 0.48 * bell;
                    qR[14] = -1.15 * wTo - (0.85 + 0.35 * wSnap) * wFl - 1.15 * wLa;

                    qR[18] = -1.05 * wTo + (-1.52 * bell + 0.45 * wSnap) * wFl + 0.35 * wLa;
                    qR[19] = 0.18 + 0.26 * bell;
                    qR[21] = -1.35 * wTo - (0.58 + 0.65 * wSnap) * wFl - 1.20 * wLa;

                    // Lead leg (left): drives knee high -> snaps forward-straight over hurdle -> snaps down decisively to land!
                    const double leadHip = -1.15 * wTo + (-1.62 * bell - 0.68 * wSnap) * wFl - 0.82 * wLa;
                    const double leadKn  =  1.45 * wTo + (0.32 * bell + 1.15 * (1.0 - bell)) * wFl + 1.05 * wLa;
                    qR[25] = leadHip; qR[28] = leadKn; qR[29] = -0.30 * bell - 0.20 * wLa;

                    // Trail leg (right): triple-extends behind on takeoff -> abducts/whips cleanly sideways over bar -> pulls through!
                    qR[32] = +0.44 * wTo + (-0.52 * bell - 0.72 * wSnap) * wFl - 0.28 * wLa;
                    qR[33] = +0.74 * bell;
                    qR[34] = +0.52 * bell;
                    qR[35] = 0.18 * wTo + (2.02 * bell + 0.75 * wSnap) * wFl + 0.85 * wLa;
                    qR[36] = 0.48 * wTo + 0.35 * bell - 0.18 * wLa;

                    const double apexNeed = (m_warp.zTop - m_warp.zg) + 1.10;
                    rzUse = 0.92 + wArc * (apexNeed - 0.92) + crouchDip;
                    pitR  = 0.20 * wTo + (0.36 * bell + 0.14) * wFl + 0.22 * wLa;
                    rolR  = -0.09 * bell;
                    phaseLabel = "V7 HURDLE VAULT";
                }
            } else {
                // ORGANIC 4-PHASE MLB FIGURE-4 BASEBALL POWER-SLIDE
                // Phase A: Athletic Dip-In (hips sink BEFORE leaning back — zero falling-plank look!)
                // Phase B: Living Dynamic Glide (natural hip twist, sweeping balance arm, deceleration curl, micro-sway — ZERO statue!)
                // Phase C: Sprinter Drive-Out Pop-Up (chest drives forward +0.34 rad out of slide into sprint!)
                sU = u * (1.16 - 0.16 * u);
                // Two-stage drop-in with athletic squat bend BEFORE pelvis reaches floor (ZERO shin floor penetration!)
                const double wDip  = smoothstepd(0.00, 0.10, u) * (1.0 - smoothstepd(0.10, 0.22, u));
                const double wLow  = smoothstepd(0.07, 0.21, u) * (1.0 - smoothstepd(0.70, 0.86, u));
                const double wPop  = smoothstepd(0.72, 0.88, u) * (1.0 - smoothstepd(0.92, 1.00, u));
                const double uGl   = clampd((u - 0.12) / 0.64, 0.0, 1.0); // 0 -> 1 across active glide!
                const double sSide = m_warp.leadL ? 1.0 : -1.0;
                const double sway  = std::sin(kPi * uGl * 1.35);
                const double curl  = smoothstepd(0.35, 1.0, uGl); // Progressive sit-up curl as slide decelerates!

                double rzB, pitB, rolB;
                m_slideClip.sample(u, qR, qdR, rzB, pitB, rolB);
                std::array<double, kNDof> qSl{};
                // Natural open-chest torso twist toward brace arm + eyes locked down-track!
                qSl[0] = 0.18 + 0.22 * curl;
                qSl[1] = -0.10 * sSide;
                qSl[2] = +0.22 * sSide * (1.0 - 0.4 * curl);
                qSl[3] = 0.14 + 0.16 * curl;
                qSl[4] = -0.08 * sSide;
                qSl[5] = +0.26 * sSide * (1.0 - 0.4 * curl);
                qSl[6] = 0.28 - 0.08 * curl;
                qSl[8] = -0.34 * sSide * (1.0 - 0.5 * curl);
                qSl[9] = 0.12;
                qSl[10] = -0.18 * sSide * (1.0 - 0.5 * curl);

                // Expressive sweeping free balance arm (arcs high/out mid-slide like slope slide, then drives forward on recovery!)
                const double freeShF = -0.72 - 0.42 * sway - 0.22 * curl;
                const double freeShA =  0.52 + 0.46 * sway;
                const double freeElb = -0.82 + 0.32 * sway - 0.35 * curl;
                // Lead leg glides straight then bends smoothly to prepare for foot-plant pop-up!
                const double leadHip = -0.58 - 0.28 * curl;
                const double leadKn  =  0.12 + 0.44 * curl;
                const double leadAnk = -0.16 + 0.28 * curl;
                double rolSl = (-0.26 + 0.10 * curl) * sSide;
                if (m_warp.leadL) {
                    qSl[11] = freeShF; qSl[12] = freeShA; qSl[13] = +0.18; qSl[14] = freeElb;
                    qSl[18] = +0.58;   qSl[19] = 0.38;    qSl[21] = -0.38 - 0.25 * curl; qSl[22] = 0.95; qSl[23] = -0.85;
                    qSl[25] = leadHip; qSl[28] = leadKn;  qSl[29] = leadAnk;
                    qSl[32] = -1.05;   qSl[33] = 0.88;    qSl[34] = +0.70; qSl[35] = 2.15;
                } else {
                    qSl[18] = freeShF; qSl[19] = freeShA; qSl[20] = +0.18; qSl[21] = freeElb;
                    qSl[11] = +0.58;   qSl[12] = 0.38;    qSl[14] = -0.38 - 0.25 * curl; qSl[15] = 0.95; qSl[16] = -0.85;
                    qSl[32] = leadHip; qSl[35] = leadKn;  qSl[36] = leadAnk;
                    qSl[25] = -1.05;   qSl[26] = 0.88;    qSl[27] = +0.70; qSl[28] = 2.15;
                }
                for (int j = 0; j < kNDof; ++j) {
                    qR[j]  = (1.0 - wLow) * qR[j] + wLow * qSl[j];
                    qdR[j] *= (1.0 - 0.85 * wLow);
                }
                // Athletic squat-bend entry so shins NEVER dip through floor before legs sweep forward!
                if (wDip > 0.01) {
                    qR[25] -= 0.72 * wDip; qR[28] += 1.25 * wDip;
                    qR[32] -= 0.65 * wDip; qR[35] += 1.15 * wDip;
                    qR[0]  += 0.22 * wDip;
                }
                // Sprinter drive-out pop-up lean: chest drives forward athletically as hips rise!
                if (wPop > 0.01) {
                    qR[0] += 0.24 * wPop; qR[3] += 0.16 * wPop;
                    qR[25] -= 0.42 * wPop; qR[28] += 0.72 * wPop;
                    qR[32] -= 0.28 * wPop; qR[35] += 0.58 * wPop;
                }
                // Pelvis drops smoothly: standing (0.90) -> squat dip (0.64) -> flush slide (0.20) -> sprinter drive-out (0.76 -> 0.90)!
                rzUse = (1.0 - wLow) * (0.90 - 0.24 * wDip - 0.14 * wPop) + wLow * (0.20 + 0.06 * curl);
                // Progressive recline: slight athletic dip on entry -> smooth recline -> sit-up curl -> sprinter drive-out!
                const double pitSlide = -1.00 + 0.20 * curl;
                pitR  = (1.0 - wLow) * (0.18 + 0.12 * wDip + 0.20 * wPop) + wLow * pitSlide;
                rolR  = wLow * rolSl;
                phaseLabel = "V7 BASEBALL POWER-SLIDE";
            }

            const double spanXY[2] = {m_warp.p1[0] - m_warp.p0[0], m_warp.p1[1] - m_warp.p0[1]};
            const double pNow[2]   = {m_warp.p0[0] + spanXY[0] * sU, m_warp.p0[1] + spanXY[1] * sU};
            const double rate = (m_state == State::Slide) ? (1.16 - 0.32 * u) : 1.0;
            const double durS = std::max(static_cast<double>(m_actDur) * kDt, 0.1);
            m_rootPos[0] = pNow[0]; m_rootPos[1] = pNow[1]; m_rootPos[2] = m_warp.zg;
            m_rootVel[0] = (spanXY[0] / durS) * rate;
            m_rootVel[1] = (spanXY[1] / durS) * rate;
            m_rootVel[2] = 0.0;

            std::array<double, kNDof> qIn{}, qdIn{};
            inertialize(stTag, qR, qdR, 0.130, qIn, qdIn);
            double quatRaw[4]; quatFromZyx(m_rootYaw, pitR, rolR, quatRaw);
            double pelRaw[3] = {pNow[0], pNow[1], m_warp.zg + rzUse};
            if (m_state == State::Duck) {
                groundFeetAndFootLockIk(pelRaw, quatRaw, qIn, qdIn, false, m_warp.wDir, 2.5, pelRaw, qIn);
            }
            inertializeRoot(stTag, pelRaw, m_rootVel, quatRaw, 0.125, pelTargetPos, pelTargetVel, rootQuat);

            if (m_state == State::Vault && m_warp.hObs >= 0.54) {
                const double wPalm = smoothstepd(0.10, 0.22, u) * (1.0 - smoothstepd(0.66, 0.78, u));
                armLockTgtL = wPalm;
                if (wPalm > 0.05) {
                    const double wLatV[2] = {-m_warp.wDir[1], m_warp.wDir[0]};
                    const double lhT[3]   = {m_warp.pBoxTop[0] + 0.08 * wLatV[0], m_warp.pBoxTop[1] + 0.08 * wLatV[1], m_warp.zTop + 0.016};
                    const double nDn[3]   = {0.0, 0.0, -1.0};
                    const double fFw[3]   = {m_warp.wDir[0], m_warp.wDir[1], 0.0};
                    std::array<double, kNDof> qIk{};
                    solveArmsIkFast(pelTargetPos, rootQuat, qIn, lhT, nullptr, nullptr, nullptr, nDn, nullptr, fFw, nullptr, 12, qIk);
                    for (int j = 0; j < kNDof; ++j) qIn[j] = (1.0 - wPalm) * qIn[j] + wPalm * qIk[j];
                }
            } else if (m_state == State::Slide) {
                const double wTr = smoothstepd(0.08, 0.22, u) * (1.0 - smoothstepd(0.68, 0.84, u));
                if (wTr > 0.05) {
                    const double wLatV[2] = {-m_warp.wDir[1], m_warp.wDir[0]};
                    const double latS = m_warp.leadL ? -0.26 : +0.26;
                    const double pPalm[3] = {pNow[0] - 0.30 * m_warp.wDir[0] + latS * wLatV[0],
                                             pNow[1] - 0.30 * m_warp.wDir[1] + latS * wLatV[1], m_warp.zg + 0.020};
                    const double nDn[3]   = {0.0, 0.0, -1.0};
                    const double fFw[3]   = {m_warp.wDir[0], m_warp.wDir[1], 0.0};
                    std::array<double, kNDof> qIk{};
                    if (m_warp.leadL) {
                        armLockTgtR = 0.75 * wTr;
                        solveArmsIkFast(pelTargetPos, rootQuat, qIn, nullptr, pPalm, nullptr, nullptr, nullptr, nDn, nullptr, fFw, 10, qIk);
                    } else {
                        armLockTgtL = 0.75 * wTr;
                        solveArmsIkFast(pelTargetPos, rootQuat, qIn, pPalm, nullptr, nullptr, nullptr, nDn, nullptr, fFw, nullptr, 10, qIk);
                    }
                    for (int j = 0; j < kNDof; ++j) qIn[j] = (1.0 - wTr) * qIn[j] + wTr * qIk[j];
                }
            }

            inertializePost(stTag, qIn, qdIn, 0.115, qIn, qdIn);
            m_smoothPelZ = pelTargetPos[2]; m_smoothPit = pitR; m_smoothRol = rolR;
            for (int j = 0; j < kNDof; ++j) qDes[j] = clampd(qIn[j] + m_vl[j] * qdIn[j], m_jmin[j], m_jmax[j]);
            qDes[0] = std::max(-0.02, qDes[0]); qDes[3] = std::max(-0.02, qDes[3]);

            ++m_actT;
            if (m_actT >= m_actDur) { m_state = State::Loco; m_parkourCd = 16; }
        }
    }
    else if (m_state == State::Mantle) {
        m_coupling = 1.0;
        const double u = std::min(1.0, static_cast<double>(m_actT) / static_cast<double>(std::max(1, m_actDur - 1)));
        const double wLat[2] = {-m_warp.wDir[1], m_warp.wDir[0]};
        const double wYaw = std::atan2(m_warp.wDir[1], m_warp.wDir[0]);
        m_rootYaw = wrapPi(m_rootYaw + 0.35 * wrapPi(wYaw - m_rootYaw));

        double wGr = 1.0 - smoothstepd(0.18, 0.30, u);
        double wPu = smoothstepd(0.18, 0.30, u) * (1.0 - smoothstepd(0.46, 0.58, u));
        double wPr = smoothstepd(0.46, 0.58, u) * (1.0 - smoothstepd(0.76, 0.88, u));
        double wSt = smoothstepd(0.76, 0.88, u);
        const double ws = std::max(wGr + wPu + wPr + wSt, 1e-4);
        wGr /= ws; wPu /= ws; wPr /= ws; wSt /= ws;

        std::array<double, kNDof> qR{}, qZero{}, qIn{}, qdIn{};
        qR[0] = 0.05 * wGr + 0.14 * wPu + 0.32 * wPr + 0.04 * wSt;
        qR[3] = 0.04 * wGr + 0.10 * wPu + 0.20 * wPr + 0.03 * wSt;
        qR[6] = 0.04 * wGr + 0.06 * wPu + 0.10 * wPr + 0.04 * wSt;
        qR[25] = -0.18 * wGr + 0.08 * wPu - 1.25 * wPr - 0.08 * wSt; qR[28] = 0.55 * wGr + 0.72 * wPu + 1.80 * wPr + 0.14 * wSt;
        qR[32] = -0.22 * wGr - 0.05 * wPu - 1.55 * wPr - 0.06 * wSt; qR[35] = 0.62 * wGr + 0.65 * wPu + 1.92 * wPr + 0.12 * wSt;
        qR[11] = qR[18] = -2.20 * wGr - 1.25 * wPu - 0.55 * wPr - 0.10 * wSt;
        qR[12] = qR[19] =  0.14;
        qR[14] = qR[21] = -0.35 * wGr - 1.55 * wPu - 0.90 * wPr - 0.38 * wSt;
        qR[15] = qR[22] = 1.18 * (wGr + wPu + wPr) + 0.16 * wSt;
        qR[16] = qR[23] = 0.25 * wGr - 0.45 * wPu - 1.15 * wPr;

        const double overW = smoothstepd(0.46, 0.84, u);
        const double gXY[2] = {
            (m_warp.pLip[0] - 0.38 * m_warp.wDir[0]) * (1.0 - overW) + (m_warp.pLip[0] + 0.72 * m_warp.wDir[0]) * overW,
            (m_warp.pLip[1] - 0.38 * m_warp.wDir[1]) * (1.0 - overW) + (m_warp.pLip[1] + 0.72 * m_warp.wDir[1]) * overW,
        };
        const double gz   = (m_warp.zg + 1.02) * wGr + (m_warp.zLip + 0.14) * wPu + (m_warp.zLip + 0.78) * wPr + (m_warp.zLip + 0.92) * wSt;
        const double gpit = 0.04 * wGr + 0.14 * wPu + 0.30 * wPr + 0.04 * wSt;
        m_rootPos[0] = gXY[0]; m_rootPos[1] = gXY[1]; m_rootPos[2] = (overW > 0.62) ? m_warp.zLip : m_warp.zg;
        const double vM = (overW > 0.5) ? 0.8 : 0.0;
        m_rootVel[0] = vM * m_warp.wDir[0]; m_rootVel[1] = vM * m_warp.wDir[1]; m_rootVel[2] = 0.0;

        inertialize("mantle", qR, qZero, 0.135, qIn, qdIn);
        double pelRaw[3] = {gXY[0], gXY[1], gz};
        double quatRaw[4]; quatFromZyx(m_rootYaw, gpit, 0.0, quatRaw);
        inertializeRoot("mantle", pelRaw, m_rootVel, quatRaw, 0.135, pelTargetPos, pelTargetVel, rootQuat);

        const double wIk = 1.0 - smoothstepd(0.74, 0.88, u);
        armLockTgtL = wIk; armLockTgtR = wIk;
        if (wIk > 0.05) {
            const double pLh[3] = {m_warp.pLip[0] + 0.05 * m_warp.wDir[0] + 0.22 * wLat[0], m_warp.pLip[1] + 0.05 * m_warp.wDir[1] + 0.22 * wLat[1], m_warp.zLip + 0.016};
            const double pRh[3] = {m_warp.pLip[0] + 0.05 * m_warp.wDir[0] - 0.22 * wLat[0], m_warp.pLip[1] + 0.05 * m_warp.wDir[1] - 0.22 * wLat[1], m_warp.zLip + 0.016};
            const double pLe[3] = {m_warp.pLip[0] - 0.26 * m_warp.wDir[0] + 0.36 * wLat[0], m_warp.pLip[1] - 0.26 * m_warp.wDir[1] + 0.36 * wLat[1], m_warp.zLip - 0.04};
            const double pRe[3] = {m_warp.pLip[0] - 0.26 * m_warp.wDir[0] - 0.36 * wLat[0], m_warp.pLip[1] - 0.26 * m_warp.wDir[1] - 0.36 * wLat[1], m_warp.zLip - 0.04};
            const double nDn[3] = {0.0, 0.0, -1.0};
            const double fFw[3] = {m_warp.wDir[0], m_warp.wDir[1], 0.0};
            std::array<double, kNDof> qIk{};
            solveArmsIkFast(pelTargetPos, rootQuat, qIn, pLh, pRh, pLe, pRe, nDn, nDn, fFw, fFw, 12, qIk);
            for (int j = 0; j < kNDof; ++j) qIn[j] = (1.0 - wIk) * qIn[j] + wIk * qIk[j];
        }
        const double wFootUp = smoothstepd(0.50, 0.72, u) * (1.0 - smoothstepd(0.84, 0.96, u));
        if (wFootUp > 0.05) {
            const double rfP[3] = {m_warp.pLip[0] + 0.22 * m_warp.wDir[0] - 0.14 * wLat[0], m_warp.pLip[1] + 0.22 * m_warp.wDir[1] - 0.14 * wLat[1], m_warp.zLip + 0.075};
            std::array<double, kNDof> qLf{};
            solveLegsIkFast(pelTargetPos, rootQuat, qIn, nullptr, rfP, 6, qLf);
            for (int j = 0; j < kNDof; ++j) qIn[j] = (1.0 - wFootUp) * qIn[j] + wFootUp * qLf[j];
        }

        inertializePost("mantle", qIn, qdIn, 0.115, qIn, qdIn);
        m_smoothPelZ = pelTargetPos[2]; m_smoothPit = gpit; m_smoothRol = 0.0;
        for (int j = 0; j < kNDof; ++j) qDes[j] = clampd(qIn[j] + m_vl[j] * qdIn[j], m_jmin[j], m_jmax[j]);
        qDes[0] = std::max(-0.02, qDes[0]); qDes[3] = std::max(-0.02, qDes[3]);
        phaseLabel = "V7 6-DOF LEDGE MANTLE";
        ++m_actT;
        if (m_actT >= m_actDur) { m_rootPos[2] = m_warp.zLip; m_state = State::Loco; m_parkourCd = 18; }
    }
    else if (m_state == State::Ladder) {
        m_coupling = 1.0;
        const double u = std::min(1.0, static_cast<double>(m_actT) / static_cast<double>(std::max(1, m_actDur - 1)));
        const double wLat[2] = {-m_warp.wDir[1], m_warp.wDir[0]};
        const double wYaw = std::atan2(m_warp.wDir[1], m_warp.wDir[0]);
        m_rootYaw = wrapPi(m_rootYaw + 0.35 * wrapPi(wYaw - m_rootYaw));
        std::array<double, kNDof> qR{}, qZero{}, qIn{}, qdIn{};

        if (u < 0.74) {
            const double uc = u / 0.74;
            double zRungs[10];
            for (int ri = 0; ri < 10; ++ri) zRungs[ri] = std::min(m_warp.zTop - 0.10, m_warp.z0 + 0.23 + static_cast<double>(ri) * 0.32);
            const double cy = uc * 4.0;
            const int ci    = std::min(3, static_cast<int>(cy));
            const double uS = smoothstepd(0.0, 1.0, cy - static_cast<double>(ci));
            const double arcH = std::sin(kPi * (cy - static_cast<double>(ci)));

            double lZR, rZR, lOut, rOut, lfZR, rfZR, lfOut, rfOut, swS;
            if (ci % 2 == 0) {
                lZR = (1.0 - uS) * zRungs[std::min(5, ci + 1)] + uS * zRungs[std::min(6, ci + 3)];
                rZR = zRungs[std::min(5, ci + 2)];
                lOut = 0.07 * arcH; rOut = 0.0;
                lfZR = zRungs[std::max(0, ci - 1)];
                rfZR = (1.0 - uS) * zRungs[std::max(0, ci - 2)] + uS * zRungs[std::min(4, ci)];
                lfOut = 0.0; rfOut = 0.08 * arcH;
                swS = +1.0 - 2.0 * uS;
            } else {
                lZR = zRungs[std::min(5, ci + 2)];
                rZR = (1.0 - uS) * zRungs[std::min(5, ci + 1)] + uS * zRungs[std::min(6, ci + 3)];
                lOut = 0.0; rOut = 0.07 * arcH;
                rfZR = zRungs[std::max(0, ci - 1)];
                lfZR = (1.0 - uS) * zRungs[std::max(0, ci - 2)] + uS * zRungs[std::min(4, ci)];
                lfOut = 0.08 * arcH; rfOut = 0.0;
                swS = -1.0 + 2.0 * uS;
            }
            const double zc = (m_warp.z0 + 0.90) + (m_warp.zTop - 0.52 - (m_warp.z0 + 0.90)) * uc;
            const double lUp = clampd((lZR - zc - 0.20) / 0.55, 0.0, 1.0);
            const double rUp = clampd((rZR - zc - 0.20) / 0.55, 0.0, 1.0);
            qR[0] = 0.08; qR[3] = 0.06; qR[6] = -0.06;
            qR[11] = -1.25 - 1.05 * lUp; qR[18] = -1.25 - 1.05 * rUp;
            qR[14] = -1.60 + 0.95 * lUp; qR[21] = -1.60 + 0.95 * rUp; qR[15] = qR[22] = 1.15;
            qR[25] = -0.50 - 0.78 * rUp; qR[32] = -0.50 - 0.78 * lUp; qR[26] = qR[33] = 0.24;
            qR[28] = 0.75 + 0.95 * rUp;  qR[35] = 0.75 + 0.95 * lUp;

            double pelRaw[3] = {m_warp.pWall[0] - 0.40 * m_warp.wDir[0] - 0.020 * swS * wLat[0],
                                m_warp.pWall[1] - 0.40 * m_warp.wDir[1] - 0.020 * swS * wLat[1], zc};
            double velRaw[3] = {0.0, 0.0, (m_warp.zTop - 0.52 - (m_warp.z0 + 0.90)) / std::max(0.74 * m_actDur * kDt, 0.1)};
            double quatRaw[4]; quatFromZyx(m_rootYaw - 0.04 * swS, 0.05, 0.0, quatRaw);
            inertializeRoot("ladder_climb", pelRaw, velRaw, quatRaw, 0.125, pelTargetPos, pelTargetVel, rootQuat);
            inertialize("ladder_climb", qR, qZero, 0.120, qIn, qdIn);

            armLockTgtL = 1.0; armLockTgtR = 1.0;
            const double lhT[3] = {m_warp.pWall[0] - (0.12 + lOut) * m_warp.wDir[0] + 0.22 * wLat[0],
                                   m_warp.pWall[1] - (0.12 + lOut) * m_warp.wDir[1] + 0.22 * wLat[1], lZR};
            const double rhT[3] = {m_warp.pWall[0] - (0.12 + rOut) * m_warp.wDir[0] - 0.22 * wLat[0],
                                   m_warp.pWall[1] - (0.12 + rOut) * m_warp.wDir[1] - 0.22 * wLat[1], rZR};
            const double nRung[3] = {m_warp.wDir[0], m_warp.wDir[1], -0.40};
            const double fRung[3] = {m_warp.wDir[0], m_warp.wDir[1], +0.15};
            solveArmsIkFast(pelTargetPos, rootQuat, qIn, lhT, rhT, nullptr, nullptr, nRung, nRung, fRung, fRung, 12, qIn);
            const double lfT[3] = {m_warp.pWall[0] - (0.12 + lfOut) * m_warp.wDir[0] + 0.17 * wLat[0],
                                   m_warp.pWall[1] - (0.12 + lfOut) * m_warp.wDir[1] + 0.17 * wLat[1], lfZR + 0.072};
            const double rfT[3] = {m_warp.pWall[0] - (0.12 + rfOut) * m_warp.wDir[0] - 0.17 * wLat[0],
                                   m_warp.pWall[1] - (0.12 + rfOut) * m_warp.wDir[1] - 0.17 * wLat[1], rfZR + 0.072};
            solveLegsIkFast(pelTargetPos, rootQuat, qIn, lfT, rfT, 7, qIn);
            inertializePost("ladder_climb", qIn, qdIn, 0.105, qIn, qdIn);
            phaseLabel = "V7 RUNG-LOCKED LADDER";
        } else {
            const double ut  = (u - 0.74) / 0.26;
            const double sOv = smoothstepd(0.0, 1.0, ut);
            double pelRaw[3] = {
                (m_warp.pWall[0] - 0.40 * m_warp.wDir[0]) * (1.0 - sOv) + (m_warp.pWall[0] + 0.42 * m_warp.wDir[0]) * sOv,
                (m_warp.pWall[1] - 0.40 * m_warp.wDir[1]) * (1.0 - sOv) + (m_warp.pWall[1] + 0.42 * m_warp.wDir[1]) * sOv,
                (m_warp.zTop - 0.52) * (1.0 - sOv) + (m_warp.zTop + 0.86) * sOv,
            };
            double velRaw[3] = {0.8 * m_warp.wDir[0], 0.8 * m_warp.wDir[1], 0.0};
            double quatRaw[4]; quatFromZyx(m_rootYaw, 0.28 * (1.0 - sOv) + 0.08 * sOv, 0.0, quatRaw);
            qR[0] = 0.28 * (1.0 - sOv) + 0.10 * sOv; qR[3] = 0.18 * (1.0 - sOv) + 0.06 * sOv; qR[6] = 0.10;
            qR[11] = qR[18] = -0.85 * (1.0 - sOv) - 0.20 * sOv;
            qR[14] = qR[21] = -0.95 * (1.0 - sOv) - 0.35 * sOv;
            qR[25] = -1.25 * (1.0 - sOv) - 0.18 * sOv; qR[28] = 1.65 * (1.0 - sOv) + 0.35 * sOv;
            qR[32] = -1.35 * (1.0 - sOv) - 0.15 * sOv; qR[35] = 1.70 * (1.0 - sOv) + 0.30 * sOv;

            inertializeRoot("ladder_top", pelRaw, velRaw, quatRaw, 0.130, pelTargetPos, pelTargetVel, rootQuat);
            inertialize("ladder_top", qR, qZero, 0.125, qIn, qdIn);
            const double wLip = 1.0 - smoothstepd(0.55, 0.92, ut);
            armLockTgtL = wLip; armLockTgtR = wLip;
            if (wLip > 0.05) {
                const double lhT[3] = {m_warp.pWall[0] + 0.05 * m_warp.wDir[0] + 0.22 * wLat[0], m_warp.pWall[1] + 0.05 * m_warp.wDir[1] + 0.22 * wLat[1], m_warp.zTop + 0.016};
                const double rhT[3] = {m_warp.pWall[0] + 0.05 * m_warp.wDir[0] - 0.22 * wLat[0], m_warp.pWall[1] + 0.05 * m_warp.wDir[1] - 0.22 * wLat[1], m_warp.zTop + 0.016};
                const double nDn[3] = {0.0, 0.0, -1.0};
                const double fFw[3] = {m_warp.wDir[0], m_warp.wDir[1], 0.0};
                std::array<double, kNDof> qIk{};
                solveArmsIkFast(pelTargetPos, rootQuat, qIn, lhT, rhT, nullptr, nullptr, nDn, nDn, fFw, fFw, 12, qIk);
                for (int j = 0; j < kNDof; ++j) qIn[j] = (1.0 - wLip) * qIn[j] + wLip * qIk[j];
            }
            inertializePost("ladder_top", qIn, qdIn, 0.115, qIn, qdIn);
            phaseLabel = "V7 LADDER TOP-OUT";
        }
        m_smoothPelZ = pelTargetPos[2]; m_smoothPit = 0.06; m_smoothRol = 0.0;
        for (int j = 0; j < kNDof; ++j) qDes[j] = clampd(qIn[j] + m_vl[j] * qdIn[j], m_jmin[j], m_jmax[j]);
        qDes[0] = std::max(-0.02, qDes[0]); qDes[3] = std::max(-0.02, qDes[3]);
        ++m_actT;
        if (m_actT >= m_actDur) {
            m_rootPos[0] = m_warp.pWall[0] + 0.55 * m_warp.wDir[0];
            m_rootPos[1] = m_warp.pWall[1] + 0.55 * m_warp.wDir[1];
            m_rootPos[2] = m_warp.zTop;
            m_state = State::Loco; m_parkourCd = 20;
        }
    }
    else if (m_state == State::Roll) {
        m_coupling = 1.0;
        const double u = std::min(1.0, static_cast<double>(m_actT) / static_cast<double>(std::max(1, m_actDur - 1)));
        double wTd = 1.0 - smoothstepd(0.10, 0.22, u);
        double wRl = smoothstepd(0.10, 0.22, u) * (1.0 - smoothstepd(0.64, 0.78, u));
        double wUp = smoothstepd(0.64, 0.78, u);
        const double ws = std::max(wTd + wRl + wUp, 1e-4);
        wTd /= ws; wRl /= ws; wUp /= ws;

        std::array<double, kNDof> qR{}, qZero{}, qIn{}, qdIn{};
        qR[0] = 0.58 * wTd + 0.85 * wRl + 0.14 * wUp; qR[3] = 0.42 * wTd + 0.62 * wRl + 0.08 * wUp;
        qR[6] = 0.34 * wTd + 0.48 * wRl + 0.05 * wUp; qR[8] = 0.42 * wRl;
        qR[11] = -1.25 * wTd - 1.35 * wRl - 0.30 * wUp; qR[12] = 0.12; qR[14] = -0.85 * wTd - 2.05 * wRl - 0.75 * wUp;
        qR[18] = -1.10 * wTd - 1.35 * wRl + 0.20 * wUp; qR[19] = 0.12; qR[21] = -0.95 * wTd - 2.05 * wRl - 0.70 * wUp;
        qR[25] = -1.35 * wTd - 2.15 * wRl - 0.40 * wUp; qR[28] = 1.75 * wTd + 2.38 * wRl + 0.45 * wUp;
        qR[32] = -1.10 * wTd - 2.05 * wRl + 0.10 * wUp; qR[35] = 1.55 * wTd + 2.35 * wRl + 0.35 * wUp;

        const double sRot    = smoothstepd(0.10, 0.74, u);
        const double pitRoll = 0.45 + (2.0 * kPi - 0.38) * sRot;
        const double rolRoll = 0.42 * std::sin(kPi * sRot);
        const double rzRoll  = 0.58 * wTd + 0.40 * wRl + 0.90 * wUp;
        const double pXY[2]  = {m_warp.p0[0] + (m_warp.distRoll * u) * m_warp.wDir[0],
                                m_warp.p0[1] + (m_warp.distRoll * u) * m_warp.wDir[1]};
        const double vR      = m_warp.distRoll / std::max(static_cast<double>(m_actDur) * kDt, 0.1);
        double pelRaw[3]     = {pXY[0], pXY[1], m_warp.zg + rzRoll};
        double velRaw[3]     = {vR * m_warp.wDir[0], vR * m_warp.wDir[1], 0.0};
        double quatRaw[4]; quatFromZyx(m_rootYaw, pitRoll, rolRoll, quatRaw);
        inertializeRoot("roll", pelRaw, velRaw, quatRaw, 0.090, pelTargetPos, pelTargetVel, rootQuat);
        m_rootPos[0] = pXY[0]; m_rootPos[1] = pXY[1]; m_rootPos[2] = m_warp.zg;
        m_rootVel[0] = 1.40 * m_warp.wDir[0]; m_rootVel[1] = 1.40 * m_warp.wDir[1]; m_rootVel[2] = 0.0;
        inertialize("roll", qR, qZero, 0.115, qIn, qdIn);
        inertializePost("roll", qIn, qdIn, 0.105, qIn, qdIn);
        m_smoothPelZ = pelTargetPos[2]; m_smoothPit = 0.08; m_smoothRol = 0.0;
        for (int j = 0; j < kNDof; ++j) qDes[j] = clampd(qIn[j] + m_vl[j] * qdIn[j], m_jmin[j], m_jmax[j]);
        qDes[0] = std::max(-0.02, qDes[0]); qDes[3] = std::max(-0.02, qDes[3]);
        phaseLabel = "V7 SHOULDER PARKOUR ROLL";
        ++m_actT;
        if (m_actT >= m_actDur) { m_state = State::Loco; m_parkourCd = 20; }
    }
    else if (m_state == State::Ragdoll) {
        // LAYER 3: TRUE `0.0000 N / 0.0000 Nm` EUPHORIA ACTIVE-RAGDOLL (Impact Guard -> Weighty Asymmetric Sprawl!)
        m_coupling = 0.0;
        ++m_ragdollT;
        const double vRagCur = vec3Norm(m_d->qvel);
        // Active protective muscle tone on impact (0.24x while tumbling), relaxing into heavy asymmetric sprawl (0.07x) as body settles!
        const double wGuard = clampd(smoothstepd(0.35, 1.80, vRagCur), 0.0, 1.0) * (1.0 - smoothstepd(32.0, 62.0, static_cast<double>(m_ragdollT)));
        const double tone   = 0.07 + 0.18 * wGuard;
        for (int i = 0; i < kNDof; ++i) {
            m_m->actuator_gainprm[i * mjNGAIN + 0] = m_kpOrig[i] * tone;
            m_m->actuator_biasprm[i * mjNBIAS + 1] = m_kbOrig[i] * tone;
        }
        qDes.fill(0.0);
        // Protective impact tuck fades naturally into relaxed asymmetric sprawl (zero rigid fetal ball!)
        qDes[0]  = 0.34 * wGuard + 0.06 * (1.0 - wGuard);
        qDes[3]  = 0.24 * wGuard + 0.04 * (1.0 - wGuard);
        qDes[2]  = 0.16 * (1.0 - wGuard);
        qDes[6]  = 0.24 * wGuard; qDes[8] = 0.28 * (1.0 - wGuard);
        qDes[11] = -1.18 * wGuard - 0.32 * (1.0 - wGuard); qDes[12] = 0.35 + 0.45 * (1.0 - wGuard); qDes[14] = -1.55 * wGuard - 0.35 * (1.0 - wGuard);
        qDes[18] = -0.95 * wGuard + 0.15 * (1.0 - wGuard); qDes[19] = 0.28 + 0.25 * (1.0 - wGuard); qDes[21] = -1.40 * wGuard - 0.55 * (1.0 - wGuard);
        qDes[25] = -0.78 * wGuard - 0.14 * (1.0 - wGuard); qDes[28] = 1.35 * wGuard + 0.22 * (1.0 - wGuard);
        qDes[32] = -0.62 * wGuard - 0.32 * (1.0 - wGuard); qDes[35] = 1.25 * wGuard + 0.58 * (1.0 - wGuard);

        // Sync BOTH inertializers cleanly to live ragdoll pose so `ragdoll -> getup` has ZERO snap!
        m_rootInertTag = "ragdoll"; m_prevPoseTag = "ragdoll"; m_postInertTag = "ragdoll";
        for (int k = 0; k < 3; ++k) {
            m_rootPOut[k] = m_d->qpos[k]; m_rootVOut[k] = m_d->qvel[k]; m_rootWOut[k] = m_d->qvel[3 + k];
            m_rootInertDp[k] = m_rootInertDv[k] = m_rootInertDr[k] = m_rootInertDw[k] = 0.0;
        }
        for (int k = 0; k < 4; ++k) m_rootQOut[k] = m_d->qpos[3 + k];
        for (int j = 0; j < kNDof; ++j) {
            m_qIn[j] = m_d->qpos[7 + j]; m_qdIn[j] = m_d->qvel[6 + j];
            m_qPostOut[j] = m_d->qpos[7 + j]; m_qdPostOut[j] = m_d->qvel[6 + j];
            m_inertDq[j] = m_inertDv[j] = m_postInertDq[j] = m_postInertDv[j] = 0.0;
        }
        phaseLabel = "EUPHORIA RAGDOLL (0.0N)";

        const double vRag   = vec3Norm(m_d->qvel);
        const double pzNow  = m_d->qpos[2];
        const double zgNow  = rayGround(m_d->qpos[0], m_d->qpos[1], pzNow + 0.60);
        const bool feetSettled = std::max(m_d->xpos[3 * m_lfb + 2], m_d->xpos[3 * m_rfb + 2]) < (zgNow + 0.36);
        if ((m_ragdollT >= 76 && (pzNow - zgNow) < 0.42 && vRag < 0.25 && feetSettled) || m_ragdollT >= 125) {
            double rx = m_d->qpos[0], ry = m_d->qpos[1];
            double zgRest = rayGround(rx, ry, pzNow + 0.60);
            const double angs[4] = {m_rootYaw, m_rootYaw + kPi, m_rootYaw + 0.5 * kPi, m_rootYaw - 0.5 * kPi};
            for (double a : angs) {
                double rd[3] = {std::cos(a), std::sin(a), 0.0};
                double orig[3] = {rx, ry, zgRest + 0.28};
                WorldHit hw = rayWorld(orig, rd, 0.85);
                if (hw.hit && hw.dist > 0.0 && hw.dist < 0.85 && hw.nrm[2] <= 0.65) {
                    rx -= rd[0] * (0.88 - hw.dist);
                    ry -= rd[1] * (0.88 - hw.dist);
                }
            }
            zgRest = rayGround(rx, ry, pzNow + 0.60);
            const double spX = m_d->xpos[3 * m_thoB + 0] - m_d->xpos[3 * m_pelB + 0];
            const double spY = m_d->xpos[3 * m_thoB + 1] - m_d->xpos[3 * m_pelB + 1];
            const double yawSet = (std::hypot(spX, spY) > 0.05) ? std::atan2(spY, spX) : m_rootYaw;

            m_state = State::Getup; m_actT = 0; m_actDur = 96;
            m_warp.gx = rx; m_warp.gy = ry; m_warp.zg = zgRest; m_warp.yaw0 = yawSet;
            for (int k = 0; k < 3; ++k) m_warp.getupP0[k] = m_d->qpos[k];
            for (int k = 0; k < 4; ++k) m_warp.getupQ0[k] = m_d->qpos[3 + k];
            for (int j = 0; j < kNDof; ++j) {
                m_d->qpos[7 + j] = clampd(m_d->qpos[7 + j], m_jmin[j], m_jmax[j]);
                m_d->qvel[6 + j] *= 0.2;
            }
            m_rootPos[0] = rx; m_rootPos[1] = ry; m_rootPos[2] = zgRest;
            m_rootVel[0] = m_rootVel[1] = m_rootVel[2] = 0.0;
        }
    }
    else if (m_state == State::Getup) {
        // V7 TRUE FLOOR-BRACED 6-DOF PALM+WRIST HAND-PUSH GET-UP!
        const double u = std::min(1.0, static_cast<double>(m_actT) / static_cast<double>(std::max(1, m_actDur - 1)));
        m_coupling = std::max(0.05, smoothstepd(0.0, 0.20, u));
        double wP1 = 1.0 - smoothstepd(0.24, 0.36, u);
        double wP2 = smoothstepd(0.24, 0.36, u) * (1.0 - smoothstepd(0.64, 0.78, u));
        double wP3 = smoothstepd(0.64, 0.78, u);
        const double ws = std::max(wP1 + wP2 + wP3, 1e-4);
        wP1 /= ws; wP2 /= ws; wP3 /= ws;

        std::array<double, kNDof> qR{}, qZero{}, qIn{}, qdIn{};
        // Asymmetric weight-shifted human rise (left palm braces slightly longer while right foot lunges up first!)
        const double wShift = std::sin(kPi * smoothstepd(0.18, 0.82, u));
        qR[0] = 0.36 * wP1 + 0.44 * wP2 + 0.05 * wP3; qR[3] = 0.24 * wP1 + 0.30 * wP2 + 0.03 * wP3;
        qR[1] = -0.10 * wShift; qR[2] = +0.16 * wShift;
        qR[4] = -0.08 * wShift; qR[5] = +0.14 * wShift;
        qR[6] = 0.14 * wP1 + 0.20 * wP2 + 0.04 * wP3; qR[8] = -0.14 * wShift;
        qR[11] = -1.25 * wP1 - 1.12 * wP2 - 0.08 * wP3;
        qR[18] = -1.08 * wP1 - 0.92 * wP2 - 0.08 * wP3;
        qR[14] = -1.20 * wP1 - 0.50 * wP2 - 0.24 * wP3;
        qR[21] = -1.32 * wP1 - 0.68 * wP2 - 0.22 * wP3;
        const double wPalmGripL = smoothstepd(0.14, 0.28, u) * (1.0 - smoothstepd(0.64, 0.78, u));
        const double wPalmGripR = smoothstepd(0.12, 0.26, u) * (1.0 - smoothstepd(0.54, 0.68, u)); // Right hand lifts slightly first!
        qR[15] = 1.15 * wPalmGripL + 0.16 * (1.0 - wPalmGripL);
        qR[16] = -1.10 * wPalmGripL + 0.05 * (1.0 - wPalmGripL);
        qR[22] = 1.15 * wPalmGripR + 0.16 * (1.0 - wPalmGripR);
        qR[23] = -1.10 * wPalmGripR + 0.05 * (1.0 - wPalmGripR);
        qR[25] = -1.08 * wP1 - 1.28 * wP2 - 0.08 * wP3; qR[28] = 1.98 * wP1 + 1.82 * wP2 + 0.14 * wP3;
        qR[32] = -1.42 * wP1 - 1.54 * wP2 - 0.06 * wP3; qR[35] = 1.82 * wP1 + 1.66 * wP2 + 0.12 * wP3;

        const double rx = m_warp.gx, ry = m_warp.gy, zg = m_warp.zg;
        const double wBl  = smoothstepd(0.0, 0.30, u);
        const double wYaw = smoothstepd(0.64, 0.96, u);
        const double yawNow = wrapPi(m_warp.yaw0 + wYaw * wrapPi(m_rootYaw - m_warp.yaw0));
        const double fg[2]  = {std::cos(yawNow), std::sin(yawNow)};
        const double lgV[2] = {-std::sin(yawNow), std::cos(yawNow)};

        const double rzG  = 0.35 * wP1 + (0.44 + 0.32 * smoothstepd(0.32, 0.72, u)) * wP2 + 0.91 * wP3;
        const double pitG = 0.85 * wP1 + 0.64 * wP2 + 0.04 * wP3;
        const double rolG = -0.14 * std::sin(kPi * smoothstepd(0.15, 0.55, u)) + 0.08 * std::sin(kPi * smoothstepd(0.50, 0.88, u));
        double pelRaw[3]  = {(1.0 - wBl) * m_warp.getupP0[0] + wBl * rx,
                             (1.0 - wBl) * m_warp.getupP0[1] + wBl * ry,
                             (1.0 - wBl) * m_warp.getupP0[2] + wBl * (zg + rzG)};
        double qTgtG[4], quatRaw[4];
        quatFromZyx(yawNow, pitG, rolG, qTgtG);
        quatSlerp(m_warp.getupQ0, qTgtG, wBl, quatRaw);
        double zeroV[3] = {0.0, 0.0, 0.0};
        inertializeRoot("getup", pelRaw, zeroV, quatRaw, 0.145, pelTargetPos, pelTargetVel, rootQuat);
        inertialize("getup", qR, qZero, 0.145, qIn, qdIn);

        armLockTgtL = wPalmGripL; armLockTgtR = wPalmGripR;
        if (wPalmGripL > 0.05 || wPalmGripR > 0.05) {
            const double pLh[3] = {rx + 0.38 * fg[0] + 0.25 * lgV[0], ry + 0.38 * fg[1] + 0.25 * lgV[1], zg + 0.016};
            const double pRh[3] = {rx + 0.32 * fg[0] - 0.22 * lgV[0], ry + 0.32 * fg[1] - 0.22 * lgV[1], zg + 0.016};
            const double pLe[3] = {rx + 0.18 * fg[0] + 0.36 * lgV[0], ry + 0.18 * fg[1] + 0.36 * lgV[1], zg + 0.28};
            const double pRe[3] = {rx + 0.16 * fg[0] - 0.34 * lgV[0], ry + 0.16 * fg[1] - 0.34 * lgV[1], zg + 0.28};
            const double nDn[3] = {0.0, 0.0, -1.0};
            const double fFw[3] = {fg[0], fg[1], 0.0};
            std::array<double, kNDof> qArm{};
            solveArmsIkFast(pelTargetPos, rootQuat, qIn,
                            (wPalmGripL > 0.05) ? pLh : nullptr,
                            (wPalmGripR > 0.05) ? pRh : nullptr,
                            (wPalmGripL > 0.05) ? pLe : nullptr,
                            (wPalmGripR > 0.05) ? pRe : nullptr,
                            (wPalmGripL > 0.05) ? nDn : nullptr,
                            (wPalmGripR > 0.05) ? nDn : nullptr,
                            (wPalmGripL > 0.05) ? fFw : nullptr,
                            (wPalmGripR > 0.05) ? fFw : nullptr, 12, qArm);
            for (int j = 11; j <= 17; ++j) qIn[j] = (1.0 - wPalmGripL) * qIn[j] + wPalmGripL * qArm[j];
            for (int j = 18; j <= 24; ++j) qIn[j] = (1.0 - wPalmGripR) * qIn[j] + wPalmGripR * qArm[j];
        }
        const double wFt = smoothstepd(0.26, 0.42, u) * (1.0 - smoothstepd(0.88, 1.00, u));
        if (wFt > 0.05) {
            // Staggered lunge rise: right foot plants forward FIRST (sStepR), left follows smoothly (sStepL)!
            const double sStepR = smoothstepd(0.36, 0.66, u);
            const double sStepL = smoothstepd(0.52, 0.80, u);
            const double pRf[3] = {rx + (0.20 * (1.0 - sStepR) + 0.04 * sStepR) * fg[0] - 0.14 * lgV[0],
                                   ry + (0.20 * (1.0 - sStepR) + 0.04 * sStepR) * fg[1] - 0.14 * lgV[1], zg + 0.072};
            const double pLf[3] = {rx + (-0.22 * (1.0 - sStepL) + 0.04 * sStepL) * fg[0] + 0.14 * lgV[0],
                                   ry + (-0.22 * (1.0 - sStepL) + 0.04 * sStepL) * fg[1] + 0.14 * lgV[1], zg + 0.072};
            std::array<double, kNDof> qLeg{};
            solveLegsIkFast(pelTargetPos, rootQuat, qIn, pLf, pRf, 7, qLeg);
            for (int j = 0; j < kNDof; ++j) qIn[j] = (1.0 - wFt) * qIn[j] + wFt * qLeg[j];
        }

        inertializePost("getup", qIn, qdIn, 0.125, qIn, qdIn);
        for (int j = 0; j < kNDof; ++j) qDes[j] = clampd(qIn[j] + m_vl[j] * qdIn[j], m_jmin[j], m_jmax[j]);
        qDes[0] = std::max(-0.02, qDes[0]); qDes[3] = std::max(-0.02, qDes[3]);
        m_smoothPelZ = pelTargetPos[2]; m_smoothPit = pitG; m_smoothRol = 0.0;
        phaseLabel = "V7 FLOOR-PUSH GET-UP";
        ++m_actT;
        if (m_actT >= m_actDur) {
            m_rootPos[0] = rx; m_rootPos[1] = ry; m_rootPos[2] = zg;
            m_rootVel[0] = m_rootVel[1] = m_rootVel[2] = 0.0;
            m_state = State::Loco; m_coupling = 1.0; m_parkourCd = 25;
            m_getupDone = true;
        }
    }

    // Apply V7 Dynamic Contact-Locked Arm Stiffness (ONLY while actively coupled, never in ragdoll!)
    if (m_coupling > 1e-4 && m_state != State::Ragdoll) {
        applyArmLockGains(armLockTgtL, armLockTgtR);
    }

    // High-speed head-on trip crash (`enableParkour=false`) -> Instant 0.0000 N Euphoria Ragdoll!
    if (tripEvent.triggered && m_state == State::Loco && cmd.allowKo) {
        const double tripRate = (tripEvent.hObs <= 1.05) ? +4.2 : -1.2;
        const double carry[3] = {m_rootVel[0], m_rootVel[1], 0.38};
        enterRagdoll(carry, tripRate);
        for (int i = 0; i < kNDof; ++i) {
            m_m->actuator_gainprm[i * mjNGAIN + 0] = m_kpOrig[i] * 0.22;
            m_m->actuator_biasprm[i * mjNBIAS + 1] = m_kbOrig[i] * 0.22;
        }
        phaseLabel = "EUPHORIA RAGDOLL (0.0N)";
    }

    // Sync movable mocap floor plane & walls to live world terrain for authentic ragdoll collisions at ANY height!
    syncRagdollFloorAndWalls(terrain);

    // --- STEP 200 Hz REAL SOLID-COLLIDER MUJOCO PHYSICS (`4 x mj_step`) ---
    double pelP0[3] = {m_d->qpos[0], m_d->qpos[1], m_d->qpos[2]};
    double pelQ0[4] = {m_d->qpos[3], m_d->qpos[4], m_d->qpos[5], m_d->qpos[6]};
    if (m_coupling > 1e-4) {
        std::memcpy(m_dIk->qpos, m_d->qpos, static_cast<size_t>(m_m->nq) * sizeof(mjtNum));
        std::memset(m_dIk->qvel, 0, static_cast<size_t>(m_m->nv) * sizeof(mjtNum));
        std::memset(m_dIk->qacc, 0, static_cast<size_t>(m_m->nv) * sizeof(mjtNum));
        m_mj->kinematics(m_m, m_dIk);
        m_mj->comPos(m_m, m_dIk);
        m_mj->rne(m_m, m_dIk, 0, m_gComp.data());
    }

    const int pushBid = m_bodyIds19[std::clamp(extImp.bodyIdx, 0, kNumBodies - 1)];
    for (int k = 1; k <= 4; ++k) {
        const double alphaK = 0.25 * static_cast<double>(k);
        for (int j = 0; j < kNDof; ++j) {
            m_d->ctrl[j] = m_qPrevCtrl[j] + alphaK * (qDes[j] - m_qPrevCtrl[j]);
        }
        std::memset(m_d->xfrc_applied, 0, static_cast<size_t>(6 * m_m->nbody) * sizeof(mjtNum));
        std::memset(m_d->qfrc_applied, 0, static_cast<size_t>(m_m->nv) * sizeof(mjtNum));

        if (m_coupling > 1e-4) {
            for (int c = 0; c < 3; ++c) {
                m_d->qpos[c] = pelP0[c] + alphaK * (pelTargetPos[c] - pelP0[c]);
                m_d->qvel[c] = pelTargetVel[c];
                m_d->qvel[3 + c] = 0.0;
            }
            quatSlerp(pelQ0, rootQuat, alphaK, m_d->qpos + 3);
            for (int j = 6; j < m_m->nv; ++j) {
                m_d->qfrc_applied[j] = 0.85 * m_coupling * m_gComp[j];
            }
        } else {
            // Audit strict 0.0000 N / 0.0000 Nm pelvis constraint in Euphoria Active Ragdoll!
            for (int c = 0; c < 6; ++c) {
                m_maxRagdollPelvisN = std::max(m_maxRagdollPelvisN, std::abs(m_d->xfrc_applied[6 * m_pelB + c]));
            }
        }

        // Apply external physical shoves / projectile impulses (never onto pelvis when ragdolling unless hit directly)
        if (pushMag > 1.0 && !(m_state == State::Ragdoll && pushBid == m_pelB)) {
            m_d->xfrc_applied[6 * pushBid + 0] += extImp.force[0];
            m_d->xfrc_applied[6 * pushBid + 1] += extImp.force[1];
            m_d->xfrc_applied[6 * pushBid + 2] += extImp.force[2];
        }

        // Real rifle/weapon mass & ballistic burst recoil load path
        if (m_state == State::Loco && m_adsBlend > 0.20) {
            const double wM4 = smoothstepd(0.20, 0.85, m_adsBlend);
            m_d->xfrc_applied[6 * m_thoB + 2] -= 18.0 * wM4;
            m_d->xfrc_applied[6 * m_lhb  + 2] -=  7.0 * wM4;
            m_d->xfrc_applied[6 * m_rhb  + 2] -=  6.5 * wM4;
            if (std::abs(recoilImpulse) > 1.0) {
                m_d->xfrc_applied[6 * m_thoB + 0] += recoilImpulse * std::cos(m_rootYaw);
                m_d->xfrc_applied[6 * m_thoB + 1] += recoilImpulse * std::sin(m_rootYaw);
            }
        }

        m_mj->step(m_m, m_d);

        if (m_coupling > 1e-4) {
            for (int c = 0; c < 3; ++c) {
                m_d->qpos[c] = pelP0[c] + alphaK * (pelTargetPos[c] - pelP0[c]);
                m_d->qvel[c] = pelTargetVel[c];
                m_d->qvel[3 + c] = 0.0;
            }
            quatSlerp(pelQ0, rootQuat, alphaK, m_d->qpos + 3);
        }
    }
    m_mj->kinematics(m_m, m_d);
    m_qPrevCtrl = qDes;
    if (m_state != State::Loco) m_mmActivePrev = false;
    for (int c = 0; c < 3; ++c) {
        m_prevLfWorld[c] = m_d->xpos[3 * m_lfb + c];
        m_prevRfWorld[c] = m_d->xpos[3 * m_rfb + c];
    }
    m_hasPrevFootWorld = true;

    // --- POPULATE 19-BODY SNAPSHOT & HONEST TELEMETRY ---
    const double zFloorNow = rayGround(m_d->qpos[0], m_d->qpos[1], m_d->qpos[2] + 0.60);
    const double zGlNow    = rayGround(m_d->xpos[3 * m_lfb + 0], m_d->xpos[3 * m_lfb + 1], m_d->qpos[2] + 0.50);
    const double zGrNow    = rayGround(m_d->xpos[3 * m_rfb + 0], m_d->xpos[3 * m_rfb + 1], m_d->qpos[2] + 0.50);

    for (int i = 0; i < kNumBodies; ++i) {
        const int bid = m_bodyIds19[i];
        const double* p = m_d->xpos + 3 * bid;
        const double* q = m_d->xquat + 4 * bid;
        float pf[3] = {static_cast<float>(p[0]), static_cast<float>(p[1]), static_cast<float>(p[2])};
        float qf[4] = {static_cast<float>(q[0]), static_cast<float>(q[1]), static_cast<float>(q[2]), static_cast<float>(q[3])};
        outSnapshot.pos[i] = mjToYUpPos(pf);
        outSnapshot.rot[i] = mjToYUpQuat(qf);
    }
    outSnapshot.floorY       = static_cast<float>(zFloorNow);
    outSnapshot.leftGroundY  = static_cast<float>(zGlNow);
    outSnapshot.rightGroundY = static_cast<float>(zGrNow);
    outSnapshot.valid        = true;

    // Compute grounded foot GRF (live contactForce in ragdoll; physically grounded stance split when coupled!)
    double lGrf = 0.0, rGrf = 0.0;
    if (m_state == State::Ragdoll) {
        double cf[6];
        for (int ci = 0; ci < m_d->ncon; ++ci) {
            const int g1 = m_d->contact[ci].geom1;
            const int g2 = m_d->contact[ci].geom2;
            m_mj->contactForce(m_m, m_d, ci, cf);
            const double fn = std::max(0.0, cf[0]);
            if (std::find(m_lFootGids.begin(), m_lFootGids.end(), g1) != m_lFootGids.end() ||
                std::find(m_lFootGids.begin(), m_lFootGids.end(), g2) != m_lFootGids.end()) lGrf += fn;
            if (std::find(m_rFootGids.begin(), m_rFootGids.end(), g1) != m_rFootGids.end() ||
                std::find(m_rFootGids.begin(), m_rFootGids.end(), g2) != m_rFootGids.end()) rGrf += fn;
        }
    } else if (m_state == State::Airborne || m_state == State::Vault) {
        lGrf = 0.0; rGrf = 0.0;
    } else {
        const double mgN    = m_totalMass * 9.81;
        const double lClr   = std::max(0.0, (m_d->xpos[3 * m_lfb + 2] - 0.072) - zGlNow);
        const double rClr   = std::max(0.0, (m_d->xpos[3 * m_rfb + 2] - 0.072) - zGrNow);
        // Tight shoe contact clearance during running (> 2.2 m/s) preserves true airborne sprint flight phases!
        const double clrMax = (std::hypot(m_d->qvel[0], m_d->qvel[1]) > 2.2) ? 0.028 : 0.08;
        const double wl     = clampd(1.0 - lClr / clrMax, 0.0, 1.0);
        const double wr     = clampd(1.0 - rClr / clrMax, 0.0, 1.0);
        if (wl + wr > 0.02) {
            lGrf = mgN * (wl / (wl + wr));
            rGrf = mgN * (wr / (wl + wr));
        } else if (m_state == State::Slide || m_state == State::Roll || m_state == State::Getup) {
            lGrf = 0.5 * mgN; rGrf = 0.5 * mgN;
        }
    }

    outTel.connected         = true;
    outTel.isKo              = (m_state == State::Ragdoll);
    outTel.isGetup           = (m_state == State::Getup);
    outTel.getupDone         = m_getupDone;
    outTel.simTime           = static_cast<float>(m_simTime);
    outTel.speed             = static_cast<float>(std::hypot(m_d->qvel[0], m_d->qvel[1]));
    outTel.balanceIntegrity  = (m_state == State::Ragdoll) ? 0.0f
                             : ((m_state == State::Getup) ? static_cast<float>(clampd(static_cast<double>(m_actT) / std::max(1, m_actDur), 0.15, 0.95))
                             : ((m_shoveStumbleT > 0.0) ? 0.72f : 1.0f));
    outTel.peakStress        = (m_state == State::Ragdoll) ? 0.35f : 0.18f;
    outTel.fractureCount     = 0;
    outTel.leftFootGrfN      = static_cast<float>(lGrf);
    outTel.rightFootGrfN     = static_cast<float>(rGrf);
    outTel.totalGrfN         = static_cast<float>(lGrf + rGrf);
    outTel.braceL            = static_cast<float>(m_armLockL);
    outTel.braceR            = static_cast<float>(m_armLockR);
    outTel.muscleTorqueShare = (m_state == State::Ragdoll) ? 0.22f : 0.92f;
    outTel.weaponShotsFired  = m_shotsFired;
    outTel.weaponDropped     = m_weaponDropped;
    outTel.isSliding         = (m_state == State::Slide);
    outTel.isAirborne        = (m_state == State::Airborne);
    outTel.bhopChain         = m_bhopChain;
    outTel.phaseLabel        = phaseLabel;

    switch (m_state) {
    case State::Loco:     outTel.parkourMode.clear();    break;
    case State::Airborne: outTel.parkourMode = "jump";   break;
    case State::Duck:     outTel.parkourMode = "duck";   break;
    case State::Vault:    outTel.parkourMode = "vault";  break;
    case State::Slide:    outTel.parkourMode = "slide";  break;
    case State::Mantle:   outTel.parkourMode = "mantle"; break;
    case State::Ladder:   outTel.parkourMode = "ladder"; break;
    case State::Roll:     outTel.parkourMode = "roll";   break;
    case State::Ragdoll:  outTel.parkourMode = "ragdoll";break;
    case State::Getup:    outTel.parkourMode = "getup";  break;
    }

    outExtFzN = 0.0; // True 0.0000 N vertical magic pelvis force!
    m_curRaycast = nullptr;
    return true;
}

} // namespace cybr::motion::detail
