#include "cybr_motion/native_backend.hpp"

#include <mujoco/mjdata.h>
#include <mujoco/mjmodel.h>
#include <mujoco/mujoco.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cstdlib>
#include <dlfcn.h>
#endif

namespace cybr::motion {

namespace {

constexpr int kNDof = 39;
constexpr int kNMus = 76;
constexpr int kInDim = kNDof * 3; // 117
constexpr double kPi = 3.14159265358979323846;

constexpr std::array<const char*, kNumBodies> kBodyNames = {
    "pelvis", "lumbar", "thorax", "neck", "head",
    "l_upper_arm", "l_forearm", "l_hand",
    "r_upper_arm", "r_forearm", "r_hand",
    "l_thigh", "l_shin", "l_foot", "l_toes",
    "r_thigh", "r_shin", "r_foot", "r_toes",
};

constexpr std::array<const char*, kNDof> kJointNames = {
    "lumbar_ext", "lumbar_bend", "lumbar_rot",
    "thorax_ext", "thorax_bend", "thorax_rot",
    "neck_pitch", "neck_roll", "neck_yaw",
    "head_pitch", "head_yaw",
    "shoulder_flex_l", "shoulder_abd_l", "shoulder_rot_l",
    "elbow_flex_l", "pronation_l", "wrist_flex_l", "wrist_dev_l",
    "shoulder_flex_r", "shoulder_abd_r", "shoulder_rot_r",
    "elbow_flex_r", "pronation_r", "wrist_flex_r", "wrist_dev_r",
    "hip_flex_l", "hip_abd_l", "hip_rot_l",
    "knee_flex_l", "ankle_flex_l", "ankle_inv_l", "toe_flex_l",
    "hip_flex_r", "hip_abd_r", "hip_rot_r",
    "knee_flex_r", "ankle_flex_r", "ankle_inv_r", "toe_flex_r",
};

// Exact calibrated muscle torque envelopes from assets/muscle_envelopes.json
constexpr std::array<std::pair<double, double>, kNDof> kMuscleEnvelopes = {{
    {-102.16, 185.00}, {-185.00, 185.00}, {-60.43,  55.00},
    {-185.00, 185.00}, {-185.00, 185.00}, {-55.00,  55.00},
    { -38.00,  38.00}, { -37.67,  37.67}, {-14.37,  14.43},
    { -38.00,  14.00}, { -14.60,  14.60},
    { -80.22,  87.79}, {-110.00,  94.74}, {-46.78,  39.76},
    { -66.81,  32.00}, { -14.00,  14.00}, {-14.00,  14.00}, {-14.00, 14.00},
    { -79.25,  92.76}, {-110.00,  94.63}, {-47.01,  39.79},
    { -65.24,  32.00}, { -14.00,  14.00}, {-14.00,  14.00}, {-14.00, 14.00},
    {-284.16, 320.00}, {-170.60, 150.09}, {-71.22,  81.56},
    {-298.66, 320.00}, {-109.19, 260.00}, {-45.00,  45.00}, {-14.00, 14.00},
    {-284.16, 320.00}, {-171.59, 150.17}, {-71.52,  81.36},
    {-296.96, 320.00}, {-109.19, 260.00}, {-45.00,  45.00}, {-14.00, 14.00},
}};

// Exact physiological cortical bone tolerances from assets/anatomy_manifest.json
struct BoneTolSpec {
    double maxCompN;
    double maxBendNm;
    double maxImpN;
    double axis[3];
};

constexpr std::array<BoneTolSpec, kNumBodies> kBoneTolerances = {{
    {8500.0, 380.0, 11000.0, {0.0, 1.0, 0.0}}, // pelvis
    {4600.0, 145.0,  6000.0, {0.0, 0.0, 1.0}}, // lumbar
    {5200.0, 210.0,  7500.0, {0.0, 0.0, 1.0}}, // thorax
    {2400.0,  58.0,  3200.0, {0.0, 0.0, 1.0}}, // neck
    {3500.0,  95.0,  4200.0, {0.0, 0.0, 1.0}}, // head
    {3400.0, 115.0,  4400.0, {0.0, 0.0, 1.0}}, // l_upper_arm
    {2300.0,  68.0,  3100.0, {0.0, 0.0, 1.0}}, // l_forearm
    {1800.0,  42.0,  2500.0, {0.0, 0.0, 1.0}}, // l_hand
    {3400.0, 115.0,  4400.0, {0.0, 0.0, 1.0}}, // r_upper_arm
    {2300.0,  68.0,  3100.0, {0.0, 0.0, 1.0}}, // r_forearm
    {1800.0,  42.0,  2500.0, {0.0, 0.0, 1.0}}, // r_hand
    {6800.0, 270.0,  8600.0, {0.0, 0.0, 1.0}}, // l_thigh
    {5400.0, 195.0,  7200.0, {0.0, 0.0, 1.0}}, // l_shin
    {4800.0, 220.0,  6500.0, {1.0, 0.0, 0.0}}, // l_foot
    {2200.0,  95.0,  3000.0, {1.0, 0.0, 0.0}}, // l_toes
    {6800.0, 270.0,  8600.0, {0.0, 0.0, 1.0}}, // r_thigh
    {5400.0, 195.0,  7200.0, {0.0, 0.0, 1.0}}, // r_shin
    {4800.0, 220.0,  6500.0, {1.0, 0.0, 0.0}}, // r_foot
    {2200.0,  95.0,  3000.0, {1.0, 0.0, 0.0}}, // r_toes
}};

// ---------- Math Helpers ----------
inline double safeFinite(double x, double fallback = 0.0) {
    return std::isfinite(x) ? x : fallback;
}

inline double clampd(double x, double lo, double hi) {
    if (!std::isfinite(x)) return lo;
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

inline double wrapPi(double a) {
    double r = std::fmod(a + kPi, 2.0 * kPi);
    if (r < 0.0) r += 2.0 * kPi;
    return r - kPi;
}

inline bool startsWith(const char* s, const char* pfx) {
    return std::strncmp(s, pfx, std::strlen(pfx)) == 0;
}

inline void quatToRotMat(const double q[4], double R[9]) {
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    R[0] = 1.0 - 2.0 * (y * y + z * z);
    R[1] = 2.0 * (x * y - z * w);
    R[2] = 2.0 * (x * z + y * w);
    R[3] = 2.0 * (x * y + z * w);
    R[4] = 1.0 - 2.0 * (x * x + z * z);
    R[5] = 2.0 * (y * z - x * w);
    R[6] = 2.0 * (x * z - y * w);
    R[7] = 2.0 * (y * z + x * w);
    R[8] = 1.0 - 2.0 * (x * x + y * y);
}

inline void eulerZyxToRotMat(double yaw, double pitch, double roll, double R[9]) {
    const double cy = std::cos(yaw), sy = std::sin(yaw);
    const double cp = std::cos(pitch), sp = std::sin(pitch);
    const double cr = std::cos(roll), sr = std::sin(roll);
    R[0] = cy * cp;
    R[1] = cy * sp * sr - sy * cr;
    R[2] = cy * sp * cr + sy * sr;
    R[3] = sy * cp;
    R[4] = sy * sp * sr + cy * cr;
    R[5] = sy * sp * cr - cy * sr;
    R[6] = -sp;
    R[7] = cp * sr;
    R[8] = cp * cr;
}

inline void rotErrWorld(const double Rt[9], const double Rc[9], double err[3]) {
    // Re = Rt * Rc^T
    double Re[9];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            Re[r * 3 + c] = Rt[r * 3 + 0] * Rc[c * 3 + 0]
                          + Rt[r * 3 + 1] * Rc[c * 3 + 1]
                          + Rt[r * 3 + 2] * Rc[c * 3 + 2];
        }
    }
    err[0] = 0.5 * (Re[7] - Re[5]);
    err[1] = 0.5 * (Re[2] - Re[6]);
    err[2] = 0.5 * (Re[3] - Re[1]);
}

inline void quatFromZToVec(const double v[3], double q[4]) {
    double vn = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (vn < 1e-6) { q[0] = 1.0; q[1] = q[2] = q[3] = 0.0; return; }
    double ux = v[0] / vn, uy = v[1] / vn, uz = v[2] / vn;
    double d = clampd(uz, -1.0, 1.0);
    if (d > 0.99999) { q[0] = 1.0; q[1] = q[2] = q[3] = 0.0; return; }
    if (d < -0.99999) { q[0] = 0.0; q[1] = 1.0; q[2] = 0.0; q[3] = 0.0; return; }
    double ax = -uy, ay = ux;
    double an = std::hypot(ax, ay);
    if (an < 1e-6) { q[0] = 1.0; q[1] = q[2] = q[3] = 0.0; return; }
    ax /= an; ay /= an;
    double ang = std::acos(d);
    double s = std::sin(0.5 * ang);
    q[0] = std::cos(0.5 * ang);
    q[1] = ax * s;
    q[2] = ay * s;
    q[3] = 0.0;
}

inline void quatFromXToVec(const double v[3], double q[4]) {
    if (std::hypot(v[0], v[1]) < 1e-5) { q[0] = 1.0; q[1] = q[2] = q[3] = 0.0; return; }
    double yaw = std::atan2(v[1], v[0]);
    q[0] = std::cos(0.5 * yaw);
    q[1] = 0.0;
    q[2] = 0.0;
    q[3] = std::sin(0.5 * yaw);
}

inline double interp1D(double x, const double* xp, const double* fp, int n) {
    if (x <= xp[0]) return fp[0];
    if (x >= xp[n - 1]) return fp[n - 1];
    int lo = 0, hi = n - 1;
    while (hi - lo > 1) {
        int mid = (lo + hi) / 2;
        if (xp[mid] <= x) lo = mid;
        else hi = mid;
    }
    double denom = std::max(xp[hi] - xp[lo], 1e-9);
    double t = (x - xp[lo]) / denom;
    return fp[lo] + t * (fp[hi] - fp[lo]);
}

// ---------- Dynamic MuJoCo 3.3.7 DLL Loader (Zero Static Link Dependency) ----------
struct MujocoApi {
    using FnVersion          = int(*)();
    using FnDefaultVFS       = void(*)(mjVFS*);
    using FnAddBufferVFS     = int(*)(mjVFS*, const char*, const void*, int);
    using FnDeleteVFS        = void(*)(mjVFS*);
    using FnLoadXML          = mjModel*(*)(const char*, const mjVFS*, char*, int);
    using FnDeleteModel      = void(*)(mjModel*);
    using FnMakeData         = mjData*(*)(const mjModel*);
    using FnDeleteData       = void(*)(mjData*);
    using FnResetData        = void(*)(const mjModel*, mjData*);
    using FnForward          = void(*)(const mjModel*, mjData*);
    using FnStep             = void(*)(const mjModel*, mjData*);
    using FnFwdActuation     = void(*)(const mjModel*, mjData*);
    using FnRnePostConstraint= void(*)(const mjModel*, mjData*);
    using FnName2Id          = int(*)(const mjModel*, int, const char*);
    using FnId2Name          = const char*(*)(const mjModel*, int, int);
    using FnKinematics       = void(*)(const mjModel*, mjData*);
    using FnComPos           = void(*)(const mjModel*, mjData*);
    using FnJac              = void(*)(const mjModel*, const mjData*, mjtNum*, mjtNum*, const mjtNum[3], int);
    using FnJacBody          = void(*)(const mjModel*, const mjData*, mjtNum*, mjtNum*, int);
    using FnObjectVelocity   = void(*)(const mjModel*, const mjData*, int, int, mjtNum[6], int);
    using FnContactForce     = void(*)(const mjModel*, const mjData*, int, mjtNum[6]);
    using FnRay              = mjtNum(*)(const mjModel*, const mjData*, const mjtNum[3], const mjtNum[3],
                                         const mjtByte*, mjtByte, int, int[1]);

    FnVersion           version           = nullptr;
    FnDefaultVFS        defaultVFS        = nullptr;
    FnAddBufferVFS      addBufferVFS      = nullptr;
    FnDeleteVFS         deleteVFS         = nullptr;
    FnLoadXML           loadXML           = nullptr;
    FnDeleteModel       deleteModel       = nullptr;
    FnMakeData          makeData          = nullptr;
    FnDeleteData        deleteData        = nullptr;
    FnResetData         resetData         = nullptr;
    FnForward           forward           = nullptr;
    FnStep              step              = nullptr;
    FnFwdActuation      fwdActuation      = nullptr;
    FnRnePostConstraint rnePostConstraint = nullptr;
    FnName2Id           name2id           = nullptr;
    FnId2Name           id2name           = nullptr;
    FnKinematics        kinematics        = nullptr;
    FnComPos            comPos            = nullptr;
    FnJac               jac               = nullptr;
    FnJacBody           jacBody           = nullptr;
    FnObjectVelocity    objectVelocity    = nullptr;
    FnContactForce      contactForce      = nullptr;
    FnRay               ray               = nullptr;

    bool loaded = false;
    int  ver    = 0;

    static MujocoApi& instance() {
        static MujocoApi s_api;
        return s_api;
    }

    bool ensureLoaded(const std::wstring& explicitDllPath, std::string& errOut) {
        static std::mutex s_mtx;
        std::lock_guard<std::mutex> lk(s_mtx);
        if (loaded) return true;
        namespace fs = std::filesystem;
#ifdef _WIN32
        auto getEnvW = [](const wchar_t* name) -> std::wstring {
            DWORD len = GetEnvironmentVariableW(name, nullptr, 0);
            if (len == 0) return L"";
            std::wstring buf(len, L'\0');
            DWORD got = GetEnvironmentVariableW(name, buf.data(), len);
            buf.resize(got);
            return buf;
        };

        std::vector<fs::path> cands;
        if (!explicitDllPath.empty()) cands.emplace_back(explicitDllPath);
        if (auto envDll = getEnvW(L"CYBR_MOTION_MUJOCO_DLL"); !envDll.empty()) cands.emplace_back(envDll);
        cands.push_back(fs::current_path() / "mujoco.dll");
#ifdef CYBR_MOTION_ROOT_DIR
        cands.push_back(fs::path(CYBR_MOTION_ROOT_DIR) / "assets/bin/mujoco.dll");
        cands.push_back(fs::path(CYBR_MOTION_ROOT_DIR) / "third_party/mujoco/bin/mujoco.dll");
#endif
        if (auto localApp = getEnvW(L"LOCALAPPDATA"); !localApp.empty()) {
            cands.push_back(fs::path(localApp) / "Programs/Python/Python312/Lib/site-packages/mujoco/mujoco.dll");
            cands.push_back(fs::path(localApp) / "Programs/Python/Python311/Lib/site-packages/mujoco/mujoco.dll");
        }
        cands.push_back(fs::path("C:/Python312/Lib/site-packages/mujoco/mujoco.dll"));

        HMODULE hMod = nullptr;
        for (const auto& p : cands) {
            if (fs::exists(p)) {
                hMod = LoadLibraryW(p.c_str());
                if (hMod) break;
            }
        }
        if (!hMod) hMod = LoadLibraryW(L"mujoco.dll");
        if (!hMod) {
            errOut = "Could not load mujoco.dll (set CYBR_MOTION_MUJOCO_DLL or place mujoco.dll next to executable).";
            return false;
        }
        auto getSym = [&](const char* sym) -> void* { return reinterpret_cast<void*>(GetProcAddress(hMod, sym)); };
        auto freeLib = [&]() { FreeLibrary(hMod); };
#else
        std::vector<std::string> cands;
        if (!explicitDllPath.empty()) {
            cands.emplace_back(explicitDllPath.begin(), explicitDllPath.end());
        }
        if (const char* envSo = std::getenv("CYBR_MOTION_MUJOCO_DLL"); envSo && *envSo) {
            cands.emplace_back(envSo);
        }
#ifdef __APPLE__
        cands.push_back("./libmujoco.dylib");
        cands.push_back("libmujoco.dylib");
#else
        cands.push_back("./libmujoco.so");
        cands.push_back("libmujoco.so");
#endif
        void* hMod = nullptr;
        for (const auto& p : cands) {
            hMod = dlopen(p.c_str(), RTLD_LAZY | RTLD_LOCAL);
            if (hMod) break;
        }
        if (!hMod) {
            errOut = "Could not load libmujoco.so / libmujoco.dylib (set CYBR_MOTION_MUJOCO_DLL).";
            return false;
        }
        auto getSym = [&](const char* sym) -> void* { return dlsym(hMod, sym); };
        auto freeLib = [&]() { dlclose(hMod); };
#endif

        auto bind = [&](auto& fn, const char* sym) -> bool {
            fn = reinterpret_cast<std::decay_t<decltype(fn)>>(getSym(sym));
            if (!fn) {
                errOut = std::string("Missing MuJoCo C symbol: ") + sym;
                return false;
            }
            return true;
        };

        if (!bind(version, "mj_version") ||
            !bind(defaultVFS, "mj_defaultVFS") ||
            !bind(addBufferVFS, "mj_addBufferVFS") ||
            !bind(deleteVFS, "mj_deleteVFS") ||
            !bind(loadXML, "mj_loadXML") ||
            !bind(deleteModel, "mj_deleteModel") ||
            !bind(makeData, "mj_makeData") ||
            !bind(deleteData, "mj_deleteData") ||
            !bind(resetData, "mj_resetData") ||
            !bind(forward, "mj_forward") ||
            !bind(step, "mj_step") ||
            !bind(fwdActuation, "mj_fwdActuation") ||
            !bind(rnePostConstraint, "mj_rnePostConstraint") ||
            !bind(name2id, "mj_name2id") ||
            !bind(id2name, "mj_id2name") ||
            !bind(kinematics, "mj_kinematics") ||
            !bind(comPos, "mj_comPos") ||
            !bind(jac, "mj_jac") ||
            !bind(jacBody, "mj_jacBody") ||
            !bind(objectVelocity, "mj_objectVelocity") ||
            !bind(contactForce, "mj_contactForce") ||
            !bind(ray, "mj_ray"))
        {
            freeLib();
            return false;
        }

        ver = version();
        if (ver < 300) {
            errOut = "Unsupported MuJoCo version (expected >= 3.0.0, got " + std::to_string(ver) + ")";
            freeLib();
            return false;
        }
        loaded = true;
        return true;
    }
};

// ---------- Zero-Dependency Uncompressed NPZ / NPY Float32 Reader ----------
struct NpyFloatArray {
    std::vector<size_t> shape;
    std::vector<float>  data;
};

inline uint16_t rdU16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t rdU32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

bool loadNpzFloat32(
    const std::filesystem::path& path,
    std::unordered_map<std::string, NpyFloatArray>& outArrays,
    std::string& errOut)
{
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        errOut = "Failed to open NPZ file: " + path.string();
        return false;
    }
    const std::streamsize fsize = ifs.tellg();
    if (fsize < 22) {
        errOut = "NPZ file too small: " + path.string();
        return false;
    }
    std::vector<uint8_t> buf(static_cast<size_t>(fsize));
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), fsize)) {
        errOut = "Failed to read NPZ file: " + path.string();
        return false;
    }

    // Locate ZIP End of Central Directory (0x06054b50)
    const size_t minOff = (buf.size() > 65557) ? (buf.size() - 65557) : 0;
    size_t eocdPos = std::string::npos;
    for (size_t i = buf.size() - 22; ; --i) {
        if (rdU32(buf.data() + i) == 0x06054b50u) {
            eocdPos = i;
            break;
        }
        if (i == minOff) break;
    }
    if (eocdPos == std::string::npos) {
        errOut = "Invalid ZIP/NPZ archive (missing EOCD): " + path.string();
        return false;
    }

    const uint16_t numEntries = rdU16(buf.data() + eocdPos + 10);
    const uint32_t cdOffset   = rdU32(buf.data() + eocdPos + 16);
    size_t pos = cdOffset;

    for (uint16_t ei = 0; ei < numEntries; ++ei) {
        if (pos + 46 > buf.size() || rdU32(buf.data() + pos) != 0x02014b50u) {
            errOut = "Corrupt ZIP Central Directory in: " + path.string();
            return false;
        }
        const uint16_t method     = rdU16(buf.data() + pos + 10);
        const uint32_t uncompSize = rdU32(buf.data() + pos + 24);
        const uint16_t nameLen    = rdU16(buf.data() + pos + 28);
        const uint16_t extraLen   = rdU16(buf.data() + pos + 30);
        const uint16_t commentLen = rdU16(buf.data() + pos + 32);
        const uint32_t locOff     = rdU32(buf.data() + pos + 42);

        if (pos + 46 + nameLen > buf.size()) break;
        std::string name(reinterpret_cast<const char*>(buf.data() + pos + 46), nameLen);
        pos += 46 + nameLen + extraLen + commentLen;

        if (method != 0) {
            errOut = "Compressed NPZ entry not supported without zlib (re-save with np.savez): " + name;
            return false;
        }
        if (locOff + 30 > buf.size() || rdU32(buf.data() + locOff) != 0x04034b50u) continue;
        const uint16_t lNameLen  = rdU16(buf.data() + locOff + 26);
        const uint16_t lExtraLen = rdU16(buf.data() + locOff + 28);
        const size_t dataOff     = static_cast<size_t>(locOff) + 30 + lNameLen + lExtraLen;
        if (dataOff + uncompSize > buf.size() || uncompSize < 16) continue;

        const uint8_t* p = buf.data() + dataOff;
        if (std::memcmp(p, "\x93NUMPY", 6) != 0) continue;
        const uint8_t major = p[6];
        size_t hdrOff = 0, hdrLen = 0;
        if (major == 1) {
            hdrLen = rdU16(p + 8);
            hdrOff = 10;
        } else {
            hdrLen = rdU32(p + 8);
            hdrOff = 12;
        }
        if (hdrOff + hdrLen > uncompSize) continue;
        std::string hdr(reinterpret_cast<const char*>(p + hdrOff), hdrLen);
        // Only load float32 little-endian arrays; silently skip object metadata arrays (e.g. names/source)
        if (hdr.find("<f4") == std::string::npos && hdr.find("f4") == std::string::npos) continue;

        size_t shKey = hdr.find("shape");
        if (shKey == std::string::npos) continue;
        size_t lp = hdr.find('(', shKey);
        size_t rp = hdr.find(')', lp);
        if (lp == std::string::npos || rp == std::string::npos) continue;

        NpyFloatArray arr;
        size_t total = 1;
        std::string shStr = hdr.substr(lp + 1, rp - lp - 1);
        std::stringstream ss(shStr);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            size_t a = tok.find_first_of("0123456789");
            if (a == std::string::npos) continue;
            size_t dim = static_cast<size_t>(std::stoull(tok.substr(a)));
            arr.shape.push_back(dim);
            total *= dim;
        }
        const size_t payloadOff = hdrOff + hdrLen;
        if (payloadOff + total * sizeof(float) > uncompSize) continue;

        arr.data.resize(total);
        std::memcpy(arr.data.data(), p + payloadOff, total * sizeof(float));

        if (name.size() > 4 && name.substr(name.size() - 4) == ".npy") {
            name.resize(name.size() - 4);
        }
        outArrays.emplace(std::move(name), std::move(arr));
    }
    return !outArrays.empty();
}

// ---------- Pure C++20 76-Muscle Neural MLP Decoder ----------
struct NativeMuscleDecoder {
    bool ready = false;
    std::array<float, kNDof> tauScale{};
    std::array<float, kNDof> jntMid{};
    std::array<float, kNDof> jntHalf{};

    // Weights kept row-major [outDim x inDim] for cache-linear dot products!
    std::vector<float> w0, b0, ln0w, ln0b;   // 256 x 117
    std::vector<float> w1, b1, ln1w, ln1b;   // 256 x 256
    std::vector<float> w2, b2, ln2w, ln2b;   // 256 x 256
    std::vector<float> wh0, bh0;             // 128 x 256
    std::vector<float> wh2, bh2;             // 76 x 128

    bool load(const std::filesystem::path& npzPath, std::string& errOut) {
        std::unordered_map<std::string, NpyFloatArray> m;
        if (!loadNpzFloat32(npzPath, m, errOut)) return false;
        auto req = [&](const char* key, size_t expectedSize, std::vector<float>& dst) -> bool {
            auto it = m.find(key);
            if (it == m.end() || it->second.data.size() != expectedSize) {
                errOut = std::string("muscle_decoder.npz missing or malformed tensor: ") + key;
                return false;
            }
            dst = std::move(it->second.data);
            return true;
        };
        std::vector<float> ts, jm, jh;
        if (!req("tau_scale", kNDof, ts) || !req("jnt_mid", kNDof, jm) || !req("jnt_half", kNDof, jh) ||
            !req("in_proj__0__weight", 256 * kInDim, w0) || !req("in_proj__0__bias", 256, b0) ||
            !req("in_proj__1__weight", 256, ln0w) || !req("in_proj__1__bias", 256, ln0b) ||
            !req("block1__0__weight", 256 * 256, w1) || !req("block1__0__bias", 256, b1) ||
            !req("block1__1__weight", 256, ln1w) || !req("block1__1__bias", 256, ln1b) ||
            !req("block1__3__weight", 256 * 256, w2) || !req("block1__3__bias", 256, b2) ||
            !req("block1__4__weight", 256, ln2w) || !req("block1__4__bias", 256, ln2b) ||
            !req("head__0__weight", 128 * 256, wh0) || !req("head__0__bias", 128, bh0) ||
            !req("head__2__weight", kNMus * 128, wh2) || !req("head__2__bias", kNMus, bh2))
        {
            return false;
        }
        std::memcpy(tauScale.data(), ts.data(), kNDof * sizeof(float));
        std::memcpy(jntMid.data(), jm.data(), kNDof * sizeof(float));
        std::memcpy(jntHalf.data(), jh.data(), kNDof * sizeof(float));
        ready = true;
        return true;
    }

    static inline float silu(float x) {
        float c = (x < -30.0f) ? -30.0f : ((x > 30.0f) ? 30.0f : x);
        return x / (1.0f + std::exp(-c));
    }

    static inline void linear(
        const float* x, int inDim,
        const float* W, const float* b,
        float* y, int outDim)
    {
        for (int o = 0; o < outDim; ++o) {
            const float* row = W + static_cast<size_t>(o) * inDim;
            float acc = b[o];
            for (int i = 0; i < inDim; ++i) {
                acc += row[i] * x[i];
            }
            y[o] = acc;
        }
    }

    static inline void layerNormInplace(float* x, int n, const float* w, const float* b, bool applySilu) {
        float mean = 0.0f;
        for (int i = 0; i < n; ++i) mean += x[i];
        mean /= static_cast<float>(n);
        float var = 0.0f;
        for (int i = 0; i < n; ++i) {
            float d = x[i] - mean;
            var += d * d;
        }
        float invStd = 1.0f / std::sqrt(var / static_cast<float>(n) + 1e-5f);
        for (int i = 0; i < n; ++i) {
            float v = (x[i] - mean) * invStd * w[i] + b[i];
            x[i] = applySilu ? silu(v) : v;
        }
    }

    void predict(const double q[kNDof], const double qd[kNDof], const double tauDes[kNDof], double outCtrl[kNMus]) const {
        if (!ready) {
            for (int i = 0; i < kNMus; ++i) outCtrl[i] = 0.15;
            return;
        }
        float x[kInDim];
        for (int i = 0; i < kNDof; ++i) {
            x[i]             = static_cast<float>((q[i] - jntMid[i]) / jntHalf[i]);
            float tn         = static_cast<float>(tauDes[i]) / tauScale[i];
            x[kNDof + i]     = (tn < -2.5f) ? -2.5f : ((tn > 2.5f) ? 2.5f : tn);
            float qds        = static_cast<float>(qd[i]) * 0.1f;
            x[2 * kNDof + i] = (qds < -5.0f) ? -5.0f : ((qds > 5.0f) ? 5.0f : qds);
        }
        float h[256], r1[256], r2[256], o[128], logits[kNMus];
        linear(x, kInDim, w0.data(), b0.data(), h, 256);
        layerNormInplace(h, 256, ln0w.data(), ln0b.data(), true);

        linear(h, 256, w1.data(), b1.data(), r1, 256);
        layerNormInplace(r1, 256, ln1w.data(), ln1b.data(), true);

        linear(r1, 256, w2.data(), b2.data(), r2, 256);
        layerNormInplace(r2, 256, ln2w.data(), ln2b.data(), false);

        for (int i = 0; i < 256; ++i) h[i] = silu(h[i] + r2[i]);

        linear(h, 256, wh0.data(), bh0.data(), o, 128);
        for (int i = 0; i < 128; ++i) o[i] = silu(o[i]);

        linear(o, 128, wh2.data(), bh2.data(), logits, kNMus);
        for (int i = 0; i < kNMus; ++i) {
            float c = (logits[i] < -30.0f) ? -30.0f : ((logits[i] > 30.0f) ? 30.0f : logits[i]);
            double u = 0.01 + 0.99 / (1.0 + std::exp(-static_cast<double>(c)));
            outCtrl[i] = clampd(u, 0.01, 1.0);
        }
    }
};

// ---------- Pure C++20 Phase 2 V1/V2 Zero-Root-Force Strict-CC0 Neural Policy (0.0 N / 0.0 Nm) ----------
struct NativeZeroRootActor {
    static constexpr int kMaxObsDim = 192;
    int  obsDim = 185;
    bool ready  = false;
    std::array<float, kMaxObsDim> obsMean{};
    std::array<float, kMaxObsDim> obsInvStd{};
    std::array<float, kNDof>      actScale{};
    std::array<float, kNDof>      alphaVec{};

    std::vector<float> w0, b0, ln0w, ln0b; // 512 x obsDim (185 V1, 192 V2, 186 V3, or 173 V4)
    std::vector<float> w1, b1, ln1w, ln1b; // 256 x 512
    std::vector<float> w2, b2;             // 128 x 256
    std::vector<float> w3, b3;             //  39 x 128

    // Phase 4 V4 self-contained biomechanical joint mechanics (loaded directly from biomech_zero_root_v4.npz!)
    bool hasV4Biomech = false;
    std::array<double, kNDof> qNeutral{};
    std::array<double, kNDof> kpVec{};
    std::array<double, kNDof> dofDampVec{};
    std::array<double, kNDof> jntStiffVec{};
    std::array<double, kNDof> ctrlMin{};
    std::array<double, kNDof> ctrlMax{};
    std::array<double, kNDof> tauMin{};
    std::array<double, kNDof> tauMax{};

    bool isV2() const { return obsDim == 192; }
    bool isV3() const { return obsDim == 186; }
    bool isV4() const { return obsDim == 173 && hasV4Biomech; }

    bool load(const std::filesystem::path& npzPath) {
        ready = false;
        hasV4Biomech = false;
        if (!std::filesystem::exists(npzPath)) return false;
        std::unordered_map<std::string, NpyFloatArray> m;
        std::string err;
        if (!loadNpzFloat32(npzPath, m, err)) return false;
        auto itMean = m.find("obs_mean");
        if (itMean == m.end()) return false;
        const size_t dIn = itMean->second.data.size();
        if (dIn != 173u && dIn != 185u && dIn != 186u && dIn != 192u) return false;
        obsDim = static_cast<int>(dIn);

        auto req = [&](const char* k, size_t sz, std::vector<float>& dst) -> bool {
            auto it = m.find(k);
            if (it == m.end() || it->second.data.size() != sz) return false;
            dst = std::move(it->second.data);
            return true;
        };
        std::vector<float> om, ov, as, av;
        if (!req("obs_mean", static_cast<size_t>(obsDim), om) ||
            !req("obs_var", static_cast<size_t>(obsDim), ov) ||
            !req("act_scale", kNDof, as) || !req("alpha_vec", kNDof, av) ||
            !req("w0", 512u * static_cast<size_t>(obsDim), w0) || !req("b0", 512, b0) ||
            !req("ln0_w", 512, ln0w) || !req("ln0_b", 512, ln0b) ||
            !req("w1", 256 * 512, w1) || !req("b1", 256, b1) ||
            !req("ln1_w", 256, ln1w) || !req("ln1_b", 256, ln1b) ||
            !req("w2", 128 * 256, w2) || !req("b2", 128, b2) ||
            !req("w3", kNDof * 128, w3) || !req("b3", kNDof, b3))
        {
            return false;
        }
        obsMean.fill(0.0f);
        obsInvStd.fill(1.0f);
        for (int i = 0; i < obsDim; ++i) {
            obsMean[i]   = om[i];
            obsInvStd[i] = 1.0f / std::sqrt(std::max(ov[i], 1e-6f) + 1e-6f);
        }
        for (int i = 0; i < kNDof; ++i) {
            actScale[i] = as[i];
            alphaVec[i] = av[i];
        }
        if (obsDim == 173) {
            std::vector<float> qn, kpV, ddV, jsV, cLo, cHi, tLo, tHi;
            if (!req("q_neutral", kNDof, qn) || !req("kp_vec", kNDof, kpV) ||
                !req("dof_damp_vec", kNDof, ddV) || !req("jnt_stiff_vec", kNDof, jsV) ||
                !req("ctrl_min", kNDof, cLo) || !req("ctrl_max", kNDof, cHi) ||
                !req("tau_min", kNDof, tLo) || !req("tau_max", kNDof, tHi))
            {
                return false;
            }
            for (int i = 0; i < kNDof; ++i) {
                qNeutral[i]    = qn[i];
                kpVec[i]       = kpV[i];
                dofDampVec[i]  = ddV[i];
                jntStiffVec[i] = jsV[i];
                ctrlMin[i]     = cLo[i];
                ctrlMax[i]     = cHi[i];
                tauMin[i]      = tLo[i];
                tauMax[i]      = tHi[i];
            }
            hasV4Biomech = true;
        }
        ready = true;
        return true;
    }

    void actNorm(const float x[kMaxObsDim], float outAct[kNDof]) const {
        float h0[512], h1[256], h2[128], raw[kNDof];
        NativeMuscleDecoder::linear(x, obsDim, w0.data(), b0.data(), h0, 512);
        NativeMuscleDecoder::layerNormInplace(h0, 512, ln0w.data(), ln0b.data(), true);
        NativeMuscleDecoder::linear(h0, 512, w1.data(), b1.data(), h1, 256);
        NativeMuscleDecoder::layerNormInplace(h1, 256, ln1w.data(), ln1b.data(), true);
        NativeMuscleDecoder::linear(h1, 256, w2.data(), b2.data(), h2, 128);
        for (int i = 0; i < 128; ++i) h2[i] = NativeMuscleDecoder::silu(h2[i]);
        NativeMuscleDecoder::linear(h2, 128, w3.data(), b3.data(), raw, kNDof);
        for (int i = 0; i < kNDof; ++i) outAct[i] = std::tanh(raw[i]);
    }

    void act(const float obsRaw[kMaxObsDim], float outAct[kNDof]) const {
        float x[kMaxObsDim]{};
        for (int i = 0; i < obsDim; ++i) {
            float v = (obsRaw[i] - obsMean[i]) * obsInvStd[i];
            x[i] = (v < -8.0f) ? -8.0f : ((v > 8.0f) ? 8.0f : v);
        }
        actNorm(x, outAct);
    }

    // Exact Phase 4 Architectural Bilateral Mirror Equivariance: mu_sym(s) = 0.5 * (mu(s) + M_a(mu(M_o(s))))
    void actV4Sym(const float obsRaw[kMaxObsDim], float outAct[kNDof]) const {
        float x[kMaxObsDim]{};
        for (int i = 0; i < obsDim; ++i) {
            float v = (obsRaw[i] - obsMean[i]) * obsInvStd[i];
            x[i] = (v < -8.0f) ? -8.0f : ((v > 8.0f) ? 8.0f : v);
        }
        float xm[kMaxObsDim]{};
        for (int i = 0; i < obsDim; ++i) xm[i] = x[i];
        xm[2] = -x[2]; xm[5] = -x[5]; xm[7] = -x[7]; xm[9] = -x[9];
        auto mirrorJ39 = [&](int base) {
            static constexpr int kFlip[7] = {1, 2, 4, 5, 7, 8, 10};
            for (int f : kFlip) xm[base + f] = -x[base + f];
            for (int k = 0; k < 7; ++k) {
                xm[base + 11 + k] = x[base + 18 + k];
                xm[base + 18 + k] = x[base + 11 + k];
                xm[base + 25 + k] = x[base + 32 + k];
                xm[base + 32 + k] = x[base + 25 + k];
            }
        };
        mirrorJ39(10);
        mirrorJ39(49);
        xm[89] = -x[89];
        for (int k = 0; k < 3; ++k) {
            xm[91 + k] = x[94 + k]; xm[94 + k] = x[91 + k];
            xm[97 + k] = x[100 + k]; xm[100 + k] = x[97 + k];
        }
        xm[92] = -xm[92]; xm[95] = -xm[95]; xm[98] = -xm[98]; xm[101] = -xm[101];
        xm[103] = x[104]; xm[104] = x[103];
        mirrorJ39(105);
        static constexpr int kCmdFlip[6] = {145, 146, 148, 149, 150, 151};
        for (int f : kCmdFlip) xm[f] = -x[f];
        xm[153] = x[154]; xm[154] = x[153];

        float a1[kNDof]{}, a2[kNDof]{}, a2m[kNDof]{};
        actNorm(x, a1);
        actNorm(xm, a2);
        for (int j = 0; j < kNDof; ++j) a2m[j] = a2[j];
        static constexpr int kFlipA[7] = {1, 2, 4, 5, 7, 8, 10};
        for (int f : kFlipA) a2m[f] = -a2[f];
        for (int k = 0; k < 7; ++k) {
            a2m[11 + k] = a2[18 + k]; a2m[18 + k] = a2[11 + k];
            a2m[25 + k] = a2[32 + k]; a2m[32 + k] = a2[25 + k];
        }
        for (int j = 0; j < kNDof; ++j) outAct[j] = 0.5f * (a1[j] + a2m[j]);
    }
};

// ---------- Phase 3 V3: 100% First-Party Analytical 2-Bone-IK + SLIP-Dynamics Procedural Motion Prior ----------
// Exact 1:1 C++20 mirror of `training/procedural_ik_prior.py` (ZERO proprietary mocap, ZERO sim-to-sim gap!)
inline double procSmoothstep(double a, double b, double x) {
    double t = clampd((x - a) / std::max(b - a, 1e-6), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

inline double procCadenceCpp(double vMag) {
    double v = clampd(vMag, 0.0, 5.0);
    if (v < 0.06) return 0.0;
    double cWalk = 0.72 + 0.21 * v;
    double cRun  = 0.86 + 0.185 * v;
    double wRun  = procSmoothstep(1.45, 2.35, v);
    return (1.0 - wRun) * cWalk + wRun * cRun;
}

inline void solve2BoneLegIkCpp(double dx, double dyOut, double dz, double& outHipFl, double& outHipAb, double& outKneeFl) {
    constexpr double kL1 = 0.439;
    constexpr double kL2 = 0.431;
    double negDz = std::max(-dz, 0.14);
    outHipAb = clampd(std::atan2(dyOut, negDz), -0.30, 0.72);
    double dzPlane = -std::hypot(negDz, clampd(dyOut, -0.45, 0.45));
    double r = clampd(std::hypot(dx, dzPlane), 0.22, kL1 + kL2 - 0.012);
    double cosK = clampd((kL1 * kL1 + kL2 * kL2 - r * r) / (2.0 * kL1 * kL2), -1.0, 1.0);
    outKneeFl = clampd(kPi - std::acos(cosK), 0.04, 2.30);
    double cosB = clampd((kL1 * kL1 + r * r - kL2 * kL2) / (2.0 * kL1 * r), -1.0, 1.0);
    double beta = std::acos(cosB);
    double alpha = std::atan2(dx, -dzPlane);
    outHipFl = clampd(-(alpha + beta), -2.05, 0.50);
}

void evalProceduralPoseCpp(
    double vx, double vy, double wz, double ax, double slope, double phase,
    int skillMode, double skillU,
    const std::array<double, kNDof>& jntMin,
    const std::array<double, kNDof>& jntMax,
    std::array<double, kNDof>& outQ,
    double& outRz, double& outPitch, double& outRoll)
{
    constexpr double kHipZOff = -0.003;
    constexpr double kSoleOff = 0.072;
    outQ.fill(0.0);

    double vMag    = std::hypot(vx, vy);
    double vFwd    = std::max(vx, 0.0);
    double vBack   = std::max(-vx, 0.0);
    double moveW   = procSmoothstep(0.08, 0.35, vMag);
    double pivotW  = (1.0 - moveW) * procSmoothstep(0.22, 0.65, std::abs(wz));
    double actW    = clampd(moveW + 0.65 * pivotW, 0.0, 1.0);
    double jogW    = procSmoothstep(1.55, 2.55, vFwd);
    double sprintW = procSmoothstep(2.55, 3.85, vFwd);
    double strafeW = clampd(std::abs(vy) / std::max(vMag, 0.35), 0.0, 1.0) * moveW;
    double backW   = clampd(vBack / std::max(vMag, 0.35), 0.0, 1.0) * moveW;

    double ph2 = 2.0 * kPi * phase;
    double bounceWalk = -0.015 * std::cos(2.0 * ph2) * moveW * (1.0 - jogW);
    double bounceRun  = (0.032 + 0.014 * sprintW) * std::cos(2.0 * ph2) * jogW;
    double crouchSlp  = -0.016 * std::max(slope, 0.0) - 0.028 * std::max(-slope, 0.0);
    double rzLoco     = 0.940 - 0.014 * moveW - 0.016 * jogW - 0.006 * sprintW + bounceWalk + bounceRun + crouchSlp;

    double pitchAccel = clampd(0.048 * ax, -0.14, 0.16);
    double pitchLoco  = 0.025 + 0.032 * vFwd + 0.035 * sprintW + pitchAccel * moveW + 0.36 * slope - 0.05 * backW;
    double rollLoco   = clampd(-vFwd * wz / 9.81, -0.24, 0.24);

    double duty   = 0.62 - 0.20 * jogW - 0.08 * sprintW;
    double cad    = std::max(procCadenceCpp(std::max(vMag, 0.55 * pivotW)), 0.55);
    double strSc  = 0.86 + 0.14 * jogW;
    double sxHalf = clampd(0.5 * (vx / cad) * strSc * 0.52, -0.34, 0.52);
    double syHalf = clampd(0.5 * (vy / cad) * strSc * 0.58, -0.26, 0.26);
    double liftH  = 0.105 * moveW + 0.175 * jogW + 0.155 * sprintW + 0.085 * pivotW + 0.26 * std::max(slope, 0.0);

    auto evalLeg = [&](double phLeg, double sideSign, int baseIdx) {
        double u = std::fmod(phLeg, 1.0);
        if (u < 0.0) u += 1.0;
        bool inStance = (u < duty);
        double uSt = clampd(u / std::max(duty, 0.20), 0.0, 1.0);
        double uSw = clampd((u - duty) / std::max(1.0 - duty, 0.20), 0.0, 1.0);
        double sSw = uSw * uSw * uSw * (10.0 + uSw * (-15.0 + 6.0 * uSw));

        double fwdBias = 0.035 * vFwd / 4.0 + 0.03 * jogW;
        double dxSt = (1.0 - 2.0 * uSt) * sxHalf + fwdBias;
        double dxSw = (-1.0 + 2.0 * sSw) * sxHalf + fwdBias;
        double dx   = (inStance ? dxSt : dxSw) * moveW;

        double dySt = sideSign * (1.0 - 2.0 * uSt) * syHalf;
        double dySw = sideSign * (-1.0 + 2.0 * sSw) * syHalf;
        double baseOut = 0.012 + 0.025 * strafeW + 0.025 * pivotW;
        double dyOut = baseOut + (inStance ? dySt : dySw) + (inStance ? 0.0 : (0.035 * strafeW * std::sin(kPi * uSw)));

        double zGroundLoc = -rzLoco + kSoleOff - kHipZOff + dx * std::tan(slope);
        double swArc = std::sin(kPi * std::pow(clampd(uSw, 1e-4, 1.0), 0.85));
        double zSw = zGroundLoc + liftH * swArc;
        double zSt = zGroundLoc + 0.014 * std::sin(kPi * uSt) * (1.0 - jogW);
        double dz  = inStance ? zSt : zSw;

        double dxEff = actW * dx;
        double dyEff = (1.0 - actW) * 0.018 + actW * dyOut;
        double dzEff = (1.0 - actW) * (-0.940 + kSoleOff - kHipZOff) + actW * dz;

        double hipFl, hipAb, kneeFl;
        solve2BoneLegIkCpp(dxEff, dyEff, dzEff, hipFl, hipAb, kneeFl);

        if (!inStance) {
            kneeFl = clampd(kneeFl + (0.38 * jogW + 0.42 * sprintW) * std::sin(kPi * uSw), 0.05, 2.28);
            hipFl  = clampd(hipFl  - (0.14 * jogW + 0.18 * sprintW) * std::sin(kPi * clampd((uSw - 0.32) / 0.68, 0.0, 1.0)), -2.05, 0.50);
        }

        double shinPitch = pitchLoco + hipFl + kneeFl;
        double ankLevel  = -(shinPitch - slope);
        double heelDorsi = -0.16 * (1.0 - jogW) * clampd(1.0 - uSt / 0.22, 0.0, 1.0);
        double toePush   = (0.28 + 0.22 * jogW) * std::sin(kPi * clampd((uSt - 0.62) / 0.38, 0.0, 1.0));
        double ankSt = ankLevel + heelDorsi + toePush;
        double ankSw = -0.14 * std::sin(kPi * uSw) + 0.16 * jogW * clampd(1.0 - uSw * 2.0, 0.0, 1.0);
        double ankFl = clampd((1.0 - actW) * (-0.06) + actW * (inStance ? ankSt : ankSw), -0.78, 0.85);
        double ankInv = clampd(-hipAb * 0.55, -0.35, 0.35);
        double toeFl = clampd(
            actW * (inStance ? (-0.42 * std::sin(kPi * clampd((uSt - 0.60) / 0.40, 0.0, 1.0))) : -0.10),
            -0.85, 0.45);
        double wzSgn = (wz > 0.0) ? 1.0 : ((wz < 0.0) ? -1.0 : 0.0);
        double hipRot = -0.04 + (inStance ? 0.0 : (0.14 * pivotW * wzSgn * sideSign));

        outQ[baseIdx + 0] = hipFl;
        outQ[baseIdx + 1] = hipAb;
        outQ[baseIdx + 2] = hipRot;
        outQ[baseIdx + 3] = kneeFl;
        outQ[baseIdx + 4] = ankFl;
        outQ[baseIdx + 5] = ankInv;
        outQ[baseIdx + 6] = toeFl;
    };
    evalLeg(phase,       +1.0, 25);
    evalLeg(phase + 0.5, -1.0, 32);

    double sCyc     = std::cos(ph2);
    double sCycLead = std::cos(ph2 + 0.35);
    double torsAmp  = (0.06 + 0.08 * jogW + 0.06 * sprintW) * moveW * (1.0 - 0.7 * strafeW);
    outQ[0] = 0.04 + 0.05 * jogW + 0.05 * sprintW + 0.025 * std::cos(2.0 * ph2) * jogW + 0.18 * std::max(slope, 0.0);
    outQ[1] = -0.028 * sCyc * moveW * (1.0 - strafeW);
    outQ[2] = 0.42 * torsAmp * sCyc;
    outQ[3] = 0.03 + 0.04 * jogW + 0.03 * sprintW + 0.020 * std::cos(2.0 * ph2) * jogW;
    outQ[4] = -0.018 * sCyc * moveW * (1.0 - strafeW);
    outQ[5] = 0.72 * torsAmp * sCyc;

    double thPitchEst = pitchLoco + outQ[0] + outQ[3];
    outQ[6]  = clampd(-0.52 * thPitchEst, -0.40, 0.35);
    outQ[7]  = clampd(0.65 * rollLoco, -0.25, 0.25);
    outQ[8]  = clampd(0.16 * wz, -0.30, 0.30);
    outQ[9]  = clampd(-0.38 * thPitchEst, -0.30, 0.28);
    outQ[10] = clampd(0.12 * wz, -0.22, 0.22);

    double armAmp  = (0.34 * moveW + 0.40 * jogW + 0.30 * sprintW) * (1.0 - 0.55 * strafeW);
    double armBias = -0.06 - 0.12 * jogW - 0.08 * sprintW;
    double armAbd  = 0.14 + 0.10 * moveW + 0.08 * jogW + 0.06 * sprintW + 0.12 * strafeW;
    double elbBase = -0.22 - 0.22 * moveW - 0.92 * jogW - 0.16 * sprintW;
    double elbDyn  = 0.24 * moveW + 0.20 * jogW;
    outQ[11] = armBias + armAmp * sCyc;
    outQ[12] = armAbd;
    outQ[13] = 0.10 * moveW + 0.08 * jogW;
    outQ[14] = clampd(elbBase + elbDyn * sCycLead, -1.92, -0.16);
    outQ[15] = 0.20 * jogW;
    outQ[18] = armBias - armAmp * sCyc;
    outQ[19] = armAbd;
    outQ[20] = 0.10 * moveW + 0.08 * jogW;
    outQ[21] = clampd(elbBase - elbDyn * sCycLead, -1.92, -0.16);
    outQ[22] = 0.20 * jogW;

    outRz    = rzLoco;
    outPitch = pitchLoco;
    outRoll  = rollLoco;

    if (skillMode == 1) {
        double u = clampd(skillU, 0.0, 1.0);
        double wCr = procSmoothstep(0.00, 0.10, u) * (1.0 - procSmoothstep(0.16, 0.25, u));
        double wPu = procSmoothstep(0.15, 0.23, u) * (1.0 - procSmoothstep(0.32, 0.42, u));
        double wFl = procSmoothstep(0.30, 0.44, u) * (1.0 - procSmoothstep(0.72, 0.84, u));
        double wLa = procSmoothstep(0.72, 0.84, u) * (1.0 - procSmoothstep(0.95, 1.00, u));
        double wSum = std::max(wCr + wPu + wFl + wLa, 1e-4);
        double jEnv = clampd(wCr + wPu + wFl + wLa, 0.0, 1.0);
        double wc = wCr / wSum, wp_ = wPu / wSum, wf = wFl / wSum, wl = wLa / wSum;

        std::array<double, kNDof> qj{};
        qj[0]  = 0.30 * wc + 0.03 * wp_ + 0.18 * wf + 0.16 * wl;
        qj[2]  = 0.16 * wf;
        qj[3]  = 0.18 * wc + 0.02 * wp_ + 0.10 * wf + 0.08 * wl;
        qj[5]  = 0.22 * wf;
        qj[6]  = -0.22 * wc - 0.10 * wf - 0.12 * wl;
        qj[9]  = -0.14 * wc - 0.08 * wf;
        qj[11] = +0.76 * wc - 1.75 * wp_ + 0.48 * wf - 0.32 * wl;
        qj[12] =  0.22 * wc + 0.30 * wp_ + 0.36 * wf + 0.24 * wl;
        qj[14] = -0.75 * wc - 0.35 * wp_ - 1.10 * wf - 0.90 * wl;
        qj[18] = +0.76 * wc - 1.85 * wp_ - 1.38 * wf - 0.40 * wl;
        qj[19] =  0.22 * wc + 0.30 * wp_ + 0.32 * wf + 0.24 * wl;
        qj[21] = -0.75 * wc - 0.35 * wp_ - 1.18 * wf - 0.90 * wl;
        qj[25] = -1.08 * wc + 0.12 * wp_ - 1.62 * wf - 0.56 * wl;
        qj[26] =  0.08;
        qj[28] =  1.28 * wc + 0.06 * wp_ + 1.48 * wf + 0.68 * wl;
        qj[29] = -0.38 * wc + 0.52 * wp_ + 0.08 * wf - 0.18 * wl;
        qj[31] = -0.10 * wc - 0.42 * wp_;
        qj[32] = -0.92 * wc + 0.26 * wp_ - 1.02 * wf - 0.32 * wl;
        qj[33] =  0.08;
        qj[35] =  1.18 * wc + 0.08 * wp_ + 2.12 * wf + 0.62 * wl;
        qj[36] = -0.34 * wc + 0.58 * wp_ + 0.30 * wf - 0.12 * wl;
        qj[38] = -0.10 * wc - 0.48 * wp_;
        for (int j = 0; j < kNDof; ++j) outQ[j] = (1.0 - jEnv) * outQ[j] + jEnv * qj[j];
        outRz    = (1.0 - jEnv) * rzLoco    + jEnv * (0.72 * wc + 0.98 * wp_ + 1.38 * wf + 0.84 * wl);
        outPitch = (1.0 - jEnv) * pitchLoco + jEnv * (0.24 * wc + 0.06 * wp_ + 0.18 * wf + 0.14 * wl);
        outRoll  = 0.0;
    } else if (skillMode == 2) {
        // High-Speed Parkour Low-Duck Sprint-Skim (1:1 exact match to procedural_ik_prior.py!)
        double u = clampd(skillU, 0.0, 1.0);
        double wDk = procSmoothstep(0.02, 0.16, u) * (1.0 - procSmoothstep(0.72, 0.94, u));

        std::array<double, kNDof> qs = outQ;
        qs[25] = outQ[25] - 0.52 * wDk;
        qs[26] = outQ[26] + 0.08 * wDk;
        qs[28] = outQ[28] + 0.78 * wDk;
        qs[29] = outQ[29] - 0.22 * wDk;
        qs[32] = outQ[32] - 0.52 * wDk;
        qs[33] = outQ[33] + 0.08 * wDk;
        qs[35] = outQ[35] + 0.78 * wDk;
        qs[36] = outQ[36] - 0.22 * wDk;

        qs[0]  = (1.0 - wDk) * outQ[0] + wDk * 0.52;
        qs[1]  = (1.0 - wDk) * outQ[1];
        qs[2]  = (1.0 - wDk) * outQ[2];
        qs[3]  = (1.0 - wDk) * outQ[3] + wDk * 0.32;
        qs[4]  = (1.0 - wDk) * outQ[4];
        qs[5]  = (1.0 - wDk) * outQ[5];
        qs[6]  = (1.0 - wDk) * outQ[6] + wDk * (-0.46);
        qs[7]  = (1.0 - wDk) * outQ[7];
        qs[9]  = (1.0 - wDk) * outQ[9] + wDk * (-0.30);

        qs[11] = (1.0 - wDk) * outQ[11] + wDk * 0.65;
        qs[12] = (1.0 - wDk) * outQ[12] + wDk * 0.36;
        qs[14] = (1.0 - wDk) * outQ[14] + wDk * (-0.78);
        qs[18] = (1.0 - wDk) * outQ[18] + wDk * 0.65;
        qs[19] = (1.0 - wDk) * outQ[19] + wDk * 0.36;
        qs[21] = (1.0 - wDk) * outQ[21] + wDk * (-0.78);

        outQ     = qs;
        outRz    = (1.0 - wDk) * rzLoco    + wDk * 0.64;
        outPitch = (1.0 - wDk) * pitchLoco + wDk * 0.36;
        outRoll  = (1.0 - wDk) * rollLoco;
    }

    for (int j = 0; j < kNDof; ++j) outQ[j] = clampd(outQ[j], jntMin[j], jntMax[j]);
}

void evalProceduralPriorWithVelCpp(
    double vx, double vy, double wz, double ax, double slope, double phase,
    int skillMode, double skillU, double skillDuDt,
    const std::array<double, kNDof>& jntMin,
    const std::array<double, kNDof>& jntMax,
    std::array<double, kNDof>& outQ,
    std::array<double, kNDof>& outQd,
    double& outRz, double& outPitch, double& outRoll)
{
    evalProceduralPoseCpp(vx, vy, wz, ax, slope, phase, skillMode, skillU, jntMin, jntMax, outQ, outRz, outPitch, outRoll);
    constexpr double kDtFd = 0.01;
    double vMag   = std::hypot(vx, vy);
    double pivotW = (1.0 - procSmoothstep(0.08, 0.35, vMag)) * procSmoothstep(0.22, 0.65, std::abs(wz));
    double cad    = procCadenceCpp(std::max(vMag, 0.55 * pivotW));
    double dph    = cad * kDtFd;
    double du     = (skillMode > 0) ? (skillDuDt * kDtFd) : 0.0;
    std::array<double, kNDof> qP{}, qM{};
    double rzTmp, ptTmp, rlTmp;
    evalProceduralPoseCpp(vx, vy, wz, ax, slope, phase + dph, skillMode, clampd(skillU + du, 0.0, 1.0), jntMin, jntMax, qP, rzTmp, ptTmp, rlTmp);
    evalProceduralPoseCpp(vx, vy, wz, ax, slope, phase - dph, skillMode, clampd(skillU - du, 0.0, 1.0), jntMin, jntMax, qM, rzTmp, ptTmp, rlTmp);
    for (int j = 0; j < kNDof; ++j) {
        outQd[j] = clampd((qP[j] - qM[j]) / (2.0 * kDtFd), -16.0, 16.0);
    }
}

// ---------- Pure C++20 120 Hz CMU BlendSpace ----------
struct BlendSample {
    std::array<double, kNDof> q{};
    std::array<double, kNDof> qd{};
    double rz    = 0.945;
    double vz    = 0.0;
    double pitch = 0.0;
    double roll  = 0.0;
    double yaw   = 0.0;
    double lat   = 0.0;
    double vlat  = 0.0;
};

struct DirClip {
    bool valid = false;
    bool hasEe = false;
    std::vector<float> q, qd;
    std::vector<float> rz, vz, pitch, roll, yaw;
    std::vector<float> ee; // [nFrames, 15]
    double speed   = 0.0;
    double cadence = 0.8;
};

struct NativeBlendSpace {
    int nFrames = 64;
    std::vector<float> q, qd; // [4, nFrames, 39]
    std::vector<float> rz, vz, pitch, roll, yaw, lat, vlat; // [4, nFrames]
    std::array<double, 4> cadence{};
    std::array<double, 4> speed{};

    // Pre-baked 33-point FK zero-slip stride LUT (instant <200ms startup!)
    bool hasPrebakedLut = false;
    bool hasEe          = false;
    std::vector<float> ee; // [4, nFrames, 15]
    std::array<double, 4>  clipStride{};
    std::array<double, 4>  clipTrueSpd{};
    std::array<double, 33> lutBspd{};
    std::array<double, 33> lutStride{};
    std::array<double, 33> lutRzOff{};

    // Strict CC0 1.0 directional, Lencioni 200Hz optical stairs, parkour & impact channels
    DirClip dirIdle, dirCrouchIdle, dirCrouchWalk, dirBack, dirStrafeL, dirStrafeR;
    DirClip dirStairUp, dirStairDn;
    DirClip pkJStart, pkJAir, pkJLand, pkClimb, pkHitC;

    bool load(const std::filesystem::path& npzPath, std::string& errOut) {
        std::unordered_map<std::string, NpyFloatArray> m;
        if (!loadNpzFloat32(npzPath, m, errOut)) return false;
        auto itQ = m.find("q");
        if (itQ == m.end() || itQ->second.shape.size() != 3 || itQ->second.shape[0] != 4 || itQ->second.shape[2] != kNDof) {
            errOut = "commercial_blendspace.npz missing valid q[4, F, 39] tensor";
            return false;
        }
        nFrames = static_cast<int>(itQ->second.shape[1]);
        const size_t nClipF = 4u * static_cast<size_t>(nFrames);
        auto getReq = [&](const char* k, size_t sz, std::vector<float>& dst) -> bool {
            auto it = m.find(k);
            if (it == m.end() || it->second.data.size() != sz) {
                errOut = std::string("commercial_blendspace.npz missing tensor: ") + k;
                return false;
            }
            dst = std::move(it->second.data);
            return true;
        };
        auto getOpt = [&](const char* k, size_t sz, std::vector<float>& dst) {
            auto it = m.find(k);
            if (it != m.end() && it->second.data.size() == sz) dst = std::move(it->second.data);
            else dst.assign(sz, 0.0f);
        };
        std::vector<float> cadV, spdV;
        if (!getReq("q", nClipF * kNDof, q) ||
            !getReq("qd", nClipF * kNDof, qd) ||
            !getReq("rz", nClipF, rz) ||
            !getReq("pitch", nClipF, pitch) ||
            !getReq("cadence", 4, cadV) ||
            !getReq("speed", 4, spdV))
        {
            return false;
        }
        getOpt("vz", nClipF, vz);
        getOpt("roll", nClipF, roll);
        getOpt("yaw", nClipF, yaw);
        getOpt("lat", nClipF, lat);
        getOpt("vlat", nClipF, vlat);
        auto itEe = m.find("ee");
        if (itEe != m.end() && itEe->second.data.size() == nClipF * 15u) {
            ee = std::move(itEe->second.data);
            hasEe = true;
        }
        for (int i = 0; i < 4; ++i) {
            cadence[i] = static_cast<double>(cadV[i]);
            speed[i]   = static_cast<double>(spdV[i]);
        }

        // Load pre-baked FK LUT if present (eliminates 2,112 startup mj_forward calls!)
        auto itCs = m.find("clip_stride");
        auto itCt = m.find("clip_true_spd");
        auto itLb = m.find("lut_bspd");
        auto itLs = m.find("lut_stride");
        auto itLr = m.find("lut_rz_off");
        if (itCs != m.end() && itCs->second.data.size() == 4 &&
            itCt != m.end() && itCt->second.data.size() == 4 &&
            itLb != m.end() && itLb->second.data.size() == 33 &&
            itLs != m.end() && itLs->second.data.size() == 33 &&
            itLr != m.end() && itLr->second.data.size() == 33)
        {
            for (int i = 0; i < 4; ++i) {
                clipStride[i]  = itCs->second.data[i];
                clipTrueSpd[i] = itCt->second.data[i];
            }
            for (int i = 0; i < 33; ++i) {
                lutBspd[i]   = itLb->second.data[i];
                lutStride[i] = itLs->second.data[i];
                lutRzOff[i]  = itLr->second.data[i];
            }
            hasPrebakedLut = true;
        }

        auto loadDir = [&](const std::string& pfx, const char* metaKey, DirClip& dst) {
            auto itDq = m.find("q_" + pfx);
            auto itRz = m.find("rz_" + pfx);
            if (itDq == m.end() || itRz == m.end()) return;
            if (itDq->second.data.size() != static_cast<size_t>(nFrames) * kNDof ||
                itRz->second.data.size() != static_cast<size_t>(nFrames)) return;
            dst.q = std::move(itDq->second.data);
            dst.rz = std::move(itRz->second.data);
            getOpt(("qd_" + pfx).c_str(), static_cast<size_t>(nFrames) * kNDof, dst.qd);
            getOpt(("vz_" + pfx).c_str(), static_cast<size_t>(nFrames), dst.vz);
            getOpt(("pitch_" + pfx).c_str(), static_cast<size_t>(nFrames), dst.pitch);
            getOpt(("roll_" + pfx).c_str(), static_cast<size_t>(nFrames), dst.roll);
            getOpt(("yaw_" + pfx).c_str(), static_cast<size_t>(nFrames), dst.yaw);
            auto itDee = m.find("ee_" + pfx);
            if (itDee != m.end() && itDee->second.data.size() == static_cast<size_t>(nFrames) * 15u) {
                dst.ee = std::move(itDee->second.data);
                dst.hasEe = true;
            }
            if (metaKey) {
                auto itM = m.find(metaKey);
                if (itM != m.end() && itM->second.data.size() >= 2) {
                    dst.speed   = itM->second.data[0];
                    dst.cadence = itM->second.data[1];
                }
            }
            dst.valid = true;
        };
        loadDir("idle_live", "idle_live_meta", dirIdle);
        loadDir("crouch_idle", "crouch_idle_meta", dirCrouchIdle);
        loadDir("crouch_walk", "crouch_walk_meta", dirCrouchWalk);
        loadDir("back", "back_meta", dirBack);
        loadDir("strafe_l", "strafe_meta", dirStrafeL);
        loadDir("strafe_r", "strafe_meta", dirStrafeR);
        loadDir("stair_up", "stair_up_meta", dirStairUp);
        loadDir("stair_dn", "stair_dn_meta", dirStairDn);
        if (dirStairUp.valid) dirStairUp.cadence = 0.96;
        if (dirStairDn.valid) dirStairDn.cadence = 0.96;
        loadDir("pk_jstart", "pk_jstart_meta", pkJStart);
        loadDir("pk_jair", "pk_jair_meta", pkJAir);
        loadDir("pk_jland", "pk_jland_meta", pkJLand);
        loadDir("pk_climb", "pk_climb_meta", pkClimb);
        loadDir("pk_hit_c", "pk_hit_c_meta", pkHitC);
        return true;
    }

    BlendSample sampleAction(const DirClip& clip, double u) const {
        double uc = clampd(u, 0.0, 1.0) * static_cast<double>(nFrames - 1);
        int f0 = static_cast<int>(std::floor(uc));
        int f1 = std::min(f0 + 1, nFrames - 1);
        double wf = uc - std::floor(uc);
        auto b1 = [&](const std::vector<float>& t) -> double {
            return (1.0 - wf) * t[static_cast<size_t>(f0)] + wf * t[static_cast<size_t>(f1)];
        };
        BlendSample out{};
        const size_t b0 = static_cast<size_t>(f0) * kNDof;
        const size_t b1i = static_cast<size_t>(f1) * kNDof;
        for (int j = 0; j < kNDof; ++j) {
            out.q[j]  = (1.0 - wf) * clip.q[b0 + j]  + wf * clip.q[b1i + j];
            out.qd[j] = (1.0 - wf) * clip.qd[b0 + j] + wf * clip.qd[b1i + j];
        }
        out.rz    = b1(clip.rz);
        out.vz    = b1(clip.vz);
        out.pitch = b1(clip.pitch);
        out.roll  = b1(clip.roll);
        out.yaw   = b1(clip.yaw);
        return out;
    }

    BlendSample sampleDir(const DirClip& clip, double phase) const {
        double pMod = std::fmod(phase, 1.0);
        if (pMod < 0.0) pMod += 1.0;
        double ph = pMod * static_cast<double>(nFrames);
        int f0 = static_cast<int>(std::floor(ph)) % nFrames;
        int f1 = (f0 + 1) % nFrames;
        double wf = ph - std::floor(ph);
        auto b1 = [&](const std::vector<float>& t) -> double {
            return (1.0 - wf) * t[static_cast<size_t>(f0)] + wf * t[static_cast<size_t>(f1)];
        };
        BlendSample out{};
        const size_t b0 = static_cast<size_t>(f0) * kNDof;
        const size_t b1i = static_cast<size_t>(f1) * kNDof;
        for (int j = 0; j < kNDof; ++j) {
            out.q[j]  = (1.0 - wf) * clip.q[b0 + j]  + wf * clip.q[b1i + j];
            out.qd[j] = (1.0 - wf) * clip.qd[b0 + j] + wf * clip.qd[b1i + j];
        }
        out.rz    = b1(clip.rz);
        out.vz    = b1(clip.vz);
        out.pitch = b1(clip.pitch);
        out.roll  = b1(clip.roll);
        out.yaw   = b1(clip.yaw);
        return out;
    }

    void bracket(double spd, int& i0, int& i1, double& w) const {
        double v = clampd(spd, speed[0], speed[3]);
        if (v < speed[1]) i0 = 0;
        else if (v < speed[2]) i0 = 1;
        else i0 = 2;
        i1 = i0 + 1;
        w = clampd((v - speed[i0]) / std::max(speed[i1] - speed[i0], 1e-4), 0.0, 1.0);
    }

    double sampleCadence(double spd) const {
        int i0, i1; double w;
        bracket(spd, i0, i1, w);
        double cBase = (1.0 - w) * cadence[i0] + w * cadence[i1];
        double over  = clampd(spd / std::max(speed[3], 1.0), 1.0, 1.15);
        return cBase * over;
    }

    BlendSample sampleFull(double spd, double phase) const {
        int i0, i1; double ws;
        bracket(spd, i0, i1, ws);
        double pMod = std::fmod(phase, 1.0);
        if (pMod < 0.0) pMod += 1.0;
        double ph = pMod * static_cast<double>(nFrames);
        int f0 = static_cast<int>(std::floor(ph)) % nFrames;
        int f1 = (f0 + 1) % nFrames;
        double wf = ph - std::floor(ph);

        auto blend1 = [&](const std::vector<float>& tbl) -> double {
            double v0 = (1.0 - wf) * tbl[static_cast<size_t>(i0 * nFrames + f0)]
                      + wf         * tbl[static_cast<size_t>(i0 * nFrames + f1)];
            double v1 = (1.0 - wf) * tbl[static_cast<size_t>(i1 * nFrames + f0)]
                      + wf         * tbl[static_cast<size_t>(i1 * nFrames + f1)];
            return (1.0 - ws) * v0 + ws * v1;
        };

        BlendSample out{};
        const size_t base00 = (static_cast<size_t>(i0) * nFrames + f0) * kNDof;
        const size_t base01 = (static_cast<size_t>(i0) * nFrames + f1) * kNDof;
        const size_t base10 = (static_cast<size_t>(i1) * nFrames + f0) * kNDof;
        const size_t base11 = (static_cast<size_t>(i1) * nFrames + f1) * kNDof;
        for (int j = 0; j < kNDof; ++j) {
            double q0  = (1.0 - wf) * q[base00 + j]  + wf * q[base01 + j];
            double q1  = (1.0 - wf) * q[base10 + j]  + wf * q[base11 + j];
            double qd0 = (1.0 - wf) * qd[base00 + j] + wf * qd[base01 + j];
            double qd1 = (1.0 - wf) * qd[base10 + j] + wf * qd[base11 + j];
            out.q[j]  = (1.0 - ws) * q0  + ws * q1;
            out.qd[j] = (1.0 - ws) * qd0 + ws * qd1;
        }
        out.rz    = blend1(rz);
        out.vz    = blend1(vz);
        out.pitch = blend1(pitch);
        out.roll  = blend1(roll);
        out.yaw   = blend1(yaw);
        out.lat   = blend1(lat);
        out.vlat  = blend1(vlat);
        return out;
    }

    void sampleZeroRootRef(
        double spd, double phase,
        std::array<double, kNDof>& outQ,
        std::array<double, kNDof>& outQdRadS,
        std::array<double, 15>& outEe) const
    {
        int i0, i1; double ws;
        bracket(spd, i0, i1, ws);
        double pMod = std::fmod(phase, 1.0);
        if (pMod < 0.0) pMod += 1.0;
        double ph = pMod * static_cast<double>(nFrames);
        int f0 = static_cast<int>(std::floor(ph)) % nFrames;
        int f1 = (f0 + 1) % nFrames;
        double wf = ph - std::floor(ph);
        const double c0 = (i0 == 0) ? 0.0 : cadence[i0];
        const double c1 = (i1 == 0) ? 0.0 : cadence[i1];
        const size_t base00 = (static_cast<size_t>(i0) * nFrames + f0) * kNDof;
        const size_t base01 = (static_cast<size_t>(i0) * nFrames + f1) * kNDof;
        const size_t base10 = (static_cast<size_t>(i1) * nFrames + f0) * kNDof;
        const size_t base11 = (static_cast<size_t>(i1) * nFrames + f1) * kNDof;
        for (int j = 0; j < kNDof; ++j) {
            double q0  = (1.0 - wf) * q[base00 + j]  + wf * q[base01 + j];
            double q1  = (1.0 - wf) * q[base10 + j]  + wf * q[base11 + j];
            double qd0 = ((1.0 - wf) * qd[base00 + j] + wf * qd[base01 + j]) * c0;
            double qd1 = ((1.0 - wf) * qd[base10 + j] + wf * qd[base11 + j]) * c1;
            outQ[j]      = (1.0 - ws) * q0  + ws * q1;
            outQdRadS[j] = (1.0 - ws) * qd0 + ws * qd1;
        }
        if (hasEe) {
            const size_t e00 = (static_cast<size_t>(i0) * nFrames + f0) * 15u;
            const size_t e01 = (static_cast<size_t>(i0) * nFrames + f1) * 15u;
            const size_t e10 = (static_cast<size_t>(i1) * nFrames + f0) * 15u;
            const size_t e11 = (static_cast<size_t>(i1) * nFrames + f1) * 15u;
            for (int k = 0; k < 15; ++k) {
                double e0 = (1.0 - wf) * ee[e00 + k] + wf * ee[e01 + k];
                double e1 = (1.0 - wf) * ee[e10 + k] + wf * ee[e11 + k];
                outEe[k]  = (1.0 - ws) * e0 + ws * e1;
            }
        }
    }

    void sampleZeroRootExtra(
        const DirClip& clip, double phase,
        std::array<double, kNDof>& outQ,
        std::array<double, kNDof>& outQdRadS,
        std::array<double, 15>& outEe) const
    {
        double pMod = std::fmod(phase, 1.0);
        if (pMod < 0.0) pMod += 1.0;
        double ph = pMod * static_cast<double>(nFrames);
        int f0 = static_cast<int>(std::floor(ph)) % nFrames;
        int f1 = (f0 + 1) % nFrames;
        double wf = ph - std::floor(ph);
        const size_t b0 = static_cast<size_t>(f0) * kNDof;
        const size_t b1 = static_cast<size_t>(f1) * kNDof;
        for (int j = 0; j < kNDof; ++j) {
            outQ[j]      = (1.0 - wf) * clip.q[b0 + j]  + wf * clip.q[b1 + j];
            outQdRadS[j] = ((1.0 - wf) * clip.qd[b0 + j] + wf * clip.qd[b1 + j]) * clip.cadence;
        }
        if (clip.hasEe) {
            const size_t e0 = static_cast<size_t>(f0) * 15u;
            const size_t e1 = static_cast<size_t>(f1) * 15u;
            for (int k = 0; k < 15; ++k) {
                outEe[k] = (1.0 - wf) * clip.ee[e0 + k] + wf * clip.ee[e1 + k];
            }
        }
    }
};

// ---------- In-Memory XML Builder (Strips Visual Meshes + Injects Mocap Floor & 6 Wall Proxies) ----------
bool buildRuntimeXmlInMemory(const std::filesystem::path& xmlPath, std::string& xmlOut, std::string& errOut) {
    std::ifstream ifs(xmlPath, std::ios::binary);
    if (!ifs) {
        errOut = "Failed to open humanoid_anatomy.xml: " + xmlPath.string();
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    std::string raw = oss.str();

    // Process line by line: strip <mesh .../>, convert vis_* geoms to tiny non-colliding spheres,
    // push static floor down to -80m, and append mocap proxies right before </worldbody>.
    std::istringstream iss(raw);
    std::ostringstream out;
    std::string line;
    bool injectedMocap = false;
    while (std::getline(iss, line)) {
        if (line.find("<mesh ") != std::string::npos) {
            continue; // strip visual STL mesh assets for ultra-fast <80ms compile!
        }
        if (line.find("<compiler ") != std::string::npos) {
            // Remove meshdir="meshes" so VFS load never touches filesystem
            size_t md = line.find("meshdir=\"");
            if (md != std::string::npos) {
                size_t mdEnd = line.find('"', md + 9);
                if (mdEnd != std::string::npos) {
                    line.erase(md, mdEnd - md + 1);
                }
            }
        } else if (line.find("name=\"vis_") != std::string::npos && line.find("<geom ") != std::string::npos) {
            // Replace mesh visual geom with tiny non-colliding sphere
            size_t ns = line.find("name=\"");
            size_t ne = line.find('"', ns + 6);
            std::string gname = line.substr(ns + 6, ne - (ns + 6));
            line = "        <geom name=\"" + gname + "\" type=\"sphere\" size=\"0.005\" contype=\"0\" conaffinity=\"0\" group=\"2\"/>";
        } else if (line.find("name=\"floor\"") != std::string::npos && line.find("<geom ") != std::string::npos) {
            size_t endTag = line.rfind("/>");
            if (endTag != std::string::npos) {
                line.insert(endTag, " pos=\"0 0 -80\"");
            }
        } else if (line.find("</worldbody>") != std::string::npos && !injectedMocap) {
            out << "    <body name=\"aether_floor_body\" mocap=\"true\" pos=\"0 0 0\">\n"
                << "      <geom name=\"aether_floor_proxy\" type=\"box\" pos=\"0 0 -0.10\" size=\"4.0 4.0 0.10\" "
                << "group=\"0\" contype=\"2\" conaffinity=\"1\" friction=\"2.10 0.08 0.005\" condim=\"4\" rgba=\"0.3 0.3 0.35 1\"/>\n"
                << "    </body>\n"
                << "    <body name=\"aether_lfoot_body\" mocap=\"true\" pos=\"0 0 -50\">\n"
                << "      <geom name=\"aether_lfoot_pad\" type=\"box\" pos=\"0 0 -0.10\" size=\"0.32 0.32 0.10\" "
                << "group=\"0\" contype=\"2\" conaffinity=\"1\" friction=\"2.10 0.08 0.005\" condim=\"4\" rgba=\"0.2 0.6 0.4 0.5\"/>\n"
                << "    </body>\n"
                << "    <body name=\"aether_rfoot_body\" mocap=\"true\" pos=\"0 0 -50\">\n"
                << "      <geom name=\"aether_rfoot_pad\" type=\"box\" pos=\"0 0 -0.10\" size=\"0.32 0.32 0.10\" "
                << "group=\"0\" contype=\"2\" conaffinity=\"1\" friction=\"2.10 0.08 0.005\" condim=\"4\" rgba=\"0.2 0.6 0.4 0.5\"/>\n"
                << "    </body>\n";
            for (int wi = 0; wi < kNumWalls; ++wi) {
                out << "    <body name=\"aether_wall_body_" << wi << "\" mocap=\"true\" pos=\"0 0 -50\">\n"
                    << "      <geom name=\"aether_wall_" << wi << "\" type=\"box\" pos=\"-0.06 0 0\" size=\"0.06 0.55 1.35\" "
                    << "group=\"1\" contype=\"2\" conaffinity=\"1\" friction=\"0.85 0.02 0.002\" rgba=\"0.8 0.4 0.2 1\"/>\n"
                    << "    </body>\n";
            }
            injectedMocap = true;
        } else if (line.find("</contact>") != std::string::npos) {
            out << "    <exclude body1=\"aether_lfoot_body\" body2=\"r_foot\"/>\n"
                << "    <exclude body1=\"aether_lfoot_body\" body2=\"r_toes\"/>\n"
                << "    <exclude body1=\"aether_lfoot_body\" body2=\"r_shin\"/>\n"
                << "    <exclude body1=\"aether_lfoot_body\" body2=\"r_thigh\"/>\n"
                << "    <exclude body1=\"aether_rfoot_body\" body2=\"l_foot\"/>\n"
                << "    <exclude body1=\"aether_rfoot_body\" body2=\"l_toes\"/>\n"
                << "    <exclude body1=\"aether_rfoot_body\" body2=\"l_shin\"/>\n"
                << "    <exclude body1=\"aether_rfoot_body\" body2=\"l_thigh\"/>\n";
        }
        out << line << "\n";
    }
    if (!injectedMocap) {
        errOut = "Malformed humanoid_anatomy.xml: missing </worldbody>";
        return false;
    }
    xmlOut = out.str();
    return true;
}

std::filesystem::path discoverAssetsDir(const std::wstring& explicitDir) {
    namespace fs = std::filesystem;
    if (!explicitDir.empty() && fs::exists(fs::path(explicitDir) / "humanoid_anatomy.xml")) {
        return fs::path(explicitDir);
    }
    std::vector<fs::path> cands;
#ifdef CYBR_MOTION_ROOT_DIR
    cands.push_back(fs::path(CYBR_MOTION_ROOT_DIR) / "assets");
#endif
    cands.push_back(fs::current_path() / "assets");
    cands.push_back(fs::current_path() / "third_party/cybr-motion/assets");
    cands.push_back(fs::current_path() / "../assets");
    cands.push_back(fs::current_path() / "../third_party/cybr-motion/assets");
    cands.push_back(fs::current_path() / "../../assets");
    cands.push_back(fs::current_path() / "../../third_party/cybr-motion/assets");
    for (const auto& p : cands) {
        if (fs::exists(p / "humanoid_anatomy.xml")) return p;
    }
    return {};
}

// ---------- Idle Ready Pose Prior (skill_id == 0) ----------
void getIdleReadyPose(std::array<double, kNDof>& q) {
    q.fill(0.0);
    q[0]  =  0.02;  // lumbar_ext
    q[25] = -0.15; q[32] = -0.15; // hip_flex
    q[28] =  0.22; q[35] =  0.22; // knee_flex
    q[29] = -0.15; q[36] = -0.15; // ankle_flex
    q[11] = -0.04; q[18] = -0.04; // shoulder_flex
    q[12] =  0.22; q[19] =  0.22; // shoulder_abd
    q[14] = -0.18; q[21] = -0.18; // elbow_flex
}

} // namespace

// =========================================================================
// NativeMotionBackend::Impl — Full C++20 CommercialActiveRagdoll Runtime
// =========================================================================
struct NativeMotionBackend::Impl {
    MujocoApi* mj = nullptr;
    mjModel*   model = nullptr;
    mjData*    data  = nullptr;

    NativeBlendSpace    blend;
    NativeMuscleDecoder decoder;

    bool        running = false;
    std::string lastError;
    double      lastStepMsVal = 0.0;
    double      lastExtFz     = 0.0;

    // Model IDs & addresses
    std::array<int, kNumBodies> bodyIds19{};
    std::array<int, kNDof>      jntQadr{};
    std::array<int, kNDof>      jntId{};
    std::array<int, kNDof>      jntVadr{};
    std::array<int, kNDof>      jntBodyMonIdx{};
    std::array<double, kNDof>   jntMin{};
    std::array<double, kNDof>   jntMax{};
    std::array<double, kNDof>   baseDofDamping{};
    std::array<double, kNDof>   baseJntStiff{};
    std::array<double, kNDof>   baseDofArmature{};

    int pelvisId = -1, thoraxId = -1, headId = -1, lFootId = -1, rFootId = -1, lToesId = -1, rToesId = -1, lHandId = -1, rHandId = -1;
    NativeZeroRootActor zeroRootActor;
    NativeZeroRootActor v3Actor;
    NativeZeroRootActor v4Actor;
    std::array<double, kNDof> zrKp{}, zrKd{}, zrDTot{}, zrVelLead{}, zrTauMin{}, zrTauMax{};
    std::array<double, kNDof> v3DTot{}, v3VelLead{}, v3CtrlMin{}, v3CtrlMax{}, v3TauMin{}, v3TauMax{};
    std::array<double, kNDof> zrActFilt{}, zrQRef{}, zrQdRef{}, zrQRefFrom{};
    std::array<double, 15>    zrEeRef{};
    double zrVBlend = 0.0, zrPhase = 0.0, zrCmdVx = 0.0, zrCmdVy = 0.0;
    double v3CmdAx = 0.0, v3RzRef = 0.94;
    double v4PrevLOn = 1.0, v4PrevROn = 1.0, v4JumpGroundZ = 0.0;
    int    v3SkillMode = 0, v3SkillStep = 0, v3SkillDur = 42, v3SkillCd = 0, v3PostSlideGrace = 0, v3PostJumpGrace = 0;
    const DirClip* zrPrevExClip = nullptr;
    int    zrQRefBlendT = 0;
    int    contactProfileMode = -1; // 0=Phase1, 1=Phase2 V1/V2, 2=Phase3 V3 Multi-Material, 3=Phase4 V4 BioMech
    bool   zrContactMode = false;
    int floorMid = -1, lFootPadMid = -1, rFootPadMid = -1;
    std::array<int, kNumWalls> wallMids{};
    std::array<int, 4> footColGids{{-1, -1, -1, -1}}; // heel_l, midfoot_l, heel_r, midfoot_r
    std::array<int, 2> toeColGids{{-1, -1}};          // col_toes_l, col_toes_r
    std::array<int, 2> handColGids{{-1, -1}};         // col_hand_l, col_hand_r
    int floorProxyGid = -1, lFootPadGid = -1, rFootPadGid = -1;
    std::vector<uint8_t> isCharBody;
    std::vector<uint8_t> isCharGeom;
    std::vector<uint8_t> isFootColGeom;
    std::vector<uint8_t> isHandColGeom;
    std::vector<uint8_t> isFloorGeom;
    std::array<std::pair<int, int>, kNMus> actBodyIdx{};

    // Impedance gains & envelopes
    std::array<double, kNDof> kp{}, kd{}, dTot{}, velLead{};
    std::array<double, kNDof> envKp{}, envKd{}; // base env.kp/env.kd used in get-up
    std::array<double, kNDof> pdTauMin{}, pdTauMax{}, tauMin{}, tauMax{};

    double charMass = 75.0;
    double mg       = 735.75;

    // Live FK zero-slip stride LUT
    std::array<double, 4>  clipStride{};
    std::array<double, 4>  clipTrueSpd{};
    std::array<double, 33> lutBspd{};
    std::array<double, 33> lutStride{};
    std::array<double, 33> lutRzOff{};
    double rzJogMean = 0.935;

    // Bone tolerance monitor state
    std::array<double, kNumBodies> smoothedStress{};
    std::array<double, kNumBodies> fatigue{};
    std::array<uint8_t, kNumBodies> fractured{};
    double peakStressEver = 0.0;

    // Controller state
    double phase          = 0.26;
    double targetYaw      = 0.0;
    double vSmooth        = 0.0;
    double vSmoothX       = 0.0;
    double vSmoothY       = 0.0;
    double aFwdSmooth     = 0.0;
    double aLatSmooth     = 0.0;
    double rollSmooth     = 0.0;
    double pitchInSmooth  = 0.0;
    double slopeSmooth    = 0.0;
    double zGroundSmooth  = 0.0;
    double stepUpSmooth   = 0.0;
    double stairDescSmooth= 0.0;
    double vIntXY[2]      = {0.0, 0.0};
    double zIntErr        = 0.0;
    std::array<double, kNDof> lastTauVmc{};
    double balanceIntegrity = 1.0;
    int    staggerTimer   = 0;
    bool   koRagdoll      = false;
    int    koSettleSteps  = 0;
    int    getupTuckSteps = 0;
    int    postGetupRamp  = 0;
    bool   getupCompleted = false;
    int    landingAbsorbT = 0;
    int    airDropSteps   = 0;
    int    jumpCooldown   = 0;
    double simTime        = 0.0;
    double braceLSmooth   = 0.0;
    double braceRSmooth   = 0.0;

    // 3-state floor get-up state machine
    bool   getupActive     = false;
    int    getupState      = 0;
    int    getupT          = 0;
    int    getupRiseT      = 0;
    int    getupFadeT      = 0;
    int    getupOkSteps    = 0;
    int    getupStuckT     = 0;
    int    getupUncrossT   = 0;
    int    getupUncrossSide= 0;
    double getupRollDir    = 1.0;
    int    downSteps       = 0;

    std::array<double, kNDof> qPrev{};
    std::array<double, kNDof> qInertOff{};
    double inertRem  = 0.0;
    double inertDur  = 0.22;
    int    lastModeSig = 0;
    double stairUpW = 0.0;
    double lastMusShare = 0.0;
    double rzPrev = 0.945;
    double vzPrev = 0.0;

    // Multi-height parkour & athletic movement state machine (100% parity + manual jump + tactical sprint-slide)
    std::string parkourMode;
    int    parkourT       = 0;
    int    parkourDur     = 0;
    double parkourStartZ  = 0.0;
    double parkourTargetZ = 0.0;
    int    parkourCooldown= 0;
    int    slideCooldown  = 0;
    int    jumpBufferT    = 0;
    int    slideBufferT   = 0;
    bool   slideFrictionActive = false;
    double slideYaw       = 0.0;
    double slideInitSpd   = 0.0;

    // Native C++20 Tactical Weapons Handling state (Carbine / Shotgun / Pistol + Recoil + Pump + Reload + KO Drop)
    double wpStanceBlend  = 0.0;
    double wpFireCooldown = 0.0;
    double wpRecoilTimer  = 0.0;
    double wpRecoilPitch  = 0.0;
    double wpPumpTimer    = 0.0;
    double wpReloadTimer  = 0.0;
    double wpAimPitchSm   = 0.0;
    double wpAimPitchVel  = 0.0;
    double wpAimYawSm     = 0.0;
    double wpAimYawVel    = 0.0;
    double wpTurnLead     = 0.0;
    double wpTurnLeadVel  = 0.0;
    int32_t wpShotsFired  = 0;
    bool   wpDropped      = false;

    // Scratch Jacobians (3 x nv) & reusable IK workspace
    mjData*             dIk = nullptr;
    std::vector<double> jacpL, jacpR, jacpIk;

    // Stepper & pose interpolation state
    float            accumDt    = 0.0f;
    float            lastFloorY = 0.0f;
    BodyPoseSnapshot prevPose{};
    BodyPoseSnapshot currPose{};
    Telemetry        telemetry{};

    // Queued impulse state
    int32_t   pendingPushBody  = static_cast<int32_t>(BodyId::Thorax);
    glm::vec3 pendingPushForce{0.0f};
    bool      pendingKoHit     = false;
    float     pendingPushTimer = 0.0f;

    ~Impl() { shutdown(); }

    void shutdown() {
        if (dIk && mj)   { mj->deleteData(dIk);    dIk   = nullptr; }
        if (data && mj)  { mj->deleteData(data);   data  = nullptr; }
        if (model && mj) { mj->deleteModel(model); model = nullptr; }
        running = false;
        telemetry = Telemetry{};
    }

    static void stepSpringDamper(double& x, double& v, double xTgt, double omega, double dt, double zeta = 1.0) {
        double e = x - xTgt;
        double a = -2.0 * zeta * omega * v - (omega * omega) * e;
        v += a * dt;
        x += v * dt;
    }

    // Live 3-DOF Capture-Point Swing-Foot IK (hip_flex, hip_abd, knee_flex) with strict vertical-shin guard
    void solveSwingFootIk(std::array<double, kNDof>& qDes, bool rightLeg, const double pTargetW[3], double weight) {
        if (!dIk || weight < 0.02) return;
        const int footBid = rightLeg ? rFootId : lFootId;
        if (footBid < 0) return;
        const int jidx[3] = { rightLeg ? 32 : 25, rightLeg ? 33 : 26, rightLeg ? 35 : 28 };
        const int vadr[3] = { jntVadr[jidx[0]], jntVadr[jidx[1]], jntVadr[jidx[2]] };

        std::memcpy(dIk->qpos, data->qpos, static_cast<size_t>(model->nq) * sizeof(mjtNum));
        for (int j = 0; j < kNDof; ++j) dIk->qpos[jntQadr[j]] = clampd(qDes[j], jntMin[j], jntMax[j]);
        mj->kinematics(model, dIk);
        mj->comPos(model, dIk);

        for (int iter = 0; iter < 6; ++iter) {
            const double* fp = dIk->xpos + 3 * footBid;
            const double* fm = dIk->xmat + 9 * footBid;
            double pF[3] = {
                fp[0] + fm[0] * 0.025 + fm[2] * (-0.042),
                fp[1] + fm[3] * 0.025 + fm[5] * (-0.042),
                fp[2] + fm[6] * 0.025 + fm[8] * (-0.042),
            };
            double err[3] = { pTargetW[0] - pF[0], pTargetW[1] - pF[1], pTargetW[2] - pF[2] };
            if (err[0] * err[0] + err[1] * err[1] + err[2] * err[2] < 3.6e-5) break;

            mj->jac(model, dIk, jacpIk.data(), nullptr, pF, footBid);
            double J[3][3]{};
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    J[r][c] = jacpIk[static_cast<size_t>(r * model->nv + vadr[c])];
                }
            }
            // Solve (J J^T + 0.014 I) y = err (3x3 SPD system via Cramer/cofactor inverse)
            double A[3][3]{};
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    A[r][c] = J[r][0] * J[c][0] + J[r][1] * J[c][1] + J[r][2] * J[c][2] + ((r == c) ? 0.014 : 0.0);
                }
            }
            double c00 = A[1][1] * A[2][2] - A[1][2] * A[2][1];
            double c01 = A[1][2] * A[2][0] - A[1][0] * A[2][2];
            double c02 = A[1][0] * A[2][1] - A[1][1] * A[2][0];
            double det = A[0][0] * c00 + A[0][1] * c01 + A[0][2] * c02;
            if (std::abs(det) < 1e-10) break;
            double invDet = 1.0 / det;
            double invA[3][3] = {
                { c00 * invDet, (A[0][2] * A[2][1] - A[0][1] * A[2][2]) * invDet, (A[0][1] * A[1][2] - A[0][2] * A[1][1]) * invDet },
                { c01 * invDet, (A[0][0] * A[2][2] - A[0][2] * A[2][0]) * invDet, (A[0][2] * A[1][0] - A[0][0] * A[1][2]) * invDet },
                { c02 * invDet, (A[0][1] * A[2][0] - A[0][0] * A[2][1]) * invDet, (A[0][0] * A[1][1] - A[0][1] * A[1][0]) * invDet },
            };
            double y[3]{};
            for (int r = 0; r < 3; ++r) y[r] = invA[r][0] * err[0] + invA[r][1] * err[1] + invA[r][2] * err[2];
            double qN[3]{};
            for (int c = 0; c < 3; ++c) {
                double dq = clampd(J[0][c] * y[0] + J[1][c] * y[1] + J[2][c] * y[2], -0.28, 0.28);
                qN[c] = clampd(dIk->qpos[jntQadr[jidx[c]]] + dq, jntMin[jidx[c]], jntMax[jidx[c]]);
            }
            qN[1] = std::max(qN[1], 0.045);
            if (qN[0] < -0.14) qN[2] = std::max(qN[2], -1.04 * qN[0] + 0.10);
            qN[2] = std::max(qN[2], 0.18);
            for (int c = 0; c < 3; ++c) dIk->qpos[jntQadr[jidx[c]]] = qN[c];
            mj->kinematics(model, dIk);
            mj->comPos(model, dIk);
        }
        for (int c = 0; c < 3; ++c) {
            qDes[jidx[c]] = (1.0 - weight) * qDes[jidx[c]] + weight * dIk->qpos[jntQadr[jidx[c]]];
        }
    }

    // Closed-loop 4-DOF Arm Hand IK (shoulder flex/abd/rot + elbow flex) for live torso-compensated tactical weapon handling!
    void solveArmHandIk(std::array<double, kNDof>& qDes, bool rightArm, const double pTargetW[3], double weight, bool useLiveTorso) {
        if (!dIk || weight < 0.02) return;
        const int handBid = rightArm ? rHandId : lHandId;
        if (handBid < 0) return;
        const int jidx[4] = {
            rightArm ? 18 : 11, rightArm ? 19 : 12, rightArm ? 20 : 13, rightArm ? 21 : 14
        };
        const int vadr[4] = { jntVadr[jidx[0]], jntVadr[jidx[1]], jntVadr[jidx[2]], jntVadr[jidx[3]] };

        std::memcpy(dIk->qpos, data->qpos, static_cast<size_t>(model->nq) * sizeof(mjtNum));
        for (int j = 0; j < kNDof; ++j) {
            if (useLiveTorso && j < 6) continue;
            dIk->qpos[jntQadr[j]] = clampd(qDes[j], jntMin[j], jntMax[j]);
        }
        mj->kinematics(model, dIk);
        mj->comPos(model, dIk);

        for (int iter = 0; iter < 6; ++iter) {
            const double* hp = dIk->xpos + 3 * handBid;
            double err[3] = { pTargetW[0] - hp[0], pTargetW[1] - hp[1], pTargetW[2] - hp[2] };
            if (err[0] * err[0] + err[1] * err[1] + err[2] * err[2] < 2.5e-5) break;

            mj->jac(model, dIk, jacpIk.data(), nullptr, hp, handBid);
            double J[3][4]{};
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 4; ++c) {
                    J[r][c] = jacpIk[static_cast<size_t>(r * model->nv + vadr[c])];
                }
            }
            double A[3][3]{};
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    A[r][c] = J[r][0] * J[c][0] + J[r][1] * J[c][1] + J[r][2] * J[c][2] + J[r][3] * J[c][3] + ((r == c) ? 0.012 : 0.0);
                }
            }
            double c00 = A[1][1] * A[2][2] - A[1][2] * A[2][1];
            double c01 = A[1][2] * A[2][0] - A[1][0] * A[2][2];
            double c02 = A[1][0] * A[2][1] - A[1][1] * A[2][0];
            double det = A[0][0] * c00 + A[0][1] * c01 + A[0][2] * c02;
            if (std::abs(det) < 1e-10) break;
            double invDet = 1.0 / det;
            double invA[3][3] = {
                { c00 * invDet, (A[0][2] * A[2][1] - A[0][1] * A[2][2]) * invDet, (A[0][1] * A[1][2] - A[0][2] * A[1][1]) * invDet },
                { c01 * invDet, (A[0][0] * A[2][2] - A[0][2] * A[2][0]) * invDet, (A[0][2] * A[1][0] - A[0][0] * A[1][2]) * invDet },
                { c02 * invDet, (A[0][1] * A[2][0] - A[0][0] * A[2][1]) * invDet, (A[0][0] * A[1][1] - A[0][1] * A[1][0]) * invDet },
            };
            double y[3]{};
            for (int r = 0; r < 3; ++r) y[r] = invA[r][0] * err[0] + invA[r][1] * err[1] + invA[r][2] * err[2];
            for (int c = 0; c < 4; ++c) {
                double dq = clampd(J[0][c] * y[0] + J[1][c] * y[1] + J[2][c] * y[2], -0.32, 0.32);
                double qN = clampd(dIk->qpos[jntQadr[jidx[c]]] + dq, jntMin[jidx[c]], jntMax[jidx[c]]);
                if (c == 1) qN = std::max(qN, 0.02);
                dIk->qpos[jntQadr[jidx[c]]] = qN;
            }
            mj->kinematics(model, dIk);
            mj->comPos(model, dIk);
        }
        for (int c = 0; c < 4; ++c) {
            qDes[jidx[c]] = (1.0 - weight) * qDes[jidx[c]] + weight * dIk->qpos[jntQadr[jidx[c]]];
        }
    }

    // Switch contact physics cleanly ONLY when switching between Phase 1 (0), Phase 2 (1), Phase 3 V3 (2), or Phase 4 V4 BioMech (3)!
    void setContactProfile(bool zeroRootMode, bool v3MultiMat = false, bool v4Biomech = false) {
        const int wantMode = zeroRootMode ? (v4Biomech ? 3 : (v3MultiMat ? 2 : 1)) : 0;
        if (!model || contactProfileMode == wantMode) return;
        contactProfileMode = wantMode;
        zrContactMode = zeroRootMode;
        const bool multiMat = (wantMode >= 2);
        const double footMu  = multiMat ? 1.25 : (zeroRootMode ? 1.15 : 2.10);
        const double floorMu = multiMat ? 0.20 : (zeroRootMode ? 1.15 : 2.10);
        const double bodyMu  = multiMat ? 0.22 : 0.85;
        const double handMu  = multiMat ? 0.80 : 0.85;
        const double footSolT = (wantMode == 3) ? 0.018 : ((wantMode == 2) ? 0.014 : 0.015);
        const double footSolD = (wantMode == 3) ? 0.92  : 1.0;
        for (int tg : toeColGids) {
            if (tg < 0) continue;
            model->geom_contype[tg]     = zeroRootMode ? 1 : 0;
            model->geom_conaffinity[tg] = zeroRootMode ? 2 : 0;
            if (zeroRootMode) {
                model->geom_friction[3 * tg + 0] = footMu;
                model->geom_friction[3 * tg + 1] = 0.03;
                model->geom_friction[3 * tg + 2] = 0.002;
                model->geom_solref[2 * tg + 0]   = footSolT;
                model->geom_solref[2 * tg + 1]   = footSolD;
                model->geom_condim[tg]           = 3;
            }
        }
        for (int fg : footColGids) {
            if (fg < 0) continue;
            if (zeroRootMode) {
                model->geom_friction[3 * fg + 0] = footMu;
                model->geom_friction[3 * fg + 1] = 0.03;
                model->geom_friction[3 * fg + 2] = 0.002;
                model->geom_solref[2 * fg + 0]   = footSolT;
                model->geom_solref[2 * fg + 1]   = footSolD;
                model->geom_condim[fg]           = 3;
            } else {
                model->geom_friction[3 * fg + 0] = 2.10;
                model->geom_friction[3 * fg + 1] = 0.08;
                model->geom_friction[3 * fg + 2] = 0.005;
                model->geom_solref[2 * fg + 0]   = 0.008;
                model->geom_solref[2 * fg + 1]   = 1.0;
                model->geom_condim[fg]           = 4;
            }
        }
        for (int g = 0; g < model->ngeom; ++g) {
            const int bid = model->geom_bodyid[g];
            if (isCharGeom[g]) {
                if (model->geom_contype[g] > 0) model->geom_conaffinity[g] = zeroRootMode ? 2 : 3;
                if (!isFootColGeom[g] && g != toeColGids[0] && g != toeColGids[1] && model->geom_contype[g] > 0) {
                    const bool isHand = (g < static_cast<int>(isHandColGeom.size()) && isHandColGeom[g]);
                    model->geom_friction[3 * g + 0] = isHand ? handMu : bodyMu;
                    model->geom_friction[3 * g + 1] = isHand ? 0.02   : 0.005;
                    model->geom_friction[3 * g + 2] = isHand ? 0.002  : 0.001;
                    model->geom_condim[g]           = 3;
                }
            } else if (model->geom_contype[g] > 0) {
                model->geom_contype[g] |= 2;
                if (bid == 0 || isFloorGeom[g]) {
                    model->geom_friction[3 * g + 0] = floorMu;
                    model->geom_friction[3 * g + 1] = multiMat ? 0.004 : (zeroRootMode ? 0.03  : 0.08);
                    model->geom_friction[3 * g + 2] = multiMat ? 0.001 : (zeroRootMode ? 0.002 : 0.005);
                    model->geom_condim[g]           = zeroRootMode ? 3 : 4;
                }
            }
        }
        // Apply/restore Phase 4 passive Achilles & windlass tendon springs + ballistic armature!
        for (int i = 0; i < kNDof; ++i) {
            if (wantMode == 3 && v4Actor.hasV4Biomech) {
                model->jnt_stiffness[jntId[i]]  = v4Actor.jntStiffVec[i];
                model->qpos_spring[jntQadr[i]]  = 0.0;
                model->dof_armature[jntVadr[i]] = 0.022;
            } else {
                model->jnt_stiffness[jntId[i]]  = baseJntStiff[i];
                model->dof_armature[jntVadr[i]] = baseDofArmature[i];
            }
        }
    }

    // Low kinetic sliding friction during tactical baseball slides (restores full rubber-sole grip immediately on pop-up!)
    void setSlideFriction(bool sliding) {
        if (!model || slideFrictionActive == sliding) return;
        slideFrictionActive = sliding;
        for (int g = 0; g < model->ngeom; ++g) {
            if (model->geom_contype[g] <= 0) continue;
            const int bid = model->geom_bodyid[g];
            if (sliding) {
                if (bid == 0 || isFloorGeom[g] || isCharGeom[g]) {
                    model->geom_friction[3 * g + 0] = 0.22;
                    model->geom_friction[3 * g + 1] = 0.004;
                    model->geom_friction[3 * g + 2] = 0.001;
                    model->geom_condim[g]           = 3;
                }
            } else {
                if (bid == 0 || isFloorGeom[g] || isFootColGeom[g]) {
                    model->geom_friction[3 * g + 0] = zrContactMode ? 1.15  : 2.10;
                    model->geom_friction[3 * g + 1] = zrContactMode ? 0.03  : 0.08;
                    model->geom_friction[3 * g + 2] = zrContactMode ? 0.002 : 0.005;
                    model->geom_condim[g]           = zrContactMode ? 3     : 4;
                } else if (isCharGeom[g]) {
                    model->geom_friction[3 * g + 0] = 0.85;
                    model->geom_friction[3 * g + 1] = 0.005;
                    model->geom_friction[3 * g + 2] = 0.001;
                    model->geom_condim[g]           = 3;
                }
            }
        }
    }

    void resetTolerance() {
        smoothedStress.fill(0.0);
        fatigue.fill(0.0);
        fractured.fill(0);
        peakStressEver = 0.0;
    }

    void stepTolerance(double dt, double bendScale) {
        mj->rnePostConstraint(model, data);
        const double* comRef = data->subtree_com + 3 * bodyIds19[0];

        std::array<double, kNumBodies> axial{}, bending{}, extF{};
        for (int i = 0; i < kNumBodies; ++i) {
            const int bid = bodyIds19[i];
            const double* ci = data->cfrc_int + 6 * bid; // [rot(3), trans(3)]
            const double* ce = data->cfrc_ext + 6 * bid;
            const double* xm = data->xmat + 9 * bid;
            const double* xi = data->xipos + 3 * bid;
            const double* la = kBoneTolerances[i].axis;

            double wa[3] = {
                xm[0] * la[0] + xm[1] * la[1] + xm[2] * la[2],
                xm[3] * la[0] + xm[4] * la[1] + xm[5] * la[2],
                xm[6] * la[0] + xm[7] * la[1] + xm[8] * la[2],
            };
            double f[3] = {ci[3], ci[4], ci[5]};
            double r[3] = {xi[0] - comRef[0], xi[1] - comRef[1], xi[2] - comRef[2]};
            double t[3] = {
                ci[0] - (r[1] * f[2] - r[2] * f[1]),
                ci[1] - (r[2] * f[0] - r[0] * f[2]),
                ci[2] - (r[0] * f[1] - r[1] * f[0]),
            };
            extF[i] = std::sqrt(ce[3] * ce[3] + ce[4] * ce[4] + ce[5] * ce[5]);
            double fAx = f[0] * wa[0] + f[1] * wa[1] + f[2] * wa[2];
            axial[i] = std::abs(fAx);
            double tAx = t[0] * wa[0] + t[1] * wa[1] + t[2] * wa[2];
            double tp0 = t[0] - tAx * wa[0];
            double tp1 = t[1] - tAx * wa[1];
            double tp2 = t[2] - tAx * wa[2];
            bending[i] = std::sqrt(tp0 * tp0 + tp1 * tp1 + tp2 * tp2) + 0.55 * std::abs(tAx);
        }
        axial[0]   = std::max(axial[1] + axial[11] + axial[15], extF[0]) * 0.5;
        bending[0] = std::max(bending[1], 0.5 * (bending[11] + bending[15]));

        const double alpha = 1.0 - std::exp(-std::max(dt, 1e-4) / 0.045);
        for (int i = 0; i < kNumBodies; ++i) {
            double cTerm = axial[i] / kBoneTolerances[i].maxCompN;
            double bTerm = (bending[i] * bendScale) / kBoneTolerances[i].maxBendNm;
            double iTerm = extF[i] / kBoneTolerances[i].maxImpN;
            double raw = std::max(std::sqrt(cTerm * cTerm + bTerm * bTerm), iTerm);
            smoothedStress[i] = (1.0 - alpha) * smoothedStress[i] + alpha * raw;

            double exc = std::max(smoothedStress[i] - 0.65, 0.0);
            double rec = (smoothedStress[i] < 0.55) ? (0.18 * dt) : 0.0;
            fatigue[i] = clampd(fatigue[i] + exc * exc * 0.015 * (dt / 0.002) - rec, 0.0, 1.5);
            double eff = std::max(smoothedStress[i], fatigue[i]);
            peakStressEver = std::max(peakStressEver, smoothedStress[i]);
            if (data->time > 0.04 && eff >= 1.0) {
                fractured[i] = 1;
            }
        }
    }

    int fractureCount() const {
        int c = 0;
        for (uint8_t f : fractured) c += (f != 0 ? 1 : 0);
        return c;
    }

    void measureAtBlendSpeed(mjData* dFk, double bSpd, double& outStride, double& outRzOff) const {
        constexpr int N = 64;
        std::array<double, N> zs{}, xs{}, minBoth{};
        for (int k = 0; k < N; ++k) {
            BlendSample sr = blend.sampleFull(bSpd, static_cast<double>(k) / N);
            std::memset(dFk->qpos, 0, static_cast<size_t>(model->nq) * sizeof(mjtNum));
            dFk->qpos[2] = sr.rz;
            double hp = 0.5 * sr.pitch;
            dFk->qpos[3] = std::cos(hp);
            dFk->qpos[5] = std::sin(hp);
            for (int j = 0; j < kNDof; ++j) dFk->qpos[jntQadr[j]] = sr.q[j];
            mj->forward(model, dFk);

            auto soleZ = [&](int g) -> double {
                const double* xm = dFk->geom_xmat + 9 * g;
                const double* gs = model->geom_size + 3 * g;
                double halfZ = std::abs(xm[6]) * gs[0] + std::abs(xm[7]) * gs[1] + std::abs(xm[8]) * gs[2];
                return dFk->geom_xpos[3 * g + 2] - halfZ;
            };
            double zl = std::min(soleZ(footColGids[0]), soleZ(footColGids[1]));
            double zr = std::min(soleZ(footColGids[2]), soleZ(footColGids[3]));
            zs[k]      = zl;
            minBoth[k] = std::min(zl, zr);
            xs[k]      = 0.5 * (dFk->geom_xpos[3 * footColGids[0]] + dFk->geom_xpos[3 * footColGids[1]]);
        }
        double minZ = *std::min_element(zs.begin(), zs.end());
        std::array<double, N> zsSorted = zs;
        std::sort(zsSorted.begin(), zsSorted.end());
        double p30 = zsSorted[static_cast<size_t>(0.30 * (N - 1))];
        double zThr = std::max(minZ + 0.022, p30);

        std::vector<double> sweeps;
        sweeps.reserve(N);
        for (int k = 0; k < N; ++k) {
            if (zs[k] <= zThr) {
                int kn = (k + 1) % N;
                int kpIdx = (k + N - 1) % N;
                double dxDph = (xs[kn] - xs[kpIdx]) / (2.0 / N);
                sweeps.push_back(-dxDph);
            }
        }
        double strideM = 1.25;
        if (!sweeps.empty()) {
            std::sort(sweeps.begin(), sweeps.end());
            strideM = sweeps[sweeps.size() / 2];
        }
        double minB = *std::min_element(minBoth.begin(), minBoth.end());
        outStride = std::max(strideM, 0.20);
        outRzOff  = std::max(0.0, -minB);
    }

    void calibrateZeroSlipKinematics() {
        double sumJogRz = 0.0;
        for (int f = 0; f < blend.nFrames; ++f) {
            sumJogRz += blend.rz[static_cast<size_t>(2 * blend.nFrames + f)];
        }
        rzJogMean = sumJogRz / static_cast<double>(blend.nFrames);

        // Instant (<0.1 ms) boot when commercial_blendspace.npz carries the pre-baked 33-pt FK LUT!
        if (blend.hasPrebakedLut) {
            clipStride  = blend.clipStride;
            clipTrueSpd = blend.clipTrueSpd;
            lutBspd     = blend.lutBspd;
            lutStride   = blend.lutStride;
            lutRzOff    = blend.lutRzOff;
            return;
        }

        mjData* dFk = mj->makeData(model);
        clipStride.fill(0.0);
        clipTrueSpd.fill(0.0);
        for (int ci = 1; ci <= 3; ++ci) {
            double stM = 1.25, rzO = 0.0;
            measureAtBlendSpeed(dFk, blend.speed[ci], stM, rzO);
            clipStride[ci]  = stM;
            clipTrueSpd[ci] = stM * blend.cadence[ci];
        }
        for (int i = 0; i < 33; ++i) {
            double bs = blend.speed[3] * (static_cast<double>(i) / 32.0);
            lutBspd[i] = bs;
            if (bs < 0.05) {
                lutStride[i] = clipStride[1];
                lutRzOff[i]  = 0.0;
            } else {
                measureAtBlendSpeed(dFk, bs, lutStride[i], lutRzOff[i]);
            }
        }
        mj->deleteData(dFk);
    }

    void worldSpdToBlend(double vWorld, double& bSpd, double& cad, double& rzOff) const {
        double v = std::max(0.0, vWorld);
        double vWalkTop = std::max(clipTrueSpd[1], 1.52);
        double vJogTop  = std::max(clipTrueSpd[2], 2.10);
        if (v <= clipTrueSpd[1]) {
            double w = v / std::max(clipTrueSpd[1], 0.3);
            bSpd = blend.speed[1] * w;
        } else if (v <= vWalkTop) {
            bSpd = blend.speed[1];
        } else if (v <= vJogTop) {
            double w = (v - vWalkTop) / std::max(vJogTop - vWalkTop, 0.2);
            bSpd = blend.speed[1] + w * (blend.speed[2] - blend.speed[1]);
        } else {
            double w = clampd((v - vJogTop) / std::max(clipTrueSpd[3] - vJogTop, 0.3), 0.0, 1.0);
            bSpd = blend.speed[2] + w * (blend.speed[3] - blend.speed[2]);
        }
        double strideM = interp1D(bSpd, lutBspd.data(), lutStride.data(), 33);
        rzOff          = interp1D(bSpd, lutBspd.data(), lutRzOff.data(), 33);
        cad            = clampd(v / std::max(strideM, 0.35), 0.0, 2.25);
    }

    bool start(const glm::vec3& spawnPosYUp, float spawnYawRad, const WorkerLaunchConfig& cfg) {
        if (running) {
            resetPose(spawnPosYUp, spawnYawRad);
            return true;
        }
        lastError.clear();
        mj = &MujocoApi::instance();
        if (!mj->ensureLoaded(cfg.mujocoDllPath, lastError)) {
            return false;
        }
        auto assetsDir = discoverAssetsDir(cfg.assetsDir);
        if (assetsDir.empty()) {
            lastError = "Could not locate cybr-motion assets/ directory (humanoid_anatomy.xml).";
            return false;
        }
        if (!blend.load(assetsDir / "commercial_blendspace.npz", lastError)) return false;
        if (!decoder.load(assetsDir / "muscle_decoder.npz", lastError)) return false;
        zeroRootActor.load(assetsDir / "cc0_zero_root_policy.npz");   // Phase 2 V1/V2 zero-root RL policy
        v3Actor.load(assetsDir / "procedural_zero_root_v3.npz");       // Phase 3 V3 pure procedural-IK -> zero-root parkour RL!
        bool disableV4 = false;
#ifdef _WIN32
        char disV4Buf[16]{};
        if (GetEnvironmentVariableA("CYBR_MOTION_DISABLE_V4", disV4Buf, sizeof(disV4Buf)) > 0 && std::strcmp(disV4Buf, "1") == 0) {
            disableV4 = true;
        }
#else
        if (const char* disV4 = std::getenv("CYBR_MOTION_DISABLE_V4"); disV4 && std::strcmp(disV4, "1") == 0) {
            disableV4 = true;
        }
#endif
        if (!disableV4) {
            v4Actor.load(assetsDir / "biomech_zero_root_v4.npz");      // Phase 4 V4 first-principles biomechanical mirror-symmetric RL!
        }

        std::string runtimeXml;
        if (!buildRuntimeXmlInMemory(assetsDir / "humanoid_anatomy.xml", runtimeXml, lastError)) return false;

        mjVFS vfs{};
        mj->defaultVFS(&vfs);
        int rc = mj->addBufferVFS(&vfs, "cybr_motion_runtime.xml", runtimeXml.data(), static_cast<int>(runtimeXml.size()));
        if (rc != 0) {
            mj->deleteVFS(&vfs);
            lastError = "mj_addBufferVFS failed (rc=" + std::to_string(rc) + ")";
            return false;
        }
        char errBuf[1024]{};
        model = mj->loadXML("cybr_motion_runtime.xml", &vfs, errBuf, sizeof(errBuf));
        mj->deleteVFS(&vfs);
        if (!model) {
            lastError = std::string("MuJoCo mj_loadXML failed: ") + errBuf;
            return false;
        }
        data = mj->makeData(model);
        if (!data) {
            mj->deleteModel(model);
            model = nullptr;
            lastError = "MuJoCo mj_makeData failed";
            return false;
        }

        // Cache body, joint, geom, and mocap IDs
        for (int i = 0; i < kNumBodies; ++i) {
            bodyIds19[i] = mj->name2id(model, mjOBJ_BODY, kBodyNames[i]);
            if (bodyIds19[i] < 0) {
                lastError = std::string("Missing body in XML: ") + kBodyNames[i];
                shutdown();
                return false;
            }
        }
        pelvisId = bodyIds19[0];
        thoraxId = bodyIds19[2];
        headId   = bodyIds19[4];
        lHandId  = bodyIds19[7];
        rHandId  = bodyIds19[10];
        lFootId  = bodyIds19[13];
        lToesId  = bodyIds19[14];
        rFootId  = bodyIds19[17];
        rToesId  = bodyIds19[18];

        int flBid = mj->name2id(model, mjOBJ_BODY, "aether_floor_body");
        floorMid = (flBid >= 0) ? model->body_mocapid[flBid] : -1;
        int lfpBid = mj->name2id(model, mjOBJ_BODY, "aether_lfoot_body");
        int rfpBid = mj->name2id(model, mjOBJ_BODY, "aether_rfoot_body");
        lFootPadMid = (lfpBid >= 0) ? model->body_mocapid[lfpBid] : -1;
        rFootPadMid = (rfpBid >= 0) ? model->body_mocapid[rfpBid] : -1;
        for (int wi = 0; wi < kNumWalls; ++wi) {
            std::string wn = "aether_wall_body_" + std::to_string(wi);
            int wb = mj->name2id(model, mjOBJ_BODY, wn.c_str());
            wallMids[wi] = (wb >= 0) ? model->body_mocapid[wb] : -1;
        }

        // Body -> monitor index map for fracture impairment
        std::unordered_map<int, int> mjToMon;
        for (int i = 0; i < kNumBodies; ++i) mjToMon[bodyIds19[i]] = i;

        for (int i = 0; i < kNDof; ++i) {
            int jid = mj->name2id(model, mjOBJ_JOINT, kJointNames[i]);
            jntId[i]          = jid;
            jntQadr[i]        = model->jnt_qposadr[jid];
            jntVadr[i]        = model->jnt_dofadr[jid];
            jntMin[i]         = model->jnt_range[2 * jid];
            jntMax[i]         = model->jnt_range[2 * jid + 1];
            baseDofDamping[i] = model->dof_damping[jntVadr[i]];
            baseJntStiff[i]   = model->jnt_stiffness[jid];
            baseDofArmature[i]= model->dof_armature[jntVadr[i]];
            auto itM          = mjToMon.find(model->jnt_bodyid[jid]);
            jntBodyMonIdx[i]  = (itM != mjToMon.end()) ? itM->second : 0;
        }

        // Map each muscle actuator's tendon origin/insertion bodies for fracture impairment
        for (int a = 0; a < std::min(model->nu, kNMus); ++a) {
            int tid = model->actuator_trnid[2 * a];
            int bA = 0, bB = 0;
            if (tid >= 0 && tid < model->ntendon) {
                int adr = model->tendon_adr[tid];
                int num = model->tendon_num[tid];
                int firstB = -1, lastB = -1;
                for (int w = adr; w < adr + num; ++w) {
                    if (model->wrap_type[w] == mjWRAP_SITE) {
                        int sid = model->wrap_objid[w];
                        int bid = model->site_bodyid[sid];
                        auto it = mjToMon.find(bid);
                        if (it != mjToMon.end()) {
                            if (firstB < 0) firstB = it->second;
                            lastB = it->second;
                        }
                    }
                }
                if (firstB >= 0) bA = firstB;
                if (lastB >= 0)  bB = lastB;
            }
            actBodyIdx[a] = {bA, bB};
        }

        // Character subtree mass & geom masks
        isCharBody.assign(static_cast<size_t>(model->nbody), 0);
        charMass = 0.0;
        for (int b = 1; b < model->nbody; ++b) {
            int cur = b;
            while (cur > 0) {
                if (cur == pelvisId) {
                    isCharBody[b] = 1;
                    charMass += model->body_mass[b];
                    break;
                }
                cur = model->body_parentid[cur];
            }
        }
        mg = charMass * 9.81;

        static constexpr const char* kFootColNames[4] = {"col_heel_l", "col_midfoot_l", "col_heel_r", "col_midfoot_r"};
        for (int k = 0; k < 4; ++k) footColGids[k] = mj->name2id(model, mjOBJ_GEOM, kFootColNames[k]);
        floorProxyGid = mj->name2id(model, mjOBJ_GEOM, "aether_floor_proxy");
        lFootPadGid   = mj->name2id(model, mjOBJ_GEOM, "aether_lfoot_pad");
        rFootPadGid   = mj->name2id(model, mjOBJ_GEOM, "aether_rfoot_pad");

        isCharGeom.assign(static_cast<size_t>(model->ngeom), 0);
        isFootColGeom.assign(static_cast<size_t>(model->ngeom), 0);
        isHandColGeom.assign(static_cast<size_t>(model->ngeom), 0);
        isFloorGeom.assign(static_cast<size_t>(model->ngeom), 0);
        if (model->ngeom > 0) isFloorGeom[0] = 1;
        if (floorProxyGid >= 0) isFloorGeom[floorProxyGid] = 1;
        if (lFootPadGid >= 0)   isFloorGeom[lFootPadGid]   = 1;
        if (rFootPadGid >= 0)   isFloorGeom[rFootPadGid]   = 1;
        for (int k = 0; k < 4; ++k) if (footColGids[k] >= 0) isFootColGeom[footColGids[k]] = 1;
        handColGids[0] = mj->name2id(model, mjOBJ_GEOM, "col_hand_l");
        handColGids[1] = mj->name2id(model, mjOBJ_GEOM, "col_hand_r");
        for (int hg : handColGids) if (hg >= 0) isHandColGeom[hg] = 1;

        for (int g = 0; g < model->ngeom; ++g) {
            int bid = model->geom_bodyid[g];
            bool isMocap = (model->body_mocapid[bid] >= 0);
            if (isCharBody[bid]) {
                isCharGeom[g] = 1;
                if (model->geom_contype[g] == 0) model->geom_group[g] = 2;
            } else if (bid > 0 && !isMocap) {
                model->geom_group[g] = 5;
            }
        }

        // Cache & disable toe collision boxes for Phase 1 (re-enabled cleanly on-demand for Phase 2 Zero-Root!)
        toeColGids[0] = mj->name2id(model, mjOBJ_GEOM, "col_toes_l");
        toeColGids[1] = mj->name2id(model, mjOBJ_GEOM, "col_toes_r");
        zrContactMode = false;
        for (int tg : toeColGids) {
            if (tg >= 0) {
                model->geom_contype[tg] = 0;
                model->geom_conaffinity[tg] = 0;
            }
        }
        for (int k = 0; k < 4; ++k) {
            int fg = footColGids[k];
            if (fg >= 0) {
                model->geom_friction[3 * fg + 0] = 2.10;
                model->geom_friction[3 * fg + 1] = 0.08;
                model->geom_friction[3 * fg + 2] = 0.005;
                model->geom_condim[fg] = 4;
                model->geom_solref[2 * fg + 0] = 0.008;
                model->geom_solref[2 * fg + 1] = 1.0;
                model->geom_solimp[5 * fg + 0] = 0.98;
                model->geom_solimp[5 * fg + 1] = 0.996;
                model->geom_solimp[5 * fg + 2] = 0.001;
                model->geom_solimp[5 * fg + 3] = 0.5;
                model->geom_solimp[5 * fg + 4] = 2.0;
            }
        }
        for (int g = 0; g < model->ngeom; ++g) {
            int bid = model->geom_bodyid[g];
            if ((bid == 0 || isFloorGeom[g]) && model->geom_contype[g] > 0) {
                model->geom_friction[3 * g + 0] = 2.10;
                model->geom_friction[3 * g + 1] = 0.08;
                model->geom_friction[3 * g + 2] = 0.005;
                model->geom_condim[g] = 4;
            }
        }

        // Configure exact fluid PD gains, sarcomere damping, armature, torque budgets, and IMPLICITFAST
        for (int i = 0; i < kNDof; ++i) {
            const char* jn = kJointNames[i];
            double tmin = kMuscleEnvelopes[i].first * 1.15;
            double tmax = kMuscleEnvelopes[i].second * 1.15;
            if (std::strcmp(jn, "lumbar_ext") == 0) tmin = std::min(tmin, -215.0);
            pdTauMin[i] = tmin;
            pdTauMax[i] = tmax;
            tauMin[i]   = tmin;
            tauMax[i]   = tmax;
            if (startsWith(jn, "hip_flex_") || startsWith(jn, "knee_flex_") || startsWith(jn, "ankle_flex_")) {
                tauMin[i] = std::min(tauMin[i] * 1.45, -280.0);
                tauMax[i] = std::max(tauMax[i] * 1.45, +280.0);
            }

            double kpf = 30.0, kvf = 2.5;
            if (std::strcmp(jn, "lumbar_ext") == 0 || std::strcmp(jn, "lumbar_bend") == 0) { kpf = 420.0; kvf = 36.0; }
            else if (std::strcmp(jn, "thorax_ext") == 0 || std::strcmp(jn, "thorax_bend") == 0) { kpf = 360.0; kvf = 30.0; }
            else if (std::strcmp(jn, "lumbar_rot") == 0 || std::strcmp(jn, "thorax_rot") == 0) { kpf = 160.0; kvf = 12.0; }
            else if (startsWith(jn, "hip_flex_"))   { kpf = 400.0; kvf = 14.0; }
            else if (startsWith(jn, "hip_abd_"))    { kpf = 320.0; kvf = 13.0; }
            else if (startsWith(jn, "hip_rot_"))    { kpf = 185.0; kvf =  8.0; }
            else if (startsWith(jn, "knee_flex_"))  { kpf = 380.0; kvf = 13.0; }
            else if (startsWith(jn, "ankle_flex_")) { kpf = 260.0; kvf =  7.0; }
            else if (startsWith(jn, "ankle_inv_"))  { kpf = 140.0; kvf =  5.0; }
            else if (startsWith(jn, "shoulder_flex_") || startsWith(jn, "shoulder_abd_")) { kpf = 130.0; kvf = 11.0; }
            else if (startsWith(jn, "shoulder_rot_")) { kpf = 65.0; kvf = 4.5; }
            else if (startsWith(jn, "elbow_flex_"))   { kpf = 90.0; kvf = 6.5; }
            else if (startsWith(jn, "neck_") || startsWith(jn, "head_")) { kpf = 55.0; kvf = 5.0; }

            // Cache exact Phase 2 Zero-Root fluid gains (1:1 match to GPU `humanoid_torque_fluid.xml`!)
            double zrBaseD = (startsWith(jn, "hip_") || startsWith(jn, "knee_") || startsWith(jn, "ankle_") ||
                              startsWith(jn, "lumbar_") || startsWith(jn, "thorax_"))
                                 ? 1.5
                                 : std::min(baseDofDamping[i], 1.2);
            zrKp[i]      = kpf;
            zrKd[i]      = kvf;
            zrDTot[i]    = zrBaseD + kvf;
            zrVelLead[i] = 0.65 * (zrDTot[i] / std::max(kpf, 1.0));
            zrTauMin[i]  = (startsWith(jn, "hip_flex_") || startsWith(jn, "knee_flex_") || startsWith(jn, "ankle_flex_")) ? std::min(pdTauMin[i], -240.0) : pdTauMin[i];
            zrTauMax[i]  = (startsWith(jn, "hip_flex_") || startsWith(jn, "knee_flex_") || startsWith(jn, "ankle_flex_")) ? std::max(pdTauMax[i], +240.0) : pdTauMax[i];
            const bool isV3LegExt = startsWith(jn, "hip_flex_") || startsWith(jn, "knee_flex_") || startsWith(jn, "ankle_flex_");
            v3DTot[i]    = zrBaseD + (isV3LegExt ? 0.45 * kvf : kvf);
            v3VelLead[i] = 0.72 * (v3DTot[i] / std::max(kpf, 1.0));
            v3CtrlMin[i] = isV3LegExt ? (jntMin[i] - 0.85) : jntMin[i];
            v3CtrlMax[i] = isV3LegExt ? (jntMax[i] + 0.85) : jntMax[i];
            v3TauMin[i]  = isV3LegExt ? std::min(pdTauMin[i], -380.0)
                         : ((startsWith(jn, "lumbar_") || startsWith(jn, "thorax_")) ? std::min(pdTauMin[i], -260.0) : pdTauMin[i]);
            v3TauMax[i]  = isV3LegExt ? std::max(pdTauMax[i], +380.0)
                         : ((startsWith(jn, "lumbar_") || startsWith(jn, "thorax_")) ? std::max(pdTauMax[i], +260.0) : pdTauMax[i]);

            if (startsWith(jn, "hip_flex_") || startsWith(jn, "knee_flex_")) kpf *= 1.50;
            else if (startsWith(jn, "ankle_flex_")) kpf *= 1.32;
            else if (startsWith(jn, "lumbar_") || startsWith(jn, "thorax_")) { kpf *= 0.84; kvf *= 0.86; }
            else if (startsWith(jn, "shoulder_") || startsWith(jn, "elbow_")) { kpf *= 0.64; kvf *= 0.78; }
            else if (startsWith(jn, "neck_") || startsWith(jn, "head_")) kpf *= 0.72;
            else if (startsWith(jn, "toe_flex_")) { kpf = 14.0; kvf = 1.2; }

            kp[i]      = kpf;
            kd[i]      = kvf;
            dTot[i]    = baseDofDamping[i] + kd[i];
            velLead[i] = dTot[i] / std::max(kp[i], 1.0);
            if (i < 25) velLead[i] = std::min(velLead[i], 0.045);

            // Base env.kp / env.kd used by floor get-up machine
            double ekp = 120.0, ekd = 12.0;
            if (startsWith(jn, "lumbar_") || startsWith(jn, "thorax_"))      { ekp = 420.0; ekd = 36.0; }
            else if (startsWith(jn, "hip_flex_") || startsWith(jn, "hip_abd_")) { ekp = 380.0; ekd = 28.0; }
            else if (startsWith(jn, "knee_flex_"))                           { ekp = 360.0; ekd = 22.0; }
            else if (startsWith(jn, "ankle_flex_"))                          { ekp = 340.0; ekd = 22.0; }
            else if (startsWith(jn, "hip_") || startsWith(jn, "knee_") || startsWith(jn, "ankle_")) { ekp = 300.0; ekd = 22.0; }
            else if (startsWith(jn, "shoulder_abd_"))                        { ekp = 220.0; ekd = 14.0; }
            else if (startsWith(jn, "shoulder_") || startsWith(jn, "elbow_")){ ekp = 150.0; ekd = 11.0; }
            else if (startsWith(jn, "wrist_") || startsWith(jn, "neck_") || startsWith(jn, "head_") || startsWith(jn, "toe_")) { ekp = 45.0; ekd = 4.0; }
            envKp[i] = ekp * 0.65;
            envKd[i] = ekd * 1.25;
            if (i == 31 || i == 38) { envKp[i] = 18.0; envKd[i] = 2.5; }

            model->dof_damping[jntVadr[i]]  = dTot[i];
            model->dof_armature[jntVadr[i]] = 0.028;
        }
        model->opt.integrator = mjINT_IMPLICITFAST;

        jacpL.assign(static_cast<size_t>(3 * model->nv), 0.0);
        jacpR.assign(static_cast<size_t>(3 * model->nv), 0.0);
        jacpIk.assign(static_cast<size_t>(3 * model->nv), 0.0);
        dIk = mj->makeData(model);

        calibrateZeroSlipKinematics();
        running = true;
        resetPose(spawnPosYUp, spawnYawRad);
        return true;
    }

    void snapshotPose(float floorY, float lGroundY, float rGroundY) {
        prevPose = currPose;
        for (int i = 0; i < kNumBodies; ++i) {
            const int bid = bodyIds19[i];
            const double* p = data->xpos + 3 * bid;
            const double* q = data->xquat + 4 * bid;
            float pf[3] = {static_cast<float>(p[0]), static_cast<float>(p[1]), static_cast<float>(p[2])};
            float qf[4] = {static_cast<float>(q[0]), static_cast<float>(q[1]), static_cast<float>(q[2]), static_cast<float>(q[3])};
            currPose.pos[i] = mjToYUpPos(pf);
            currPose.rot[i] = mjToYUpQuat(qf);
        }
        currPose.floorY       = floorY;
        currPose.leftGroundY  = lGroundY;
        currPose.rightGroundY = rGroundY;
        currPose.valid        = true;
    }

    void resetPose(const glm::vec3& posYUp, float yawRad) {
        if (!running || !model || !data) return;
        mj->resetData(model, data);
        resetTolerance();

        phase = 0.26;
        targetYaw = static_cast<double>(yawRad);
        vSmooth = vSmoothX = vSmoothY = 0.0;
        aFwdSmooth = aLatSmooth = 0.0;
        rollSmooth = pitchInSmooth = slopeSmooth = 0.0;
        stepUpSmooth = stairDescSmooth = 0.0;
        vIntXY[0] = vIntXY[1] = 0.0;
        zIntErr = 0.0;
        lastTauVmc.fill(0.0);
        balanceIntegrity = 1.0;
        staggerTimer = 0;
        koRagdoll = false;
        koSettleSteps = 0;
        getupTuckSteps = 0;
        postGetupRamp = 0;
        getupCompleted = false;
        landingAbsorbT = 0;
        airDropSteps = 0;
        jumpCooldown = 0;
        simTime = 0.0;
        braceLSmooth = braceRSmooth = 0.0;
        lastExtFz = 0.0;
        getupActive = false;
        getupState = getupT = getupRiseT = getupFadeT = getupOkSteps = getupStuckT = getupUncrossT = downSteps = 0;
        getupRollDir = 1.0;

        BlendSample s0 = blend.sampleFull(0.0, phase);
        glm::vec3 spMj = yUpToMjPos(posYUp);
        data->qpos[0] = spMj.x;
        data->qpos[1] = spMj.y;
        data->qpos[2] = spMj.z + s0.rz;
        double cy = std::cos(0.5 * targetYaw), sy = std::sin(0.5 * targetYaw);
        double cp = std::cos(0.5 * s0.pitch),  sp = std::sin(0.5 * s0.pitch);
        data->qpos[3] = cy * cp;
        data->qpos[4] = -sy * sp;
        data->qpos[5] = cy * sp;
        data->qpos[6] = sy * cp;
        for (int j = 0; j < kNDof; ++j) data->qpos[jntQadr[j]] = s0.q[j];
        std::memset(data->qvel, 0, static_cast<size_t>(model->nv) * sizeof(mjtNum));
        for (int a = 0; a < model->nu; ++a) data->act[a] = 0.10;

        if (floorMid >= 0) {
            data->mocap_pos[3 * floorMid + 0] = spMj.x;
            data->mocap_pos[3 * floorMid + 1] = spMj.y;
            data->mocap_pos[3 * floorMid + 2] = spMj.z;
            data->mocap_quat[4 * floorMid + 0] = 1.0;
            data->mocap_quat[4 * floorMid + 1] = 0.0;
            data->mocap_quat[4 * floorMid + 2] = 0.0;
            data->mocap_quat[4 * floorMid + 3] = 0.0;
        }
        for (int wi = 0; wi < kNumWalls; ++wi) {
            int mid = wallMids[wi];
            if (mid >= 0) {
                data->mocap_pos[3 * mid + 0] = 0.0;
                data->mocap_pos[3 * mid + 1] = 0.0;
                data->mocap_pos[3 * mid + 2] = -50.0;
                data->mocap_quat[4 * mid + 0] = 1.0;
                data->mocap_quat[4 * mid + 1] = 0.0;
                data->mocap_quat[4 * mid + 2] = 0.0;
                data->mocap_quat[4 * mid + 3] = 0.0;
            }
        }
        for (int i = 0; i < kNDof; ++i) model->dof_damping[jntVadr[i]] = dTot[i];
        zGroundSmooth = spMj.z;
        rzPrev = data->qpos[2];
        vzPrev = 0.0;
        qPrev  = s0.q;
        qInertOff.fill(0.0);
        inertRem = 0.0;
        lastModeSig = 0;
        zrVBlend = 0.0;
        zrPhase  = 0.0;
        zrCmdVx  = 0.0;
        zrCmdVy  = 0.0;
        v3CmdAx  = 0.0;
        v3RzRef  = 0.94;
        v4PrevLOn = 1.0;
        v4PrevROn = 1.0;
        v3SkillMode = v3SkillStep = v3SkillCd = v3PostSlideGrace = v3PostJumpGrace = 0;
        v3SkillDur  = 42;
        zrPrevExClip = nullptr;
        zrQRefBlendT = 0;
        zrActFilt.fill(0.0);
        contactProfileMode = -1;
        setContactProfile(false);
        setSlideFriction(false);
        blend.sampleZeroRootRef(0.0, 0.0, zrQRef, zrQdRef, zrEeRef);
        stairUpW = 0.0;
        lastMusShare = 0.0;
        parkourMode.clear();
        parkourT = parkourDur = parkourCooldown = slideCooldown = jumpBufferT = slideBufferT = 0;
        parkourStartZ = parkourTargetZ = slideYaw = slideInitSpd = 0.0;
        wpStanceBlend = wpFireCooldown = wpRecoilTimer = wpRecoilPitch = wpPumpTimer = wpReloadTimer = 0.0;
        wpAimPitchSm = wpAimPitchVel = wpAimYawSm = wpAimYawVel = wpTurnLead = wpTurnLeadVel = 0.0;
        wpShotsFired = 0;
        wpDropped = false;
        if (lFootPadMid >= 0) {
            data->mocap_pos[3 * lFootPadMid + 0] = 0.0;
            data->mocap_pos[3 * lFootPadMid + 1] = 0.0;
            data->mocap_pos[3 * lFootPadMid + 2] = -50.0;
            data->mocap_quat[4 * lFootPadMid + 0] = 1.0;
            data->mocap_quat[4 * lFootPadMid + 1] = data->mocap_quat[4 * lFootPadMid + 2] = data->mocap_quat[4 * lFootPadMid + 3] = 0.0;
        }
        if (rFootPadMid >= 0) {
            data->mocap_pos[3 * rFootPadMid + 0] = 0.0;
            data->mocap_pos[3 * rFootPadMid + 1] = 0.0;
            data->mocap_pos[3 * rFootPadMid + 2] = -50.0;
            data->mocap_quat[4 * rFootPadMid + 0] = 1.0;
            data->mocap_quat[4 * rFootPadMid + 1] = data->mocap_quat[4 * rFootPadMid + 2] = data->mocap_quat[4 * rFootPadMid + 3] = 0.0;
        }

        mj->forward(model, data);
        snapshotPose(posYUp.y, posYUp.y, posYUp.y);
        prevPose = currPose;
        lastFloorY = posYUp.y;
        accumDt = 0.0f;
        pendingPushTimer = 0.0f;
        pendingKoHit = false;

        telemetry = Telemetry{};
        telemetry.connected = true;
        telemetry.balanceIntegrity = 1.0f;
        telemetry.phaseLabel = "BREATHING IDLE";
    }

    void syncWorldProxies(const TerrainSample& terrain, bool allowCloseWalls) {
        const double px = data->qpos[0];
        const double py = data->qpos[1];
        const double zFloor = safeFinite(static_cast<double>(terrain.groundY), 0.0);
        const double zL = safeFinite(static_cast<double>(terrain.leftFootY), zFloor);
        const double zR = safeFinite(static_cast<double>(terrain.rightFootY), zFloor);

        glm::vec3 fnMj = yUpToMjPos(terrain.floorNormal);
        double fn[3] = {safeFinite(fnMj.x, 0.0), safeFinite(fnMj.y, 0.0), safeFinite(fnMj.z, 1.0)};
        double fnLen = std::sqrt(fn[0] * fn[0] + fn[1] * fn[1] + fn[2] * fn[2]);
        if (!std::isfinite(fnLen) || fnLen < 0.2 || fn[2] / fnLen < 0.85) {
            fn[0] = 0.0; fn[1] = 0.0; fn[2] = 1.0;
        } else {
            fn[0] /= fnLen; fn[1] /= fnLen; fn[2] /= fnLen;
        }

        // Independent multi-height foot pads ONLY on horizontal stair treads (fn.z >= 0.992) & NEVER mid-jump!
        // Prevents an 8x8m floor proxy or foot-pad from teleporting upward through a trailing foot over hurdles/vaults!
        const bool jumpingNow = (v3SkillMode == 1) || (parkourMode == "jump") || (parkourMode == "hurdle") || (parkourMode == "vault");
        const bool onSmoothRamp = (fn[2] < 0.992);
        const bool multiStep = !onSmoothRamp && !jumpingNow &&
                               ((std::abs(zL - zR) > 0.025) || (std::abs(zL - zFloor) > 0.025) || (std::abs(zR - zFloor) > 0.025));
        const double zMain = (multiStep || jumpingNow) ? std::min({zFloor, zL, zR}) : zFloor;
        if (floorMid >= 0) {
            data->mocap_pos[3 * floorMid + 0] = px;
            data->mocap_pos[3 * floorMid + 1] = py;
            data->mocap_pos[3 * floorMid + 2] = zMain;
            quatFromZToVec(fn, data->mocap_quat + 4 * floorMid);
        }
        if (lFootPadMid >= 0 && rFootPadMid >= 0) {
            if (multiStep && allowCloseWalls) {
                const double* lf = data->xpos + 3 * lFootId;
                const double* rf = data->xpos + 3 * rFootId;
                // One-way sole guard: never teleport a solid stair pad upward through a planted foot!
                const double lSole = lf[2] - 0.042;
                const double rSole = rf[2] - 0.042;
                const double zLPad = (lSole < zL - 0.025) ? std::min(zL, lSole - 0.002) : zL;
                const double zRPad = (rSole < zR - 0.025) ? std::min(zR, rSole - 0.002) : zR;
                data->mocap_pos[3 * lFootPadMid + 0] = lf[0];
                data->mocap_pos[3 * lFootPadMid + 1] = lf[1];
                data->mocap_pos[3 * lFootPadMid + 2] = zLPad;
                data->mocap_pos[3 * rFootPadMid + 0] = rf[0];
                data->mocap_pos[3 * rFootPadMid + 1] = rf[1];
                data->mocap_pos[3 * rFootPadMid + 2] = zRPad;
            } else {
                data->mocap_pos[3 * lFootPadMid + 0] = 0.0;
                data->mocap_pos[3 * lFootPadMid + 1] = 0.0;
                data->mocap_pos[3 * lFootPadMid + 2] = -50.0;
                data->mocap_pos[3 * rFootPadMid + 0] = 0.0;
                data->mocap_pos[3 * rFootPadMid + 1] = 0.0;
                data->mocap_pos[3 * rFootPadMid + 2] = -50.0;
            }
            data->mocap_quat[4 * lFootPadMid + 0] = 1.0;
            data->mocap_quat[4 * lFootPadMid + 1] = data->mocap_quat[4 * lFootPadMid + 2] = data->mocap_quat[4 * lFootPadMid + 3] = 0.0;
            data->mocap_quat[4 * rFootPadMid + 0] = 1.0;
            data->mocap_quat[4 * rFootPadMid + 1] = data->mocap_quat[4 * rFootPadMid + 2] = data->mocap_quat[4 * rFootPadMid + 3] = 0.0;
        }

        const double minWallDist = allowCloseWalls ? 0.22 : 0.65;
        const int wc = std::clamp(terrain.wallCount, 0, kNumWalls);
        for (int wi = 0; wi < kNumWalls; ++wi) {
            int mid = wallMids[wi];
            if (mid < 0) continue;
            bool placed = false;
            if (wi < wc) {
                glm::vec3 wp = yUpToMjPos(terrain.walls[wi].point);
                glm::vec3 wn = yUpToMjPos(terrain.walls[wi].normal);
                double hNorm = std::hypot(wn.x, wn.y);
                double dist  = std::hypot(wp.x - px, wp.y - py);
                if (std::isfinite(wp.x) && std::isfinite(wp.y) && hNorm > 0.1 && dist >= minWallDist) {
                    double hn[3] = {wn.x / hNorm, wn.y / hNorm, 0.0};
                    data->mocap_pos[3 * mid + 0] = wp.x;
                    data->mocap_pos[3 * mid + 1] = wp.y;
                    data->mocap_pos[3 * mid + 2] = zFloor + 1.35;
                    quatFromXToVec(hn, data->mocap_quat + 4 * mid);
                    placed = true;
                }
            }
            if (!placed) {
                data->mocap_pos[3 * mid + 0] = 0.0;
                data->mocap_pos[3 * mid + 1] = 0.0;
                data->mocap_pos[3 * mid + 2] = -50.0;
                data->mocap_quat[4 * mid + 0] = 1.0;
                data->mocap_quat[4 * mid + 1] = 0.0;
                data->mocap_quat[4 * mid + 2] = 0.0;
                data->mocap_quat[4 * mid + 3] = 0.0;
            }
        }
    }

    double measureStanceSlipFwd(double yaw) const {
        const double cy = std::cos(yaw), sy = std::sin(yaw);
        double cf[6], cvel[6];
        double wSum = 0.0, vSum = 0.0;
        for (int ci = 0; ci < data->ncon; ++ci) {
            const mjContact& con = data->contact[ci];
            int g1 = con.geom1, g2 = con.geom2;
            int b1 = model->geom_bodyid[g1], b2 = model->geom_bodyid[g2];
            int fg = -1;
            if (isFootColGeom[g1] && (b2 == 0 || model->body_mocapid[b2] >= 0)) fg = g1;
            else if (isFootColGeom[g2] && (b1 == 0 || model->body_mocapid[b1] >= 0)) fg = g2;
            else continue;

            mj->contactForce(model, data, ci, cf);
            double fn = cf[0];
            if (fn < 60.0) continue;
            int bid = model->geom_bodyid[fg];
            mj->objectVelocity(model, data, mjOBJ_BODY, bid, cvel, 0);
            const double* xip = data->xipos + 3 * bid;
            double rx = con.pos[0] - xip[0], ry = con.pos[1] - xip[1], rz = con.pos[2] - xip[2];
            double vx = cvel[3] + (cvel[1] * rz - cvel[2] * ry);
            double vy = cvel[4] + (cvel[2] * rx - cvel[0] * rz);
            double vz = cvel[5] + (cvel[0] * ry - cvel[1] * rx);
            const double* nw = con.frame;
            double vn = vx * nw[0] + vy * nw[1] + vz * nw[2];
            double vtx = vx - vn * nw[0];
            double vty = vy - vn * nw[1];
            double vFwd = cy * vtx + sy * vty;
            wSum += fn;
            vSum += fn * vFwd;
        }
        return (wSum > 60.0) ? (vSum / wSum) : 0.0;
    }

    void detectObstacleTrip(double yaw, double& maxTripBack, double& maxBodyHit) const {
        const double cy = std::cos(yaw), sy = std::sin(yaw);
        maxTripBack = 0.0;
        maxBodyHit  = 0.0;
        double cf[6];
        for (int ci = 0; ci < data->ncon; ++ci) {
            const mjContact& con = data->contact[ci];
            int g1 = con.geom1, g2 = con.geom2;
            int cg = -1; double sgn = 1.0;
            if (isCharGeom[g1] && !isCharGeom[g2] && !isFloorGeom[g2]) { cg = g1; sgn = 1.0; }
            else if (isCharGeom[g2] && !isCharGeom[g1] && !isFloorGeom[g1]) { cg = g2; sgn = -1.0; }
            else continue;

            mj->contactForce(model, data, ci, cf);
            const double* fr = con.frame;
            double fw0 = (-sgn) * (fr[0] * cf[0] + fr[3] * cf[1] + fr[6] * cf[2]);
            double fw1 = (-sgn) * (fr[1] * cf[0] + fr[4] * cf[1] + fr[7] * cf[2]);
            double fFwd = cy * fw0 + sy * fw1;
            if (std::abs(fr[2]) < 0.55 && fFwd < -40.0) {
                if (isFootColGeom[cg]) maxTripBack = std::max(maxTripBack, -fFwd);
                else maxBodyHit = std::max(maxBodyHit, -fFwd);
            }
        }
    }

    void senseArmBraceTargets(double yaw, double& lReach, double& rReach) const {
        static constexpr mjtByte kObsGroup[6] = {0, 1, 0, 0, 0, 1};
        const double* pTh = data->xpos + 3 * thoraxId;
        double orig[3] = {pTh[0], pTh[1], pTh[2] + 0.06};
        lReach = 0.0;
        rReach = 0.0;
        static constexpr double kMaxR = 0.82;
        static constexpr struct { double off; int side; } kRays[5] = {
            {+0.44, 0}, {+0.18, 0}, {0.0, 2}, {-0.18, 1}, {-0.44, 1}
        };
        for (const auto& r : kRays) {
            double a = yaw + r.off;
            double vec[3] = {std::cos(a), std::sin(a), -0.10};
            double vl = std::sqrt(vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2]);
            vec[0] /= vl; vec[1] /= vl; vec[2] /= vl;
            int gid = -1;
            double dist = mj->ray(model, data, orig, vec, kObsGroup, 1, -1, &gid);
            if (dist > 0.08 && dist < kMaxR && gid >= 0) {
                double w = clampd((kMaxR - dist) / 0.56, 0.0, 1.0);
                if (r.side == 0 || r.side == 2) lReach = std::max(lReach, w);
                if (r.side == 1 || r.side == 2) rReach = std::max(rReach, w);
            }
        }
    }

    // ---------- 3-State Breakfall & Foot-Planted Floor Get-Up Machine ----------
    void updateGetupStateMachine(const double up0[3], const double v0[3], const double R0[9], double rz0, double yaw0) {
        bool isDown = (up0[2] < 0.56) || (rz0 < 0.42);
        double chestUp0 = R0[6]; // R0[2,0]
        double lF = data->sensordata[0] + data->sensordata[1] + data->sensordata[2];
        double rF = data->sensordata[4] + data->sensordata[5] + data->sensordata[6];
        const double* lf = data->xpos + 3 * lFootId;
        const double* rf = data->xpos + 3 * rFootId;
        const double* lt = data->xpos + 3 * lToesId;
        const double* rt = data->xpos + 3 * rToesId;
        double fmW[2] = {
            0.40 * (lf[0] + rf[0]) + 0.10 * (lt[0] + rt[0]),
            0.40 * (lf[1] + rf[1]) + 0.10 * (lt[1] + rt[1]),
        };
        const double* com = data->subtree_com + 3 * pelvisId;
        double cdist = std::hypot(com[0] - fmW[0], com[1] - fmW[1]);

        if (!getupActive) {
            if (isDown) {
                double linSpd = std::sqrt(v0[0] * v0[0] + v0[1] * v0[1] + v0[2] * v0[2]);
                double angSpd = std::sqrt(data->qvel[3] * data->qvel[3] + data->qvel[4] * data->qvel[4] + data->qvel[5] * data->qvel[5]);
                if (linSpd < 0.95 && angSpd < 2.8) ++downSteps;
                else downSteps = std::max(0, downSteps - 1);
                if (downSteps >= 12) {
                    getupActive = true;
                    getupState  = (chestUp0 > -0.30 && up0[2] < 0.60) ? 1 : 2;
                    getupT = getupRiseT = getupFadeT = getupOkSteps = getupStuckT = 0;
                }
            } else {
                downSteps = 0;
            }
            return;
        }

        if (getupUncrossT > 0) {
            --getupUncrossT;
            ++getupT;
            if (getupUncrossT == 0) { getupRiseT = 55; getupStuckT = 0; }
            return;
        }

        ++getupT;
        if (getupState == 1) {
            if (chestUp0 <= -0.35 || (up0[2] >= 0.65 && (lF + rF) > 100.0)) {
                getupState = 2; getupRiseT = 0; getupStuckT = 0;
            } else if (getupT % 55 == 54) {
                getupRollDir = -getupRollDir;
            }
        } else if (getupState == 2) {
            if (up0[2] < 0.20 && chestUp0 > -0.10 && getupRiseT < 15) {
                getupState = 1; getupRiseT = 0; getupStuckT = 0;
                return;
            }
            double s = clampd(static_cast<double>(getupRiseT) / 60.0, 0.0, 1.0);
            double zTgt = 0.44 + 0.50 * s;
            if (up0[2] > 0.78 && rz0 >= (zTgt - 0.16) && (lF + rF) > 120.0) {
                getupRiseT = std::min(65, getupRiseT + 1);
            } else if (up0[2] < 0.55) {
                getupRiseT = std::max(0, getupRiseT - 2);
            }
            bool kneesOk = std::max(data->qpos[jntQadr[28]], data->qpos[jntQadr[35]]) < 0.72;
            double cy0 = std::cos(yaw0), sy0 = std::sin(yaw0);
            double dft0 = lf[0] - rf[0], dft1 = lf[1] - rf[1];
            double dxFt = std::abs(cy0 * dft0 + sy0 * dft1);
            double dyFt = -sy0 * dft0 + cy0 * dft1;
            bool stanceOk = (dyFt >= 0.02) && (dxFt <= 0.36);
            bool feetCrossed = (dyFt < -0.02) || (dxFt > 0.44);
            bool feetOk = ((lF + rF) > 260.0) && cdist < 0.14 && (stanceOk || getupT > 200);
            if (getupRiseT >= 48 && up0[2] > 0.91 && rz0 > 0.86 && kneesOk && feetOk && std::hypot(v0[0], v0[1]) < 0.35) {
                getupState = 3; getupFadeT = 0; getupOkSteps = 0; getupStuckT = 0;
            } else if (getupRiseT >= 48 && getupT < 200 && up0[2] > 0.88 && rz0 > 0.68 &&
                       (feetCrossed || (data->qpos[jntQadr[26]] < -0.22 && data->qpos[jntQadr[33]] < -0.22)))
            {
                ++getupStuckT;
                if (getupStuckT >= 18) {
                    const double* px2 = data->xpos + 3 * pelvisId;
                    double dl = std::hypot(lf[0] - px2[0], lf[1] - px2[1]);
                    double dr = std::hypot(rf[0] - px2[0], rf[1] - px2[1]);
                    getupUncrossSide = (dxFt > 0.32) ? (dl >= dr ? 0 : 1) : (lF <= rF ? 0 : 1);
                    getupUncrossT = 18;
                    getupStuckT = 0;
                }
            } else {
                getupStuckT = 0;
            }
        } else {
            ++getupFadeT;
            if (up0[2] < 0.78 || rz0 < 0.72) {
                getupState = 2; getupRiseT = 35; getupFadeT = 0; getupOkSteps = 0;
            } else if (getupFadeT >= 25 && up0[2] > 0.90 && rz0 > 0.85 && cdist < 0.16 && std::hypot(v0[0], v0[1]) < 0.65) {
                ++getupOkSteps;
                if (getupOkSteps >= 4) {
                    getupActive = false;
                    getupState = getupT = getupRiseT = getupFadeT = downSteps = getupOkSteps = getupStuckT = getupUncrossT = 0;
                }
            } else {
                getupOkSteps = 0;
            }
        }
    }

    void computeGetupTargets(
        std::array<double, kNDof>& qTgt,
        std::array<double, kNDof>& kpEff,
        std::array<double, kNDof>& kdEff,
        double cy, double sy,
        const double vLoc[3], const double wLoc[3],
        double pitchCur, double rollCur) const
    {
        qTgt.fill(0.0);
        if (getupState == 1) {
            double rs = getupRollDir;
            qTgt[0] = 0.25; qTgt[1] = 0.35 * rs; qTgt[2] = 0.72 * rs; qTgt[5] = 0.65 * rs;
            qTgt[11] = qTgt[18] = -0.85;
            qTgt[12] = qTgt[19] = 0.08;
            qTgt[14] = qTgt[21] = -1.25;
            if (rs > 0.0) { qTgt[25] = -1.30; qTgt[28] = 1.65; qTgt[32] = -0.25; qTgt[35] = 0.25; }
            else          { qTgt[32] = -1.30; qTgt[35] = 1.65; qTgt[25] = -0.25; qTgt[28] = 0.25; }
            kpEff.fill(240.0);
            kdEff.fill(24.0);
            return;
        }
        std::array<double, kNDof> qReady{};
        getIdleReadyPose(qReady);
        if (getupState == 2) {
            double s = clampd(static_cast<double>(getupRiseT) / 60.0, 0.0, 1.0);
            std::array<double, kNDof> qSq{};
            qSq[0] = 0.22; qSq[3] = 0.06;
            qSq[11] = qSq[18] = -0.65; qSq[12] = qSq[19] = 0.16; qSq[14] = qSq[21] = -0.60;
            qSq[25] = qSq[32] = -0.82; qSq[26] = qSq[33] = 0.10;
            qSq[28] = qSq[35] =  1.62; qSq[29] = qSq[36] = -0.72;
            for (int i = 0; i < kNDof; ++i) qTgt[i] = (1.0 - s) * qSq[i] + s * qReady[i];
            qTgt[26] = std::max(qTgt[26], 0.04);
            qTgt[33] = std::max(qTgt[33], 0.04);
            static constexpr int kLegs[] = {0, 1, 3, 25, 26, 28, 29, 32, 33, 35, 36};
            for (int li : kLegs) {
                kpEff[li] = (1.0 - s) * 340.0 + s * envKp[li];
                kdEff[li] = (1.0 - s) *  30.0 + s * envKd[li];
            }
            if (getupUncrossT > 0) {
                bool lift = (getupUncrossT > 9);
                if (getupUncrossSide == 0) {
                    double hPl = clampd(data->qpos[jntQadr[32]], -0.26, 0.02);
                    qTgt[25] = lift ? -0.85 : hPl; qTgt[26] = lift ? 0.24 : 0.10;
                    qTgt[28] = lift ?  1.35 : 0.25; qTgt[29] = lift ? -0.30 : -0.15;
                    qTgt[32] = -0.18; qTgt[33] = 0.08; qTgt[35] = 0.28; qTgt[36] = -0.16;
                } else {
                    double hPl = clampd(data->qpos[jntQadr[25]], -0.26, 0.02);
                    qTgt[32] = lift ? -0.85 : hPl; qTgt[33] = lift ? 0.24 : 0.10;
                    qTgt[35] = lift ?  1.35 : 0.25; qTgt[36] = lift ? -0.30 : -0.15;
                    qTgt[25] = -0.18; qTgt[26] = 0.08; qTgt[28] = 0.28; qTgt[29] = -0.16;
                }
                for (int li : {25, 26, 28, 29, 32, 33, 35, 36}) kpEff[li] = 420.0;
            }
            return;
        }
        // State 3: fade & balance settle
        qTgt = qReady;
        qTgt[0] = -0.05; qTgt[3] = -0.02;
        for (int i = 0; i < 6; ++i) { kpEff[i] = 360.0; kdEff[i] = 32.0; }
        double fade = clampd(1.0 - static_cast<double>(getupFadeT) / 25.0, 0.0, 1.0);
        double scale = clampd(1.0 - 0.70 * fade, 0.30, 1.0);
        const double* com = data->subtree_com + 3 * pelvisId;
        const double* lf = data->xpos + 3 * lFootId;
        const double* rf = data->xpos + 3 * rFootId;
        const double* lt = data->xpos + 3 * lToesId;
        const double* rt = data->xpos + 3 * rToesId;
        double fm0 = 0.40 * (lf[0] + rf[0]) + 0.10 * (lt[0] + rt[0]);
        double fm1 = 0.40 * (lf[1] + rf[1]) + 0.10 * (lt[1] + rt[1]);
        double dxErr = cy * (com[0] - fm0) + sy * (com[1] - fm1);
        double dyErr = -sy * (com[0] - fm0) + cy * (com[1] - fm1);
        double ankFb = clampd(2.4 * dxErr + 0.65 * vLoc[0], -0.32, 0.32) * scale;
        double hipFb = clampd(0.85 * pitchCur + 0.16 * wLoc[1] + 1.1 * dxErr + 0.30 * vLoc[0], -0.38, 0.38) * scale;
        double latFb = clampd(1.4 * rollCur + 0.22 * wLoc[0] + 1.8 * dyErr + 0.35 * vLoc[1], -0.30, 0.30) * scale;
        qTgt[29] += ankFb; qTgt[36] += ankFb;
        qTgt[25] += hipFb; qTgt[32] += hipFb;
        qTgt[26] += latFb; qTgt[33] -= latFb;
        double invFb = clampd(0.9 * rollCur + 0.12 * wLoc[0], -0.25, 0.25) * scale;
        qTgt[30] += invFb; qTgt[37] -= invFb;
        qTgt[1]  -= clampd(0.8 * rollCur + 0.10 * wLoc[0], -0.25, 0.25) * scale;
    }

    bool computeGetupAssist(double upLocZ, double rzPre, const double Rpre[9], double thF[6], double pvF[6]) const {
        std::memset(thF, 0, 6 * sizeof(double));
        std::memset(pvF, 0, 6 * sizeof(double));
        if (!getupActive) return false;

        const double* Rth = data->xmat + 9 * thoraxId;
        // cross(col2, +Z) = (col2_y, -col2_x, 0)
        double errTh[3] = { Rth[5], -Rth[2], 0.0 };
        double errPv[3] = { Rpre[5], -Rpre[2], 0.0 };
        const double* lf = data->xpos + 3 * lFootId;
        const double* rf = data->xpos + 3 * rFootId;
        const double* lt = data->xpos + 3 * lToesId;
        const double* rt = data->xpos + 3 * rToesId;
        double fmW[2] = {
            0.40 * (lf[0] + rf[0]) + 0.10 * (lt[0] + rt[0]),
            0.40 * (lf[1] + rf[1]) + 0.10 * (lt[1] + rt[1]),
        };
        double lF = data->sensordata[0] + data->sensordata[1] + data->sensordata[2];
        double rF = data->sensordata[4] + data->sensordata[5] + data->sensordata[6];
        double footG = clampd((lF + rF) / 220.0, 0.0, 1.0);
        const double* com = data->subtree_com + 3 * pelvisId;

        if (getupState == 1) {
            thF[0] = -70.0 * data->qvel[0]; thF[1] = -70.0 * data->qvel[1];
            pvF[0] = -70.0 * data->qvel[0]; pvF[1] = -70.0 * data->qvel[1];
            double ax[3] = {Rpre[2], Rpre[5], Rpre[8]};
            for (int k = 0; k < 3; ++k) {
                thF[3 + k] = clampd(140.0 * getupRollDir * ax[k] - 32.0 * data->qvel[3 + k], -155.0, 155.0);
                pvF[3 + k] = clampd(120.0 * getupRollDir * ax[k] - 30.0 * data->qvel[3 + k], -135.0, 135.0);
            }
            return true;
        }
        if (getupState == 2) {
            double upGate = clampd((upLocZ - 0.25) / 0.50, 0.0, 1.0);
            double s = clampd(static_cast<double>(getupRiseT) / 60.0, 0.0, 1.0);
            double zTgt = 0.44 + 0.47 * s;
            double fz = clampd(1400.0 * (zTgt - rzPre) - 260.0 * data->qvel[2], -40.0, 460.0) * upGate;
            double c0 = clampd(fmW[0] - com[0], -0.35, 0.35) * footG;
            double c1 = clampd(fmW[1] - com[1], -0.35, 0.35) * footG;
            thF[0] = 520.0 * c0 - 110.0 * data->qvel[0];
            thF[1] = 520.0 * c1 - 110.0 * data->qvel[1];
            thF[2] = std::max(0.0, 0.50 * fz);
            pvF[0] = 460.0 * c0 - 110.0 * data->qvel[0];
            pvF[1] = 460.0 * c1 - 110.0 * data->qvel[1];
            pvF[2] = std::max(0.0, 0.50 * fz);
            for (int k = 0; k < 3; ++k) {
                thF[3 + k] = clampd(240.0 * errTh[k] - 55.0 * data->qvel[3 + k], -240.0, 240.0);
                pvF[3 + k] = clampd(220.0 * errPv[k] - 52.0 * data->qvel[3 + k], -220.0, 220.0);
            }
            if (getupUncrossT > 0) {
                int stId = (getupUncrossSide == 0) ? rFootId : lFootId;
                double cu0 = clampd(data->xpos[3 * stId + 0] - com[0], -0.30, 0.30);
                double cu1 = clampd(data->xpos[3 * stId + 1] - com[1], -0.30, 0.30);
                double fzu = clampd(2000.0 * (0.94 - rzPre) - 260.0 * data->qvel[2], 0.0, 620.0);
                thF[0] = 480.0 * cu0 - 110.0 * data->qvel[0]; thF[1] = 480.0 * cu1 - 110.0 * data->qvel[1]; thF[2] = 0.50 * fzu;
                pvF[0] = 420.0 * cu0 - 110.0 * data->qvel[0]; pvF[1] = 420.0 * cu1 - 110.0 * data->qvel[1]; pvF[2] = 0.50 * fzu;
                for (int k = 0; k < 3; ++k) {
                    thF[3 + k] = clampd(260.0 * errTh[k] - 55.0 * data->qvel[3 + k], -260.0, 260.0);
                    pvF[3 + k] = clampd(240.0 * errPv[k] - 52.0 * data->qvel[3 + k], -240.0, 240.0);
                }
            }
            return true;
        }
        double fade = clampd(1.0 - static_cast<double>(getupFadeT) / 25.0, 0.0, 1.0);
        if (fade <= 0.01) return false;
        double fz = clampd(1200.0 * (0.932 - rzPre) - 200.0 * data->qvel[2], -40.0, 320.0) * fade;
        double c0 = clampd(fmW[0] - com[0], -0.20, 0.20) * footG;
        double c1 = clampd(fmW[1] - com[1], -0.20, 0.20) * footG;
        thF[0] = (320.0 * c0 - 85.0 * data->qvel[0]) * fade;
        thF[1] = (320.0 * c1 - 85.0 * data->qvel[1]) * fade;
        thF[2] = std::max(0.0, 0.50 * fz);
        pvF[0] = (280.0 * c0 - 85.0 * data->qvel[0]) * fade;
        pvF[1] = (280.0 * c1 - 85.0 * data->qvel[1]) * fade;
        pvF[2] = std::max(0.0, 0.50 * fz);
        for (int k = 0; k < 3; ++k) {
            thF[3 + k] = clampd(140.0 * errTh[k] - 38.0 * data->qvel[3 + k], -140.0, 140.0) * fade;
            pvF[3 + k] = clampd(130.0 * errPv[k] - 36.0 * data->qvel[3 + k], -130.0, 130.0) * fade;
        }
        return true;
    }

    // ---------- Single 50 Hz Control Step (10 x 500 Hz MuJoCo Substeps) ----------
    bool stepOnce(const MotionCommand& cmd, const TerrainSample& terrain) {
        if (!running || !model || !data) return false;
        const auto t0 = std::chrono::steady_clock::now();

        lastFloorY = terrain.groundY;
        syncWorldProxies(terrain, !koRagdoll && !getupActive);
        mj->forward(model, data);

        if (jumpCooldown > 0) --jumpCooldown;
        if (slideCooldown > 0) --slideCooldown;
        if (jumpBufferT > 0) --jumpBufferT;
        if (slideBufferT > 0) --slideBufferT;
        if (cmd.jumpPressed)  jumpBufferT  = 16; // 0.32s AAA takeoff-foot-synced jump input buffer
        if (cmd.slidePressed) slideBufferT = 12; // 0.24s AAA foot-planted slide input buffer
        const bool unarmedOk     = (cmd.weapon.weaponType == WeaponType::None || cmd.weapon.stance == WeaponStance::None || wpDropped);
        const bool useV4ZeroRoot = cmd.useZeroRootPolicy && v4Actor.ready && v4Actor.isV4() && unarmedOk;
        const bool useV3ZeroRoot = !useV4ZeroRoot && cmd.useZeroRootPolicy && v3Actor.ready && v3Actor.isV3() && unarmedOk;
        const bool useModernZr   = useV4ZeroRoot || useV3ZeroRoot;
        if (cmd.useZeroRootPolicy && !useModernZr && jumpBufferT > 0 && jumpCooldown == 0 && !koRagdoll && !getupActive) {
            double grfTot = (data->sensordata[0] + data->sensordata[1] + data->sensordata[2])
                          + (data->sensordata[4] + data->sensordata[5] + data->sensordata[6]);
            if (grfTot > 120.0) {
                data->qvel[2] = std::max(data->qvel[2], 3.35);
                airDropSteps = 4;
                jumpCooldown = 30;
                jumpBufferT = 0;
            }
        }

        // Resolve queued impulse
        int pushBody = thoraxId;
        double pushF[3] = {0.0, 0.0, 0.0};
        bool isKoHit = false;
        if (pendingPushTimer > 0.0f) {
            pendingPushTimer = std::max(0.0f, pendingPushTimer - 0.02f);
            pushBody = bodyIds19[std::clamp(pendingPushBody, 0, kNumBodies - 1)];
            glm::vec3 pfMj = yUpToMjPos(pendingPushForce);
            pushF[0] = pfMj.x; pushF[1] = pfMj.y; pushF[2] = pfMj.z;
            if (pendingKoHit) {
                isKoHit = true;
                pendingKoHit = false;
            }
        }
        const double pushMag = std::sqrt(pushF[0] * pushF[0] + pushF[1] * pushF[1] + pushF[2] * pushF[2]);
        const bool allowKo   = cmd.allowKo;
        double vTgt  = clampd(safeFinite(static_cast<double>(cmd.forwardSpeedMps), 0.0), -2.0, 4.6);
        double vyTgt = clampd(safeFinite(static_cast<double>(cmd.lateralSpeedMps), 0.0), -1.8, 1.8);
        double wzTgt = clampd(safeFinite(static_cast<double>(cmd.yawRateRadSec),   0.0), -3.2, 3.2);

        const char* pushLbl = isKoHit ? "KNOCKDOWN IMPACT" : (pushMag > 120.0 ? "SHOVE STAGGER" : "");
        double vMag = std::hypot(vTgt, vyTgt);
        const char* baseLbl = "NATURAL WALK";
        if (vMag < 0.08) baseLbl = (std::abs(wzTgt) > 0.28) ? "PIVOT TURN" : "BREATHING IDLE";
        else if (std::abs(vyTgt) > 0.55 * vMag) baseLbl = (vyTgt > 0.0) ? "STRAFE LEFT" : "STRAFE RIGHT";
        else if (vTgt < -0.10) baseLbl = "ATHLETIC BACKPEDAL";
        else if (vTgt < 1.75)  baseLbl = "NATURAL WALK";
        else if (vTgt < 3.10)  baseLbl = "ATHLETIC JOG";
        else baseLbl = "FULL SPRINT";

        simTime += 0.02;

        double Rcur[9];
        quatToRotMat(data->qpos + 3, Rcur);
        double upCur[3] = {Rcur[2], Rcur[5], Rcur[8]};
        double pposCur[3] = {data->qpos[0], data->qpos[1], data->qpos[2]};
        double pzCur = pposCur[2];
        double vCur[3] = {data->qvel[0], data->qvel[1], data->qvel[2]};
        double wCurW[3] = {
            Rcur[0] * data->qvel[3] + Rcur[1] * data->qvel[4] + Rcur[2] * data->qvel[5],
            Rcur[3] * data->qvel[3] + Rcur[4] * data->qvel[4] + Rcur[5] * data->qvel[5],
            Rcur[6] * data->qvel[3] + Rcur[7] * data->qvel[4] + Rcur[8] * data->qvel[5],
        };
        double yawCur = std::atan2(Rcur[3], Rcur[0]);
        double cyC = std::cos(yawCur), syC = std::sin(yawCur);
        double vLocX = cyC * vCur[0] + syC * vCur[1];
        double vLocY = -syC * vCur[0] + cyC * vCur[1];
        double pitchCur = std::atan2(cyC * upCur[0] + syC * upCur[1], upCur[2]);
        double rollCur  = std::atan2(-syC * upCur[0] + cyC * upCur[1], upCur[2]);

        // 6-point terrain perception (host TerrainSample) — NaN-safe + cliff-edge phantom-slope filter!
        double zP    = safeFinite(static_cast<double>(terrain.groundY), 0.0);
        double zL    = safeFinite(static_cast<double>(terrain.leftFootY), zP);
        double zR    = safeFinite(static_cast<double>(terrain.rightFootY), zP);
        double zNear = safeFinite(static_cast<double>(terrain.aheadNearY), zP);
        double zFar  = safeFinite(static_cast<double>(terrain.aheadFarY), zNear);
        double zBack = safeFinite(static_cast<double>(terrain.backY), zP);
        double zClose = 0.5 * (zP + zNear);

        double lFPre = data->sensordata[0] + data->sensordata[1] + data->sensordata[2];
        double rFPre = data->sensordata[4] + data->sensordata[5] + data->sensordata[6];
        double zFeetGrf = ((lFPre + rFPre) > 60.0) ? ((lFPre * zL + rFPre * zR) / (lFPre + rFPre)) : (0.5 * (zL + zR));
        double zGBase = std::max(zP, std::min(zL, zR));
        double slope  = (std::abs(zNear - zP) < 0.28 && std::abs(zP - zBack) < 0.28 && std::abs(zNear - zBack) < 0.45)
                        ? clampd(std::atan2(zNear - zBack, 0.80), -0.35, 0.35)
                        : 0.0;

        double stepUp = 0.0, stairDesc = 0.0;
        bool onStairsUp = false, onStairsDown = false;
        const bool onSmoothRamp = (std::abs(terrain.floorNormal.y) < 0.992f);
        double dhClose = zClose - zGBase, dhNear = zNear - zGBase, dhFar = zFar - zGBase;
        double feetStepDiff = std::abs(zL - zR);
        bool isFlatShelf = !onSmoothRamp && (std::abs(zFar - zNear) < 0.045);
        bool trailingLower = (std::min(zL, zR) < std::max({zL, zR, zP}) - 0.08) && (zClose >= std::max({zL, zR, zP}) - 0.04);
        bool isStairFlight = !onSmoothRamp && (
                             (0.08 <= dhClose && dhClose <= 0.36 && zNear >= zClose - 0.02) ||
                             (0.08 <= dhNear  && dhNear  <= 0.38 && zFar >= zNear + 0.05 && dhFar <= 0.72) ||
                             trailingLower);
        if (isFlatShelf && 0.09 <= dhNear && dhNear <= 0.36) { stepUp = dhNear; onStairsUp = true; }
        else if (isFlatShelf && 0.09 <= dhFar && dhFar <= 0.36 && dhNear > 0.04) { stepUp = 0.85 * dhFar; onStairsUp = true; }
        else if (isStairFlight) {
            double riser = (0.08 <= dhClose && dhClose <= 0.34) ? dhClose : std::min(std::max({dhNear, feetStepDiff, 0.17}), 0.28);
            stepUp = clampd(riser, 0.12, 0.32);
            onStairsUp = true;
        }
        if (!onSmoothRamp &&
            ((zClose < zGBase - 0.08 && zNear < zClose - 0.02 && zClose > zGBase - 0.38) ||
             (zNear < zP - 0.09 && zFar < zNear - 0.05 && zNear > zP - 0.40) ||
             (feetStepDiff >= 0.09 && zClose < std::max(zL, zR) - 0.08 && zClose > std::max(zL, zR) - 0.42)))
        {
            stairDesc = clampd(std::max({zGBase - zClose, zP - zNear, 0.14}), 0.0, 0.32);
            onStairsDown = true;
        }
        if (onStairsUp) {
            zGBase = std::max(zP, 0.5 * (zL + zR));
            slope  = clampd(slope * 0.20, -0.06, 0.08);
        } else if (onStairsDown) {
            zGBase = (feetStepDiff > 0.06) ? std::min(zP, 0.5 * (zL + zR)) : zFeetGrf;
            slope  = clampd(slope * 0.20, -0.08, 0.06);
        } else if (slope > 0.04) {
            zGBase = std::max(zP, 0.5 * (zL + zR));
        }

        // Classify Multi-Height Parkour obstacles ahead (100% parity with Python!)
        std::string pkObs;
        double pkH = 0.0;
        double peakNear = std::max(dhClose, dhNear);
        if (0.38 <= peakNear && peakNear <= 0.68 && dhFar < 0.22) {
            pkObs = "hurdle"; pkH = peakNear;
        } else if (0.68 < peakNear && peakNear <= 1.04 && dhFar < 0.25) {
            pkObs = "vault"; pkH = peakNear;
        } else if (0.70 <= peakNear && peakNear <= 1.38 && dhFar > 0.68) {
            pkObs = "mantle"; pkH = std::max(peakNear, dhFar);
        } else if (dhNear < -0.42 && dhFar < -0.42) {
            pkObs = "gap"; pkH = std::max(0.0, zGBase - zNear);
        }
        double dropH = (onStairsUp || onStairsDown) ? 0.0 : std::max(0.0, pzCur - zP - 0.96);

        double tripF = 0.0, bodyHitF = 0.0;
        detectObstacleTrip(yawCur, tripF, bodyHitF);

        // KO / ragdoll / floor get-up state transitions
        if (isKoHit && allowKo) {
            koRagdoll = true; koSettleSteps = 0; getupTuckSteps = 0; getupCompleted = false;
            getupActive = false; getupState = 0;
            balanceIntegrity = 0.0; staggerTimer = 0;
            vSmooth = vSmoothX = vSmoothY = aFwdSmooth = aLatSmooth = pitchInSmooth = rollSmooth = 0.0;
            vIntXY[0] = vIntXY[1] = 0.0; zIntErr = 0.0; landingAbsorbT = 0; airDropSteps = 0;
        } else if (allowKo && !koRagdoll && !getupActive && !getupCompleted &&
                   parkourMode != "slide" && parkourMode != "jump" && parkourMode != "hurdle" && parkourMode != "vault" &&
                   slideCooldown <= 18 && landingAbsorbT == 0 && parkourCooldown <= 4) {
            const bool v3SlideSafe = useModernZr && (v3SkillMode == 2 || v3PostSlideGrace > 0);
            const bool v3JumpSafe  = useModernZr && (v3SkillMode == 1 || v3PostJumpGrace > 0);
            const double headZRel  = (headId >= 0) ? (data->xpos[3 * headId + 2] - zP) : 1.0;
            bool trippedKo = v3SlideSafe
                ? (headZRel < 0.24 || upCur[2] < -0.15)
                : (v3JumpSafe ? (upCur[2] < 0.24 || (pzCur - zP) < 0.36)
                              : (upCur[2] < 0.56 || (pzCur - zP) < ((landingAbsorbT > 0) ? 0.36 : 0.50)));
            if (trippedKo) {
                koRagdoll = true; koSettleSteps = 0; getupTuckSteps = 0;
                balanceIntegrity = 0.0; staggerTimer = 0;
                vSmooth = aFwdSmooth = pitchInSmooth = rollSmooth = 0.0;
                v3SkillMode = v3SkillStep = v3PostSlideGrace = v3PostJumpGrace = 0;
                vIntXY[0] = vIntXY[1] = 0.0; zIntErr = 0.0; landingAbsorbT = 0; airDropSteps = 0;
            }
        }

        if (koRagdoll && !getupActive) {
            double linSpd = std::sqrt(vCur[0] * vCur[0] + vCur[1] * vCur[1] + vCur[2] * vCur[2]);
            double angSpd = std::sqrt(wCurW[0] * wCurW[0] + wCurW[1] * wCurW[1] + wCurW[2] * wCurW[2]);
            if (pushMag < 10.0 && (upCur[2] < 0.60 || (pzCur - zP) < 0.45) && linSpd < 0.75 && angSpd < 2.2) {
                ++koSettleSteps;
            } else {
                koSettleSteps = std::max(0, koSettleSteps - 1);
            }
            if (koSettleSteps >= 16) {
                downSteps = 15;
                updateGetupStateMachine(upCur, vCur, Rcur, pzCur - zP, yawCur);
                if (getupActive) {
                    if (Rcur[6] > -0.45) getupState = 1;
                    koRagdoll = false; getupTuckSteps = 0; staggerTimer = 0;
                    resetTolerance();
                    for (int i = 0; i < kNDof; ++i) model->dof_damping[jntVadr[i]] = baseDofDamping[i] + envKd[i];
                }
            }
        } else if (getupActive) {
            updateGetupStateMachine(upCur, vCur, Rcur, pzCur - zP, yawCur);
            if (!getupActive) {
                getupCompleted = true; postGetupRamp = cmd.useZeroRootPolicy ? 44 : 28; getupTuckSteps = 0;
                targetYaw = yawCur;
                vSmooth = vSmoothX = vSmoothY = aFwdSmooth = aLatSmooth = pitchInSmooth = rollSmooth = 0.0;
                staggerTimer = landingAbsorbT = airDropSteps = 0;
                stepUpSmooth = 0.0; slopeSmooth = slope; zGroundSmooth = zGBase;
                phase = 0.26; vIntXY[0] = vIntXY[1] = 0.0; zIntErr = 0.0;
                resetTolerance();
                balanceIntegrity = 0.96;
                for (int i = 0; i < kNDof; ++i) {
                    model->dof_damping[jntVadr[i]] = dTot[i];
                    qPrev[i] = data->qpos[jntQadr[i]];
                }
                qInertOff.fill(0.0);
                inertRem = 0.0;
                lastModeSig = 0;
                stairUpW = 0.0;
                rzPrev = std::max(pzCur, zGBase + 0.90);
                vzPrev = 0.0;
                zrVBlend = 0.0;
                zrPhase  = 0.0;
                zrCmdVx  = 0.0;
                zrCmdVy  = 0.0;
                v3CmdAx  = 0.0;
                v3RzRef  = 0.94;
                v3SkillMode = v3SkillStep = v3SkillCd = v3PostSlideGrace = 0;
                v3SkillDur = 42;
                zrPrevExClip = nullptr;
                zrQRefBlendT = 0;
                zrActFilt.fill(0.0);
                blend.sampleZeroRootRef(0.0, 0.0, zrQRef, zrQdRef, zrEeRef);
            }
        }

        constexpr int kNSub = 10;
        std::string phaseLbl = baseLbl;

        auto fillImpairment = [&](double fracScale, double impairM[kNMus], double impairJ[kNDof]) {
            for (int a = 0; a < kNMus; ++a) {
                auto [bA, bB] = actBodyIdx[a];
                impairM[a] = (fractured[bA] || fractured[bB]) ? fracScale : 1.0;
            }
            for (int j = 0; j < kNDof; ++j) {
                impairJ[j] = fractured[jntBodyMonIdx[j]] ? fracScale : 1.0;
            }
        };

        auto finishStep = [&](const std::string& lbl) {
            std::memset(data->qfrc_applied, 0, static_cast<size_t>(model->nv) * sizeof(mjtNum));
            std::memset(data->xfrc_applied, 0, static_cast<size_t>(6 * model->nbody) * sizeof(mjtNum));
            snapshotPose(terrain.groundY, terrain.leftFootY, terrain.rightFootY);
            double lGrf = data->sensordata[0] + data->sensordata[1] + data->sensordata[2];
            double rGrf = data->sensordata[4] + data->sensordata[5] + data->sensordata[6];
            telemetry.connected        = true;
            telemetry.isKo             = koRagdoll;
            telemetry.isGetup          = getupActive;
            telemetry.getupDone        = getupCompleted;
            telemetry.simTime          = static_cast<float>(simTime);
            telemetry.speed            = static_cast<float>(std::hypot(data->qvel[0], data->qvel[1]));
            telemetry.balanceIntegrity = static_cast<float>(balanceIntegrity);
            telemetry.peakStress       = static_cast<float>(peakStressEver);
            telemetry.fractureCount    = fractureCount();
            telemetry.leftFootGrfN     = static_cast<float>(lGrf);
            telemetry.rightFootGrfN    = static_cast<float>(rGrf);
            telemetry.totalGrfN        = static_cast<float>(lGrf + rGrf);
            telemetry.braceL            = static_cast<float>(braceLSmooth);
            telemetry.braceR            = static_cast<float>(braceRSmooth);
            telemetry.muscleTorqueShare = static_cast<float>(lastMusShare);
            telemetry.weaponShotsFired  = wpShotsFired;
            telemetry.weaponDropped     = wpDropped;
            telemetry.isSliding         = (parkourMode == "slide");
            telemetry.parkourMode       = parkourMode;
            telemetry.phaseLabel        = lbl;
            const auto t1 = std::chrono::steady_clock::now();
            lastStepMsVal = std::chrono::duration<double, std::milli>(t1 - t0).count();
        };

        // ---- BRANCH 1: Pure 0%-Balance Active Ragdoll Collapse ----
        if (koRagdoll) {
            setContactProfile(false);
        setSlideFriction(false);
            if (cmd.weapon.weaponType != WeaponType::None) wpDropped = true;
            phaseLbl = (pushMag > 10.0) ? pushLbl : "ACTIVE RAGDOLL IMPACT";
            balanceIntegrity = 0.0;
            std::array<double, kNDof> qBrace{};
            for (int j = 0; j < kNDof; ++j) qBrace[j] = data->qpos[jntQadr[j]];
            if (vLocX < -0.25) {
                qBrace[0] = 0.30; qBrace[3] = 0.24; qBrace[6] = 0.42;
                qBrace[11] = qBrace[18] = 0.45; qBrace[12] = qBrace[19] = 0.58; qBrace[14] = qBrace[21] = -0.82;
            } else if (vLocX > 0.25) {
                qBrace[0] = 0.18; qBrace[3] = 0.12; qBrace[6] = -0.25;
                qBrace[11] = qBrace[18] = -1.18; qBrace[12] = qBrace[19] = 0.28; qBrace[14] = qBrace[21] = -0.68;
            } else {
                qBrace[0] = 0.22; qBrace[3] = 0.16;
                qBrace[11] = qBrace[18] = -0.75;
                qBrace[12] = (vLocY > 0.0) ? 0.85 : 0.30;
                qBrace[19] = (vLocY < 0.0) ? 0.85 : 0.30;
                qBrace[14] = qBrace[21] = -0.85;
            }
            qBrace[25] = qBrace[32] = -0.35;
            qBrace[28] = qBrace[35] =  0.65;

            double qNow[kNDof], qdNow[kNDof], tauM[kNDof], ctrl76[kNMus], impairM[kNMus], impairJ[kNDof];
            fillImpairment(0.28, impairM, impairJ);
            for (int j = 0; j < kNDof; ++j) {
                model->dof_damping[jntVadr[j]] = baseDofDamping[j] + kd[j] * 0.45;
                qNow[j]  = data->qpos[jntQadr[j]];
                qdNow[j] = data->qvel[jntVadr[j]];
                tauM[j]  = clampd(kp[j] * 0.14 * (qBrace[j] - qNow[j]) - (kd[j] * 0.45) * qdNow[j], pdTauMin[j], pdTauMax[j]);
            }
            decoder.predict(qNow, qdNow, tauM, ctrl76);
            for (int a = 0; a < kNMus; ++a) ctrl76[a] = clampd(ctrl76[a] * impairM[a], 0.0, 1.0);

            for (int s = 0; s < kNSub; ++s) {
                for (int a = 0; a < model->nu; ++a) data->ctrl[a] = ctrl76[a];
                mj->fwdActuation(model, data);
                std::memset(data->qfrc_applied, 0, static_cast<size_t>(model->nv) * sizeof(mjtNum));
                for (int j = 0; j < kNDof; ++j) {
                    double td = clampd(kp[j] * 0.14 * (qBrace[j] - data->qpos[jntQadr[j]]), pdTauMin[j], pdTauMax[j]) * impairJ[j];
                    data->qfrc_applied[jntVadr[j]] = td - data->qfrc_actuator[jntVadr[j]];
                }
                std::memset(data->xfrc_applied, 0, static_cast<size_t>(6 * model->nbody) * sizeof(mjtNum));
                if (pushMag > 1.0) {
                    data->xfrc_applied[6 * pushBody + 0] = pushF[0];
                    data->xfrc_applied[6 * pushBody + 1] = pushF[1];
                    data->xfrc_applied[6 * pushBody + 2] = pushF[2];
                }
                mj->step(model, data);
            }
            stepTolerance(0.02, 0.58);
            lastExtFz = 0.0;
            finishStep(phaseLbl);
            return true;
        }

        // ---- BRANCH 2: Foot-Planted Physics Floor Get-Up ----
        if (getupActive) {
            phaseLbl = (getupState == 1) ? "GET-UP: ROLLING PRONE" :
                       (getupState == 2) ? "GET-UP: PUSHING UP" : "GET-UP: BALANCING";
            balanceIntegrity = 0.0;
            double vLoc[3] = {cyC * vCur[0] + syC * vCur[1], -syC * vCur[0] + cyC * vCur[1], vCur[2]};
            double wLoc[3] = {cyC * wCurW[0] + syC * wCurW[1], -syC * wCurW[0] + cyC * wCurW[1], wCurW[2]};
            std::array<double, kNDof> qTgt{}, kpEff = envKp, kdEff = envKd;
            computeGetupTargets(qTgt, kpEff, kdEff, cyC, syC, vLoc, wLoc, pitchCur, rollCur);
            if (cmd.useZeroRootPolicy && getupState == 3 && blend.hasEe) {
                // Square both feet cleanly into the exact Zero-Root idle stance before 0N/0Nm handoff!
                std::array<double, kNDof> qZrIdle{}, qdZrIdle{};
                std::array<double, 15> eeZrIdle{};
                blend.sampleZeroRootRef(0.0, 0.0, qZrIdle, qdZrIdle, eeZrIdle);
                double wSq = clampd(static_cast<double>(getupFadeT) / 20.0, 0.0, 0.75);
                for (int j = 0; j < kNDof; ++j) {
                    qTgt[j] = (1.0 - wSq) * qTgt[j] + wSq * qZrIdle[j];
                }
            }

            double lFg = data->sensordata[0] + data->sensordata[1] + data->sensordata[2];
            double rFg = data->sensordata[4] + data->sensordata[5] + data->sensordata[6];
            double relZg = pzCur - zP;
            bool feetPlanted = (lFg + rFg) > 140.0 && relZg > 0.28;
            bool wantTuck = (getupState == 2 && !feetPlanted && relZg < 0.44 && getupRiseT < 12 && getupTuckSteps < 22);
            if (wantTuck) {
                ++getupTuckSteps;
                phaseLbl = "GET-UP: TUCKING FEET";
                qTgt[0] = 0.42; qTgt[3] = 0.18;
                qTgt[11] = qTgt[18] = -1.10; qTgt[12] = qTgt[19] = 0.20; qTgt[14] = qTgt[21] = -0.65;
                qTgt[25] = qTgt[32] = -1.15; qTgt[26] = qTgt[33] = 0.14;
                qTgt[28] = qTgt[35] =  1.80; qTgt[29] = qTgt[36] = -0.62;
                kpEff.fill(280.0);
                kdEff.fill(26.0);
            } else if (getupState != 2) {
                getupTuckSteps = 0;
            }
            double qNow[kNDof], qdNow[kNDof], tauM[kNDof], ctrl76[kNMus];
            for (int j = 0; j < kNDof; ++j) {
                qTgt[j] = clampd(qTgt[j], jntMin[j], jntMax[j]);
                qNow[j] = data->qpos[jntQadr[j]];
                qdNow[j] = data->qvel[jntVadr[j]];
                tauM[j] = clampd(kpEff[j] * (qTgt[j] - qNow[j]) - kdEff[j] * qdNow[j], pdTauMin[j], pdTauMax[j]);
                model->dof_damping[jntVadr[j]] = baseDofDamping[j] + kdEff[j];
            }
            decoder.predict(qNow, qdNow, tauM, ctrl76);

            for (int s = 0; s < kNSub; ++s) {
                for (int a = 0; a < model->nu; ++a) data->ctrl[a] = ctrl76[a];
                mj->fwdActuation(model, data);
                std::memset(data->qfrc_applied, 0, static_cast<size_t>(model->nv) * sizeof(mjtNum));
                for (int j = 0; j < kNDof; ++j) {
                    double td = clampd(kpEff[j] * (qTgt[j] - data->qpos[jntQadr[j]]), pdTauMin[j], pdTauMax[j]);
                    data->qfrc_applied[jntVadr[j]] = td - data->qfrc_actuator[jntVadr[j]];
                }
                double Rs[9], thF[6], pvF[6];
                quatToRotMat(data->qpos + 3, Rs);
                bool useA = computeGetupAssist(Rs[8], data->qpos[2] - zP, Rs, thF, pvF);
                std::memset(data->xfrc_applied, 0, static_cast<size_t>(6 * model->nbody) * sizeof(mjtNum));
                if (useA) {
                    if (wantTuck) { thF[2] *= 0.25; pvF[2] *= 0.25; }
                    std::memcpy(data->xfrc_applied + 6 * thoraxId, thF, 6 * sizeof(double));
                    std::memcpy(data->xfrc_applied + 6 * pelvisId, pvF, 6 * sizeof(double));
                }
                mj->step(model, data);
            }
            stepTolerance(0.02, 0.32);
            lastExtFz = 0.0;
            finishStep(phaseLbl);
            return true;
        }

        // ---- BRANCH 3-V4: Phase 4 First-Principles Biomechanical Mirror-Symmetric Zero-Root (0.0 N / 0.0 Nm) RL ----
        if (useV4ZeroRoot) {
            const int keyBids[5] = {headId, lHandId, rHandId, lFootId, rFootId};
            setContactProfile(true, true, true);

            if (postGetupRamp > 0) {
                --postGetupRamp;
                if (postGetupRamp > 24) {
                    vTgt = 0.0; vyTgt = 0.0; wzTgt = 0.0;
                    balanceIntegrity = 0.96;
                } else {
                    double rFrac = clampd(static_cast<double>(24 - postGetupRamp) / 24.0, 0.0, 1.0);
                    double rampS = 0.5 - 0.5 * std::cos(kPi * rFrac);
                    vTgt *= rampS; vyTgt *= rampS; wzTgt *= rampS;
                    balanceIntegrity = 0.96 + 0.04 * rFrac;
                }
                if (postGetupRamp == 0) { getupCompleted = false; balanceIntegrity = 1.0; }
            } else {
                balanceIntegrity += 0.14 * (1.0 - balanceIntegrity);
            }

            if (v3SkillCd > 0) --v3SkillCd;
            if (v3PostSlideGrace > 0) --v3PostSlideGrace;
            if (v3PostJumpGrace > 0) --v3PostJumpGrace;

            bool wasJumpV4 = false;
            if (v3SkillMode > 0) {
                ++v3SkillStep;
                if (v3SkillStep >= v3SkillDur) {
                    if (v3SkillMode == 2) v3PostSlideGrace = 24;
                    if (v3SkillMode == 1) { v3PostJumpGrace = 26; wasJumpV4 = true; }
                    v3SkillMode = 0;
                    v3SkillStep = 0;
                    v3SkillCd   = 14;
                }
            }

            static constexpr double kSoleOffV4 = 0.072;
            const bool v4InFlight = (v3SkillMode == 1 && v3SkillStep < 38);
            double zPV4 = v4InFlight ? std::min(zP, v4JumpGroundZ) : zP;
            double zLV4 = v4InFlight ? std::min(zL, v4JumpGroundZ) : zL;
            double zRV4 = v4InFlight ? std::min(zR, v4JumpGroundZ) : zR;
            double zBaseV4 = (v3SkillMode == 1) ? std::min({zPV4, zLV4, zRV4}) : std::max(zPV4, 0.5 * (zLV4 + zRV4));
            double rzRelV4 = pzCur - zBaseV4;
            double hdRelV4 = data->xpos[3 * headId + 2] - zBaseV4;
            double lfClrV4 = (data->xpos[3 * lFootId + 2] - zLV4) - kSoleOffV4;
            double rfClrV4 = (data->xpos[3 * rFootId + 2] - zRV4) - kSoleOffV4;
            double minFtV4 = std::min(lfClrV4, rfClrV4);
            bool footPlantedV4 = ((lFPre + rFPre) > 220.0) || (minFtV4 < 0.038);
            bool canDuck  = (v3SkillMode == 0 && v3SkillCd == 0 && rzRelV4 > 0.64 && hdRelV4 > 1.12 && upCur[2] > 0.78);
            bool canJump  = (v3SkillMode == 0 && v3SkillCd == 0 && rzRelV4 > 0.72 && hdRelV4 > 1.24 && upCur[2] > 0.80);
            if (canDuck && slideBufferT > 0 && (footPlantedV4 || slideBufferT == 1) && vLocX > 2.00) {
                slideBufferT = 0;
                v3SkillMode  = 2;
                v3SkillStep  = 0;
                v3SkillDur   = 52;
            } else if (canJump && jumpBufferT > 0 && (footPlantedV4 || jumpBufferT == 1)) {
                jumpBufferT   = 0;
                v3SkillMode   = 1;
                v3SkillStep   = 0;
                v3SkillDur    = 54;
                v4JumpGroundZ = std::max(zP, 0.5 * (zL + zR));
            }

            double prevVx = zrCmdVx;
            double vRawV4  = clampd(vTgt, -1.25, 4.40);
            double vyRawV4 = clampd(vyTgt, -1.40, 1.40);
            double wzCmdIn = clampd(wzTgt, -1.75, 1.75);
            if (v3SkillMode == 0) {
                zrCmdVx += clampd(vRawV4  - zrCmdVx, -0.09, 0.076);
                zrCmdVy += clampd(vyRawV4 - zrCmdVy, -0.07, 0.07);
            }
            v3CmdAx = clampd((zrCmdVx - prevVx) / 0.02, -5.0, 5.0);

            if (v3SkillMode == 0) {
                targetYaw = wrapPi(targetYaw + wzCmdIn * 0.02);
                double dyawAnti = wrapPi(targetYaw - yawCur);
                if (std::abs(wzCmdIn) < 0.04) dyawAnti *= 0.86;
                targetYaw = wrapPi(yawCur + clampd(dyawAnti, -0.60, 0.60));
            }
            double dyawV4  = wrapPi(targetYaw - yawCur);
            double cmdWzV4 = clampd(dyawV4 * 2.2, -1.75, 1.75);

            // Contact-Coupled Spinal CPG Clock (1:1 match to v4_biomech_gpu_env.py!)
            auto froudeCadCpp = [](double vm) -> double {
                double v = clampd(vm, 0.0, 5.0);
                if (v < 0.06) return 0.0;
                double cw = 0.74 + 0.21 * v;
                double cr = 0.88 + 0.18 * v;
                double wr = procSmoothstep(1.45, 2.35, v);
                return (1.0 - wr) * cw + wr * cr;
            };
            double vCmdMag = std::hypot(zrCmdVx, zrCmdVy);
            bool isPivV4   = (vCmdMag < 0.16) && (std::abs(cmdWzV4) > 0.28);
            double cadV4   = froudeCadCpp(isPivV4 ? 0.70 : vCmdMag);
            zrPhase = std::fmod(zrPhase + cadV4 * 0.02, 1.0);
            if (zrPhase < 0.0) zrPhase += 1.0;

            double lOnNow = (lfClrV4 < 0.028) ? 1.0 : 0.0;
            double rOnNow = (rfClrV4 < 0.028) ? 1.0 : 0.0;
            if (v3SkillMode == 0 && vCmdMag > 0.25) {
                if (lOnNow > 0.5 && v4PrevLOn < 0.5) {
                    double errL = std::fmod(0.0 - zrPhase + 1.5, 1.0) - 0.5;
                    zrPhase = std::fmod(zrPhase + 0.12 * errL + 1.0, 1.0);
                }
                if (rOnNow > 0.5 && v4PrevROn < 0.5) {
                    double errR = std::fmod(0.5 - zrPhase + 1.5, 1.0) - 0.5;
                    zrPhase = std::fmod(zrPhase + 0.12 * errR + 1.0, 1.0);
                }
            }
            if (wasJumpV4) {
                zrPhase = (lfClrV4 <= rfClrV4) ? 0.0 : 0.5;
            }
            v4PrevLOn = lOnNow;
            v4PrevROn = rOnNow;

            // Predictive 7-Point Forward Terrain Heightmap + 3-Point Overhead Ceiling Vision via mj->ray!
            static constexpr mjtByte kObsGroup[6] = {0, 1, 0, 0, 0, 1};
            static constexpr double kFwdDists[7]  = {0.20, 0.45, 0.75, 1.10, 1.50, 1.95, 2.45};
            static constexpr double kCeilDists[3] = {0.30, 1.00, 1.80};
            double fwdScan[7]{};
            double obsHV4 = 0.0;
            const double downVec[3] = {0.0, 0.0, -1.0};
            const double upVec[3]   = {0.0, 0.0, +1.0};
            for (int si = 0; si < 7; ++si) {
                const double dm = kFwdDists[si];
                double orig[3] = {pposCur[0] + dm * cyC, pposCur[1] + dm * syC, zBaseV4 + 1.15};
                int gid = -1;
                double dist = mj->ray(model, data, orig, downVec, kObsGroup, 1, -1, &gid);
                double hz = zP;
                if (dist >= 0.0 && dist < 3.0 && gid >= 0) {
                    hz = orig[2] - dist;
                } else {
                    if (dm <= 0.45) hz = zClose;
                    else if (dm <= 1.15) hz = zNear;
                    else hz = zFar;
                }
                double relH = hz - zBaseV4;
                fwdScan[si] = clampd(relH, -0.8, 1.2);
                if (si < 5) obsHV4 = std::max(obsHV4, clampd(relH, 0.0, 1.5));
            }
            double slopeV4 = clampd((zNear - zBack) / 0.90, -0.42, 0.42);
            if (!onSmoothRamp && (std::abs(zNear - zP) > 0.34)) slopeV4 = 0.0;

            double ceilHint = clampd(safeFinite(static_cast<double>(terrain.ceilingClearance), 2.5), 0.0, 2.5);
            double ceilScan[3]{};
            for (int ci = 0; ci < 3; ++ci) {
                const double dm = kCeilDists[ci];
                double orig[3] = {pposCur[0] + dm * cyC, pposCur[1] + dm * syC, zBaseV4 + 0.65};
                int gid = -1;
                double dist = mj->ray(model, data, orig, upVec, kObsGroup, 1, -1, &gid);
                double cc = 2.50;
                if (dist > 0.05 && dist < 1.85 && gid >= 0) {
                    cc = clampd(0.65 + dist, 0.65, 2.50);
                }
                if (ci == 0) cc = std::min(cc, ceilHint);
                ceilScan[ci] = cc / 2.50;
            }

            double skillU = clampd(static_cast<double>(v3SkillStep) / std::max(v3SkillDur, 1), 0.0, 1.0);

            // Build exact 173-D V4 observation vector (1:1 match to v4_biomech_gpu_env.py — ZERO q_ref!)
            float obs[NativeZeroRootActor::kMaxObsDim]{};
            int o = 0;
            obs[o++] = static_cast<float>(rzRelV4);
            obs[o++] = static_cast<float>(cyC * upCur[0] + syC * upCur[1]);
            obs[o++] = static_cast<float>(-syC * upCur[0] + cyC * upCur[1]);
            obs[o++] = static_cast<float>(upCur[2]);
            obs[o++] = static_cast<float>(vLocX);
            obs[o++] = static_cast<float>(vLocY);
            obs[o++] = static_cast<float>(vCur[2]);
            obs[o++] = static_cast<float>(cyC * data->qvel[3] + syC * data->qvel[4]);
            obs[o++] = static_cast<float>(-syC * data->qvel[3] + cyC * data->qvel[4]);
            obs[o++] = static_cast<float>(data->qvel[5]);
            double qNow[kNDof], qdNow[kNDof];
            for (int j = 0; j < kNDof; ++j) {
                qNow[j]  = data->qpos[jntQadr[j]];
                qdNow[j] = data->qvel[jntVadr[j]];
                double jMid  = 0.5 * (jntMin[j] + jntMax[j]);
                double jHalf = std::max(0.5 * (jntMax[j] - jntMin[j]), 0.1);
                obs[o++] = static_cast<float>((qNow[j] - jMid) / jHalf);
            }
            for (int j = 0; j < kNDof; ++j) obs[o++] = static_cast<float>(clampd(qdNow[j] * 0.1, -3.0, 3.0));
            for (int bi = 0; bi < 5; ++bi) {
                const double* bp = data->xpos + 3 * keyBids[bi];
                double dx = bp[0] - pposCur[0], dy = bp[1] - pposCur[1];
                obs[o++] = static_cast<float>(cyC * dx + syC * dy);
                obs[o++] = static_cast<float>(-syC * dx + cyC * dy);
                obs[o++] = static_cast<float>(bp[2] - zBaseV4);
            }
            auto sigmoidD = [](double x) -> double { return 1.0 / (1.0 + std::exp(-clampd(x, -20.0, 20.0))); };
            obs[o++] = static_cast<float>(sigmoidD((0.025 - lfClrV4) / 0.010));
            obs[o++] = static_cast<float>(sigmoidD((0.025 - rfClrV4) / 0.010));
            for (int j = 0; j < kNDof; ++j) obs[o++] = static_cast<float>(zrActFilt[j]);
            double bankTgtV4 = clampd(-zrCmdVx * cmdWzV4 / 9.81, -0.30, 0.30);
            obs[o++] = static_cast<float>(zrCmdVx / 4.0);
            obs[o++] = static_cast<float>(zrCmdVy / 1.5);
            obs[o++] = static_cast<float>(cmdWzV4 / 2.0);
            obs[o++] = static_cast<float>(std::cos(dyawV4));
            obs[o++] = static_cast<float>(std::sin(dyawV4));
            obs[o++] = static_cast<float>(bankTgtV4);
            obs[o++] = static_cast<float>(std::sin(2.0 * kPi * zrPhase));
            obs[o++] = static_cast<float>(std::cos(2.0 * kPi * zrPhase));
            obs[o++] = static_cast<float>(clampd(v3CmdAx / 5.0, -1.0, 1.0));
            obs[o++] = static_cast<float>(clampd(zLV4 - zBaseV4, -0.6, 0.6));
            obs[o++] = static_cast<float>(clampd(zRV4 - zBaseV4, -0.6, 0.6));
            for (int si = 0; si < 7; ++si) obs[o++] = static_cast<float>(fwdScan[si]);
            obs[o++] = static_cast<float>(slopeV4);
            for (int ci = 0; ci < 3; ++ci) obs[o++] = static_cast<float>(ceilScan[ci]);
            obs[o++] = static_cast<float>(obsHV4 / 1.5);
            obs[o++] = (v3SkillMode == 0) ? 1.0f : 0.0f;
            obs[o++] = (v3SkillMode == 1) ? 1.0f : 0.0f;
            obs[o++] = (v3SkillMode == 2) ? 1.0f : 0.0f;
            obs[o++] = static_cast<float>(skillU);
            obs[o++] = static_cast<float>(std::sin(kPi * skillU));
            obs[o++] = static_cast<float>(std::cos(kPi * skillU));
            for (int i = 0; i < v4Actor.obsDim; ++i) obs[i] = static_cast<float>(clampd(safeFinite(obs[i], 0.0), -10.0, 10.0));

            float actRaw[kNDof]{};
            v4Actor.actV4Sym(obs, actRaw);

            std::array<double, kNDof> qTgtNew{};
            double tauMusTgt[kNDof], ctrl76[kNMus], impairM[kNMus], impairJ[kNDof];
            fillImpairment(0.28, impairM, impairJ);
            for (int j = 0; j < kNDof; ++j) {
                model->dof_damping[jntVadr[j]] = v4Actor.dofDampVec[j];
                zrActFilt[j] += static_cast<double>(v4Actor.alphaVec[j]) * (static_cast<double>(actRaw[j]) - zrActFilt[j]);
                qTgtNew[j] = clampd(v4Actor.qNeutral[j] + static_cast<double>(v4Actor.actScale[j]) * zrActFilt[j],
                                    v4Actor.ctrlMin[j], v4Actor.ctrlMax[j]);
                tauMusTgt[j] = clampd(0.45 * (v4Actor.kpVec[j] * (qTgtNew[j] - qNow[j]) - v4Actor.dofDampVec[j] * qdNow[j]),
                                      v4Actor.tauMin[j] * 0.65, v4Actor.tauMax[j] * 0.65);
            }
            decoder.predict(qNow, qdNow, tauMusTgt, ctrl76);
            for (int a = 0; a < kNMus; ++a) ctrl76[a] = clampd(ctrl76[a] * impairM[a], 0.0, 1.0);

            double musShareAcc = 0.0;
            for (int subI = 1; subI <= kNSub; ++subI) {
                double wSub = static_cast<double>(subI) / kNSub;
                for (int a = 0; a < model->nu; ++a) data->ctrl[a] = ctrl76[a];
                mj->fwdActuation(model, data);
                std::memset(data->qfrc_applied, 0, static_cast<size_t>(model->nv) * sizeof(mjtNum));
                double dotAT = 0.0, normT2 = 0.0;
                for (int j = 0; j < kNDof; ++j) {
                    double qSubJ = qPrev[j] + wSub * (qTgtNew[j] - qPrev[j]);
                    double td = clampd(v4Actor.kpVec[j] * (qSubJ - data->qpos[jntQadr[j]]),
                                       v4Actor.tauMin[j], v4Actor.tauMax[j]) * impairJ[j];
                    double qa = data->qfrc_actuator[jntVadr[j]];
                    dotAT  += qa * td;
                    normT2 += td * td;
                    data->qfrc_applied[jntVadr[j]] = td - qa;
                }
                if (normT2 > 1e-4) musShareAcc += clampd(dotAT / normT2, 0.0, 1.0);
                // STRICT ZERO-ROOT-FORCE GUARANTEE: xfrc_applied[pelvis] == [0, 0, 0, 0, 0, 0] ALWAYS!
                std::memset(data->xfrc_applied, 0, static_cast<size_t>(6 * model->nbody) * sizeof(mjtNum));
                if (pushMag > 1.0) {
                    data->xfrc_applied[6 * pushBody + 0] += pushF[0];
                    data->xfrc_applied[6 * pushBody + 1] += pushF[1];
                    data->xfrc_applied[6 * pushBody + 2] += pushF[2];
                }
                mj->step(model, data);
            }
            qPrev = qTgtNew;
            lastExtFz = 0.0;
            lastMusShare = musShareAcc / static_cast<double>(kNSub);
            stepTolerance(0.02, 0.28);
            parkourMode = (v3SkillMode == 1) ? "jump" : ((v3SkillMode == 2) ? "slide" : "");
            const char* v4Lbl = (v3SkillMode == 1) ? "V4 0N BIOMECH JUMP"
                              : ((v3SkillMode == 2) ? "V4 0N BIOMECH DUCK" : "V4 0N BIOMECH RL");
            finishStep(v4Lbl);
            return true;
        }

        // ---- BRANCH 3-V3: Phase 3 Pure Procedural-IK -> Zero-Root (0.0 N / 0.0 Nm) Unified Athletic & Parkour RL ----
        if (useV3ZeroRoot) {
            static constexpr int kV3KeyDofIdx[19] = {0,1,3, 11,12,14, 18,19,21, 25,26,27,28,29, 32,33,34,35,36};
            const int keyBids[5] = {headId, lHandId, rHandId, lFootId, rFootId};
            setContactProfile(true, true);

            if (postGetupRamp > 0) {
                --postGetupRamp;
                if (postGetupRamp > 24) {
                    vTgt = 0.0; vyTgt = 0.0; wzTgt = 0.0;
                    balanceIntegrity = 0.96;
                } else {
                    double rFrac = clampd(static_cast<double>(24 - postGetupRamp) / 24.0, 0.0, 1.0);
                    double rampS = 0.5 - 0.5 * std::cos(kPi * rFrac);
                    vTgt *= rampS; vyTgt *= rampS; wzTgt *= rampS;
                    balanceIntegrity = 0.96 + 0.04 * rFrac;
                }
                if (postGetupRamp == 0) { getupCompleted = false; balanceIntegrity = 1.0; }
            } else {
                balanceIntegrity += 0.14 * (1.0 - balanceIntegrity);
            }

            if (v3SkillCd > 0) --v3SkillCd;
            if (v3PostSlideGrace > 0) --v3PostSlideGrace;
            if (v3PostJumpGrace > 0) --v3PostJumpGrace;

            if (v3SkillMode > 0) {
                ++v3SkillStep;
                if (v3SkillStep >= v3SkillDur) {
                    if (v3SkillMode == 2) v3PostSlideGrace = 24;
                    if (v3SkillMode == 1) v3PostJumpGrace  = 16;
                    v3SkillMode = 0;
                    v3SkillStep = 0;
                    v3SkillCd   = 14;
                }
            }

            double zBaseV3 = (v3SkillMode == 1) ? std::min({zP, zL, zR}) : std::max(zP, 0.5 * (zL + zR));
            double rzRelV3 = pzCur - zBaseV3;
            double hdRelV3 = data->xpos[3 * headId + 2] - zBaseV3;
            double minFtV3 = std::min(data->xpos[3 * lFootId + 2] - zL, data->xpos[3 * rFootId + 2] - zR);
            bool footPlantedV3 = ((lFPre + rFPre) > 220.0) || (minFtV3 < 0.085);
            bool canSlide  = (v3SkillMode == 0 && v3SkillCd == 0 && rzRelV3 > 0.64 && hdRelV3 > 1.12 && upCur[2] > 0.78);
            bool canJump   = (v3SkillMode == 0 && v3SkillCd == 0 && rzRelV3 > 0.72 && hdRelV3 > 1.24 && upCur[2] > 0.80);
            if (canSlide && slideBufferT > 0 && (footPlantedV3 || slideBufferT == 1) && vLocX > 2.00) {
                slideBufferT = 0;
                v3SkillMode  = 2;
                v3SkillStep  = 0;
                v3SkillDur   = 44; // 0.88s high-speed parkour low-duck sprint-skim (1:1 match with SLIDE_DUR_STEPS!)
            } else if (canJump && jumpBufferT > 0 && (footPlantedV3 || jumpBufferT == 1)) {
                jumpBufferT  = 0;
                v3SkillMode  = 1;
                v3SkillStep  = 0;
                v3SkillDur   = 42;
            }

            double prevVx = zrCmdVx;
            double vRawV3  = clampd(vTgt, -1.25, 4.40);
            double vyRawV3 = clampd(vyTgt, -1.40, 1.40);
            double wzCmdIn = clampd(wzTgt, -1.75, 1.75);
            if (v3SkillMode == 0) {
                zrCmdVx += clampd(vRawV3  - zrCmdVx, -0.09, 0.076);
                zrCmdVy += clampd(vyRawV3 - zrCmdVy, -0.07, 0.07);
            }
            v3CmdAx = clampd((zrCmdVx - prevVx) / 0.02, -5.0, 5.0);

            if (v3SkillMode == 0) {
                targetYaw = wrapPi(targetYaw + wzCmdIn * 0.02);
                double dyawAnti = wrapPi(targetYaw - yawCur);
                if (std::abs(wzCmdIn) < 0.04) dyawAnti *= 0.86;
                targetYaw = wrapPi(yawCur + clampd(dyawAnti, -0.60, 0.60));
            }
            double dyawV3  = wrapPi(targetYaw - yawCur);
            double cmdWzV3 = clampd(dyawV3 * 2.2, -1.75, 1.75);

            double slopeV3 = clampd((zNear - zBack) / 0.76, -0.45, 0.45);
            if (!onSmoothRamp && (std::abs(zNear - zP) > 0.34)) slopeV3 = 0.0; // ignore hurdle/vault vertical steps in slope!
            double ceilC = clampd(safeFinite(static_cast<double>(terrain.ceilingClearance), 2.5), 0.0, 2.5);
            double obsH  = clampd(std::max({zClose, zNear, zFar}) - zBaseV3, 0.0, 1.5);

            double vCmdMag = std::hypot(zrCmdVx, zrCmdVy);
            bool isPivV3   = (vCmdMag < 0.16) && (std::abs(cmdWzV3) > 0.28);
            double cadV3   = procCadenceCpp(isPivV3 ? 0.70 : vCmdMag);
            zrPhase = std::fmod(zrPhase + cadV3 * 0.02, 1.0);
            if (zrPhase < 0.0) zrPhase += 1.0;

            double skillU    = clampd(static_cast<double>(v3SkillStep) / std::max(v3SkillDur, 1), 0.0, 1.0);
            double skillDuDt = 1.0 / std::max(static_cast<double>(v3SkillDur) * 0.02, 0.2);

            double ptRefV3 = 0.0, rlRefV3 = 0.0;
            evalProceduralPriorWithVelCpp(
                zrCmdVx, zrCmdVy, cmdWzV3, v3CmdAx, slopeV3, zrPhase,
                v3SkillMode, skillU, skillDuDt, jntMin, jntMax,
                zrQRef, zrQdRef, v3RzRef, ptRefV3, rlRefV3);

            // Build exact 186-D V3 observation vector (1:1 match to v3_procedural_gpu_env.py!)
            float obs[NativeZeroRootActor::kMaxObsDim]{};
            int o = 0;
            obs[o++] = static_cast<float>(rzRelV3);
            obs[o++] = static_cast<float>(cyC * upCur[0] + syC * upCur[1]);
            obs[o++] = static_cast<float>(-syC * upCur[0] + cyC * upCur[1]);
            obs[o++] = static_cast<float>(upCur[2]);
            obs[o++] = static_cast<float>(vLocX);
            obs[o++] = static_cast<float>(vLocY);
            obs[o++] = static_cast<float>(vCur[2]);
            obs[o++] = static_cast<float>(cyC * data->qvel[3] + syC * data->qvel[4]);
            obs[o++] = static_cast<float>(-syC * data->qvel[3] + cyC * data->qvel[4]);
            obs[o++] = static_cast<float>(data->qvel[5]);
            double qNow[kNDof], qdNow[kNDof];
            for (int j = 0; j < kNDof; ++j) {
                qNow[j]  = data->qpos[jntQadr[j]];
                qdNow[j] = data->qvel[jntVadr[j]];
                double jMid  = 0.5 * (jntMin[j] + jntMax[j]);
                double jHalf = std::max(0.5 * (jntMax[j] - jntMin[j]), 0.1);
                obs[o++] = static_cast<float>((qNow[j] - jMid) / jHalf);
            }
            for (int j = 0; j < kNDof; ++j) obs[o++] = static_cast<float>(clampd(qdNow[j] * 0.1, -3.0, 3.0));
            for (int bi = 0; bi < 5; ++bi) {
                const double* bp = data->xpos + 3 * keyBids[bi];
                double dx = bp[0] - pposCur[0], dy = bp[1] - pposCur[1];
                obs[o++] = static_cast<float>(cyC * dx + syC * dy);
                obs[o++] = static_cast<float>(-syC * dx + cyC * dy);
                obs[o++] = static_cast<float>(bp[2] - zBaseV3);
            }
            for (int k = 0; k < 19; ++k) {
                int ji = kV3KeyDofIdx[k];
                obs[o++] = static_cast<float>(zrQRef[ji] - qNow[ji]);
            }
            for (int j = 0; j < kNDof; ++j) obs[o++] = static_cast<float>(zrActFilt[j]);
            double bankTgtV3 = clampd(-zrCmdVx * cmdWzV3 / 9.81, -0.30, 0.30);
            obs[o++] = static_cast<float>(zrCmdVx / 4.0);
            obs[o++] = static_cast<float>(zrCmdVy / 1.5);
            obs[o++] = static_cast<float>(cmdWzV3 / 2.0);
            obs[o++] = static_cast<float>(std::cos(dyawV3));
            obs[o++] = static_cast<float>(std::sin(dyawV3));
            obs[o++] = static_cast<float>(bankTgtV3);
            obs[o++] = static_cast<float>(std::sin(2.0 * kPi * zrPhase));
            obs[o++] = static_cast<float>(std::cos(2.0 * kPi * zrPhase));
            obs[o++] = 1.0f;
            obs[o++] = static_cast<float>(clampd(zL - zBaseV3, -0.6, 0.6));
            obs[o++] = static_cast<float>(clampd(zR - zBaseV3, -0.6, 0.6));
            obs[o++] = static_cast<float>(clampd(zClose - zBaseV3, -0.8, 1.0));
            obs[o++] = static_cast<float>(clampd(zNear - zBaseV3, -0.8, 1.0));
            obs[o++] = static_cast<float>(clampd(zFar - zBaseV3, -0.8, 1.0));
            obs[o++] = static_cast<float>(slopeV3);
            obs[o++] = static_cast<float>(ceilC / 2.5);
            obs[o++] = static_cast<float>(obsH / 1.5);
            obs[o++] = (v3SkillMode == 0) ? 1.0f : 0.0f;
            obs[o++] = (v3SkillMode == 1) ? 1.0f : 0.0f;
            obs[o++] = (v3SkillMode == 2) ? 1.0f : 0.0f;
            obs[o++] = static_cast<float>(skillU);
            obs[o++] = static_cast<float>(std::sin(kPi * skillU));
            obs[o++] = static_cast<float>(std::cos(kPi * skillU));
            obs[o++] = static_cast<float>(clampd(v3CmdAx / 5.0, -1.0, 1.0));
            obs[o++] = static_cast<float>(clampd(v3RzRef, 0.0, 1.8));
            for (int i = 0; i < v3Actor.obsDim; ++i) obs[i] = static_cast<float>(clampd(safeFinite(obs[i], 0.0), -10.0, 10.0));

            float actRaw[kNDof]{};
            v3Actor.act(obs, actRaw);

            std::array<double, kNDof> qTgtNew{};
            double tauMusTgt[kNDof], ctrl76[kNMus], impairM[kNMus], impairJ[kNDof];
            fillImpairment(0.28, impairM, impairJ);
            for (int j = 0; j < kNDof; ++j) {
                model->dof_damping[jntVadr[j]] = v3DTot[j];
                zrActFilt[j] += static_cast<double>(v3Actor.alphaVec[j]) * (static_cast<double>(actRaw[j]) - zrActFilt[j]);
                double qFf = zrQRef[j] + v3VelLead[j] * zrQdRef[j];
                qTgtNew[j] = clampd(qFf + static_cast<double>(v3Actor.actScale[j]) * zrActFilt[j], v3CtrlMin[j], v3CtrlMax[j]);
                tauMusTgt[j] = clampd(0.45 * (zrKp[j] * (qTgtNew[j] - qNow[j]) - zrKd[j] * qdNow[j]), v3TauMin[j] * 0.65, v3TauMax[j] * 0.65);
            }
            decoder.predict(qNow, qdNow, tauMusTgt, ctrl76);
            for (int a = 0; a < kNMus; ++a) ctrl76[a] = clampd(ctrl76[a] * impairM[a], 0.0, 1.0);

            double musShareAcc = 0.0;
            for (int subI = 1; subI <= kNSub; ++subI) {
                double wSub = static_cast<double>(subI) / kNSub;
                for (int a = 0; a < model->nu; ++a) data->ctrl[a] = ctrl76[a];
                mj->fwdActuation(model, data);
                std::memset(data->qfrc_applied, 0, static_cast<size_t>(model->nv) * sizeof(mjtNum));
                double dotAT = 0.0, normT2 = 0.0;
                for (int j = 0; j < kNDof; ++j) {
                    double qSubJ = qPrev[j] + wSub * (qTgtNew[j] - qPrev[j]);
                    double td = clampd(zrKp[j] * (qSubJ - data->qpos[jntQadr[j]]), v3TauMin[j], v3TauMax[j]) * impairJ[j];
                    double qa = data->qfrc_actuator[jntVadr[j]];
                    dotAT  += qa * td;
                    normT2 += td * td;
                    data->qfrc_applied[jntVadr[j]] = td - qa;
                }
                if (normT2 > 1e-4) musShareAcc += clampd(dotAT / normT2, 0.0, 1.0);
                // STRICT ZERO-ROOT-FORCE GUARANTEE: xfrc_applied[pelvis] == [0, 0, 0, 0, 0, 0] ALWAYS!
                std::memset(data->xfrc_applied, 0, static_cast<size_t>(6 * model->nbody) * sizeof(mjtNum));
                if (pushMag > 1.0) {
                    data->xfrc_applied[6 * pushBody + 0] += pushF[0];
                    data->xfrc_applied[6 * pushBody + 1] += pushF[1];
                    data->xfrc_applied[6 * pushBody + 2] += pushF[2];
                }
                mj->step(model, data);
            }
            qPrev = qTgtNew;
            lastExtFz = 0.0;
            lastMusShare = musShareAcc / static_cast<double>(kNSub);
            stepTolerance(0.02, 0.28);
            parkourMode = (v3SkillMode == 1) ? "jump" : ((v3SkillMode == 2) ? "slide" : "");
            const char* v3Lbl = (v3SkillMode == 1) ? "V3 0N ATHLETIC JUMP"
                              : ((v3SkillMode == 2) ? "V3 0N GROUND SLIDE" : "V3 0N PROCEDURAL RL");
            finishStep(v3Lbl);
            return true;
        }

        // ---- BRANCH 3-ZR: Phase 2 V1/V2 Pure C++20 Zero-Root-Force (0.0 N / 0.0 Nm) Strict-CC0 Neural RL ----
        const bool zrAllowWp = zeroRootActor.isV2();
        const bool zrUseWp   = zrAllowWp && (cmd.weapon.weaponType != WeaponType::None && cmd.weapon.stance != WeaponStance::None && !wpDropped);
        if (cmd.useZeroRootPolicy && zeroRootActor.ready && blend.hasEe &&
            parkourMode.empty() && (zrAllowWp || cmd.weapon.weaponType == WeaponType::None))
        {
            static constexpr int kAmpDofIdx[19] = {0,1,3, 11,12,14, 18,19,21, 25,26,27,28,29, 32,33,34,35,36};
            static constexpr double kWpTrainedUp[25] = {
                0.095, 0.0, -0.13, 0.055, 0.0, -0.16,
                0.19, -0.19, 0.26, -0.12, 0.10,
                -0.88, 0.22, -0.24, -1.22, -1.05, 0.18, 0.0,
                -0.62, 0.22, 0.12, -1.62, 0.10, 0.0, 0.0
            };
            const int keyBids[5] = {headId, lHandId, rHandId, lFootId, rFootId};
            const bool isV2 = zeroRootActor.isV2();
            // Switch to GPU humanoid_torque_fluid.xml foot/toe contact physics ONCE on mode entry (zero per-frame overhead!)
            setContactProfile(true);
            if (postGetupRamp > 0) {
                --postGetupRamp;
                if (postGetupRamp > 24) {
                    // Exact 1:1 parity with ZeroRootCC0Controller: 0.40s calm upright foot-square settle before moving!
                    vTgt = 0.0;
                    vyTgt = 0.0;
                    wzTgt = 0.0;
                    balanceIntegrity = 0.96;
                } else {
                    double rFrac = clampd(static_cast<double>(24 - postGetupRamp) / 24.0, 0.0, 1.0);
                    double rampS = 0.5 - 0.5 * std::cos(kPi * rFrac);
                    vTgt  *= rampS;
                    vyTgt *= rampS;
                    wzTgt *= rampS;
                    balanceIntegrity = 0.96 + 0.04 * rFrac;
                }
                if (postGetupRamp == 0) {
                    getupCompleted = false;
                    balanceIntegrity = 1.0;
                }
            } else {
                balanceIntegrity += 0.14 * (1.0 - balanceIntegrity);
            }
            // Pre-sync trained upper-body manifold BEFORE obs on frame 0 of weapon equip (fixes 1-frame stale obs lag!)
            if (zrUseWp) {
                for (int j = 0; j < 25; ++j) {
                    zrQRef[j]  = kWpTrainedUp[j];
                    zrQdRef[j] = 0.0;
                }
            }

            double vRawZr  = clampd(vTgt, isV2 ? -0.92 : 0.0, 4.2);
            double vyRawZr = clampd(vyTgt, isV2 ? -1.35 : -0.6, isV2 ? 1.35 : 0.6);
            double wzCmdZr = clampd(wzTgt, isV2 ? -1.6 : -1.5, isV2 ? 1.6 : 1.5);
            // Post-pivot high-speed launch guard, strafe->backpedal & backpedal->pivot guards + exact GPU ±0.05/step velocity ramp!
            if (isV2 && std::abs(data->qvel[5]) > 0.45 && vRawZr > 1.65) vRawZr = 1.65;
            if (isV2 && std::abs(zrCmdVy) > 0.35 && vRawZr < -0.25) vRawZr = 0.0;
            if (isV2 && zrCmdVx < -0.25 && std::abs(wzCmdZr) > 0.35) wzCmdZr = 0.0;
            if (isV2) {
                zrCmdVx += clampd(vRawZr  - zrCmdVx, -0.05, 0.05);
                zrCmdVy += clampd(vyRawZr - zrCmdVy, -0.05, 0.05);
            } else {
                zrCmdVx = vRawZr;
                zrCmdVy = vyRawZr;
            }
            double vCmdZr  = zrCmdVx;
            double vyCmdZr = zrCmdVy;
            targetYaw = wrapPi(targetYaw + wzCmdZr * 0.02);
            // Anti-windup clamp: prevent open-loop targetYaw from racing >34 deg ahead of physical pelvis yaw,
            // and gently relax residual dyaw when player releases steering so stopping a turn never pulls sideways!
            double dyawAnti = wrapPi(targetYaw - yawCur);
            if (std::abs(wzCmdZr) < 0.04) {
                dyawAnti *= 0.86;
            }
            targetYaw = wrapPi(yawCur + clampd(dyawAnti, -0.60, 0.60));

            double zBaseZr = isV2 ? std::max(zP, 0.5 * (zL + zR)) : 0.0;
            double slopeZr = isV2 ? clampd((zNear - zBack) / 0.94, -0.6, 0.6) : 0.0;

            float obs[NativeZeroRootActor::kMaxObsDim]{};
            int o = 0;
            obs[o++] = static_cast<float>(pzCur - zBaseZr);
            obs[o++] = static_cast<float>(cyC * upCur[0] + syC * upCur[1]);
            obs[o++] = static_cast<float>(-syC * upCur[0] + cyC * upCur[1]);
            obs[o++] = static_cast<float>(upCur[2]);
            obs[o++] = static_cast<float>(vLocX);
            obs[o++] = static_cast<float>(vLocY);
            obs[o++] = static_cast<float>(vCur[2]);
            obs[o++] = static_cast<float>(cyC * data->qvel[3] + syC * data->qvel[4]);
            obs[o++] = static_cast<float>(-syC * data->qvel[3] + cyC * data->qvel[4]);
            obs[o++] = static_cast<float>(data->qvel[5]);
            double qNow[kNDof], qdNow[kNDof], qObs[kNDof], qdObs[kNDof];
            for (int j = 0; j < kNDof; ++j) {
                qNow[j]  = data->qpos[jntQadr[j]];
                qdNow[j] = data->qvel[jntVadr[j]];
                qObs[j]  = (zrUseWp && j >= 6 && j < 25) ? kWpTrainedUp[j] : qNow[j];
                qdObs[j] = (zrUseWp && j >= 6 && j < 25) ? 0.0 : qdNow[j];
                double jMid  = 0.5 * (jntMin[j] + jntMax[j]);
                double jHalf = std::max(0.5 * (jntMax[j] - jntMin[j]), 0.1);
                obs[o++] = static_cast<float>((qObs[j] - jMid) / jHalf);
            }
            for (int j = 0; j < kNDof; ++j) obs[o++] = static_cast<float>(clampd(qdObs[j] * 0.1, -3.0, 3.0));
            float eeCur[15]{};
            for (int bi = 0; bi < 5; ++bi) {
                const double* bp = data->xpos + 3 * keyBids[bi];
                double dx = bp[0] - pposCur[0], dy = bp[1] - pposCur[1];
                eeCur[bi * 3 + 0] = static_cast<float>(cyC * dx + syC * dy);
                eeCur[bi * 3 + 1] = static_cast<float>(-syC * dx + cyC * dy);
                eeCur[bi * 3 + 2] = static_cast<float>(bp[2] - zBaseZr);
                obs[o++] = eeCur[bi * 3 + 0];
                obs[o++] = eeCur[bi * 3 + 1];
                obs[o++] = eeCur[bi * 3 + 2];
            }
            for (int k = 0; k < 19; ++k) {
                int ji = kAmpDofIdx[k];
                obs[o++] = static_cast<float>(zrQRef[ji] - qObs[ji]);
            }
            for (int k = 0; k < 15; ++k) obs[o++] = static_cast<float>(zrEeRef[k] - eeCur[k]);
            for (int j = 0; j < kNDof; ++j) obs[o++] = static_cast<float>(zrActFilt[j]);
            double dyaw = wrapPi(targetYaw - yawCur);
            double cmdWz = clampd(dyaw * 2.0, isV2 ? -1.50 : -1.35, isV2 ? 1.50 : 1.35);
            double bankTgt = clampd(vCmdZr * cmdWz / 9.81, -0.30, 0.30);
            obs[o++] = static_cast<float>(vCmdZr / 4.0);
            obs[o++] = static_cast<float>(vyCmdZr / 1.5);
            obs[o++] = static_cast<float>(cmdWz / 2.0);
            obs[o++] = static_cast<float>(std::cos(dyaw));
            obs[o++] = static_cast<float>(std::sin(dyaw));
            obs[o++] = static_cast<float>(bankTgt);
            obs[o++] = static_cast<float>(std::sin(2.0 * kPi * zrPhase));
            obs[o++] = static_cast<float>(std::cos(2.0 * kPi * zrPhase));
            obs[o++] = 1.0f;
            if (isV2) {
                obs[o++] = static_cast<float>(clampd(zL - zBaseZr, -0.5, 0.5));
                obs[o++] = static_cast<float>(clampd(zR - zBaseZr, -0.5, 0.5));
                obs[o++] = static_cast<float>(clampd(zClose - zBaseZr, -0.5, 0.5));
                obs[o++] = static_cast<float>(clampd(zNear - zBaseZr, -0.5, 0.5));
                obs[o++] = static_cast<float>(clampd(zFar - zBaseZr, -0.5, 0.5));
                obs[o++] = static_cast<float>(slopeZr);
                obs[o++] = zrUseWp ? static_cast<float>(clampd((std::hypot(vCmdZr, vyCmdZr) - 0.05) / 0.25, 0.0, 1.0)) : 0.0f;
            }
            for (int i = 0; i < zeroRootActor.obsDim; ++i) {
                obs[i] = static_cast<float>(clampd(safeFinite(obs[i], 0.0), -10.0, 10.0));
            }

            float actRaw[kNDof]{};
            zeroRootActor.act(obs, actRaw);

            // Multi-modal strict CC0 reference selection (exact parity with CC0ZeroRootGPUEnv!)
            bool onStUpZr = isV2 && (((zClose - zBaseZr) > 0.08) || ((zNear - zBaseZr) > 0.08));
            bool onStDnZr = isV2 && !onStUpZr && (((zClose - zBaseZr) < -0.08) || ((zNear - zBaseZr) < -0.08));
            bool isStrLZr = isV2 && !onStUpZr && !onStDnZr && (vyCmdZr > 0.30) && (std::abs(vyCmdZr) > std::abs(vCmdZr));
            bool isStrRZr = isV2 && !onStUpZr && !onStDnZr && (vyCmdZr < -0.30) && (std::abs(vyCmdZr) > std::abs(vCmdZr));
            bool isBackZr = isV2 && !onStUpZr && !onStDnZr && !isStrLZr && !isStrRZr && (vCmdZr < -0.25);
            bool isPivZr  = isV2 && !onStUpZr && !onStDnZr && (std::hypot(vCmdZr, vyCmdZr) < 0.18) && (std::abs(cmdWz) > 0.30);

            const DirClip* exClip = nullptr;
            if (onStUpZr && blend.dirStairUp.valid && blend.dirStairUp.hasEe) exClip = &blend.dirStairUp;
            else if (onStDnZr && blend.dirStairDn.valid && blend.dirStairDn.hasEe) exClip = &blend.dirStairDn;
            else if (isStrLZr && blend.dirStrafeL.valid && blend.dirStrafeL.hasEe) exClip = &blend.dirStrafeL;
            else if (isStrRZr && blend.dirStrafeR.valid && blend.dirStrafeR.hasEe) exClip = &blend.dirStrafeR;
            else if (isBackZr && blend.dirBack.valid && blend.dirBack.hasEe) exClip = &blend.dirBack;

            double ctT = std::cos(targetYaw), stT = std::sin(targetYaw);
            double vActPre = clampd(ctT * vCur[0] + stT * vCur[1], 0.0, 4.5);
            double vFwdCmd = std::max(0.0, vCmdZr);
            double vGoal = isPivZr ? 0.55 : ((vFwdCmd < 0.18) ? 0.0 : clampd(vFwdCmd, std::max(0.0, vActPre - 0.55), vActPre + 1.15));
            zrVBlend += clampd(vGoal - zrVBlend, -0.05, 0.05);
            double cadZr = exClip ? exClip->cadence : blend.sampleCadence(zrVBlend);
            zrPhase = std::fmod(zrPhase + cadZr * 0.02, 1.0);
            if (zrPhase < 0.0) zrPhase += 1.0;
            std::array<double, kNDof> prevQRef = zrQRef;
            std::array<double, kNDof> qRefRaw{}, qdRefRaw{};
            if (exClip) blend.sampleZeroRootExtra(*exClip, zrPhase, qRefRaw, qdRefRaw, zrEeRef);
            else        blend.sampleZeroRootRef(zrVBlend, zrPhase, qRefRaw, qdRefRaw, zrEeRef);
            if (!zrUseWp && exClip != zrPrevExClip) {
                zrPrevExClip = exClip;
                zrQRefFrom   = prevQRef;
                zrQRefBlendT = 8;
            } else if (zrUseWp) {
                zrPrevExClip = exClip;
                zrQRefBlendT = 0;
            }
            if (zrQRefBlendT > 0) {
                double wCf = static_cast<double>(8 - zrQRefBlendT + 1) / 8.0;
                --zrQRefBlendT;
                for (int j = 0; j < kNDof; ++j) {
                    zrQRef[j]  = (1.0 - wCf) * zrQRefFrom[j] + wCf * qRefRaw[j];
                    zrQdRef[j] = wCf * qdRefRaw[j];
                }
            } else {
                zrQRef  = qRefRaw;
                zrQdRef = qdRefRaw;
            }
            if (!zrUseWp && zeroRootActor.actScale[6] <= 0.05f) {
                // Built-in Biomechanical Vestibulo-Collic Reflex (VCR) World-Horizon Head Stabilization
                // (Exact 1:1 match to CC0ZeroRootGPUEnv._pre_physics() & Python ZeroRootCC0Controller; native kp=55, 0N/0Nm!)
                double upFwdP = cyC * upCur[0] + syC * upCur[1];
                double upLatP = -syC * upCur[0] + cyC * upCur[1];
                double pelPPre = std::atan2(upFwdP, std::max(upCur[2], 0.2));
                double pelRPre = std::atan2(upLatP, std::max(upCur[2], 0.2));
                double thPPre  = pelPPre + qNow[0] + qNow[3];
                double thRPre  = pelRPre - qNow[1] - qNow[4];
                double hdPVcr  = onStDnZr ? 0.16 : 0.0;
                zrQRef[6]  = clampd(-0.56 * (thPPre - hdPVcr) - 0.015, -0.45, 0.42);
                zrQRef[7]  = clampd(+1.05 * thRPre, -0.38, 0.38);
                zrQRef[8]  = clampd(0.28 * dyaw + 0.10 * cmdWz, -0.35, 0.35);
                zrQRef[9]  = clampd(-0.44 * (thPPre - hdPVcr) - 0.010, -0.35, 0.32);
                zrQRef[10] = clampd(0.20 * dyaw + 0.08 * cmdWz, -0.25, 0.25);
                for (int nj = 6; nj <= 10; ++nj) zrQdRef[nj] = 0.0;
            }

            std::array<double, kNDof> qTgtNew{};
            double tauMusTgt[kNDof], ctrl76[kNMus], impairM[kNMus], impairJ[kNDof];
            fillImpairment(0.28, impairM, impairJ);
            for (int j = 0; j < kNDof; ++j) {
                model->dof_damping[jntVadr[j]] = zrDTot[j];
                zrActFilt[j] += static_cast<double>(zeroRootActor.alphaVec[j]) * (static_cast<double>(actRaw[j]) - zrActFilt[j]);
                double qFf = zrQRef[j] + zrVelLead[j] * zrQdRef[j];
                qTgtNew[j] = clampd(qFf + static_cast<double>(zeroRootActor.actScale[j]) * zrActFilt[j], jntMin[j], jntMax[j]);
            }

            // Optional V2 Upper-Body Masked Tactical Weapon Overlay (`qTgtNew[0..24]` tactical aim; `qTgtNew[25..38]` 100% 0N/0Nm RL legs!)
            double zrRecoilF[3] = {0.0, 0.0, 0.0};
            if (zrUseWp) {
                const bool isPistol  = (cmd.weapon.weaponType == WeaponType::Pistol);
                const bool isShotgun = (cmd.weapon.weaponType == WeaponType::Shotgun);
                const double omegaA  = isPistol ? 17.5 : (isShotgun ? 11.2 : 13.5);
                const double zetaA   = isPistol ? 0.98 : (isShotgun ? 0.88 : 0.92);
                const double lagK    = isPistol ? 0.028 : (isShotgun ? 0.068 : 0.050);
                double cmdP = clampd(safeFinite(cmd.weapon.aimPitchRad, 0.0), -0.45, 0.50);
                double cmdY = clampd(safeFinite(cmd.weapon.aimYawRelRad, 0.0), -0.45, 0.45);
                stepSpringDamper(wpAimPitchSm, wpAimPitchVel, cmdP, omegaA, 0.02, zetaA);
                stepSpringDamper(wpAimYawSm,   wpAimYawVel,   cmdY, omegaA, 0.02, zetaA);
                stepSpringDamper(wpTurnLead,   wpTurnLeadVel, wzCmdZr, 15.0, 0.02, 1.0);
                wpRecoilPitch *= 0.74;
                if (wpFireCooldown > 0.0) wpFireCooldown = std::max(0.0, wpFireCooldown - 0.02);
                if (wpRecoilTimer  > 0.0) wpRecoilTimer  = std::max(0.0, wpRecoilTimer  - 0.02);
                if (wpPumpTimer    > 0.0) wpPumpTimer    = std::max(0.0, wpPumpTimer    - 0.02);
                if (cmd.weapon.reloadPulse && wpReloadTimer <= 0.0) wpReloadTimer = 1.10;
                if (wpReloadTimer  > 0.0) wpReloadTimer  = std::max(0.0, wpReloadTimer  - 0.02);
                double rpm   = isShotgun ? 135.0 : (isPistol ? 420.0 : 750.0);
                double recNs = isShotgun ? 9.5   : (isPistol ? 1.85  : 4.2);
                if (cmd.weapon.fire && wpFireCooldown <= 0.0 && wpReloadTimer <= 0.0 && wpPumpTimer <= 0.0) {
                    ++wpShotsFired;
                    wpFireCooldown = 60.0 / rpm;
                    wpRecoilTimer  = 0.04;
                    wpRecoilPitch  = std::min(0.14, wpRecoilPitch + 0.008 * recNs);
                    if (isShotgun) wpPumpTimer = 0.24;
                }
                if (wpRecoilTimer > 0.0) {
                    double fMag = std::min(recNs, 8.0) / 0.04;
                    double ay = yawCur + wpAimYawSm;
                    zrRecoilF[0] = -fMag * std::cos(ay);
                    zrRecoilF[1] = -fMag * std::sin(ay);
                    zrRecoilF[2] =  0.14 * fMag;
                }
                double tl = clampd(wpTurnLead, -1.6, 1.6);
                double y = clampd(wpAimYawSm - lagK * tl, -0.48, 0.48);
                double p = clampd(wpAimPitchSm + wpRecoilPitch, -0.45, 0.50);
                double headN = clampd(0.13 * tl, -0.22, 0.22);
                double headH = clampd(0.10 * tl, -0.16, 0.16);
                double pumpW = (wpPumpTimer > 0.0) ? std::sin(kPi * (1.0 - wpPumpTimer / 0.24)) : 0.0;
                double rlW   = (wpReloadTimer > 0.0) ? std::sin(kPi * (1.0 - wpReloadTimer / 1.10)) : 0.0;
                if (isPistol) {
                    qTgtNew[0] = 0.55 * qTgtNew[0] + 0.45 * 0.09; qTgtNew[2] = 0.55 * qTgtNew[2] + 0.45 * (-0.04);
                    qTgtNew[3] = 0.55 * qTgtNew[3] + 0.45 * 0.05; qTgtNew[5] = 0.55 * qTgtNew[5] + 0.45 * (-0.05 + 0.38 * y);
                    qTgtNew[6] = 0.09 - 0.45 * p; qTgtNew[8] = 0.06 + 0.48 * y + headN; qTgtNew[9] = -0.10 - 0.35 * p; qTgtNew[10] = 0.32 * y + headH;
                    qTgtNew[18] = -1.16 - 0.85 * p; qTgtNew[19] = 0.20; qTgtNew[20] = 0.12 + 0.45 * y; qTgtNew[21] = -0.68;
                    qTgtNew[11] = -1.12 - 0.85 * p + 0.85 * rlW; qTgtNew[12] = 0.24; qTgtNew[13] = -0.28 + 0.45 * y; qTgtNew[14] = -0.74 - 0.45 * rlW;
                } else {
                    qTgtNew[0] = 0.55 * qTgtNew[0] + 0.45 * 0.095; qTgtNew[2] = 0.55 * qTgtNew[2] + 0.45 * (-0.13);
                    qTgtNew[3] = 0.55 * qTgtNew[3] + 0.45 * 0.055; qTgtNew[5] = 0.55 * qTgtNew[5] + 0.45 * (-0.16 + 0.38 * y);
                    qTgtNew[6] = 0.19 - 0.45 * p; qTgtNew[7] = -0.19; qTgtNew[8] = 0.26 + 0.45 * y + headN; qTgtNew[9] = -0.12 - 0.35 * p; qTgtNew[10] = 0.10 + 0.30 * y + headH;
                    qTgtNew[18] = -0.62 - 0.80 * p; qTgtNew[19] = 0.22; qTgtNew[20] = 0.12 + 0.45 * y; qTgtNew[21] = -1.62;
                    qTgtNew[11] = -0.88 - 0.75 * p + 0.22 * pumpW + 0.75 * rlW; qTgtNew[12] = 0.22;
                    qTgtNew[13] = -0.24 + 0.40 * y; qTgtNew[14] = -1.22 - 0.35 * pumpW - 0.30 * rlW;
                    qTgtNew[15] = -1.05; qTgtNew[16] = 0.18;
                }
                // Closed-loop 4-DOF live-torso Hand IK for grip & forend tracking (compensates dynamic RL spine pitch!)
                {
                    double aimYawW = yawCur + y;
                    double cyA = std::cos(aimYawW), syA = std::sin(aimYawW);
                    double cpA = std::cos(p), spA = std::sin(p);
                    // Exact FK-calibrated pelvis-relative grip & forend coordinates matching Python WeaponController!
                    double gLoc[3] = { isPistol ? 0.388 : 0.328, isPistol ? -0.093 : -0.230, (isPistol ? 0.342 : 0.326) + 0.14 * spA };
                    double fLoc[3] = { gLoc[0] + (isPistol ? 0.058 : (0.245 - 0.085 * pumpW)) * cpA,
                                       isPistol ? 0.056 : (gLoc[1] + 0.072),
                                       gLoc[2] + (isPistol ? -0.013 : (0.057 + 0.245 * spA - 0.16 * rlW)) };
                    double pGripW[3] = {
                        pposCur[0] + cyA * gLoc[0] - syA * gLoc[1],
                        pposCur[1] + syA * gLoc[0] + cyA * gLoc[1],
                        pposCur[2] + gLoc[2],
                    };
                    double pForeW[3] = {
                        pposCur[0] + cyA * fLoc[0] - syA * fLoc[1],
                        pposCur[1] + syA * fLoc[0] + cyA * fLoc[1],
                        pposCur[2] + fLoc[2],
                    };
                    solveArmHandIk(qTgtNew, true,  pGripW, 0.85, true);
                    solveArmHandIk(qTgtNew, false, pForeW, 0.85 * (1.0 - 0.7 * rlW), true);
                }
                for (int j = 0; j < 25; ++j) {
                    if (j >= 6) qTgtNew[j] = clampd(qTgtNew[j], jntMin[j], jntMax[j]);
                    zrQRef[j] = kWpTrainedUp[j];
                    zrQdRef[j] = 0.0;
                }
            }

            std::array<double, kNDof> zrKpEff = zrKp;
            std::array<double, kNDof> zrTMinEff = zrTauMin;
            std::array<double, kNDof> zrTMaxEff = zrTauMax;
            if (zrUseWp) {
                for (int aj : {11, 12, 13, 14, 18, 19, 20, 21}) {
                    zrKpEff[aj]   = 245.0;
                    model->dof_damping[jntVadr[aj]] = 25.0;
                    zrTMinEff[aj] = std::min(zrTMinEff[aj], -130.0);
                    zrTMaxEff[aj] = std::max(zrTMaxEff[aj], +130.0);
                }
                for (int wj : {15, 16, 17, 22, 23, 24}) {
                    zrKpEff[wj]   = 95.0;
                    model->dof_damping[jntVadr[wj]] = 10.0;
                    zrTMinEff[wj] = std::min(zrTMinEff[wj], -45.0);
                    zrTMaxEff[wj] = std::max(zrTMaxEff[wj], +45.0);
                }
            }

            double musEffZr = (exClip == &blend.dirStairUp || exClip == &blend.dirStairDn || zrUseWp || zrQRefBlendT > 0)
                                  ? 0.28
                                  : ((exClip != nullptr || isPivZr || std::abs(wzCmdZr) > 0.30) ? 0.34 : 0.58);
            for (int j = 0; j < kNDof; ++j) {
                tauMusTgt[j] = clampd(musEffZr * (zrKpEff[j] * (qTgtNew[j] - qNow[j]) - zrKd[j] * qdNow[j]), zrTMinEff[j] * 0.60, zrTMaxEff[j] * 0.60);
            }
            decoder.predict(qNow, qdNow, tauMusTgt, ctrl76);
            for (int a = 0; a < kNMus; ++a) ctrl76[a] = clampd(ctrl76[a] * impairM[a], 0.0, 1.0);

            double musShareAcc = 0.0;
            for (int subI = 1; subI <= kNSub; ++subI) {
                double wSub = static_cast<double>(subI) / kNSub;
                for (int a = 0; a < model->nu; ++a) data->ctrl[a] = ctrl76[a];
                mj->fwdActuation(model, data);
                std::memset(data->qfrc_applied, 0, static_cast<size_t>(model->nv) * sizeof(mjtNum));
                double dotAT = 0.0, normT2 = 0.0;
                for (int j = 0; j < kNDof; ++j) {
                    double qSubJ = qPrev[j] + wSub * (qTgtNew[j] - qPrev[j]);
                    double armGravJ = (zrUseWp && ((j >= 11 && j < 25) || j < 6))
                        ? clampd(((j < 6) ? 0.35 : 1.0) * data->qfrc_bias[jntVadr[j]], -35.0, 35.0)
                        : 0.0;
                    double td = clampd(zrKpEff[j] * (qSubJ - data->qpos[jntQadr[j]]) + armGravJ, zrTMinEff[j], zrTMaxEff[j]) * impairJ[j];
                    double qa = data->qfrc_actuator[jntVadr[j]];
                    dotAT  += qa * td;
                    normT2 += td * td;
                    data->qfrc_applied[jntVadr[j]] = td - qa;
                }
                if (normT2 > 1e-4) musShareAcc += clampd(dotAT / normT2, 0.0, 1.0);
                // STRICT ZERO-ROOT-FORCE GUARANTEE: xfrc_applied[pelvis] == [0, 0, 0, 0, 0, 0] ALWAYS!
                std::memset(data->xfrc_applied, 0, static_cast<size_t>(6 * model->nbody) * sizeof(mjtNum));
                if (zrUseWp && (std::abs(zrRecoilF[0]) > 0.1 || std::abs(zrRecoilF[1]) > 0.1)) {
                    data->xfrc_applied[6 * thoraxId + 0] += zrRecoilF[0];
                    data->xfrc_applied[6 * thoraxId + 1] += zrRecoilF[1];
                    data->xfrc_applied[6 * thoraxId + 2] += zrRecoilF[2];
                }
                if (pushMag > 1.0) {
                    data->xfrc_applied[6 * pushBody + 0] += pushF[0];
                    data->xfrc_applied[6 * pushBody + 1] += pushF[1];
                    data->xfrc_applied[6 * pushBody + 2] += pushF[2];
                }
                mj->step(model, data);
            }
            qPrev = qTgtNew;
            lastExtFz = 0.0;
            lastMusShare = musShareAcc / static_cast<double>(kNSub);
            stepTolerance(0.02, 0.30);
            finishStep(zrUseWp ? "ZERO-ROOT V2 ARMED (0N/0Nm)" : (isV2 ? "ZERO-ROOT V2 CC0 RL (0N/0Nm)" : "ZERO-ROOT CC0 RL (0N/0Nm)"));
            return true;
        }

        // ---- BRANCH 3: Natural-Inertia 360-deg True Full-Gravity Jacobian VMC Locomotion ----
        setContactProfile(false);
        setSlideFriction(false);
        for (int i = 0; i < kNDof; ++i) model->dof_damping[jntVadr[i]] = dTot[i];
        if (postGetupRamp > 0) {
            --postGetupRamp;
            double rFrac = clampd(static_cast<double>(28 - postGetupRamp) / 28.0, 0.0, 1.0);
            double rampS = 0.5 - 0.5 * std::cos(kPi * rFrac);
            vTgt *= rampS;
            vyTgt *= rampS;
            if (postGetupRamp == 0) getupCompleted = false;
        }

        if (parkourMode == "slide") {
            targetYaw = wrapPi(slideYaw + clampd(wzTgt * 0.004, -0.02, 0.02));
            slideYaw = targetYaw;
        } else {
            targetYaw = wrapPi(targetYaw + wzTgt * 0.02);
        }
        // Tread-matched stair pacing (matches 34-36cm treads -> ZERO skipped steps & ZERO top-of-stairs skip!)
        if (onStairsDown)      vTgt = clampd(vTgt, -0.72, 0.70);
        else if (onStairsUp)   vTgt = clampd(vTgt, -0.95, 0.96);
        else if (stairUpW > 0.30) vTgt = clampd(vTgt, -1.05, 1.15);

        double vxErr = vTgt - vSmoothX;
        double aTgtX, jLimX;
        if (std::abs(vTgt) < 0.05 && std::abs(vyTgt) < 0.05 && std::abs(vSmoothX) > 0.35) {
            aTgtX = clampd(4.4 * vxErr, -6.2, 6.2);
            jLimX = 20.0;
        } else if (std::abs(vSmoothX) < 0.85 && (vxErr * (vTgt >= 0.0 ? 1.0 : -1.0)) > 0.0) {
            aTgtX = clampd(2.6 * vxErr, -2.45, 2.45);
            jLimX = 6.5;
        } else {
            aTgtX = clampd(3.2 * vxErr, -4.8, 3.8);
            jLimX = 14.0;
        }
        aFwdSmooth = clampd(aFwdSmooth + clampd(aTgtX - aFwdSmooth, -jLimX * 0.02, jLimX * 0.02), -6.2, 3.8);
        vSmoothX   = clampd(vSmoothX + aFwdSmooth * 0.02, -2.0, 5.0);
        if (std::abs(vTgt) < 0.02 && std::abs(vSmoothX) < 0.03 && std::abs(aFwdSmooth) < 0.15) {
            vSmoothX = 0.0; aFwdSmooth = 0.0;
        }

        double vyErr = vyTgt - vSmoothY;
        double aTgtY = clampd(4.8 * vyErr, -5.2, 5.2);
        aLatSmooth = clampd(aLatSmooth + clampd(aTgtY - aLatSmooth, -18.0 * 0.02, 18.0 * 0.02), -5.2, 5.2);
        vSmoothY   = clampd(vSmoothY + aLatSmooth * 0.02, -1.8, 1.8);
        if (std::abs(vyTgt) < 0.02 && std::abs(vSmoothY) < 0.03 && std::abs(aLatSmooth) < 0.15) {
            vSmoothY = 0.0; aLatSmooth = 0.0;
        }

        vSmooth = std::hypot(vSmoothX, vSmoothY);
        double strafeW = (std::abs(vSmoothY) > 0.10) ? clampd(std::abs(vSmoothY) / std::max(vSmooth, 0.35), 0.0, 1.0) : 0.0;
        double backW   = (vSmoothX < -0.10) ? clampd((-vSmoothX) / std::max(vSmooth, 0.35), 0.0, 1.0) : 0.0;

        double dvX = vLocX - vSmoothX, dvY = vLocY - vSmoothY;
        bool onCurbStep = (stepUpSmooth > 0.04) || (stepUp > 0.06) || onStairsUp || onStairsDown;
        bool heavyTrip  = !onCurbStep && ((tripF > 250.0 && vSmooth > 0.75) || (bodyHitF > 260.0));
        bool lightBump  = !onCurbStep && !heavyTrip && (tripF > 110.0 || bodyHitF > 120.0);
        if (pushMag > 120.0) staggerTimer = 44;
        else if (heavyTrip)  staggerTimer = std::max(staggerTimer, 34);
        else if (lightBump)  staggerTimer = std::max(staggerTimer, 12);
        else if (staggerTimer > 0) --staggerTimer;

        double targetInt = 1.0;
        if (pushMag > 120.0) targetInt = 0.22;
        else if (heavyTrip)  targetInt = 0.30;
        else if (lightBump)  targetInt = 0.72;
        else if (staggerTimer > 0) {
            double rec = 1.0 - (static_cast<double>(staggerTimer) / 44.0);
            targetInt = 0.24 + 0.76 * std::pow(rec, 1.25);
        } else if (postGetupRamp > 0) {
            targetInt = 0.94 + 0.06 * (1.0 - static_cast<double>(postGetupRamp) / 28.0);
        }
        balanceIntegrity += ((targetInt < balanceIntegrity) ? 0.55 : 0.14) * (targetInt - balanceIntegrity);
        double stumbleW = clampd((0.92 - balanceIntegrity) / 0.70, 0.0, 1.0);

        double lFNow = data->sensordata[0] + data->sensordata[1] + data->sensordata[2];
        double rFNow = data->sensordata[4] + data->sensordata[5] + data->sensordata[6];
        bool inDropAir = (dropH > 0.14) && ((lFNow + rFNow) < 25.0);
        if (inDropAir) {
            ++airDropSteps;
        } else {
            if (airDropSteps >= 4) landingAbsorbT = 18;
            airDropSteps = 0;
        }
        if (landingAbsorbT > 0) --landingAbsorbT;
        double landW = static_cast<double>(landingAbsorbT) / 18.0;

        bool onStairsNow = onStairsUp || onStairsDown;
        double zGAlpha = onStairsNow ? 0.28 : ((zGBase > zGroundSmooth) ? 0.42 : 0.22);
        zGroundSmooth  += zGAlpha * (zGBase - zGroundSmooth);
        slopeSmooth    += 0.14 * (slope - slopeSmooth);
        stepUpSmooth   += ((stepUp > stepUpSmooth) ? 0.36 : 0.18) * (stepUp - stepUpSmooth);
        stairDescSmooth+= ((stairDesc > stairDescSmooth) ? 0.36 : 0.18) * (stairDesc - stairDescSmooth);
        double stairUpTgt = onStairsUp ? 1.0 : 0.0;
        stairUpW += ((stairUpTgt > stairUpW) ? 0.30 : 0.07) * (stairUpTgt - stairUpW);
        double stairBlend = clampd(std::max(stairUpW, stairDescSmooth / 0.14), 0.0, 1.0);
        bool onStairsActive = onStairsNow || (stairBlend > 0.12);

        // ---- Multi-Height Parkour + Manual Athletic Jump & Sprint-Slide State Machine ----
        if (parkourCooldown > 0) --parkourCooldown;
        // Allow triggering slide/jump seamlessly even during a brief 40ms sprint-stride flight phase!
        const bool canGroundAct = (!inDropAir) && (((lFNow + rFNow) > 45.0) || ((pzCur - zP) < 1.16));
        const double vFwdNow = std::max(vSmoothX, std::max(0.0, vLocX));
        // 1) Explicit player-commanded Tactical Sprint-Slide ([Ctrl] / [C] / [X]) with 0.20s input buffer
        if (slideBufferT > 0 && parkourMode.empty() && slideCooldown == 0 && canGroundAct &&
            vFwdNow > 1.15 && stumbleW < 0.35)
        {
            slideBufferT   = 0;
            parkourMode    = "slide";
            parkourT       = 0;
            parkourDur     = 54; // 1.08s: 0.18s drop-in -> 0.58s low baseball glide -> 0.32s athletic pop-up
            parkourStartZ  = zGBase;
            parkourTargetZ = zGBase;
            slideYaw       = targetYaw;
            slideInitSpd   = clampd(vFwdNow * 1.18, 4.15, 4.85);
            vSmoothX       = slideInitSpd;
            vSmoothY       = 0.0;
            double ctS = std::cos(slideYaw), stS = std::sin(slideYaw);
            data->qvel[0]  = slideInitSpd * ctS;
            data->qvel[1]  = slideInitSpd * stS;
            data->qvel[2]  = std::min(data->qvel[2], -1.15);
        }
        // 2) Explicit player-commanded Athletic Ballistic Jump ([Space]) with 0.20s input buffer
        else if (jumpBufferT > 0 && parkourMode.empty() && jumpCooldown == 0 && canGroundAct && stumbleW < 0.35) {
            jumpBufferT    = 0;
            parkourMode    = "jump";
            parkourT       = 0;
            parkourDur     = 42; // up to 0.84s full ballistic arc (exits early on touchdown!)
            parkourStartZ  = zGBase;
            parkourTargetZ = zGBase;
            jumpCooldown   = 28;
            double ctJ = std::cos(targetYaw), stJ = std::sin(targetYaw);
            double vzJump = (vSmoothX > 2.2) ? 3.95 : (vSmoothX > 0.8 ? 3.75 : 3.60);
            data->qvel[2] = std::max(data->qvel[2], vzJump);
            if (vSmoothX > 0.5) {
                data->qvel[0] += 0.36 * ctJ;
                data->qvel[1] += 0.36 * stJ;
            }
        }
        // 3) Autonomous Raycast Parkour (Hurdle | Speed Vault | Ledge Mantle | Gap Leap)
        else {
            const bool vaultNearGround = (pkObs == "vault") && (std::min(data->xpos[3 * lFootId + 2] - zL, data->xpos[3 * rFootId + 2] - zR) < 0.12);
            if (cmd.enableParkour && parkourMode.empty() && parkourCooldown == 0 && !pkObs.empty() &&
                vSmoothX > 0.75 && ((lFNow + rFNow) > 80.0 || vaultNearGround) && stumbleW < 0.25)
            {
                parkourMode    = pkObs;
                parkourT       = 0;
                parkourStartZ  = zGBase;
                parkourTargetZ = (pkObs == "mantle") ? (zGBase + pkH) : zGBase;
                double ctPk = std::cos(targetYaw), stPk = std::sin(targetYaw);
                if (pkObs == "hurdle") {
                    parkourDur = 28;
                    data->qvel[2] = std::max(data->qvel[2], 3.82);
                    data->qvel[0] += 0.48 * ctPk; data->qvel[1] += 0.48 * stPk;
                } else if (pkObs == "vault") {
                    parkourDur = 34;
                    data->qvel[2] = std::max(data->qvel[2], 3.45);
                    data->qvel[0] += 0.56 * ctPk; data->qvel[1] += 0.56 * stPk;
                } else if (pkObs == "mantle") {
                    parkourDur = 52;
                    data->qvel[0] *= 0.35;
                    data->qvel[1] *= 0.35;
                    vSmoothX = std::min(vSmoothX, 0.75);
                    data->qvel[2] = std::max(data->qvel[2], 4.45);
                } else if (pkObs == "gap") {
                    parkourDur = 34;
                    data->qvel[2] = std::max(data->qvel[2], 3.65);
                    data->qvel[0] += 1.00 * ctPk; data->qvel[1] += 1.00 * stPk;
                }
            }
        }
        if (parkourMode == "slide") {
            double uS = clampd(static_cast<double>(parkourT) / std::max(parkourDur, 1), 0.0, 1.0);
            double decel = 1.0 - 0.25 * clampd(uS / 0.80, 0.0, 1.0);
            double popBoost = (uS > 0.76) ? (0.45 * clampd((uS - 0.76) / 0.24, 0.0, 1.0)) : 0.0;
            vSmoothX = std::max(2.60, slideInitSpd * decel + popBoost);
            vSmoothY = 0.0;
            vSmooth  = vSmoothX;
            staggerTimer = 0;
            balanceIntegrity = std::max(balanceIntegrity, 0.98);
            stumbleW = 0.0;
        }
        if (!parkourMode.empty()) {
            ++parkourT;
            double minFzPk = std::min(data->xpos[3 * lFootId + 2], data->xpos[3 * rFootId + 2]);
            bool landedEarly = false;
            if (parkourMode == "jump") {
                landedEarly = (parkourT > 16) && ((lFNow + rFNow) > 150.0) &&
                              (data->qvel[2] <= 0.15) && (minFzPk < (zP + 0.24));
            } else if (parkourMode != "mantle" && parkourMode != "slide") {
                landedEarly = parkourT > ((parkourMode == "vault") ? 26 : 16) && (lFNow + rFNow) > 140.0 &&
                              data->qvel[2] <= 0.2 && minFzPk < (zP + 0.25) && (parkourMode == "gap" || zP < parkourStartZ + 0.14);
            }
            bool mantleDone  = (parkourMode == "mantle") && parkourT > 44 && zP > (parkourTargetZ - 0.15) &&
                               pzCur > (parkourTargetZ + 0.86) && (lFNow + rFNow) > 120.0;
            if (parkourT >= parkourDur || landedEarly || mantleDone) {
                const bool wasSlide = (parkourMode == "slide");
                const bool wasJump  = (parkourMode == "jump");
                if (parkourMode != "mantle" && !wasSlide) landingAbsorbT = wasJump ? 18 : 18;
                if (parkourMode == "vault" || wasSlide) {
                    double lfFwdEx = cyC * (data->xpos[3 * lFootId + 0] - pposCur[0]) + syC * (data->xpos[3 * lFootId + 1] - pposCur[1]);
                    double rfFwdEx = cyC * (data->xpos[3 * rFootId + 0] - pposCur[0]) + syC * (data->xpos[3 * rFootId + 1] - pposCur[1]);
                    phase = (lfFwdEx >= rfFwdEx) ? 0.96 : 0.46;
                }
                if (wasSlide) {
                    slideCooldown = 30;
                    vSmoothX = std::max(vSmoothX, 2.70);
                }
                parkourMode.clear();
                parkourCooldown = (wasJump || wasSlide) ? 14 : 28;
                zGroundSmooth = zGBase;
                balanceIntegrity = std::max(balanceIntegrity, 0.96);
                staggerTimer = 0;
                vIntXY[0] = vIntXY[1] = 0.0; zIntErr = 0.0;
            }
        }
        setSlideFriction(parkourMode == "slide");

        // Exact Zero-Slip Kinematic Gait Selection
        const double vWalkTrue = clipTrueSpd[1];
        const double vJogTrue  = clipTrueSpd[2];
        const double vWalkB    = blend.speed[1];
        const double vJogB     = blend.speed[2];
        const double vRealFwd  = std::max(0.0, vLocX);
        const double vRealMag  = std::hypot(vLocX, vLocY);
        const double stanceSlipFwd = measureStanceSlipFwd(yawCur);
        const bool isBraking = (vSmoothX >= 0.0 && aFwdSmooth < -0.35 && strafeW < 0.40);
        const bool isBlocked = (vSmoothX > 0.65 && strafeW < 0.40) && (vRealFwd < 0.78 * vSmoothX);

        double vPose = 0.0, cad = 0.0, rzOffBlend = 0.0, turnInPlaceW = 0.0;
        if (stumbleW > 0.20) {
            double vEff = clampd(std::abs(vLocX) + 0.50 * std::abs(vLocY), 0.14, 2.60);
            double dirSgn = (vLocX < -0.14) ? -1.0 : 1.0;
            if (vEff >= 0.24) {
                double cadZ;
                worldSpdToBlend(vEff, vPose, cadZ, rzOffBlend);
                vPose = std::min(vPose, vJogB);
                cad   = dirSgn * cadZ * (1.0 + 0.12 * stumbleW);
            }
        } else if (strafeW > 0.45 && vSmooth > 0.12) {
            double vEff = 0.65 * vRealMag + 0.35 * vSmooth;
            double vPoseBase, cadZ;
            worldSpdToBlend(std::min(vEff, vWalkTrue), vPoseBase, cadZ, rzOffBlend);
            vPose = vPoseBase * (1.0 - 0.65 * strafeW);
            cad   = clampd(vEff / 0.86, 0.55, 1.55) * ((vSmoothX < -0.25) ? -1.0 : 1.0);
        } else if (backW > 0.45 && vSmooth > 0.10) {
            double vBackEff = 0.65 * std::max(0.0, -vLocX) + 0.35 * std::abs(vSmoothX);
            double cadZ;
            worldSpdToBlend(std::min(vBackEff, vWalkTrue * 1.15), vPose, cadZ, rzOffBlend);
            vPose = std::min(vPose, vWalkB);
            cad   = -cadZ;
        } else if (vSmooth < 0.14 && vRealMag < 0.14 && std::abs(wzTgt) > 0.28) {
            turnInPlaceW = clampd((std::abs(wzTgt) - 0.24) / 1.15, 0.0, 1.0);
            cad          = 0.58 + 0.58 * turnInPlaceW;
            vPose        = 0.26 * vWalkB * turnInPlaceW;
            rzOffBlend   = interp1D(vPose, lutBspd.data(), lutRzOff.data(), 33);
        } else if (vSmooth < 0.06 && vRealMag < 0.08) {
            cad = 0.0; phase = 0.26; vPose = 0.0;
        } else if (isBraking || isBlocked) {
            double vGait = 0.90 * vRealFwd + 0.10 * vSmooth;
            if (vGait >= 0.10) worldSpdToBlend(vGait, vPose, cad, rzOffBlend);
        } else if (vSmooth < vWalkTrue) {
            vPose      = std::min(vWalkB, vSmooth * 1.85);
            rzOffBlend = interp1D(vPose, lutBspd.data(), lutRzOff.data(), 33);
            cad        = blend.cadence[1] * (0.60 + 0.40 * (vSmooth / std::max(vWalkTrue, 0.5)));
        } else {
            double vGait = 0.32 * vRealFwd + 0.68 * vSmooth;
            worldSpdToBlend(vGait, vPose, cad, rzOffBlend);
        }

        if (cad > 0.05 && std::abs(stanceSlipFwd) > 0.05 && stumbleW <= 0.20 && strafeW < 0.35 && backW < 0.35) {
            cad = clampd(cad * (1.0 + clampd(0.38 * stanceSlipFwd, -0.35, 0.35)), 0.0, 2.35);
        }
        if ((onStairsDown || onStairsUp) && parkourMode.empty() && stumbleW <= 0.20) {
            if (onStairsDown) {
                vPose = std::min(vPose, 0.58 * vWalkB);
                cad   = clampd(std::max(vRealFwd, 0.55) / 0.64, 0.85, 1.22);
            } else {
                cad   = clampd(std::max(vRealFwd, 0.62) / 0.68, 0.82, 1.28);
            }
        }

        phase = std::fmod(phase + cad * 0.02, 1.0);
        if (phase < 0.0) phase += 1.0;

        BlendSample sRef = blend.sampleFull(vPose, phase);
        double cadNom   = std::max(blend.sampleCadence(vPose), 0.2);
        double cadRatio = (std::abs(cad) > 0.0) ? (cad / cadNom) : 0.0;

        // Blend real 200 Hz clinical optical CC0 1.0 Lencioni stair_up / stair_dn mocap on staircases!
        double descWPre = clampd(stairDescSmooth / 0.16, 0.0, 1.0);
        double wSuMocap = 0.0, wSdMocap = 0.0;
        if (stumbleW <= 0.20 && parkourMode.empty() && strafeW < 0.35 && backW < 0.35) {
            if (stairUpW > 0.06 && blend.dirStairUp.valid) {
                BlendSample sst = blend.sampleDir(blend.dirStairUp, phase);
                wSuMocap = clampd((stairUpW - 0.06) / 0.42, 0.0, 1.0) * 0.78;
                for (int j = 0; j < kNDof; ++j) {
                    sRef.q[j]  = (1.0 - wSuMocap) * sRef.q[j]  + wSuMocap * sst.q[j];
                    sRef.qd[j] = (1.0 - wSuMocap) * sRef.qd[j] + wSuMocap * sst.qd[j];
                }
                sRef.rz    = (1.0 - wSuMocap) * sRef.rz    + wSuMocap * sst.rz;
                sRef.vz    = (1.0 - wSuMocap) * sRef.vz    + wSuMocap * sst.vz;
                sRef.pitch = (1.0 - wSuMocap) * sRef.pitch + wSuMocap * sst.pitch;
                sRef.roll  = (1.0 - wSuMocap) * sRef.roll  + wSuMocap * sst.roll;
                sRef.yaw   = (1.0 - wSuMocap) * sRef.yaw   + wSuMocap * sst.yaw;
                sRef.lat  *= (1.0 - wSuMocap);
                sRef.vlat *= (1.0 - wSuMocap);
                cadRatio   = std::abs(cad) / std::max(blend.dirStairUp.cadence, 0.35);
            } else if (descWPre > 0.06 && blend.dirStairDn.valid) {
                BlendSample sst = blend.sampleDir(blend.dirStairDn, phase);
                wSdMocap = clampd((descWPre - 0.06) / 0.42, 0.0, 1.0) * 0.78;
                for (int j = 0; j < kNDof; ++j) {
                    sRef.q[j]  = (1.0 - wSdMocap) * sRef.q[j]  + wSdMocap * sst.q[j];
                    sRef.qd[j] = (1.0 - wSdMocap) * sRef.qd[j] + wSdMocap * sst.qd[j];
                }
                sRef.rz    = (1.0 - wSdMocap) * sRef.rz    + wSdMocap * sst.rz;
                sRef.vz    = (1.0 - wSdMocap) * sRef.vz    + wSdMocap * sst.vz;
                sRef.pitch = (1.0 - wSdMocap) * sRef.pitch + wSdMocap * sst.pitch;
                sRef.roll  = (1.0 - wSdMocap) * sRef.roll  + wSdMocap * sst.roll;
                sRef.yaw   = (1.0 - wSdMocap) * sRef.yaw   + wSdMocap * sst.yaw;
                sRef.lat  *= (1.0 - wSdMocap);
                sRef.vlat *= (1.0 - wSdMocap);
                cadRatio   = std::abs(cad) / std::max(blend.dirStairDn.cadence, 0.35);
            }
        }

        // Blend authentic 100STYLE (CC-BY 4.0) directional mocap for strafe, backpedal & living idle!
        const bool hasDirMocap = blend.dirBack.valid && blend.dirStrafeL.valid;
        if (stumbleW <= 0.20 && parkourMode.empty()) {
            if (strafeW > 0.45 && vSmooth > 0.12 && blend.dirStrafeL.valid && blend.dirStrafeR.valid) {
                const DirClip& dc = (vSmoothY >= 0.0) ? blend.dirStrafeL : blend.dirStrafeR;
                BlendSample sd = blend.sampleDir(dc, phase);
                double wBase = clampd((strafeW - 0.35) / 0.45, 0.0, 1.0);
                double wUp   = 0.70 * wBase;
                double wLg   = 0.72 * wBase;
                for (int j = 0; j < 25; ++j) {
                    sRef.q[j]  = (1.0 - wUp) * sRef.q[j]  + wUp * sd.q[j];
                    sRef.qd[j] = (1.0 - wUp) * sRef.qd[j] + wUp * sd.qd[j];
                }
                for (int j = 25; j < kNDof; ++j) {
                    sRef.q[j]  = (1.0 - wLg) * sRef.q[j]  + wLg * sd.q[j];
                    sRef.qd[j] = (1.0 - wLg) * sRef.qd[j] + wLg * sd.qd[j];
                }
                sRef.rz    = (1.0 - wLg) * sRef.rz    + wLg * sd.rz;
                sRef.vz    = (1.0 - wLg) * sRef.vz    + wLg * sd.vz;
                sRef.pitch = (1.0 - wUp) * sRef.pitch + wUp * sd.pitch;
                sRef.roll  = ((1.0 - wUp) * sRef.roll + wUp * sd.roll) * (1.0 - 0.85 * wBase);
                sRef.yaw   = (1.0 - wUp) * sRef.yaw   + wUp * sd.yaw;
                // Keep torso upright during lateral strafe cuts (no sideways tilt!)
                sRef.q[1] *= (1.0 - 0.75 * wBase);
                sRef.q[4] *= (1.0 - 0.75 * wBase);
                cadRatio   = std::abs(cad) / std::max(dc.cadence, 0.3);
            } else if (backW > 0.45 && vSmooth > 0.10 && blend.dirBack.valid) {
                BlendSample sd = blend.sampleDir(blend.dirBack, 1.0 - phase);
                double wd = clampd((backW - 0.35) / 0.45, 0.0, 1.0);
                for (int j = 0; j < kNDof; ++j) {
                    sRef.q[j]  = (1.0 - wd) * sRef.q[j]  + wd * sd.q[j];
                    sRef.qd[j] = (1.0 - wd) * sRef.qd[j] + wd * sd.qd[j];
                }
                sRef.rz    = (1.0 - wd) * sRef.rz    + wd * sd.rz;
                sRef.vz    = (1.0 - wd) * sRef.vz    + wd * sd.vz;
                sRef.pitch = (1.0 - wd) * sRef.pitch + wd * sd.pitch;
                sRef.roll  = (1.0 - wd) * sRef.roll  + wd * sd.roll;
                sRef.yaw   = (1.0 - wd) * sRef.yaw   + wd * sd.yaw;
                cadRatio   = std::abs(cad) / std::max(blend.dirBack.cadence, 0.3);
            } else if (vSmooth < 0.08 && vRealMag < 0.08 && turnInPlaceW < 0.05 && blend.dirIdle.valid) {
                BlendSample sd = blend.sampleDir(blend.dirIdle, std::fmod(simTime * 0.40, 1.0));
                for (int j = 0; j < kNDof; ++j) {
                    sRef.q[j]  = 0.20 * sRef.q[j] + 0.80 * sd.q[j];
                    sRef.qd[j] = 0.20 * sRef.qd[j] + 0.80 * sd.qd[j];
                }
                sRef.rz    = 0.20 * sRef.rz + 0.80 * sd.rz;
                sRef.vz    = 0.0;
                sRef.pitch = sd.pitch;
                sRef.roll  = sd.roll;
                sRef.yaw   = sd.yaw;
                cadRatio   = 0.0;
            }
        }
        // Pure Real-Optical Tactical Combat Glide (centered under CoM, fades smoothly during lateral strafe — zero Quaternius crouch_walk!)
        const bool hasActiveWeaponPre = (cmd.weapon.weaponType != WeaponType::None && cmd.weapon.stance != WeaponStance::None && !wpDropped);
        double wpCombatW = 0.0;
        if (hasActiveWeaponPre && wpStanceBlend > 0.15 && parkourMode.empty() && stumbleW < 0.35) {
            wpCombatW = wpStanceBlend;
            double wLegC = wpCombatW * (1.0 - 0.72 * strafeW);
            double hipSc = 1.0 - 0.08 * wLegC;
            sRef.q[25]  = sRef.q[25] * hipSc - 0.15 * wLegC;
            sRef.q[32]  = sRef.q[32] * hipSc - 0.15 * wLegC;
            sRef.qd[25] *= hipSc;
            sRef.qd[32] *= hipSc;
            sRef.q[28]  = std::max(sRef.q[28] + 0.15 * wLegC, 0.22 * wLegC);
            sRef.q[35]  = std::max(sRef.q[35] + 0.15 * wLegC, 0.22 * wLegC);
            sRef.q[29] -= 0.05 * wLegC;
            sRef.q[36] -= 0.05 * wLegC;
            sRef.rz    -= 0.026 * wLegC;
        }
        double vzRef    = sRef.vz * cadRatio;

        double walkW     = clampd((vWalkTrue + 0.45 - vSmooth) / 0.40, 0.0, 1.0);
        double jogW      = clampd((vSmooth - vWalkTrue) / std::max(0.5 * (vJogTrue - vWalkTrue), 0.25), 0.0, 1.0)
                         * clampd((vJogTrue + 0.85 - vSmooth) / 0.60, 0.0, 1.0);
        double midBlendW = clampd(1.0 - std::abs(vPose - 2.10) / 0.70, 0.0, 1.0);
        double rzLocal   = sRef.rz + rzOffBlend - 0.30 * jogW * (sRef.rz - rzJogMean) - 0.002 * walkW;
        if (backW > 0.35) rzLocal = std::min(rzLocal, 0.935);
        double slopeMargin = 0.036 * std::max(0.0, slopeSmooth) - 0.025 * std::max(0.0, -slopeSmooth);
        double descW       = clampd(stairDescSmooth / 0.16, 0.0, 1.0);
        double stairCrouch = -0.012 * stairUpW - 0.056 * descW;
        double rzDes     = zGroundSmooth + rzLocal + slopeMargin + stairCrouch - 0.032 * stumbleW - 0.055 * std::pow(landW, 1.2);
        double vzClean   = vzRef * (1.0 - 0.30 * jogW);
        if (onStairsActive) vzClean = clampd(vzClean, -0.45, 0.40);

        std::array<double, kNDof> qDes{};
        for (int j = 0; j < kNDof; ++j) qDes[j] = sRef.q[j] + velLead[j] * (sRef.qd[j] * cadRatio);

        // 1. Breathing idle
        double idleW = clampd((0.18 - vSmooth) / 0.18, 0.0, 1.0);
        if (idleW > 0.0) {
            double br = std::sin(2.0 * kPi * 0.28 * simTime);
            qDes[3]  += 0.025 * br * idleW;
            qDes[12] += 0.02  * br * idleW;
            qDes[19] += 0.02  * br * idleW;
            qDes[1]  += 0.015 * std::sin(2.0 * kPi * 0.14 * simTime) * idleW;
        }

        // 2. Early-swing foot clearance + real human vertical-shin stair ascent + pumping bent arms!
        const bool hasActiveWeapon = (cmd.weapon.weaponType != WeaponType::None && cmd.weapon.stance != WeaponStance::None && !wpDropped);
        const double* lfP = data->xpos + 3 * lFootId;
        const double* rfP = data->xpos + 3 * rFootId;
        double lfRelX = cyC * (lfP[0] - pposCur[0]) + syC * (lfP[1] - pposCur[1]);
        double rfRelX = cyC * (rfP[0] - pposCur[0]) + syC * (rfP[1] - pposCur[1]);
        double frontFootX = std::max(lfRelX, rfRelX);
        double sagNow = std::max(0.0, rzDes - pzCur);
        double lSw = 0.0, rSw = 0.0;
        if (vSmooth > 0.05 || vRealFwd > 0.10 || frontFootX < -0.16 || turnInPlaceW > 0.05) {
            lSw = std::max(0.0, std::sin(2.0 * kPi * (phase - 0.45)));
            rSw = std::max(0.0, std::sin(2.0 * kPi * (phase + 0.05)));
            if (frontFootX < -0.16 && std::max(lSw, rSw) < 0.65) {
                if (lFNow <= rFNow) lSw = std::max(lSw, 0.85);
                else rSw = std::max(rSw, 0.85);
            }
            double normW    = (stumbleW < 0.25) ? 1.0 : 0.0;
            double upSlp    = std::max(0.0, slopeSmooth);
            double liftDamp = 1.0 - 0.70 * stairBlend;
            double sagLift  = clampd((sagNow - 0.015) * 4.2, 0.0, 0.48) * liftDamp;
            double trailLift= clampd((-0.12 - frontFootX) * 2.6, 0.0, 0.55) * (1.0 - 0.25 * backW) * liftDamp;
            double hpTrK    = 1.25 - 0.40 * wpCombatW;
            double extraKn  = normW * (0.08 * walkW + 0.22 * midBlendW + 1.45 * upSlp) * (1.0 - 0.25 * wpCombatW) + sagLift + trailLift + 0.30 * turnInPlaceW;
            double extraHp  = normW * (-0.18 * walkW - 0.16 * midBlendW - 0.90 * upSlp) * (1.0 - 0.25 * wpCombatW) - 0.70 * sagLift - hpTrK * trailLift * (1.0 - strafeW) - 0.20 * turnInPlaceW;
            double extraAk  = normW * (-0.16 * walkW - 0.16 * midBlendW - 0.70 * upSlp) * (1.0 - 0.25 * wpCombatW) - 0.45 * (sagLift + trailLift) - 0.14 * turnInPlaceW;
            qDes[28] += extraKn * lSw;
            qDes[35] += extraKn * rSw;
            qDes[25] += extraHp * lSw;
            qDes[32] += extraHp * rSw;
            qDes[29] += extraAk * lSw;
            qDes[36] += extraAk * rSw;
            if (stairUpW > 0.04 || stepUpSmooth > 0.02) {
                double suW = clampd(std::max(stairUpW, stepUpSmooth / 0.16), 0.0, 1.0);
                double procSu = 1.0 - 0.72 * wSuMocap;
                double stSc = 1.0 - 0.12 * suW * procSu;
                qDes[25] *= stSc;
                qDes[32] *= stSc;
                double lSwStair = clampd(1.75 * std::sin(2.0 * kPi * (phase - 0.37)), 0.0, 1.0);
                double rSwStair = clampd(1.75 * std::sin(2.0 * kPi * (phase + 0.13)), 0.0, 1.0);
                double riserEff = stepUpSmooth * procSu + std::max(0.0, stepUpSmooth - 0.14) * (1.0 - procSu) * 1.45;
                qDes[28] += (5.10 * riserEff) * lSwStair + 0.10 * suW * procSu * (1.0 - lSwStair);
                qDes[35] += (5.10 * riserEff) * rSwStair + 0.10 * suW * procSu * (1.0 - rSwStair);
                qDes[25] -= (3.65 * riserEff) * lSwStair + 0.05 * suW * procSu * (1.0 - lSwStair);
                qDes[32] -= (3.65 * riserEff) * rSwStair + 0.05 * suW * procSu * (1.0 - rSwStair);
                qDes[29] -= (1.55 * riserEff) * lSwStair + 0.06 * suW * procSu * (1.0 - lSwStair);
                qDes[36] -= (1.55 * riserEff) * rSwStair + 0.06 * suW * procSu * (1.0 - rSwStair);
                if (lSwStair > 0.12 && qDes[25] < -0.14) qDes[28] = std::max(qDes[28], -1.04 * qDes[25] + 0.10);
                if (rSwStair > 0.12 && qDes[32] < -0.14) qDes[35] = std::max(qDes[35], -1.04 * qDes[32] + 0.10);
                qDes[0] += (0.14 * procSu - 0.04 * wSuMocap) * stairUpW;
                qDes[3] += (0.06 * procSu - 0.03 * wSuMocap) * stairUpW;
                qDes[6] -= 0.12 * stairUpW;
                if (!hasActiveWeapon && procSu > 0.20) {
                    double armSw = std::sin(2.0 * kPi * (phase - 0.42));
                    double awP = 0.60 * stairUpW * procSu, ewP = 0.75 * stairUpW * procSu;
                    qDes[11] = (1.0 - awP) * qDes[11] + awP * (-0.18 + 0.34 * armSw);
                    qDes[18] = (1.0 - awP) * qDes[18] + awP * (-0.18 - 0.34 * armSw);
                    qDes[14] = (1.0 - ewP) * qDes[14] + ewP * (-0.88);
                    qDes[21] = (1.0 - ewP) * qDes[21] + ewP * (-0.88);
                }
            }
            // 2B. True Olympic Sprinter Opposite Arm Pumping, Counter-Rotating Shoulders & Explosive Knee Drive!
            // Replaces Riglet CC0 jog/sprint's behind-the-back arm offsets (+25..+55 deg) with crisp AAA forward-to-back pumping!
            if (!hasActiveWeapon && parkourMode.empty() && stumbleW < 0.25 && strafeW < 0.35 && backW < 0.35 && !onStairsActive) {
                double runW    = clampd((vSmooth - 1.25) / 1.30, 0.0, 1.0);
                double sprintW = clampd((vSmooth - 2.35) / 1.45, 0.0, 1.0);
                if (runW > 0.02) {
                    double sPh   = std::sin(2.0 * kPi * (phase - 0.45)); // +1: L leg fwd, -1: R leg fwd
                    double wArm  = 0.90 * runW;
                    double ampSh = 0.56 + 0.44 * sprintW; // swings -56 deg forward to +48 deg back!
                    double lShFl = -0.08 + ampSh * sPh;
                    double rShFl = -0.08 - ampSh * sPh;
                    double armAb = 0.24 + 0.08 * sprintW; // clean clearance outside hips/ribs
                    double armRt = 0.12;                  // kill inward behind-back shoulder twist!
                    double lElb  = -1.44 - 0.34 * std::max(0.0, -sPh) + 0.28 * std::max(0.0,  sPh);
                    double rElb  = -1.44 - 0.34 * std::max(0.0,  sPh) + 0.28 * std::max(0.0, -sPh);
                    qDes[11] = (1.0 - wArm) * qDes[11] + wArm * lShFl;
                    qDes[18] = (1.0 - wArm) * qDes[18] + wArm * rShFl;
                    qDes[12] = (1.0 - wArm) * qDes[12] + wArm * armAb;
                    qDes[19] = (1.0 - wArm) * qDes[19] + wArm * armAb;
                    qDes[13] = (1.0 - wArm) * qDes[13] + wArm * armRt;
                    qDes[20] = (1.0 - wArm) * qDes[20] + wArm * armRt;
                    qDes[14] = (1.0 - wArm) * qDes[14] + wArm * lElb;
                    qDes[21] = (1.0 - wArm) * qDes[21] + wArm * rElb;
                    // Athletic hip-shoulder counter-torsion & high-speed knee drive
                    qDes[2]  += 0.09 * runW * sPh;
                    qDes[5]  += 0.16 * runW * sPh;
                    qDes[25] -= 0.16 * sprintW * lSw;
                    qDes[32] -= 0.16 * sprintW * rSw;
                    qDes[28] += 0.22 * sprintW * lSw;
                    qDes[35] += 0.22 * sprintW * rSw;
                }
            }
        }

        // 3. Accel/braking spine inertia + hip compensation + vestibulocollic gaze
        double pitchInTgt = clampd(0.030 * aFwdSmooth, -0.15, 0.14);
        pitchInSmooth += 0.18 * (pitchInTgt - pitchInSmooth);
        double slopePitchEff = slopeSmooth * (1.0 - stairBlend);
        double pitchExtra = pitchInSmooth + 0.40 * slopePitchEff;
        qDes[25] -= 0.95 * pitchExtra; qDes[32] -= 0.95 * pitchExtra;
        qDes[0]  += 0.36 * pitchInSmooth + 0.24 * std::max(0.0, slopePitchEff);
        qDes[3]  += 0.24 * pitchInSmooth;
        qDes[6]  -= 0.55 * (pitchInSmooth + 0.40 * slopePitchEff);

        // 4. Drop anticipation & athletic landing crouch (no kneeling!)
        if (inDropAir && airDropSteps >= 3) {
            qDes[25] -= 0.18; qDes[32] -= 0.18;
            qDes[28] += 0.30; qDes[35] += 0.30;
            qDes[29] -= 0.14; qDes[36] -= 0.14;
        }
        if (landW > 0.02) {
            qDes[0] += 0.15 * landW;
            qDes[25] -= 0.24 * landW; qDes[32] -= 0.24 * landW;
            qDes[28] += 0.42 * landW; qDes[35] += 0.42 * landW;
            qDes[29] -= 0.18 * landW; qDes[36] -= 0.18 * landW;
            qDes[12] += 0.24 * landW; qDes[19] += 0.24 * landW;
            qDes[14] = std::min(qDes[14], -0.82);
            qDes[21] = std::min(qDes[21], -0.82);
        }

        // 5. Capture-point & bent-elbow guard-arm stagger reflexes
        if (stumbleW > 0.05) {
            double latN = clampd(dvY / 1.0, -1.0, 1.0);
            double fwdN = clampd(dvX / 1.0, -1.0, 1.0);
            qDes[12] += 0.36 * stumbleW + 0.18 * std::max(0.0, -latN);
            qDes[19] += 0.36 * stumbleW + 0.18 * std::max(0.0,  latN);
            qDes[11] = (1.0 - 0.65 * stumbleW) * qDes[11] + (0.65 * stumbleW) * (-0.42 - 0.25 * std::max(0.0, -fwdN));
            qDes[18] = (1.0 - 0.65 * stumbleW) * qDes[18] + (0.65 * stumbleW) * (-0.42 - 0.25 * std::max(0.0, -fwdN));
            qDes[14] = (1.0 - 0.80 * stumbleW) * qDes[14] + (0.80 * stumbleW) * (-1.18);
            qDes[21] = (1.0 - 0.80 * stumbleW) * qDes[21] + (0.80 * stumbleW) * (-1.18);
            qDes[0] += clampd(0.18 * stumbleW + 0.18 * std::max(0.0, fwdN) + (heavyTrip ? 0.20 : 0.0), -0.10, 0.36);
            qDes[1] += clampd(-0.22 * latN * stumbleW, -0.26, 0.26);
            qDes[26] += clampd(0.10 * stumbleW + 0.26 * std::max(0.0,  latN), 0.0, 0.42);
            qDes[33] += clampd(0.10 * stumbleW + 0.26 * std::max(0.0, -latN), 0.0, 0.42);
            qDes[28] += 0.18 * stumbleW;
            qDes[35] += 0.18 * stumbleW;
        }

        // 6. Procedural arm-reach obstacle & wall bracing (yielded when armed or mid-parkour!)
        double lBrRaw = 0.0, rBrRaw = 0.0;
        if (!hasActiveWeapon && parkourMode.empty()) senseArmBraceTargets(yawCur, lBrRaw, rBrRaw);
        braceLSmooth += ((lBrRaw > braceLSmooth) ? 0.38 : 0.16) * (lBrRaw - braceLSmooth);
        braceRSmooth += ((rBrRaw > braceRSmooth) ? 0.38 : 0.16) * (rBrRaw - braceRSmooth);
        if (braceLSmooth > 0.04) {
            double wl = braceLSmooth;
            qDes[11] = (1.0 - wl) * qDes[11] + wl * (-1.08);
            qDes[12] = (1.0 - wl) * qDes[12] + wl * 0.30;
            qDes[14] = (1.0 - wl) * qDes[14] + wl * (-0.58);
            qDes[16] = (1.0 - wl) * qDes[16] + wl * (-0.50);
        }
        if (braceRSmooth > 0.04) {
            double wr = braceRSmooth;
            qDes[18] = (1.0 - wr) * qDes[18] + wr * (-1.08);
            qDes[19] = (1.0 - wr) * qDes[19] + wr * 0.30;
            qDes[21] = (1.0 - wr) * qDes[21] + wr * (-0.58);
            qDes[23] = (1.0 - wr) * qDes[23] + wr * (-0.50);
        }

        // 6C. Real Strict-CC0 1.0 Parkour Clips (Jump_take_off / Jump_in_the_air / Jump_landing / Move_climb_up_1_m)
        double pkFzAssist = 0.0, pkRollDes = 0.0, pkPitchDes = 0.0;
        if (!parkourMode.empty()) {
            double uPk = clampd(static_cast<double>(parkourT) / std::max(parkourDur, 1), 0.0, 1.0);
            auto sampleCc0JumpArc = [&](double u, std::array<double, kNDof>& outQ) -> bool {
                if (u < 0.12 && blend.pkJStart.valid) {
                    outQ = blend.sampleAction(blend.pkJStart, 0.62 + 0.38 * (u / 0.12)).q;
                    return true;
                } else if (u < 0.78 && blend.pkJAir.valid) {
                    outQ = blend.sampleAction(blend.pkJAir, (u - 0.12) / 0.66).q;
                    return true;
                } else if (blend.pkJLand.valid) {
                    outQ = blend.sampleAction(blend.pkJLand, (u - 0.78) / 0.22 * 0.55).q;
                    return true;
                }
                return false;
            };
            if (parkourMode == "hurdle") {
                sampleCc0JumpArc(uPk, qDes);
                double leadEnv  = std::sin(kPi * clampd(uPk / 0.82, 0.0, 1.0));
                double trailEnv = std::sin(kPi * clampd((uPk - 0.12) / 0.78, 0.0, 1.0));
                qDes[0]  = clampd(0.35 * qDes[0] + 0.12 * leadEnv, -0.10, 0.24);
                qDes[3]  = clampd(0.45 * qDes[3], -0.10, 0.14);
                qDes[2]  = 0.16 * leadEnv;
                qDes[5]  = 0.22 * leadEnv;
                qDes[25] = std::min(qDes[25], -1.52 * leadEnv);
                qDes[28] = std::max(qDes[28],  1.15 * leadEnv);
                qDes[32] = std::min(qDes[32], -0.95 * trailEnv);
                qDes[33] = std::max(qDes[33],  0.58 * trailEnv);
                qDes[35] = std::max(qDes[35],  2.15 * trailEnv);
                qDes[18] = 0.45 * qDes[18] - 0.85 * leadEnv;
                qDes[11] = 0.45 * qDes[11] + 0.38 * leadEnv;
                pkPitchDes = 0.08 * leadEnv;
                if (uPk > 0.72) {
                    double lu = clampd((uPk - 0.72) / 0.28, 0.0, 1.0);
                    qDes[28] = (1.0 - lu) * qDes[28] + lu * 0.42;
                    qDes[35] = (1.0 - lu) * qDes[35] + lu * 0.42;
                    qDes[25] = (1.0 - lu) * qDes[25] + lu * (-0.32);
                    qDes[32] = (1.0 - lu) * qDes[32] + lu * (-0.18);
                }
            } else if (parkourMode == "vault") {
                sampleCc0JumpArc(uPk, qDes);
                double plantEnv = std::sin(kPi * clampd(uPk / 0.78, 0.0, 1.0));
                double whipEnv  = std::sin(kPi * clampd((uPk - 0.04) / 0.86, 0.0, 1.0));
                qDes[0]  = clampd(0.45 * qDes[0] + 0.18 * plantEnv, -0.10, 0.30);
                qDes[3]  = clampd(0.50 * qDes[3], -0.10, 0.16);
                qDes[1]  = 0.24 * whipEnv; qDes[2] = -0.22 * whipEnv; qDes[5] = -0.26 * whipEnv;
                qDes[18] = -1.12 * plantEnv; qDes[19] = 0.22; qDes[21] = -0.25 * plantEnv;
                qDes[11] = 0.40 * qDes[11] - 0.35 * whipEnv; qDes[12] = std::max(qDes[12], 0.78 * whipEnv + 0.20);
                qDes[25] = std::min(qDes[25], -1.65 * whipEnv); qDes[26] = std::max(qDes[26], 0.36 * whipEnv + 0.08);
                qDes[28] = std::max(qDes[28],  2.05 * whipEnv); qDes[32] = std::min(qDes[32], -1.52 * whipEnv);
                qDes[35] = std::max(qDes[35],  2.30 * whipEnv);
                pkRollDes = 0.26 * whipEnv; pkPitchDes = 0.10 * plantEnv;
                if (uPk >= 0.16 && uPk <= 0.44) pkFzAssist = 0.10 * mg * std::sin(kPi * (uPk - 0.16) / 0.28);
                if (uPk > 0.72) {
                    double lu = clampd((uPk - 0.72) / 0.28, 0.0, 1.0);
                    qDes[0]  = (1.0 - lu) * qDes[0] + lu * 0.05;
                    qDes[1]  = (1.0 - lu) * qDes[1];
                    qDes[3]  = (1.0 - lu) * qDes[3] + lu * 0.02;
                    qDes[28] = (1.0 - lu) * qDes[28] + lu * 0.40;
                    qDes[35] = (1.0 - lu) * qDes[35] + lu * 0.44;
                    qDes[25] = (1.0 - lu) * qDes[25] + lu * (-0.46);
                    qDes[32] = (1.0 - lu) * qDes[32] + lu * (-0.22);
                    pkPitchDes = (1.0 - lu) * pkPitchDes + lu * 0.04;
                    pkRollDes  = (1.0 - lu) * pkRollDes;
                }
            } else if (parkourMode == "mantle") {
                if (blend.pkClimb.valid) {
                    BlendSample sCl = blend.sampleAction(blend.pkClimb, uPk);
                    qDes = sCl.q;
                    double topUp = clampd((uPk - 0.52) / 0.42, 0.0, 1.0);
                    qDes[0] = clampd(qDes[0] * (1.0 - 0.55 * topUp), -0.05, 0.32);
                    qDes[3] = clampd(qDes[3] * (1.0 - 0.50 * topUp), -0.05, 0.16);
                    pkPitchDes = clampd(0.32 * sCl.pitch * (1.0 - 0.65 * topUp), -0.08, 0.16);
                    pkRollDes  = clampd(0.45 * sCl.roll, -0.18, 0.18);
                    double hookW = std::sin(kPi * clampd(uPk / 0.78, 0.0, 1.0));
                    qDes[25] = std::min(qDes[25], -1.48 * hookW);
                    qDes[28] = std::max(qDes[28],  1.95 * hookW);
                }
                double onDeck = clampd((pzCur - (parkourTargetZ + 0.55)) / 0.35, 0.0, 1.0);
                double zTraj  = parkourStartZ + 0.96 + (parkourTargetZ - parkourStartZ) * clampd((uPk - 0.02) / 0.48, 0.0, 1.0);
                pkFzAssist    = clampd((1.02 * mg + 4400.0 * (zTraj - pzCur) - 380.0 * vCur[2]) * (1.0 - 0.72 * onDeck), 0.0, 1.38 * mg);
                if (pzCur > (parkourTargetZ + 0.15) && zP < parkourTargetZ - 0.15) vSmoothX = std::max(vSmoothX, 1.95);
            } else if (parkourMode == "gap") {
                sampleCc0JumpArc(uPk, qDes);
                double fl = std::sin(kPi * clampd(uPk / 0.85, 0.0, 1.0));
                double lp = clampd((uPk - 0.68) / 0.32, 0.0, 1.0);
                qDes[0]  = clampd(0.40 * qDes[0] + 0.10 * fl, -0.08, 0.24);
                qDes[3]  = clampd(0.45 * qDes[3], -0.08, 0.14);
                qDes[25] = 0.50 * qDes[25] - 0.70 * fl - 0.20 * lp;
                qDes[32] = 0.50 * qDes[32] + 0.25 * fl * (1.0 - lp) - 0.30 * lp;
                qDes[11] = 0.55 * qDes[11] + 0.30 * fl * (1.0 - lp);
                qDes[18] = 0.55 * qDes[18] - 0.70 * fl;
                pkPitchDes = 0.08 * fl;
            } else if (parkourMode == "jump") {
                // Explosive 3-Phase AAA Running Parkour / Hurdler Jump (ZERO floating vertical pencil!):
                // Phase A (0.00..0.34): Explosive split-stride takeoff — lead knee drives high to chest, trail leg pushes back, opposite arm punches up!
                // Phase B (0.34..0.68): Crisp hurdler apex tuck soaring cleanly over hurdle/vault box with forward athletic lean!
                // Phase C (0.68..1.00): Springy split-foot landing gear absorbing smoothly right back into sprint!
                auto smoothS = [](double a, double b, double x) {
                    double t = clampd((x - a) / std::max(b - a, 1e-6), 0.0, 1.0);
                    return t * t * (3.0 - 2.0 * t);
                };
                double wApex = smoothS(0.18, 0.44, uPk);
                double wLand = smoothS(0.64, 0.94, uPk);
                double wFlight = 1.0 - wLand;
                // Forward athletic torso drive + counter-twist
                qDes[0]  = 0.20 * wFlight + 0.08 * wLand;
                qDes[1]  = 0.0;
                qDes[2]  = 0.14 * (1.0 - wApex) * wFlight;
                qDes[3]  = 0.12 * wFlight + 0.04 * wLand;
                qDes[4]  = 0.0;
                qDes[5]  = 0.18 * (1.0 - wApex) * wFlight;
                qDes[6]  = -0.14 * wFlight; // eyes up looking ahead over obstacle!
                qDes[9]  = -0.08 * wFlight;
                // Lead Left Leg: violent knee-to-chest drive -> forward hurdler reach -> ready landing plant
                double lHipA = -1.62, lKneA = 1.78, lAnkA = -0.10;
                double lHipB = -1.48, lKneB = 1.18, lAnkB = +0.16;
                double lHipC = -0.44, lKneC = 0.40, lAnkC = -0.12;
                qDes[25] = ((1.0 - wApex) * lHipA + wApex * lHipB) * wFlight + lHipC * wLand;
                qDes[26] = 0.08;
                qDes[27] = 0.0;
                qDes[28] = ((1.0 - wApex) * lKneA + wApex * lKneB) * wFlight + lKneC * wLand;
                qDes[29] = ((1.0 - wApex) * lAnkA + wApex * lAnkB) * wFlight + lAnkC * wLand;
                // Trail Right Leg: powerful push-off extension behind -> whips sharply up into tucked heel -> balanced landing
                double rHipA = +0.34, rKneA = 0.42, rAnkA = +0.36;
                double rHipB = -1.08, rKneB = 2.18, rAnkB = +0.32;
                double rHipC = -0.18, rKneC = 0.56, rAnkC = -0.06;
                qDes[32] = ((1.0 - wApex) * rHipA + wApex * rHipB) * wFlight + rHipC * wLand;
                qDes[33] = 0.08;
                qDes[34] = 0.0;
                qDes[35] = ((1.0 - wApex) * rKneA + wApex * rKneB) * wFlight + rKneC * wLand;
                qDes[36] = ((1.0 - wApex) * rAnkA + wApex * rAnkB) * wFlight + rAnkC * wLand;
                // Bold opposite athletic arms (Right arm punches high forward-up, Left arm sweeps back-out!)
                qDes[18] = (-1.45 * (1.0 - 0.35 * wApex)) * wFlight + (-0.42) * wLand;
                qDes[19] = 0.24 + 0.12 * wFlight;
                qDes[20] = 0.10;
                qDes[21] = -1.25 * wFlight - 0.85 * wLand;
                qDes[11] = (+0.68 * (1.0 - wApex) - 0.52 * wApex) * wFlight + (-0.28) * wLand;
                qDes[12] = 0.28 + 0.14 * wFlight;
                qDes[13] = 0.10;
                qDes[14] = -1.05 * wFlight - 0.85 * wLand;
                pkPitchDes = 0.22 * wFlight + 0.04 * wLand;
            } else if (parkourMode == "slide") {
                // True AAA Apex / Mirror's Edge Reclined Power-Slide:
                // Pelvis drops low (~0.36m) & reclines -52 deg BACKWARD while spine stays sleek (NOT hunched face-down!),
                // head lifted looking straight down the track, lead left leg shot straight forward heel-up,
                // trail right leg folded tight figure-4, left arm forward-up & right hand skimming back beside right hip!
                auto smoothS = [](double a, double b, double x) {
                    double t = clampd((x - a) / std::max(b - a, 1e-6), 0.0, 1.0);
                    return t * t * (3.0 - 2.0 * t);
                };
                double dropEnv = smoothS(0.0, 0.14, uPk) * (1.0 - smoothS(0.68, 0.94, uPk));
                double popEnv  = smoothS(0.66, 0.94, uPk) * (1.0 - smoothS(0.94, 1.00, uPk));
                double sBlend  = clampd(dropEnv + 0.88 * popEnv, 0.0, 1.0);
                std::array<double, kNDof> qSl{};
                // Sleek reclined torso (-38 deg athletic baseball/Apex slide recline, head proud looking ahead!)
                qSl[0]  = +0.12 * dropEnv + 0.18 * popEnv;
                qSl[1]  = -0.12 * dropEnv;
                qSl[2]  = +0.24 * dropEnv; // open chest athletically toward lead side
                qSl[3]  = +0.06 * dropEnv + 0.08 * popEnv;
                qSl[4]  = -0.06 * dropEnv;
                qSl[5]  = +0.18 * dropEnv;
                // Eyes locked straight down the neon lane!
                qSl[6]  = +0.36 * dropEnv;
                qSl[9]  = +0.22 * dropEnv;
                // Left arm forward-up counterbalance; right hand reaching down/back beside right hip skimming track!
                qSl[11] = -0.78 * dropEnv - 0.42 * popEnv;
                qSl[12] = +0.28 * dropEnv + 0.22 * popEnv;
                qSl[13] = +0.10 * dropEnv;
                qSl[14] = -0.95 * dropEnv - 1.15 * popEnv;
                qSl[18] = +0.48 * dropEnv + 0.35 * popEnv;
                qSl[19] = +0.50 * dropEnv + 0.22 * popEnv;
                qSl[20] = +0.10 * dropEnv;
                qSl[21] = -0.36 * dropEnv - 1.05 * popEnv;
                // Lead left leg shot straight forward heel-up; trail right leg folded tight figure-4 underneath
                qSl[25] = -0.58 * dropEnv - 0.58 * popEnv;
                qSl[26] = +0.05;
                qSl[27] = -0.05 * dropEnv;
                qSl[28] = +0.18 * dropEnv + 0.68 * popEnv;
                qSl[29] = -0.20 * dropEnv - 0.14 * popEnv;
                qSl[32] = +0.06 * dropEnv - 0.26 * popEnv;
                qSl[33] = +0.36 * dropEnv + 0.06 * popEnv;
                qSl[34] = -0.16 * dropEnv;
                qSl[35] = +2.05 * dropEnv + 0.54 * popEnv;
                qSl[36] = +0.34 * dropEnv;
                for (int j = 0; j < kNDof; ++j) {
                    qDes[j] = (1.0 - sBlend) * qDes[j] + sBlend * qSl[j];
                }
                rzDes      = zGroundSmooth + 0.92 - 0.52 * dropEnv; // sleek 0.40m low glide!
                vzClean    = 0.0;
                pkPitchDes = -0.78 * dropEnv + 0.14 * popEnv;       // crisp -45 deg athletic power-slide recline!
                pkRollDes  = +0.26 * dropEnv;                       // +15 deg sleek right-hip glide bank!
                // Smooth grounded suspension (capped during pop-up so she stands directly onto feet with ZERO pop-up hop!)
                double maxFzSl = (uPk > 0.64) ? (1.12 * mg) : (1.42 * mg);
                pkFzAssist = clampd(0.90 * mg + 2600.0 * (rzDes - pzCur) - 380.0 * vCur[2], -260.0, maxFzSl);
                if (uPk > 0.64 && data->qvel[2] > 0.72) data->qvel[2] = 0.72;
            }
        }

        // Real human stair descent: driven by 200 Hz Lencioni optical stair_dn + eccentric knee cushion + gaze downward!
        if (descW > 0.05 && parkourMode.empty()) {
            double procSd = 1.0 - 0.72 * wSdMocap;
            qDes[28] = std::max(qDes[28] + (0.38 * (1.0 - lSw) + 0.24 * lSw) * descW * procSd, 0.26 * descW);
            qDes[35] = std::max(qDes[35] + (0.38 * (1.0 - rSw) + 0.24 * rSw) * descW * procSd, 0.26 * descW);
            qDes[25] = clampd(qDes[25] - 0.14 * lSw * descW * procSd, -0.58, 0.22);
            qDes[32] = clampd(qDes[32] - 0.14 * rSw * descW * procSd, -0.58, 0.22);
            if (qDes[25] < -0.14) qDes[28] = std::max(qDes[28], -0.92 * qDes[25] + 0.10);
            if (qDes[32] < -0.14) qDes[35] = std::max(qDes[35], -0.92 * qDes[32] + 0.10);
            qDes[29] += (0.14 * lSw - 0.10 * (1.0 - lSw)) * descW * procSd;
            qDes[36] += (0.14 * rSw - 0.10 * (1.0 - rSw)) * descW * procSd;
            qDes[0]  += 0.03 * descW * procSd;
            qDes[3]  += 0.02 * descW * procSd;
            qDes[6]  += 0.14 * descW;
            qDes[9]  += 0.07 * descW;
            if (!hasActiveWeapon && procSd > 0.20) {
                double armDn = std::sin(2.0 * kPi * (phase - 0.45));
                double awD = 0.55 * descW * procSd, ewD = 0.72 * descW * procSd;
                qDes[11] = (1.0 - awD) * qDes[11] + awD * (-0.06 + 0.18 * armDn);
                qDes[18] = (1.0 - awD) * qDes[18] + awD * (-0.06 - 0.18 * armDn);
                qDes[12] += 0.09 * descW * procSd;
                qDes[19] += 0.09 * descW * procSd;
                qDes[14] = (1.0 - ewD) * qDes[14] + ewD * (-0.58);
                qDes[21] = (1.0 - ewD) * qDes[21] + ewD * (-0.58);
            }
        }

        // 6A2. Exact Foothold Planning & LIPM Capture-Point Swing-Foot IK (stairs, curbs & turn-in-place pivots!)
        if (parkourMode.empty() && stumbleW < 0.25 && landW < 0.05 && !inDropAir &&
            (onStairsActive || stepUpSmooth > 0.04 || turnInPlaceW > 0.15) &&
            std::max(lSw, rSw) > 0.22)
        {
            const bool swRight = (rSw > lSw);
            const double swVal = swRight ? rSw : lSw;
            const double latS  = swRight ? -1.0 : +1.0;
            const double hCom  = std::max(0.75, pzCur - zGBase);
            const double tauL  = std::sqrt(hCom / 9.81);
            double cpX = pposCur[0] + 0.46 * vCur[0] * tauL + latS * (-syC) * 0.105;
            double cpY = pposCur[1] + 0.46 * vCur[1] * tauL + latS * (cyC)  * 0.105;
            double zTread = (stairUpW >= descW) ? std::max(zClose, zGBase) : std::min(zClose, zGBase);
            double zStance = swRight ? zL : zR;
            double zArc = (onStairsActive || stepUpSmooth > 0.04)
                ? (std::max(zStance, zTread) + 0.072 * swVal + 0.045)
                : (zGBase + 0.055 * swVal + 0.045);
            double wIk = (onStairsActive || stepUpSmooth > 0.04) ? (0.44 * swVal) : (0.24 * swVal * turnInPlaceW);
            double pTgt[3] = {cpX, cpY, zArc};
            solveSwingFootIk(qDes, swRight, pTgt, wIk);
        }

        // 6A3. Active 3-Rocker Foot Mechanics (Heel-Strike -> Flat Mid-Stance -> Toe-Off Push) & Live Ground-Slope Sole Alignment!
        if (parkourMode.empty() && stumbleW < 0.35 && landW < 0.05 && !inDropAir && strafeW < 0.25 && backW < 0.25) {
            double mvRockW   = clampd((vSmooth - 0.14) / 0.85, 0.0, 1.0);
            double ffSprintW = clampd((vSmooth - 2.65) / 1.10, 0.0, 1.0);
            double ffW       = std::max(descW, ffSprintW);
            double heelElig  = mvRockW * (1.0 - ffW) * (1.0 - 0.75 * stairUpW);
            double slopeSole = 1.0 - stairBlend;
            auto applyRocker = [&](double phF, double swF, int ankI, int toeI) {
                double stW = clampd(1.0 - swF * 1.4, 0.0, 1.0);
                if (std::abs(slopeSmooth) > 0.015 && slopeSole > 0.05 && stW > 0.10) {
                    qDes[ankI] -= 0.78 * slopeSmooth * slopeSole * stW;
                }
                if (phF < 0.14 && heelElig > 0.04) {
                    qDes[ankI] -= 0.065 * heelElig * (1.0 - phF / 0.14);
                    qDes[toeI]  = 0.0;
                } else if (phF >= 0.36 && phF <= 0.56 && mvRockW > 0.04) {
                    double pushEnv = std::sin(kPi * (phF - 0.36) / 0.20);
                    qDes[ankI] += 0.11 * mvRockW * pushEnv;
                    qDes[toeI]  = -0.30 * mvRockW * pushEnv;
                } else if (phF > 0.56 && phF < 0.86) {
                    qDes[toeI] = -0.08;
                } else if (phF >= 0.86 && ffW > 0.10) {
                    double tdEnv = (phF - 0.86) / 0.14;
                    qDes[ankI] += 0.09 * ffW * tdEnv;
                    qDes[toeI]  = -0.07 * ffW * tdEnv;
                } else {
                    qDes[toeI] = 0.0;
                }
            };
            applyRocker(phase, lSw, 29, 31);
            double phR = std::fmod(phase + 0.5, 1.0);
            applyRocker(phR, rSw, 36, 38);
        }

        // 6B. Zero-Clip Athletic Lateral Strafe & Backpedal Safeguards (layered atop real 100STYLE mocap!)
        if (strafeW > 0.05 && stumbleW < 0.30) {
            double lStSw = std::max(0.0, std::sin(2.0 * kPi * (phase - 0.45)));
            double rStSw = std::max(0.0, std::sin(2.0 * kPi * (phase + 0.05)));
            double goLeft = (vSmoothY >= 0.0) ? 1.0 : 0.0;
            double goRight = 1.0 - goLeft;
            double fastSt = hasDirMocap ? clampd((std::abs(vSmoothY) - 0.55) / 0.35, 0.40, 1.0) : 1.0;
            qDes[26] = std::max(qDes[26], 0.11 * strafeW) + fastSt * strafeW * (0.09 + 0.25 * goLeft * lStSw);
            qDes[33] = std::max(qDes[33], 0.11 * strafeW) + fastSt * strafeW * (0.09 + 0.25 * goRight * rStSw);
            qDes[28] += fastSt * strafeW * (0.12 + 0.26 * lStSw);
            qDes[35] += fastSt * strafeW * (0.12 + 0.26 * rStSw);
            qDes[25] -= fastSt * strafeW * (0.10 + 0.14 * lStSw);
            qDes[32] -= fastSt * strafeW * (0.10 + 0.14 * rStSw);
            if (!hasActiveWeapon && !hasDirMocap) {
                qDes[14] = (1.0 - 0.55 * strafeW) * qDes[14] + (0.55 * strafeW) * (-0.75);
                qDes[21] = (1.0 - 0.55 * strafeW) * qDes[21] + (0.55 * strafeW) * (-0.75);
                qDes[12] += 0.16 * strafeW;
                qDes[19] += 0.16 * strafeW;
            }
        }
        if (backW > 0.05 && stumbleW < 0.30) {
            double bEff = backW * (1.0 - 0.85 * strafeW);
            qDes[0]  += 0.10 * bEff;
            qDes[26] = std::max(qDes[26], 0.08 * backW);
            qDes[33] = std::max(qDes[33], 0.08 * backW);
            double bSc = hasDirMocap ? 0.55 : 1.0;
            qDes[28] += 0.10 * bSc * bEff; qDes[35] += 0.10 * bSc * bEff;
            qDes[25] -= 0.08 * bSc * bEff; qDes[32] -= 0.08 * bSc * bEff;
        }

        // 6D. Native C++20 Tactical Weapons Handling (Carbine / Shotgun / Pistol + Recoil + Pump + Reload!)
        double wpRecoilFW[3] = {0.0, 0.0, 0.0};
        if (hasActiveWeapon && parkourMode.empty()) {
            double actW = (balanceIntegrity < 0.15) ? 0.0 : clampd(0.55 + 0.45 * (balanceIntegrity - 0.25) / 0.55, 0.55, 1.0);
            wpStanceBlend += 0.35 * (actW - wpStanceBlend);
            double w = wpStanceBlend;

            const bool isPistol  = (cmd.weapon.weaponType == WeaponType::Pistol);
            const bool isShotgun = (cmd.weapon.weaponType == WeaponType::Shotgun);
            const double omegaA  = isPistol ? 17.5 : (isShotgun ? 11.2 : 13.5);
            const double zetaA   = isPistol ? 0.98 : (isShotgun ? 0.88 : 0.92);
            const double lagK    = isPistol ? 0.028 : (isShotgun ? 0.068 : 0.050);

            double cmdPitch = clampd(safeFinite(cmd.weapon.aimPitchRad, 0.0), -0.45, 0.50);
            double cmdYaw   = clampd(safeFinite(cmd.weapon.aimYawRelRad, 0.0), -0.45, 0.45);
            stepSpringDamper(wpAimPitchSm, wpAimPitchVel, cmdPitch, omegaA, 0.02, zetaA);
            stepSpringDamper(wpAimYawSm,   wpAimYawVel,   cmdYaw,   omegaA, 0.02, zetaA);
            stepSpringDamper(wpTurnLead,   wpTurnLeadVel, wzTgt,    15.0,   0.02, 1.0);
            wpRecoilPitch *= 0.74;
            if (wpFireCooldown > 0.0) wpFireCooldown = std::max(0.0, wpFireCooldown - 0.02);
            if (wpRecoilTimer  > 0.0) wpRecoilTimer  = std::max(0.0, wpRecoilTimer  - 0.02);
            if (wpPumpTimer    > 0.0) wpPumpTimer    = std::max(0.0, wpPumpTimer    - 0.02);
            if (cmd.weapon.reloadPulse && wpReloadTimer <= 0.0 && w > 0.5) wpReloadTimer = 1.10;
            if (wpReloadTimer  > 0.0) wpReloadTimer  = std::max(0.0, wpReloadTimer  - 0.02);

            const double rpm     = isShotgun ? 135.0 : (isPistol ? 420.0 : 750.0);
            const double recNs   = isShotgun ? 9.5 : (isPistol ? 1.85 : 4.2);

            if (cmd.weapon.fire && w > 0.65 && wpFireCooldown <= 0.0 && wpReloadTimer <= 0.0 && wpPumpTimer <= 0.0) {
                ++wpShotsFired;
                wpFireCooldown = 60.0 / rpm;
                wpRecoilTimer  = 0.04;
                wpRecoilPitch  = std::min(0.14, wpRecoilPitch + 0.008 * recNs);
                if (isShotgun) wpPumpTimer = 0.24;
            }
            if (wpRecoilTimer > 0.0) {
                double fMag = recNs / 0.04;
                double ay = yawCur + wpAimYawSm;
                wpRecoilFW[0] = -fMag * std::cos(ay);
                wpRecoilFW[1] = -fMag * std::sin(ay);
                wpRecoilFW[2] =  0.18 * fMag;
            }
            if (w > 0.02) {
                double tl    = clampd(wpTurnLead, -1.6, 1.6);
                double headN = clampd(0.13 * tl, -0.22, 0.22);
                double headH = clampd(0.10 * tl, -0.16, 0.16);
                double spdW  = (wpReloadTimer <= 0.0) ? clampd(vSmooth / 1.35, 0.0, 1.0) : 0.0;
                double stepP = 0.012 * spdW * std::sin(4.0 * kPi * phase);
                double p = clampd(wpAimPitchSm + wpRecoilPitch + stepP, -0.45, 0.50);
                double y = clampd(wpAimYawSm - lagK * tl, -0.48, 0.48);
                double pumpW = (wpPumpTimer > 0.0) ? std::sin(kPi * (1.0 - wpPumpTimer / 0.24)) : 0.0;
                double rlW   = (wpReloadTimer > 0.0) ? std::sin(kPi * (1.0 - wpReloadTimer / 1.10)) : 0.0;
                auto blendJ = [&](int idx, double val) { qDes[idx] = (1.0 - w) * qDes[idx] + w * val; };
                if (isPistol) {
                    bool ads = (cmd.weapon.stance == WeaponStance::Ads);
                    double sP = ads ? p : (p - 0.35);
                    blendJ(0, 0.09); blendJ(2, -0.04); blendJ(3, 0.05); blendJ(5, -0.05 + 0.38 * y);
                    blendJ(6, 0.09 - 0.45 * sP); blendJ(8, 0.06 + 0.48 * y + headN); blendJ(9, -0.10 - 0.35 * sP); blendJ(10, 0.32 * y + headH);
                    blendJ(18, -1.16 - 0.85 * sP); blendJ(19, 0.20); blendJ(20, 0.12 + 0.45 * y); blendJ(21, -0.68);
                    blendJ(11, -1.12 - 0.85 * sP + 0.85 * rlW); blendJ(12, 0.24); blendJ(13, -0.28 + 0.45 * y); blendJ(14, -0.74 - 0.45 * rlW);
                } else {
                    bool ads = (cmd.weapon.stance == WeaponStance::Ads);
                    double sP = ads ? p : ((cmd.weapon.stance == WeaponStance::LowReady) ? (p - 0.38) : p);
                    blendJ(0, 0.095); blendJ(2, -0.13); blendJ(3, 0.055); blendJ(5, -0.16 + 0.38 * y);
                    blendJ(6, ads ? (0.19 - 0.45 * sP) : 0.12); blendJ(7, ads ? -0.19 : 0.0);
                    blendJ(8, 0.26 + 0.45 * y + headN); blendJ(9, -0.12 - 0.35 * sP); blendJ(10, 0.10 + 0.30 * y + headH);
                    blendJ(18, -0.62 - 0.80 * sP); blendJ(19, 0.22); blendJ(20, 0.12 + 0.45 * y); blendJ(21, -1.62);
                    blendJ(22, 0.10 - 0.35 * rlW); blendJ(23, 0.0); blendJ(24, 0.0);
                    blendJ(11, -0.88 - 0.75 * sP + 0.22 * pumpW + 0.75 * rlW); blendJ(12, 0.22);
                    blendJ(13, -0.24 + 0.40 * y); blendJ(14, -1.22 - 0.35 * pumpW - 0.30 * rlW);
                    blendJ(15, -1.05); blendJ(16, 0.18);
                }
                // Closed-loop 4-DOF Grip & Forend Hand IK (tracks live stance, pitch, pump rack & reload!)
                {
                    const bool ads = (cmd.weapon.stance == WeaponStance::Ads);
                    const bool lr  = (cmd.weapon.stance == WeaponStance::LowReady);
                    const double sP = ads ? p : (lr ? (p - 0.28) : p);
                    const double aimYawW = yawCur + (lr && !isPistol ? (y + 0.18) : y);
                    const double cyA = std::cos(aimYawW), syA = std::sin(aimYawW);
                    const double cpA = std::cos(sP), spA = std::sin(sP);
                    // Exact FK-calibrated pelvis-relative grip & forend coordinates matching Python WeaponController!
                    double gLoc[3] = {
                        isPistol ? (ads ? 0.388 : 0.304) : (lr ? 0.313 : 0.328),
                        isPistol ? (ads ? -0.093 : -0.104) : (lr ? -0.181 : -0.230),
                        (isPistol ? (ads ? 0.342 : 0.232) : (lr ? 0.225 : 0.326)) + 0.14 * spA
                    };
                    double fLoc[3] = {
                        gLoc[0] + (isPistol ? 0.058 : ((lr ? 0.236 : 0.245) - 0.085 * pumpW)) * cpA,
                        isPistol ? (ads ? 0.056 : 0.052) : (lr ? -0.058 : -0.158),
                        gLoc[2] + (isPistol ? (ads ? -0.013 : -0.024) : ((lr ? -0.001 : 0.057) + 0.245 * spA - 0.16 * rlW))
                    };
                    double pGripW[3] = { pposCur[0] + cyA * gLoc[0] - syA * gLoc[1], pposCur[1] + syA * gLoc[0] + cyA * gLoc[1], pposCur[2] + gLoc[2] };
                    double pForeW[3] = { pposCur[0] + cyA * fLoc[0] - syA * fLoc[1], pposCur[1] + syA * fLoc[0] + cyA * fLoc[1], pposCur[2] + fLoc[2] };
                    solveArmHandIk(qDes, true,  pGripW, 0.72 * w, false);
                    solveArmHandIk(qDes, false, pForeW, 0.72 * w * (1.0 - 0.7 * rlW), false);
                }
                // Whole-body recoil absorption wave through lumbar, chest, rear stance hip & knees!
                double rk = clampd(wpRecoilPitch * 1.15, 0.0, 0.14);
                if (rk > 0.004) {
                    qDes[0]  -= 0.42 * rk;
                    qDes[3]  -= 0.58 * rk;
                    qDes[32] -= 0.16 * rk;
                    qDes[28] += 0.38 * rk;
                    qDes[35] += 0.44 * rk;
                }
            }
        } else {
            wpStanceBlend *= 0.80;
            if (staggerTimer > 24 && parkourMode.empty() && blend.pkHitC.valid) {
                // Real CC0 `Hit_to_the_chest.glb` visceral upper-body stagger reaction on shove!
                double uHit = clampd((44.0 - static_cast<double>(staggerTimer)) / 20.0, 0.0, 1.0);
                BlendSample sHit = blend.sampleAction(blend.pkHitC, uHit);
                double wHit = 0.45 * std::sin(kPi * uHit);
                for (int j = 0; j < 11; ++j) qDes[j] = (1.0 - wHit) * qDes[j] + wHit * sHit.q[j];
            } else if (parkourMode.empty()) {
                // Real-Time Vestibulo-Collic Reflex (VCR) World-Horizon Head Stabilization!
                const double* Rth = data->xmat + 9 * thoraxId;
                double thUp[3] = { Rth[2], Rth[5], Rth[8] };
                double thPitchW = std::atan2(cyC * thUp[0] + syC * thUp[1], thUp[2]);
                double thRollW  = std::atan2(-syC * thUp[0] + cyC * thUp[1], thUp[2]);
                double hdPTgt = 0.16 * descW;
                const bool vcrOk = (stumbleW < 0.25 && !inDropAir && landingAbsorbT == 0 && parkourCooldown == 0);
                if (vcrOk) {
                    qDes[6] = clampd(-0.56 * (thPitchW - hdPTgt), -0.40, 0.40);
                    qDes[9] = clampd(-0.44 * (thPitchW - hdPTgt), -0.32, 0.32);
                    qDes[7] = clampd(+0.92 * thRollW, -0.32, 0.32);
                    if (strafeW > 0.15) {
                        // Active upright torso stabilization during lateral strafe cuts
                        qDes[1] = clampd(qDes[1] + 0.45 * strafeW * thRollW, -0.22, 0.22);
                        qDes[4] = clampd(qDes[4] + 0.35 * strafeW * thRollW, -0.18, 0.18);
                    }
                }
                // Gaze-first turn anticipation (~80ms head/neck lead) + figure-8 hip-shoulder counter-torsion!
                if (std::abs(wzTgt) > 0.06) {
                    qDes[8]  += clampd(0.14 * wzTgt, -0.22, 0.22);
                    qDes[10] += clampd(0.10 * wzTgt, -0.15, 0.15);
                }
                if (vSmooth > 0.25) {
                    qDes[5] -= 0.38 * sRef.yaw * clampd(vSmooth / 1.2, 0.0, 1.0);
                }
            }
        }

        // Zero-clip anatomical posture margins (shoulder-width athletic combat stance when armed!)
        if (parkourMode.empty()) {
            double abdMin = hasActiveWeapon ? 0.085 : 0.045;
            qDes[26] = std::max(qDes[26], abdMin);
            qDes[33] = std::max(qDes[33], abdMin);
            if (hasActiveWeapon) {
                qDes[25] = std::max(qDes[25], -0.56);
                qDes[32] = std::max(qDes[32], -0.56);
                if (lSw > 0.20 && qDes[25] < -0.18) qDes[28] = std::max(qDes[28], -1.15 * qDes[25] + 0.14);
                if (rSw > 0.20 && qDes[32] < -0.18) qDes[35] = std::max(qDes[35], -1.15 * qDes[32] + 0.14);
            } else {
                qDes[12] = std::max(qDes[12], 0.18);
                qDes[19] = std::max(qDes[19], 0.18);
            }
        }
        for (int j = 0; j < kNDof; ++j) qDes[j] = clampd(qDes[j], jntMin[j], jntMax[j]);

        // TRUE AAA Quintic C2 Inertialization
        int pkSig = parkourMode.empty() ? 0 :
                    (parkourMode == "hurdle" ? 8 :
                    (parkourMode == "vault"  ? 16 :
                    (parkourMode == "mantle" ? 24 :
                    (parkourMode == "gap"    ? 32 :
                    (parkourMode == "jump"   ? 40 : 48)))));
        int curSig = (strafeW > 0.45 ? 1 : 0) | (backW > 0.45 ? 2 : 0) | (onStairsNow ? 4 : 0) | pkSig;
        if (curSig != lastModeSig) {
            for (int j = 0; j < kNDof; ++j) qInertOff[j] = qPrev[j] - qDes[j];
            if (hasActiveWeapon && parkourMode.empty()) {
                for (int j = 11; j < 25; ++j) qInertOff[j] = 0.0;
            }
            inertDur = parkourMode.empty() ? 0.20 : ((parkourMode == "jump" || parkourMode == "slide") ? 0.05 : 0.12);
            inertRem = inertDur;
            lastModeSig = curSig;
        }
        if (inertRem > 1e-4) {
            inertRem = std::max(0.0, inertRem - 0.02);
            double u = inertRem / std::max(inertDur, 0.04);
            double wIn = u * u * u * (10.0 + u * (-15.0 + 6.0 * u));
            for (int j = 0; j < kNDof; ++j) {
                qDes[j] = clampd(qDes[j] + wIn * qInertOff[j], jntMin[j], jntMax[j]);
            }
        }

        // Physiological joint-target angular slew limiter (eliminates >20 rad/s knee/ankle snaps!)
        if (parkourMode.empty()) {
            for (int j = 0; j < kNDof; ++j) {
                double maxDq = (j < 25) ? 0.24 : 0.28;
                qDes[j] = clampd(qPrev[j] + clampd(qDes[j] - qPrev[j], -maxDq, maxDq), jntMin[j], jntMax[j]);
            }
        }

        // Natural Pelvis Poise (ZERO Thorax Weld!)
        double pitchSt = clampd(0.22 * (dvX / 1.2) * stumbleW, -0.26, 0.28);
        double rollSt  = clampd(-0.24 * (dvY / 1.2) * stumbleW, -0.28, 0.28);
        double bankDes = clampd(-0.42 * vSmoothX * wzTgt / 9.81 - 0.008 * aLatSmooth, -0.11, 0.11) + rollSt + pkRollDes;
        rollSmooth += (parkourMode == "slide" ? 0.34 : 0.18) * (bankDes - rollSmooth);

        double motW    = clampd(vSmooth / 0.55, 0.0, 1.0) * (1.0 - 0.7 * stumbleW) * (1.0 - 0.55 * strafeW);
        double yawTgt  = (parkourMode == "slide" || parkourMode == "jump") ? targetYaw : wrapPi(targetYaw + motW * sRef.yaw);
        double pitchTgt= (parkourMode == "slide" || parkourMode == "jump")
                             ? pkPitchDes
                             : (sRef.pitch + pitchExtra + pitchSt + 0.06 * backW + pkPitchDes);
        double rollTgt = (parkourMode == "slide" || parkourMode == "jump") ? rollSmooth : (rollSmooth + motW * sRef.roll);
        double Rtgt[9];
        eulerZyxToRotMat(yawTgt, pitchTgt, rollTgt, Rtgt);

        double ct = std::cos(targetYaw), stY = std::sin(targetYaw);
        double vLatTot = vSmoothY + 1.05 * motW * sRef.vlat * cadRatio;
        double vDesW[2] = {vSmoothX * ct - vLatTot * stY, vSmoothX * stY + vLatTot * ct};
        double wDesW[3] = {0.0, 0.0, wzTgt};

        if (balanceIntegrity < 0.85 || inDropAir) { vIntXY[0] = 0.0; vIntXY[1] = 0.0; }

        // Drive 76 Hill muscles via pure C++20 Neural MLP (< 0.02 ms!) with VMC cooperation + physiological effort scaling
        double qNow[kNDof], qdNow[kNDof], tauMusTgt[kNDof], ctrl76[kNMus], impairM[kNMus], impairJ[kNDof];
        fillImpairment(0.28, impairM, impairJ);
        const bool softMus = onStairsActive || (stepUpSmooth > 0.02) || (stairDescSmooth > 0.02) || (landW > 0.05) || !parkourMode.empty() || isBraking;
        const bool wpStrafeMus = (!softMus) && (wpCombatW > 0.20) && (strafeW > 0.30 || backW > 0.30);
        const bool fastOrSt = softMus || wpStrafeMus || (vSmooth > 1.50);
        const double musEffort = softMus ? 0.15 : (wpStrafeMus ? 0.12 : (fastOrSt ? 0.32 : 0.42));
        const double vmcWM     = softMus ? 0.16 : (wpStrafeMus ? 0.14 : (fastOrSt ? 0.38 : 0.65));
        const double capM      = softMus ? 0.38 : (wpStrafeMus ? 0.32 : (fastOrSt ? 0.46 : 0.68));
        for (int j = 0; j < kNDof; ++j) {
            qNow[j]      = data->qpos[jntQadr[j]];
            qdNow[j]     = data->qvel[jntVadr[j]];
            tauMusTgt[j] = clampd(musEffort * (kp[j] * (qDes[j] - qNow[j]) - kd[j] * qdNow[j]) + vmcWM * lastTauVmc[j], pdTauMin[j] * capM, pdTauMax[j] * capM);
        }
        decoder.predict(qNow, qdNow, tauMusTgt, ctrl76);
        for (int a = 0; a < kNMus; ++a) ctrl76[a] = clampd(ctrl76[a] * impairM[a], 0.0, 1.0);

        // 500 Hz True Full-Gravity Jacobian VMC loop (10 substeps)
        const double dtSub  = 0.02 / kNSub;
        const double balXY  = balanceIntegrity * balanceIntegrity;
        const double balRot = 0.30 + 0.70 * balanceIntegrity;
        const double balVmc = (inDropAir || !parkourMode.empty()) ? 0.0 : (0.45 + 0.55 * balanceIntegrity);
        double fzExtAcc = 0.0, musShareAcc = 0.0;
        std::array<double, kNDof> tauVmcAcc{};

        for (int subI = 1; subI <= kNSub; ++subI) {
            const double wSub = static_cast<double>(subI) / kNSub;
            std::array<double, kNDof> qSub{};
            for (int j = 0; j < kNDof; ++j) qSub[j] = qPrev[j] + wSub * (qDes[j] - qPrev[j]);
            const double rzSub = rzPrev + wSub * (rzDes - rzPrev);
            const double vzSub = vzPrev + wSub * (vzClean - vzPrev);

            for (int a = 0; a < model->nu; ++a) data->ctrl[a] = ctrl76[a];
            mj->fwdActuation(model, data);

            double Rp[9], rotErr[3];
            quatToRotMat(data->qpos + 3, Rp);
            rotErrWorld(Rtgt, Rp, rotErr);
            const double* ppos = data->qpos;
            const double* vw   = data->qvel;
            double ww[3] = {
                Rp[0] * data->qvel[3] + Rp[1] * data->qvel[4] + Rp[2] * data->qvel[5],
                Rp[3] * data->qvel[3] + Rp[4] * data->qvel[4] + Rp[5] * data->qvel[5],
                Rp[6] * data->qvel[3] + Rp[7] * data->qvel[4] + Rp[8] * data->qvel[5],
            };

            double lFs = data->sensordata[0] + data->sensordata[1] + data->sensordata[2];
            double rFs = data->sensordata[4] + data->sensordata[5] + data->sensordata[6];
            double lzRel = data->xpos[3 * lFootId + 2] - zL;
            double rzRel = data->xpos[3 * rFootId + 2] - zR;
            double wl, wr;
            if ((lFs + rFs) > 80.0) {
                wl = lFs; wr = rFs;
            } else {
                wl = std::max(lFs, 90.0 * clampd((0.085 - lzRel) / 0.030, 0.0, 1.0));
                wr = std::max(rFs, 90.0 * clampd((0.085 - rzRel) / 0.030, 0.0, 1.0));
            }
            bool lSwinging = (lSw > 0.45) || ((lFs < 140.0) && ((lSw > 0.28) || ((qSub[25] - data->qpos[jntQadr[25]]) < -0.24)));
            bool rSwinging = (rSw > 0.45) || ((rFs < 140.0) && ((rSw > 0.28) || ((qSub[32] - data->qpos[jntQadr[32]]) < -0.24)));
            if (lSwinging && !rSwinging) wl *= 0.05;
            else if (rSwinging && !lSwinging) wr *= 0.05;
            double wTot = wl + wr;

            double vDesN = std::hypot(vDesW[0], vDesW[1]);
            double mvWx = (vDesN > 0.12) ? (vDesW[0] / vDesN) : ct;
            double mvWy = (vDesN > 0.12) ? (vDesW[1] / vDesN) : stY;
            double lfXs = mvWx * (data->xpos[3 * lFootId + 0] - ppos[0]) + mvWy * (data->xpos[3 * lFootId + 1] - ppos[1]);
            double rfXs = mvWx * (data->xpos[3 * rFootId + 0] - ppos[0]) + mvWy * (data->xpos[3 * rFootId + 1] - ppos[1]);
            const bool isLongGun = hasActiveWeapon && (cmd.weapon.weaponType != WeaponType::Pistol);
            const double runLeadMin = (strafeW < 0.35 && backW < 0.35 && vSmoothX > 1.55) ? clampd((vSmoothX - 1.55) / 0.85, 0.0, 0.94) : 0.0;
            const double leadMin = (strafeW > 0.35) ? ((wpCombatW > 0.20 && isLongGun) ? 0.52 : 0.98) : runLeadMin;
            const double leadGate = clampd((std::max(lfXs, rfXs) + 0.38) / 0.18, leadMin, 1.0);

            std::array<double, kNDof> tauVmc{};
            std::array<double, kNDof> qSubEff = qSub;
            double fzExt = 0.0;

            if (wTot > 15.0 && balVmc > 0.01) {
                double shareL = wl / wTot;
                double shareR = wr / wTot;
                double landCushion = 1.0 - 0.30 * landW;
                double pzErr = rzSub - ppos[2];
                if (landW < 0.05 && !inDropAir && !onStairsActive && balanceIntegrity >= 0.80 && leadGate > 0.50) {
                    zIntErr = clampd(zIntErr + pzErr * dtSub, -0.025, 0.045);
                } else {
                    zIntErr *= 0.82;
                }
                double fSupCap = (1.0 - stairBlend) * (1.95 * mg) + stairBlend * (1.20 * mg);
                double fKpZ    = (1.0 - stairBlend) * 7200.0      + stairBlend * 4000.0;
                double fKdZ    = (1.0 - stairBlend) *  620.0      + stairBlend * 1250.0;
                double fSup    = balVmc * landCushion *
                                 clampd(1.02 * mg + fKpZ * pzErr + 8500.0 * zIntErr + fKdZ * (vzSub - vw[2]), 0.0, fSupCap);

                mj->jacBody(model, data, jacpL.data(), nullptr, lFootId);
                mj->jacBody(model, data, jacpR.data(), nullptr, rFootId);
                const int nv = model->nv;
                const double* jlZ = jacpL.data() + 2 * nv;
                const double* jrZ = jacpR.data() + 2 * nv;
                for (int j = 25; j < kNDof; ++j) {
                    int va = jntVadr[j];
                    tauVmc[j] = -(jlZ[va] * (shareL * fSup) + jrZ[va] * (shareR * fSup));
                }
                tauVmc[25] = clampd(tauVmc[25], 0.0, 220.0);
                tauVmc[32] = clampd(tauVmc[32], 0.0, 220.0);
                tauVmc[28] = clampd(tauVmc[28], -250.0, 0.0) * clampd((data->qpos[jntQadr[28]] - 0.05) / 0.12, 0.0, 1.0);
                tauVmc[35] = clampd(tauVmc[35], -250.0, 0.0) * clampd((data->qpos[jntQadr[35]] - 0.05) / 0.12, 0.0, 1.0);
                for (int j : {26, 27, 33, 34}) tauVmc[j] *= 0.35;
                for (int j : {29, 30, 31, 36, 37, 38}) tauVmc[j] *= 0.40;
                for (int j = 25; j < kNDof; ++j) tauVmc[j] = clampd(tauVmc[j], -250.0, 250.0);

                if (pzErr > 0.004 && landW < 0.05) {
                    double sagTrim = clampd(pzErr * 3.8, 0.0, 0.28) * balVmc;
                    if (shareL > 0.20 && !lSwinging) qSubEff[28] = std::max(0.16, qSubEff[28] - sagTrim * shareL);
                    if (shareR > 0.20 && !rSwinging) qSubEff[35] = std::max(0.16, qSubEff[35] - sagTrim * shareR);
                }
                if (pzErr > 0.09) {
                    fzExt = balVmc * clampd(2200.0 * (pzErr - 0.09), 0.0, 160.0);
                }
            }
            fzExtAcc += fzExt;
            for (int j = 0; j < kNDof; ++j) tauVmcAcc[j] += tauVmc[j];

            // Stance-only knee hydraulic damping on stairs (eliminates 4G stair-top catapult!)
            std::array<double, kNDof> tauStairDamp{};
            if (onStairsActive && parkourMode.empty()) {
                double qdKL = data->qvel[jntVadr[28]];
                double qdKR = data->qvel[jntVadr[35]];
                if (!lSwinging && lFs > 60.0 && qdKL < -0.35) tauStairDamp[28] = -42.0 * (qdKL + 0.35);
                if (!rSwinging && rFs > 60.0 && qdKR < -0.35) tauStairDamp[35] = -42.0 * (qdKR + 0.35);
            }

            const double vcrGravW = (parkourMode.empty() && !onStairsActive && !inDropAir && landingAbsorbT == 0 && parkourCooldown == 0 && strafeW < 0.20 && backW < 0.20)
                ? clampd((2.35 - vSmooth) / 0.40, 0.0, 1.0) : 0.0;
            double kpScale = (landW > 0.02) ? (1.0 - 0.30 * landW) : 1.0;
            std::memset(data->qfrc_applied, 0, static_cast<size_t>(model->nv) * sizeof(mjtNum));
            double dotAT = 0.0, normT2 = 0.0;
            for (int j = 0; j < kNDof; ++j) {
                double kpJ = kp[j] * kpScale;
                if (onStairsActive && parkourMode.empty()) {
                    if (lSwinging && j == 29) kpJ *= 0.78;
                    if (rSwinging && j == 36) kpJ *= 0.78;
                }
                double tMinJ = tauMin[j], tMaxJ = tauMax[j];
                if (hasActiveWeapon && parkourMode.empty()) {
                    if (j < 11) kpJ *= 1.40;
                    else if ((j >= 11 && j <= 14) || (j >= 18 && j <= 21)) {
                        kpJ = std::max(kpJ * 3.5, 290.0);
                        tMinJ = std::min(tMinJ, -140.0);
                        tMaxJ = std::max(tMaxJ, +140.0);
                    } else if ((j >= 15 && j <= 17) || (j >= 22 && j <= 24)) {
                        kpJ = std::max(kpJ * 2.8, 105.0);
                        tMinJ = std::min(tMinJ, -48.0);
                        tMaxJ = std::max(tMaxJ, +48.0);
                    }
                } else if (vcrGravW > 0.02 && j >= 6 && j <= 10) {
                    kpJ = std::max(kpJ, kpJ + vcrGravW * (72.0 - kpJ));
                }
                double gravJ = 0.0;
                if (hasActiveWeapon && parkourMode.empty()) {
                    if (j < 25) gravJ = clampd(wpStanceBlend * data->qfrc_bias[jntVadr[j]], -85.0, 85.0);
                } else if (parkourMode.empty() && !inDropAir) {
                    const double fwdG = (vTgt > 0.10 && vSmoothX >= -0.05) ? 1.0 : 0.0;
                    const double gSc = (isBraking ? 0.50 : 0.78) * fwdG * clampd(1.0 - std::max(1.8 * backW, 1.8 * strafeW), 0.0, 1.0);
                    if (gSc > 0.02 && j < 6) {
                        gravJ = clampd(gSc * data->qfrc_bias[jntVadr[j]], -58.0, 58.0);
                    }
                    if (vcrGravW > 0.02 && j >= 6 && j < 11) {
                        gravJ = clampd(0.85 * vcrGravW * data->qfrc_bias[jntVadr[j]], -14.0, 14.0);
                    }
                }
                double td = clampd(kpJ * (qSubEff[j] - data->qpos[jntQadr[j]]) + tauVmc[j] + tauStairDamp[j] + gravJ, tMinJ, tMaxJ) * impairJ[j];
                double qa = data->qfrc_actuator[jntVadr[j]];
                dotAT  += qa * td;
                normT2 += td * td;
                data->qfrc_applied[jntVadr[j]] = td - qa;
            }
            if (normT2 > 1e-4) musShareAcc += clampd(dotAT / normT2, 0.0, 1.0);

            // Compliant, weightful pelvis poise (ramps authority ONLY on lateral strafe cuts, tactical slide, stair pitch & braced gun recoil!)
            double cutW  = clampd((strafeW - 0.20) / 0.55, 0.0, 1.0);
            double stabW = std::max({cutW, (hasActiveWeapon && parkourMode.empty()) ? 0.32 : 0.0, (parkourMode == "slide") ? 0.45 : 0.0});
            double kpRot0 = 920.0 + 930.0 * stabW;
            double kpRot1 = 980.0 + 870.0 * stabW + 380.0 * stairUpW;
            double kpRot2 = 760.0 + 590.0 * stabW;
            double kdRot0 =  90.0 +  72.0 * stabW;
            double kdRot1 =  94.0 +  68.0 * stabW;
            double kdRot2 =  72.0 +  46.0 * stabW;
            double rotCap = 380.0 + 400.0 * stabW;
            double tauVirt[3] = {
                balRot * clampd(kpRot0 * rotErr[0] + kdRot0 * (wDesW[0] - ww[0]), -rotCap, rotCap),
                balRot * clampd(kpRot1 * rotErr[1] + kdRot1 * (wDesW[1] - ww[1]), -rotCap, rotCap),
                balRot * clampd(kpRot2 * rotErr[2] + kdRot2 * (wDesW[2] - ww[2]), -rotCap, rotCap),
            };
            double effLeadGate = parkourMode.empty() ? leadGate : 1.0;
            double vDesSub[2] = {vDesW[0] * effLeadGate, vDesW[1] * effLeadGate};
            if (balanceIntegrity >= 0.85 && !inDropAir && parkourMode.empty() && leadGate > 0.50) {
                vIntXY[0] = clampd(vIntXY[0] + (vDesSub[0] - vw[0]) * dtSub, -0.025, 0.025);
                vIntXY[1] = clampd(vIntXY[1] + (vDesSub[1] - vw[1]) * dtSub, -0.025, 0.025);
            } else {
                vIntXY[0] *= 0.85;
                vIntXY[1] *= 0.85;
            }
            double xyKp  = 820.0 + 400.0 * cutW;
            double xyCap = 300.0 + 180.0 * cutW;
            double fxyVirt[2] = {
                balXY * clampd(xyKp * (vDesSub[0] - vw[0]) + 1650.0 * vIntXY[0], -xyCap, xyCap),
                balXY * clampd(xyKp * (vDesSub[1] - vw[1]) + 1650.0 * vIntXY[1], -xyCap, xyCap),
            };

            double v6Th[6];
            mj->objectVelocity(model, data, mjOBJ_BODY, thoraxId, v6Th, 0);
            double tauThDamp[3] = {
                balRot * clampd(-18.0 * (v6Th[0] - wDesW[0]), -120.0, 120.0),
                balRot * clampd(-18.0 * (v6Th[1] - wDesW[1]), -120.0, 120.0),
                balRot * clampd(-18.0 * (v6Th[2] - wDesW[2]), -120.0, 120.0),
            };

            double fzStairBrake = (stairBlend > 0.05 && parkourMode.empty()) ? (-1050.0 * stairBlend * std::max(0.0, vw[2] - 0.22)) : 0.0;
            std::memset(data->xfrc_applied, 0, static_cast<size_t>(6 * model->nbody) * sizeof(mjtNum));
            data->xfrc_applied[6 * pelvisId + 0] = fxyVirt[0];
            data->xfrc_applied[6 * pelvisId + 1] = fxyVirt[1];
            data->xfrc_applied[6 * pelvisId + 2] = fzExt + pkFzAssist + fzStairBrake;
            data->xfrc_applied[6 * pelvisId + 3] = tauVirt[0];
            data->xfrc_applied[6 * pelvisId + 4] = tauVirt[1];
            data->xfrc_applied[6 * pelvisId + 5] = tauVirt[2];
            data->xfrc_applied[6 * thoraxId + 3] = tauThDamp[0];
            data->xfrc_applied[6 * thoraxId + 4] = tauThDamp[1];
            data->xfrc_applied[6 * thoraxId + 5] = tauThDamp[2];
            if (rHandId >= 0 && (std::abs(wpRecoilFW[0]) > 0.1 || std::abs(wpRecoilFW[1]) > 0.1)) {
                if (cmd.weapon.weaponType != WeaponType::Pistol) {
                    // Real shouldered buttstock load path: 60% into thorax shoulder pocket, 40% into right hand!
                    data->xfrc_applied[6 * rHandId  + 0] += 0.40 * wpRecoilFW[0];
                    data->xfrc_applied[6 * rHandId  + 1] += 0.40 * wpRecoilFW[1];
                    data->xfrc_applied[6 * rHandId  + 2] += 0.40 * wpRecoilFW[2];
                    data->xfrc_applied[6 * thoraxId + 0] += 0.60 * wpRecoilFW[0];
                    data->xfrc_applied[6 * thoraxId + 1] += 0.60 * wpRecoilFW[1];
                    data->xfrc_applied[6 * thoraxId + 2] += 0.60 * wpRecoilFW[2];
                } else {
                    data->xfrc_applied[6 * rHandId + 0] += wpRecoilFW[0];
                    data->xfrc_applied[6 * rHandId + 1] += wpRecoilFW[1];
                    data->xfrc_applied[6 * rHandId + 2] += wpRecoilFW[2];
                }
            }
            if (pushMag > 1.0) {
                data->xfrc_applied[6 * pushBody + 0] += pushF[0];
                data->xfrc_applied[6 * pushBody + 1] += pushF[1];
                data->xfrc_applied[6 * pushBody + 2] += pushF[2];
            }

            mj->step(model, data);
        }

        lastExtFz    = fzExtAcc    / static_cast<double>(kNSub);
        lastMusShare = musShareAcc / static_cast<double>(kNSub);
        for (int j = 0; j < kNDof; ++j) lastTauVmc[j] = 0.45 * lastTauVmc[j] + 0.55 * (tauVmcAcc[j] / static_cast<double>(kNSub));
        stepTolerance(0.02, 0.30);
        qPrev  = qDes;
        rzPrev = rzDes;
        vzPrev = vzClean;

        if (pushMag > 120.0) phaseLbl = pushLbl;
        else if (parkourMode == "slide")  phaseLbl = "TACTICAL SLIDE";
        else if (parkourMode == "jump")   phaseLbl = "ATHLETIC JUMP";
        else if (parkourMode == "hurdle") phaseLbl = "PARKOUR: HURDLE LEAP";
        else if (parkourMode == "vault")  phaseLbl = "PARKOUR: SPEED VAULT";
        else if (parkourMode == "mantle") phaseLbl = "PARKOUR: LEDGE MANTLE";
        else if (parkourMode == "gap")    phaseLbl = "PARKOUR: ROOFTOP GAP LEAP";
        else if (inDropAir) phaseLbl = "BALLISTIC DROP";
        else if (landingAbsorbT > 2) phaseLbl = "LANDING KNEE ABSORB";
        else if (heavyTrip || staggerTimer > 8) phaseLbl = "TRIP / STAGGER CATCH";
        else if (onStairsUp) phaseLbl = "STAIRCASE CLIMB";
        else if (onStairsDown) phaseLbl = "STAIRCASE DESCENT";
        else if (std::abs(slopeSmooth) > 0.09) phaseLbl = (slopeSmooth > 0.0) ? "RAMP CLIMB" : "RAMP DESCENT";
        else if (postGetupRamp > 0) phaseLbl = "RECOVERED WALK-OUT";
        else if (pitchInSmooth < -0.055) phaseLbl = "HARD BRAKE INERTIA";
        else phaseLbl = baseLbl;

        finishStep(phaseLbl);
        return true;
    }

    TerrainSample queryWorldTerrain(const StaticRaycastFn& raycast) const {
        TerrainSample ts{};
        ts.groundY = ts.leftFootY = ts.rightFootY = ts.aheadNearY = ts.aheadFarY = ts.backY = lastFloorY;
        ts.floorNormal = glm::vec3(0.0f, 1.0f, 0.0f);
        ts.wallCount = 0;
        if (!raycast) return ts;

        glm::vec3 pPelvis = currPose.valid ? currPose.pos[0] : glm::vec3(0.0f, 0.95f, 0.0f);
        glm::vec3 fwd = currPose.valid ? (currPose.rot[0] * glm::vec3(0.0f, 0.0f, 1.0f)) : glm::vec3(0.0f, 0.0f, 1.0f);
        fwd.y = 0.0f;
        if (glm::length(fwd) < 1e-4f) fwd = glm::vec3(0.0f, 0.0f, 1.0f);
        else fwd = glm::normalize(fwd);

        auto sampleY = [&](const glm::vec3& xz, glm::vec3* outNorm) -> float {
            // Start downward probe ~30cm above pelvis (~1.24m standing, ~0.70m sliding) so overhead
            // slide beams (bottom >= 1.28m) NEVER falsely register as ground beneath the character!
            glm::vec3 orig(xz.x, pPelvis.y + 0.30f, xz.z);
            RayHit h = raycast(orig, glm::vec3(0.0f, -1.0f, 0.0f), 4.5f);
            if (h.hit) {
                if (outNorm) *outNorm = h.normal;
                return h.point.y;
            }
            if (outNorm) *outNorm = glm::vec3(0.0f, 1.0f, 0.0f);
            return lastFloorY;
        };

        ts.groundY    = sampleY(pPelvis, &ts.floorNormal);
        glm::vec3 lF  = currPose.valid ? currPose.pos[static_cast<int>(BodyId::LFoot)] : pPelvis;
        glm::vec3 rF  = currPose.valid ? currPose.pos[static_cast<int>(BodyId::RFoot)] : pPelvis;
        ts.leftFootY  = sampleY(lF, nullptr);
        ts.rightFootY = sampleY(rF, nullptr);
        ts.aheadNearY = sampleY(pPelvis + fwd * 0.48f, nullptr);
        ts.aheadFarY  = sampleY(pPelvis + fwd * 0.85f, nullptr);
        ts.backY      = sampleY(pPelvis - fwd * 0.28f, nullptr);

        // Overhead ceiling clearance probe ahead (detects 1.34m overhead slide portal beams for V3 Zero-Root RL!)
        {
            glm::vec3 ceilOrig(pPelvis.x + fwd.x * 0.55f, ts.groundY + 0.45f, pPelvis.z + fwd.z * 0.55f);
            RayHit ch = raycast(ceilOrig, glm::vec3(0.0f, 1.0f, 0.0f), 2.2f);
            ts.ceilingClearance = ch.hit ? std::max(0.45f, ch.point.y - ts.groundY) : 2.5f;
        }

        // Chest wall ray stays safely below overhead slide portals (<= groundY + 1.15m standing, ~0.64m sliding)
        // so approaching OR sliding underneath 1.34m overhead beams NEVER spawns a phantom solid wall proxy!
        glm::vec3 chestOrig(pPelvis.x, std::min(std::max(pPelvis.y + 0.24f, ts.groundY + 0.55f), ts.groundY + 1.15f), pPelvis.z);
        const float baseYaw = std::atan2(fwd.x, fwd.z);
        const float rayAngles[kNumWalls] = {0.0f, 0.45f, -0.45f, 1.25f, -1.25f, glm::pi<float>()};
        int32_t wc = 0;
        for (int ri = 0; ri < kNumWalls; ++ri) {
            float a = baseYaw + rayAngles[ri];
            glm::vec3 rdir(std::sin(a), 0.0f, std::cos(a));
            RayHit wh = raycast(chestOrig, rdir, 1.35f);
            if (wh.hit && wh.distance > 0.14f && std::abs(wh.normal.y) < 0.55f) {
                ts.walls[wc].point = wh.point;
                ts.walls[wc].normal = wh.normal;
                ++wc;
            }
        }
        ts.wallCount = wc;
        return ts;
    }
};

// =========================================================================
// NativeMotionBackend Public Wrapper
// =========================================================================
NativeMotionBackend::NativeMotionBackend() : m_impl(std::make_unique<Impl>()) {}
NativeMotionBackend::~NativeMotionBackend() = default;

bool NativeMotionBackend::start(const glm::vec3& spawnPosYUp, float spawnYawRad, const WorkerLaunchConfig& cfg) {
    return m_impl->start(spawnPosYUp, spawnYawRad, cfg);
}

void NativeMotionBackend::shutdown() {
    m_impl->shutdown();
}

bool NativeMotionBackend::isRunning() const {
    return m_impl->running;
}

const std::string& NativeMotionBackend::lastError() const {
    return m_impl->lastError;
}

void NativeMotionBackend::resetPose(const glm::vec3& posYUp, float yawRad) {
    m_impl->resetPose(posYUp, yawRad);
}

void NativeMotionBackend::queueImpulse(int32_t bodyIdx, const glm::vec3& forceYUp, bool isKoHit, float durationSec) {
    if (!std::isfinite(forceYUp.x) || !std::isfinite(forceYUp.y) || !std::isfinite(forceYUp.z)) return;
    if (m_impl->pendingPushTimer > 0.0f) {
        m_impl->pendingPushForce += forceYUp;
        if (isKoHit) m_impl->pendingPushBody = std::clamp(bodyIdx, 0, kNumBodies - 1);
        m_impl->pendingKoHit     = m_impl->pendingKoHit || isKoHit;
        m_impl->pendingPushTimer = std::max(m_impl->pendingPushTimer, std::max(0.04f, durationSec));
    } else {
        m_impl->pendingPushBody  = std::clamp(bodyIdx, 0, kNumBodies - 1);
        m_impl->pendingPushForce = forceYUp;
        m_impl->pendingKoHit     = isKoHit;
        m_impl->pendingPushTimer = std::max(0.04f, durationSec);
    }
}

bool NativeMotionBackend::step(
    float dt,
    const MotionCommand& cmd,
    const TerrainSample& terrain,
    BodyPoseSnapshot& outInterpolatedPose)
{
    if (!m_impl->running) return false;
    const float safeDt = std::clamp(dt, 1e-4f, 0.06f);
    m_impl->accumDt += safeDt;

    MotionCommand stepCmd = cmd;
    int subSteps = 0;
    while (m_impl->accumDt >= 0.02f && subSteps < 3) {
        if (!m_impl->stepOnce(stepCmd, terrain)) return false;
        stepCmd.jumpPressed = false;
        m_impl->accumDt -= 0.02f;
        ++subSteps;
    }
    if (m_impl->accumDt > 0.04f) m_impl->accumDt = 0.0f;

    const float a = std::clamp(m_impl->accumDt / 0.02f, 0.0f, 1.0f);
    for (int i = 0; i < kNumBodies; ++i) {
        outInterpolatedPose.pos[i] = glm::mix(m_impl->prevPose.pos[i], m_impl->currPose.pos[i], a);
        glm::quat q0 = m_impl->prevPose.rot[i];
        glm::quat q1 = m_impl->currPose.rot[i];
        if (glm::dot(q0, q1) < 0.0f) q1 = -q1;
        outInterpolatedPose.rot[i] = glm::normalize(glm::slerp(q0, q1, a));
    }
    outInterpolatedPose.floorY       = glm::mix(m_impl->prevPose.floorY,       m_impl->currPose.floorY,       a);
    outInterpolatedPose.leftGroundY  = glm::mix(m_impl->prevPose.leftGroundY,  m_impl->currPose.leftGroundY,  a);
    outInterpolatedPose.rightGroundY = glm::mix(m_impl->prevPose.rightGroundY, m_impl->currPose.rightGroundY, a);
    outInterpolatedPose.valid        = m_impl->currPose.valid;
    return outInterpolatedPose.valid;
}

const BodyPoseSnapshot& NativeMotionBackend::latestPose() const { return m_impl->currPose; }
const Telemetry& NativeMotionBackend::telemetry() const { return m_impl->telemetry; }
TerrainSample NativeMotionBackend::queryWorldTerrain(const StaticRaycastFn& raycast) const { return m_impl->queryWorldTerrain(raycast); }
double NativeMotionBackend::lastStepMs() const { return m_impl->lastStepMsVal; }
double NativeMotionBackend::lastExtFzN() const { return m_impl->lastExtFz; }
int NativeMotionBackend::mujocoVersion() const { return m_impl->mj ? m_impl->mj->ver : 0; }

} // namespace cybr::motion
