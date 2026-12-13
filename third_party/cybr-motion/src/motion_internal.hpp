#pragma once

#include "cybr_motion/types.hpp"

#include <mujoco/mjdata.h>
#include <mujoco/mjmodel.h>
#include <mujoco/mujoco.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <type_traits>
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

namespace cybr::motion::detail {

constexpr int    kNDof  = 39;
constexpr int    kNMus  = 76;
constexpr int    kInDim = kNDof * 3; // 117
constexpr double kPi    = 3.14159265358979323846;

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

inline double smoothstepd(double a, double b, double x) {
    double t = clampd((x - a) / std::max(b - a, 1e-6), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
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

// Exact match to `quat_from_zyx(yaw, pitch, roll)` in Python V7 (`Rz(yaw) * Ry(pitch) * Rx(roll)`)
inline void quatFromZyx(double yaw, double pitch, double roll, double q[4]) {
    const double cy = std::cos(0.5 * yaw),   sy = std::sin(0.5 * yaw);
    const double cp = std::cos(0.5 * pitch), sp = std::sin(0.5 * pitch);
    const double cr = std::cos(0.5 * roll),  sr = std::sin(0.5 * roll);
    q[0] = cr * cp * cy + sr * sp * sy;
    q[1] = sr * cp * cy - cr * sp * sy;
    q[2] = cr * sp * cy + sr * cp * sy;
    q[3] = cr * cp * sy - sr * sp * cy;
    const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (n > 1e-8) {
        q[0] /= n; q[1] /= n; q[2] /= n; q[3] /= n;
    } else {
        q[0] = 1.0; q[1] = q[2] = q[3] = 0.0;
    }
}

inline void quatMul(const double a[4], const double b[4], double out[4]) {
    const double w = a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3];
    const double x = a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2];
    const double y = a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1];
    const double z = a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0];
    out[0] = w; out[1] = x; out[2] = y; out[3] = z;
}

inline void quatNorm(double q[4]) {
    const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (n > 1e-8) {
        q[0] /= n; q[1] /= n; q[2] /= n; q[3] /= n;
    } else {
        q[0] = 1.0; q[1] = q[2] = q[3] = 0.0;
    }
}

inline void quatSlerp(const double q0[4], const double q1[4], double a, double out[4]) {
    double dot = q0[0] * q1[0] + q0[1] * q1[1] + q0[2] * q1[2] + q0[3] * q1[3];
    double sgn = (dot < 0.0) ? -1.0 : 1.0;
    out[0] = (1.0 - a) * q0[0] + a * sgn * q1[0];
    out[1] = (1.0 - a) * q0[1] + a * sgn * q1[1];
    out[2] = (1.0 - a) * q0[2] + a * sgn * q1[2];
    out[3] = (1.0 - a) * q0[3] + a * sgn * q1[3];
    quatNorm(out);
}

inline void quatAxisAngle(const double axis[3], double angle, double out[4]) {
    const double ha = 0.5 * angle;
    const double s = std::sin(ha);
    out[0] = std::cos(ha);
    out[1] = axis[0] * s;
    out[2] = axis[1] * s;
    out[3] = axis[2] * s;
}

// World-frame quaternion difference vector `dr` such that `exp(dr) * qb == qa` (exact at all 360-deg yaws!).
inline void quatSubWorld(double dr[3], const double qa[4], const double qb[4]) {
    const double qbConj[4] = {qb[0], -qb[1], -qb[2], -qb[3]};
    double qd[4];
    quatMul(qa, qbConj, qd);
    if (qd[0] < 0.0) {
        qd[0] = -qd[0]; qd[1] = -qd[1]; qd[2] = -qd[2]; qd[3] = -qd[3];
    }
    const double vn = std::sqrt(qd[1] * qd[1] + qd[2] * qd[2] + qd[3] * qd[3]);
    if (vn < 1e-8) {
        dr[0] = dr[1] = dr[2] = 0.0;
        return;
    }
    const double ang = 2.0 * std::atan2(vn, qd[0]);
    const double sc  = ang / vn;
    dr[0] = qd[1] * sc;
    dr[1] = qd[2] * sc;
    dr[2] = qd[3] * sc;
}

inline void rotErrWorld(const double Rt[9], const double Rc[9], double err[3]) {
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
    using FnSetConst         = void(*)(mjModel*, mjData*);
    using FnForward          = void(*)(const mjModel*, mjData*);
    using FnStep             = void(*)(const mjModel*, mjData*);
    using FnFwdActuation     = void(*)(const mjModel*, mjData*);
    using FnRne              = void(*)(const mjModel*, mjData*, int, mjtNum*);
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
    FnSetConst          setConst          = nullptr;
    FnForward           forward           = nullptr;
    FnStep              step              = nullptr;
    FnFwdActuation      fwdActuation      = nullptr;
    FnRne               rne               = nullptr;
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
            !bind(setConst, "mj_setConst") ||
            !bind(forward, "mj_forward") ||
            !bind(step, "mj_step") ||
            !bind(fwdActuation, "mj_fwdActuation") ||
            !bind(rne, "mj_rne") ||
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

inline bool loadNpzFloat32(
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

    bool hasPrebakedLut = false;
    bool hasEe          = false;
    std::vector<float> ee; // [4, nFrames, 15]
    std::array<double, 4>  clipStride{};
    std::array<double, 4>  clipTrueSpd{};
    std::array<double, 33> lutBspd{};
    std::array<double, 33> lutStride{};
    std::array<double, 33> lutRzOff{};

    DirClip dirIdle, dirCrouchIdle, dirCrouchWalk, dirBack, dirStrafeL, dirStrafeR;
    DirClip dirStairUp, dirStairDn;
    DirClip pkJStart, pkJAir, pkJLand, pkClimb, pkRoll, pkHitC;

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
        loadDir("pk_roll", "pk_roll_meta", pkRoll);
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
        const size_t b0  = static_cast<size_t>(f0) * kNDof;
        const size_t b1  = static_cast<size_t>(f1) * kNDof;
        const double cad = std::max(clip.cadence, 0.25);
        for (int j = 0; j < kNDof; ++j) {
            outQ[j]      = (1.0 - wf) * clip.q[b0 + j] + wf * clip.q[b1 + j];
            outQdRadS[j] = ((1.0 - wf) * clip.qd[b0 + j] + wf * clip.qd[b1 + j]) * cad;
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

} // namespace cybr::motion::detail
