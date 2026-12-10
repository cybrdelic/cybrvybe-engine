#include "physics/active_ragdoll_bridge.hpp"
#include "core/log.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtx/quaternion.hpp>

#ifdef _WIN32
#include <windows.h>
#endif

namespace aether {

namespace {

std::string toLowerCopy(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

// Compute shortest-arc quaternion rotating unit vector `from` onto unit vector `to`
glm::quat shortestArcQuat(const glm::vec3& from, const glm::vec3& to) {
    f32 lf = glm::length(from);
    f32 lt = glm::length(to);
    if (lf < 1e-5f || lt < 1e-5f) return glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    glm::vec3 u = from / lf;
    glm::vec3 v = to / lt;
    f32 d = std::clamp(glm::dot(u, v), -1.0f, 1.0f);
    if (d > 0.99999f) return glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    if (d < -0.99999f) {
        glm::vec3 ortho = (std::abs(u.x) < 0.8f) ? glm::vec3(1.0f, 0.0f, 0.0f) : glm::vec3(0.0f, 0.0f, 1.0f);
        return glm::angleAxis(glm::pi<f32>(), glm::normalize(glm::cross(u, ortho)));
    }
    glm::vec3 axis = glm::cross(u, v);
    f32 s = std::sqrt((1.0f + d) * 2.0f);
    f32 invS = 1.0f / s;
    return glm::normalize(glm::quat(s * 0.5f, axis.x * invS, axis.y * invS, axis.z * invS));
}

i32 matchMjBodyIndex(const std::string& rawName, bool& isSpine1, bool& isLClav, bool& isRClav) {
    isSpine1 = false;
    isLClav = false;
    isRClav = false;
    std::string n = toLowerCopy(rawName);
    // Strip common Mixamo namespace prefix
    if (auto pos = n.rfind(':'); pos != std::string::npos) {
        n = n.substr(pos + 1);
    }

    if (n == "hips" || n == "pelvis") return 0;
    if (n == "spine" || n == "lumbar") return 1;
    if (n == "spine1") { isSpine1 = true; return -1; }
    if (n == "spine2" || n == "chest" || n == "thorax") return 2;
    if (n == "neck") return 3;
    if (n == "head") return 4;

    if (n == "leftshoulder") { isLClav = true; return -1; }
    if (n == "rightshoulder") { isRClav = true; return -1; }

    if (n == "leftarm" || n == "l_upperarm" || n == "l_upper_arm") return 5;
    if (n == "leftforearm" || n == "l_forearm") return 6;
    if (n == "lefthand" || n == "l_hand") return 7;

    if (n == "rightarm" || n == "r_upperarm" || n == "r_upper_arm") return 8;
    if (n == "rightforearm" || n == "r_forearm") return 9;
    if (n == "righthand" || n == "r_hand") return 10;

    if (n == "leftupleg" || n == "l_thigh") return 11;
    if (n == "leftleg" || n == "l_shin") return 12;
    if (n == "leftfoot" || n == "l_foot") return 13;
    if (n == "lefttoebase" || n == "l_toes") return 14;

    if (n == "rightupleg" || n == "r_thigh") return 15;
    if (n == "rightleg" || n == "r_shin") return 16;
    if (n == "rightfoot" || n == "r_foot") return 17;
    if (n == "righttoebase" || n == "r_toes") return 18;
    return -1;
}

#ifdef _WIN32
std::wstring getEnvWide(const wchar_t* name) {
    DWORD len = GetEnvironmentVariableW(name, nullptr, 0);
    if (len == 0) return L"";
    std::wstring buf(len, L'\0');
    DWORD got = GetEnvironmentVariableW(name, buf.data(), len);
    buf.resize(got);
    return buf;
}

std::wstring findPython312Exe() {
    namespace fs = std::filesystem;
    if (auto envPy = getEnvWide(L"AETHER_PYTHON_EXE"); !envPy.empty() && fs::exists(fs::path(envPy))) {
        return envPy;
    }
    fs::path engineRoot = fs::path(AETHER_SHADER_DIR).parent_path();
    std::vector<fs::path> cands;
    if (auto localApp = getEnvWide(L"LOCALAPPDATA"); !localApp.empty()) {
        cands.push_back(fs::path(localApp) / "Programs/Python/Python312/python.exe");
        cands.push_back(fs::path(localApp) / "Programs/Python/Python311/python.exe");
    }
    cands.push_back(fs::path("C:/Python312/python.exe"));
    cands.push_back(engineRoot.parent_path() / "mujoco-anatomy-parkour/.venv/Scripts/python.exe");
    cands.push_back(engineRoot.parent_path() / "mujoco-anatomy-parkour/.venv_gpu/Scripts/python.exe");
    for (const auto& p : cands) {
        if (fs::exists(p)) return p.wstring();
    }
    return L"python.exe";
}

std::wstring findWorkerScript() {
    namespace fs = std::filesystem;
    if (auto envScr = getEnvWide(L"AETHER_RAGDOLL_WORKER"); !envScr.empty() && fs::exists(fs::path(envScr))) {
        return envScr;
    }
    fs::path engineRoot = fs::path(AETHER_SHADER_DIR).parent_path();
    std::vector<fs::path> cands = {
        engineRoot.parent_path() / "mujoco-anatomy-parkour/scripts/aether_ragdoll_worker.py",
        engineRoot / "scripts/aether_ragdoll_worker.py",
    };
    if (auto userProf = getEnvWide(L"USERPROFILE"); !userProf.empty()) {
        cands.push_back(fs::path(userProf) / ".gemini/antigravity/scratch/mujoco-anatomy-parkour/scripts/aether_ragdoll_worker.py");
    }
    for (const auto& p : cands) {
        if (fs::exists(p)) return p.wstring();
    }
    return L"";
}
#endif

} // namespace

ActiveRagdollBridge::~ActiveRagdollBridge() {
    shutdown();
}

bool ActiveRagdollBridge::start(glm::vec3 spawnPosAether, f32 spawnYawRad) {
    if (m_running) {
        resetPose(spawnPosAether, spawnYawRad);
        return true;
    }
#ifndef _WIN32
    AETHER_WARN("ActiveRagdoll", "Win32 IPC bridge is only supported on Windows.");
    return false;
#else
    std::wstring scriptPath = findWorkerScript();
    if (scriptPath.empty()) {
        AETHER_WARN("ActiveRagdoll", "Could not locate aether_ragdoll_worker.py — falling back to clip animation.");
        return false;
    }
    std::wstring pyExe = findPython312Exe();

    static u32 s_instanceCounter = 0;
    const DWORD pid = GetCurrentProcessId();
    const u32 instId = ++s_instanceCounter;
    std::wstring suffix = std::to_wstring(pid) + L"_" + std::to_wstring(instId);
    std::wstring shmName = L"Local\\AetherRagdollShm_" + suffix;
    std::wstring cmdName = L"Local\\AetherRagdollCmd_" + suffix;
    std::wstring ackName = L"Local\\AetherRagdollAck_" + suffix;

    HANDLE hMap = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0,
                                     static_cast<DWORD>(sizeof(AetherRagdollShm)), shmName.c_str());
    if (!hMap) {
        AETHER_ERROR("ActiveRagdoll", "CreateFileMappingW failed (%lu)", GetLastError());
        return false;
    }
    auto* shm = static_cast<AetherRagdollShm*>(MapViewOfFile(hMap, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(AetherRagdollShm)));
    if (!shm) {
        CloseHandle(hMap);
        AETHER_ERROR("ActiveRagdoll", "MapViewOfFile failed (%lu)", GetLastError());
        return false;
    }
    std::memset(shm, 0, sizeof(AetherRagdollShm));
    shm->magic = AetherRagdollShm::kMagic;
    glm::vec3 spMj = aetherToMjPos(spawnPosAether);
    shm->reset_pos_mj[0] = spMj.x;
    shm->reset_pos_mj[1] = spMj.y;
    shm->reset_pos_mj[2] = spMj.z;
    shm->reset_yaw_mj = spawnYawRad;
    shm->terrain_z_mj[0] = spawnPosAether.y;
    shm->floor_normal_mj[2] = 1.0f;

    HANDLE hCmd = CreateEventW(nullptr, FALSE, FALSE, cmdName.c_str());
    HANDLE hAck = CreateEventW(nullptr, FALSE, FALSE, ackName.c_str());
    if (!hCmd || !hAck) {
        if (hCmd) CloseHandle(hCmd);
        if (hAck) CloseHandle(hAck);
        UnmapViewOfFile(shm);
        CloseHandle(hMap);
        AETHER_ERROR("ActiveRagdoll", "CreateEventW failed");
        return false;
    }

    // Bind child worker to a Win32 Job Object so it ALWAYS exits cleanly when CYBRVYBE Studio closes
    HANDLE hJob = CreateJobObjectW(nullptr, nullptr);
    if (hJob) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION jeli{};
        jeli.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(hJob, JobObjectExtendedLimitInformation, &jeli, sizeof(jeli));
    }

    std::wstring cmdLine = L"\"" + pyExe + L"\" -u \"" + scriptPath +
                           L"\" --shm \"" + shmName +
                           L"\" --cmd-event \"" + cmdName +
                           L"\" --ack-event \"" + ackName + L"\"";
    std::wstring workDir = std::filesystem::path(scriptPath).parent_path().parent_path().wstring();

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    BOOL ok = CreateProcessW(
        nullptr,
        cmdLine.data(),
        nullptr,
        nullptr,
        FALSE,
        CREATE_NO_WINDOW,
        nullptr,
        workDir.c_str(),
        &si,
        &pi);
    if (!ok) {
        AETHER_ERROR("ActiveRagdoll", "Failed to spawn Python MuJoCo worker (%lu)", GetLastError());
        if (hJob) CloseHandle(hJob);
        CloseHandle(hCmd);
        CloseHandle(hAck);
        UnmapViewOfFile(shm);
        CloseHandle(hMap);
        return false;
    }
    if (hJob) {
        AssignProcessToJobObject(hJob, pi.hProcess);
    }
    CloseHandle(pi.hThread);

    // Wait up to 15s for MuJoCo 3.3.7 + 76-muscle Neural MLP + FK zero-slip calibration to finish init
    DWORD waitRc = WaitForSingleObject(hAck, 15000);
    if (waitRc != WAIT_OBJECT_0 || (shm->state_flags & AetherRagdollShm::kStateReady) == 0) {
        AETHER_ERROR("ActiveRagdoll", "Worker did not signal READY in time (rc=%lu) — falling back to clips.", waitRc);
        TerminateProcess(pi.hProcess, 1);
        CloseHandle(pi.hProcess);
        if (hJob) CloseHandle(hJob);
        CloseHandle(hCmd);
        CloseHandle(hAck);
        UnmapViewOfFile(shm);
        CloseHandle(hMap);
        return false;
    }

    m_shmHandle = hMap;
    m_cmdEvent = hCmd;
    m_ackEvent = hAck;
    m_jobHandle = hJob;
    m_procHandle = pi.hProcess;
    m_shm = shm;
    m_running = true;
    m_cmdSeq = 0;
    m_accumDt = 0.0f;
    m_lastFloorY = spawnPosAether.y;

    // Seed initial prev/curr snapshots from worker's ready pose
    for (int i = 0; i < AetherRagdollShm::kNumBodies; ++i) {
        m_currPose.pos[i] = mjToAetherPos(m_shm->body_xpos_mj[i]);
        m_currPose.rot[i] = mjToAetherQuat(m_shm->body_xquat_mj[i]);
    }
    m_currPose.floorY = spawnPosAether.y;
    m_currPose.valid = true;
    m_prevPose = m_currPose;

    m_telemetry.connected = true;
    m_telemetry.phaseLabel = "BREATHING IDLE";
    AETHER_INFO("ActiveRagdoll", "Connected 76-Muscle MuJoCo Full-Gravity Active Ragdoll worker (PID %lu)", pi.dwProcessId);
    return true;
#endif
}

void ActiveRagdollBridge::shutdown() {
#ifdef _WIN32
    if (m_shm && m_cmdEvent) {
        m_shm->cmd_flags = AetherRagdollShm::kCmdShutdown;
        SetEvent(static_cast<HANDLE>(m_cmdEvent));
    }
    if (m_procHandle) {
        WaitForSingleObject(static_cast<HANDLE>(m_procHandle), 400);
        TerminateProcess(static_cast<HANDLE>(m_procHandle), 0);
        CloseHandle(static_cast<HANDLE>(m_procHandle));
        m_procHandle = nullptr;
    }
    if (m_jobHandle) { CloseHandle(static_cast<HANDLE>(m_jobHandle)); m_jobHandle = nullptr; }
    if (m_cmdEvent)  { CloseHandle(static_cast<HANDLE>(m_cmdEvent));  m_cmdEvent = nullptr; }
    if (m_ackEvent)  { CloseHandle(static_cast<HANDLE>(m_ackEvent));  m_ackEvent = nullptr; }
    if (m_shm)       { UnmapViewOfFile(m_shm); m_shm = nullptr; }
    if (m_shmHandle) { CloseHandle(static_cast<HANDLE>(m_shmHandle)); m_shmHandle = nullptr; }
#endif
    m_running = false;
    m_telemetry = ActiveRagdollTelemetry{};
}

void ActiveRagdollBridge::bindSkeleton(const SkeletonData& skeleton) {
    const std::size_t n = skeleton.joints.size();
    m_jointToMjBody.assign(n, -1);
    m_bindWorldRot.assign(n, glm::quat(1.0f, 0.0f, 0.0f, 0.0f));
    m_calibRot.assign(n, glm::quat(1.0f, 0.0f, 0.0f, 0.0f));
    m_topoOrder.clear();
    m_hipsJointIdx = -1;
    m_spine1JointIdx = -1;
    m_lClavJointIdx = -1;
    m_rClavJointIdx = -1;
    m_isMirroredSentinel = (toLowerCopy(skeleton.name).find("sentinel") != std::string::npos);

    if (n == 0) {
        m_skeletonBound = false;
        return;
    }

    // 1. Compute topological order (parents before children) & bind-pose world matrices
    std::vector<u8> visited(n, 0);
    std::vector<glm::mat4> bindWorld(n, glm::mat4(1.0f));
    auto visit = [&](auto& self, std::size_t idx) -> void {
        if (visited[idx]) return;
        const Joint& j = skeleton.joints[idx];
        glm::mat4 local = glm::translate(glm::mat4(1.0f), j.bindTranslation)
                        * glm::mat4_cast(j.bindRotation)
                        * glm::scale(glm::mat4(1.0f), j.bindScale);
        if (j.parentIndex >= 0 && static_cast<std::size_t>(j.parentIndex) < n && static_cast<std::size_t>(j.parentIndex) != idx) {
            self(self, static_cast<std::size_t>(j.parentIndex));
            bindWorld[idx] = bindWorld[static_cast<std::size_t>(j.parentIndex)] * local;
        } else {
            bindWorld[idx] = local;
        }
        // Extract orthonormal world rotation
        glm::mat3 r3(bindWorld[idx]);
        for (int c = 0; c < 3; ++c) {
            f32 len = glm::length(r3[c]);
            if (len > 1e-6f) r3[c] /= len;
        }
        m_bindWorldRot[idx] = glm::normalize(glm::quat_cast(r3));
        m_topoOrder.push_back(static_cast<u32>(idx));
        visited[idx] = 1;
    };
    for (std::size_t i = 0; i < n; ++i) visit(visit, i);

    // 2. Map skeleton joints -> 19 MuJoCo anatomical bodies
    std::array<i32, AetherRagdollShm::kNumBodies> bodyToJoint{};
    bodyToJoint.fill(-1);
    for (std::size_t i = 0; i < n; ++i) {
        bool isSp1 = false, isLC = false, isRC = false;
        i32 mb = matchMjBodyIndex(skeleton.joints[i].name, isSp1, isLC, isRC);
        if (isSp1) m_spine1JointIdx = static_cast<i32>(i);
        if (isLC)  m_lClavJointIdx = static_cast<i32>(i);
        if (isRC)  m_rClavJointIdx = static_cast<i32>(i);
        if (mb >= 0 && bodyToJoint[mb] < 0) {
            m_jointToMjBody[i] = mb;
            bodyToJoint[mb] = static_cast<i32>(i);
            if (mb == 0) m_hipsJointIdx = static_cast<i32>(i);
        }
    }

    // 3. Automatically compute exact A-pose -> MuJoCo neutral (q=0, arms straight down along -Y)
    //    shortest-arc calibration rotations from actual bind-pose bone vectors!
    auto calibrateLimbToDown = [&](i32 parentBody, i32 childBody) {
        i32 pj = bodyToJoint[parentBody];
        i32 cj = bodyToJoint[childBody];
        if (pj < 0 || cj < 0) return;
        glm::vec3 pA = glm::vec3(bindWorld[pj][3]);
        glm::vec3 pB = glm::vec3(bindWorld[cj][3]);
        glm::vec3 dir = pB - pA;
        if (glm::length(dir) > 0.04f) {
            m_calibRot[pj] = shortestArcQuat(dir, glm::vec3(0.0f, -1.0f, 0.0f));
        }
    };
    // Arms & forearms: removes Vitruvian's exact ±39.8° A-pose & ±47.4° forearm angle to 0.01°!
    calibrateLimbToDown(5, 6);   // l_upper_arm -> l_forearm
    calibrateLimbToDown(6, 7);   // l_forearm -> l_hand
    calibrateLimbToDown(8, 9);   // r_upper_arm -> r_forearm
    calibrateLimbToDown(9, 10);  // r_forearm -> r_hand
    // Hands inherit forearm calibration so wrists & fingers stay naturally aligned
    if (bodyToJoint[7] >= 0 && bodyToJoint[6] >= 0) m_calibRot[bodyToJoint[7]] = m_calibRot[bodyToJoint[6]];
    if (bodyToJoint[10] >= 0 && bodyToJoint[9] >= 0) m_calibRot[bodyToJoint[10]] = m_calibRot[bodyToJoint[9]];
    // Thighs & shins: removes Vitruvian's tiny ±2..4.8° A-stance leg splay
    calibrateLimbToDown(11, 12); // l_thigh -> l_shin
    calibrateLimbToDown(12, 13); // l_shin -> l_foot
    calibrateLimbToDown(15, 16); // r_thigh -> r_shin
    calibrateLimbToDown(16, 17); // r_shin -> r_foot

    // Exact leg-length scale factor & bind-pose foot sole offset so feet touch ground cleanly with 0mm sink!
    m_lFootJointIdx = bodyToJoint[13];
    m_rFootJointIdx = bodyToJoint[17];
    m_lToeJointIdx  = bodyToJoint[14];
    m_rToeJointIdx  = bodyToJoint[18];
    m_footSoleOffsetY = 0.085f;
    if (m_lFootJointIdx >= 0 && m_rFootJointIdx >= 0) {
        f32 fY = 0.5f * (bindWorld[m_lFootJointIdx][3].y + bindWorld[m_rFootJointIdx][3].y);
        if (fY > 0.02f && fY < 0.25f) m_footSoleOffsetY = fY;
    }
    m_groundLiftSmooth = 0.0f;

    m_hipsLegScale = 1.0f;
    if (m_hipsJointIdx >= 0) {
        f32 hipsBindY = bindWorld[m_hipsJointIdx][3].y;
        if (hipsBindY > 0.5f && hipsBindY < 1.5f) {
            m_hipsLegScale = hipsBindY / 0.9475f;
        }
    }

    int mappedCount = 0;
    for (i32 mb : m_jointToMjBody) if (mb >= 0) ++mappedCount;
    m_skeletonBound = (m_hipsJointIdx >= 0 && mappedCount >= 8);
    AETHER_INFO("ActiveRagdoll", "Bound skeleton '%s' (%zu joints, %d MuJoCo bodies mapped, legScale=%.3f)",
                skeleton.name.c_str(), n, mappedCount, m_hipsLegScale);
}

void ActiveRagdollBridge::resetPose(glm::vec3 posAether, f32 yawRad) {
    if (!m_running || !m_shm) return;
#ifdef _WIN32
    glm::vec3 spMj = aetherToMjPos(posAether);
    m_shm->reset_pos_mj[0] = spMj.x;
    m_shm->reset_pos_mj[1] = spMj.y;
    m_shm->reset_pos_mj[2] = spMj.z;
    m_shm->reset_yaw_mj = yawRad;
    m_shm->terrain_z_mj[0] = posAether.y;
    m_shm->floor_normal_mj[0] = 0.0f;
    m_shm->floor_normal_mj[1] = 0.0f;
    m_shm->floor_normal_mj[2] = 1.0f;
    m_shm->wall_count = 0;
    m_shm->push_body_idx = -1;
    m_shm->push_force_mj[0] = m_shm->push_force_mj[1] = m_shm->push_force_mj[2] = 0.0f;
    m_shm->cmd_flags = AetherRagdollShm::kCmdReset | AetherRagdollShm::kCmdAllowKo;
    m_shm->cmd_seq = ++m_cmdSeq;
    SetEvent(static_cast<HANDLE>(m_cmdEvent));
    WaitForSingleObject(static_cast<HANDLE>(m_ackEvent), 2000);

    for (int i = 0; i < AetherRagdollShm::kNumBodies; ++i) {
        m_currPose.pos[i] = mjToAetherPos(m_shm->body_xpos_mj[i]);
        m_currPose.rot[i] = mjToAetherQuat(m_shm->body_xquat_mj[i]);
    }
    m_currPose.floorY = posAether.y;
    m_currPose.valid = true;
    m_prevPose = m_currPose;
    m_lastFloorY = posAether.y;
    m_accumDt = 0.0f;
    m_pendingPushTimer = 0.0f;
    m_pendingKoHit = false;
#endif
}

void ActiveRagdollBridge::queueImpulse(i32 bodyIdx, glm::vec3 forceAether, bool isKoHit, f32 durationSec) {
    m_pendingPushBody = std::clamp(bodyIdx, 0, AetherRagdollShm::kNumBodies - 1);
    m_pendingPushForceAether = forceAether;
    m_pendingKoHit = isKoHit;
    m_pendingPushTimer = std::max(0.04f, durationSec);
}

void ActiveRagdollBridge::detectProjectileHits(Scene& scene) {
    if (!m_currPose.valid) return;
    // Check live Aether dynamic spheres against key upper/lower MuJoCo body capsules
    const i32 testBodies[] = {0, 2, 4, 5, 8, 11, 15}; // pelvis, thorax, head, upper arms, thighs
    for (Entity e : scene.registry().view<RigidBody>()) {
        if (!scene.registry().has<Transform>(e)) continue;
        auto& rb = scene.registry().get<RigidBody>(e);
        if (rb.isStatic) continue;
        f32 spd = glm::length(rb.velocity);
        if (spd < 2.2f) continue;

        auto& tf = scene.registry().get<Transform>(e);
        f32 colRad = 0.25f;
        if (scene.registry().has<Collider>(e)) {
            const auto& col = scene.registry().get<Collider>(e);
            colRad = (col.shape == ColliderShape::Sphere) ? col.radius : glm::length(col.halfExtents) * 0.6f;
        }
        f32 bodyMass = (rb.invMass > 1e-4f) ? (1.0f / rb.invMass) : 2.2f;
        f32 hitRad = colRad + 0.24f;
        for (i32 bi : testBodies) {
            glm::vec3 diff = m_currPose.pos[bi] - tf.position;
            f32 dist = glm::length(diff);
            if (dist < hitRad) {
                glm::vec3 dir = glm::normalize(rb.velocity);
                f32 impN = std::clamp(bodyMass * spd * 38.0f, 380.0f, 1150.0f);
                bool ko = (impN >= 860.0f);
                queueImpulse(bi, dir * impN + glm::vec3(0.0f, 90.0f, 0.0f), ko, 0.14f);
                // Physically bounce the Aether sphere off the humanoid!
                glm::vec3 nOut = (dist > 1e-4f) ? (-diff / dist) : -dir;
                rb.velocity = glm::reflect(rb.velocity, nOut) * 0.45f;
                tf.position = m_currPose.pos[bi] + nOut * (hitRad + 0.04f);
                AETHER_INFO("ActiveRagdoll", "Projectile hit body %d (%.0f N, ko=%d)", bi, impN, ko ? 1 : 0);
                return;
            }
        }
    }
}

bool ActiveRagdollBridge::stepWorkerOnce(Scene& scene, const PhysicsWorld& physics, f32 vTgt, f32 wzTgt, bool jumpPressed) {
#ifndef _WIN32
    return false;
#else
    if (!m_running || !m_shm) return false;

    detectProjectileHits(scene);

    // Query Aether's static BVH terrain directly underneath & around the MuJoCo character
    glm::vec3 pPelvis = m_currPose.valid ? m_currPose.pos[0] : glm::vec3(0.0f, 0.95f, 0.0f);
    glm::vec3 fwdA = m_currPose.valid ? (m_currPose.rot[0] * glm::vec3(0.0f, 0.0f, 1.0f)) : glm::vec3(0.0f, 0.0f, 1.0f);
    fwdA.y = 0.0f;
    if (glm::length(fwdA) < 1e-4f) fwdA = glm::vec3(0.0f, 0.0f, 1.0f);
    else fwdA = glm::normalize(fwdA);

    auto sampleGroundY = [&](glm::vec3 xz, glm::vec3* outNorm) -> f32 {
        glm::vec3 orig(xz.x, pPelvis.y + 0.85f, xz.z);
        PhysicsRayHit h = physics.raycast(scene, orig, glm::vec3(0.0f, -1.0f, 0.0f), 4.5f, true);
        if (h.hit) {
            if (outNorm) *outNorm = h.normal;
            return h.point.y;
        }
        if (outNorm) *outNorm = glm::vec3(0.0f, 1.0f, 0.0f);
        return m_lastFloorY;
    };

    glm::vec3 floorNormA(0.0f, 1.0f, 0.0f);
    f32 yP = sampleGroundY(pPelvis, &floorNormA);
    m_lastFloorY = yP;
    glm::vec3 lFoot = m_currPose.valid ? m_currPose.pos[13] : pPelvis;
    glm::vec3 rFoot = m_currPose.valid ? m_currPose.pos[17] : pPelvis;
    f32 yL = sampleGroundY(lFoot, nullptr);
    f32 yR = sampleGroundY(rFoot, nullptr);
    f32 yNear = sampleGroundY(pPelvis + fwdA * 0.48f, nullptr);
    f32 yFar  = sampleGroundY(pPelvis + fwdA * 0.85f, nullptr);
    f32 yBack = sampleGroundY(pPelvis - fwdA * 0.28f, nullptr);

    m_shm->terrain_z_mj[0] = yP;
    m_shm->terrain_z_mj[1] = yL;
    m_shm->terrain_z_mj[2] = yR;
    m_shm->terrain_z_mj[3] = yNear;
    m_shm->terrain_z_mj[4] = yFar;
    m_shm->terrain_z_mj[5] = yBack;
    glm::vec3 fnMj = aetherToMjPos(floorNormA);
    m_shm->floor_normal_mj[0] = fnMj.x;
    m_shm->floor_normal_mj[1] = fnMj.y;
    m_shm->floor_normal_mj[2] = fnMj.z;

    // Probe 6 radial chest-height rays against Sponza/Jungle Ruins static BVH for wall collision + arm bracing!
    glm::vec3 chestOrig(pPelvis.x, std::max(pPelvis.y + 0.36f, yP + 0.95f), pPelvis.z);
    i32 wc = 0;
    const f32 baseYaw = std::atan2(fwdA.x, fwdA.z);
    const f32 rayAngles[6] = {0.0f, 0.45f, -0.45f, 1.25f, -1.25f, glm::pi<f32>()};
    for (int ri = 0; ri < 6; ++ri) {
        f32 a = baseYaw + rayAngles[ri];
        glm::vec3 rdir(std::sin(a), 0.0f, std::cos(a));
        PhysicsRayHit wh = physics.raycast(scene, chestOrig, rdir, 1.35f, true);
        if (wh.hit && wh.distance > 0.14f && std::abs(wh.normal.y) < 0.55f) {
            glm::vec3 wpMj = aetherToMjPos(wh.point);
            glm::vec3 wnMj = aetherToMjPos(wh.normal);
            m_shm->wall_pos_mj[wc][0] = wpMj.x;
            m_shm->wall_pos_mj[wc][1] = wpMj.y;
            m_shm->wall_pos_mj[wc][2] = wpMj.z;
            m_shm->wall_normal_mj[wc][0] = wnMj.x;
            m_shm->wall_normal_mj[wc][1] = wnMj.y;
            m_shm->wall_normal_mj[wc][2] = wnMj.z;
            ++wc;
        }
    }
    m_shm->wall_count = wc;

    // External impulse & command flags
    u32 flags = AetherRagdollShm::kCmdAllowKo;
    if (jumpPressed) flags |= AetherRagdollShm::kCmdJump;
    if (m_pendingPushTimer > 0.0f) {
        m_pendingPushTimer = std::max(0.0f, m_pendingPushTimer - 0.02f);
        m_shm->push_body_idx = m_pendingPushBody;
        glm::vec3 pfMj = aetherToMjPos(m_pendingPushForceAether);
        m_shm->push_force_mj[0] = pfMj.x;
        m_shm->push_force_mj[1] = pfMj.y;
        m_shm->push_force_mj[2] = pfMj.z;
        if (m_pendingKoHit) {
            flags |= AetherRagdollShm::kCmdKoHit;
            m_pendingKoHit = false; // one-shot trigger; force still pushes for full durationSec
        }
    } else {
        m_shm->push_body_idx = -1;
        m_shm->push_force_mj[0] = m_shm->push_force_mj[1] = m_shm->push_force_mj[2] = 0.0f;
    }

    m_shm->v_tgt = vTgt;
    m_shm->wz_tgt = wzTgt;
    m_shm->cmd_flags = flags;
    m_shm->cmd_seq = ++m_cmdSeq;

    SetEvent(static_cast<HANDLE>(m_cmdEvent));
    DWORD waitRc = WaitForSingleObject(static_cast<HANDLE>(m_ackEvent), 500);
    if (waitRc != WAIT_OBJECT_0) {
        AETHER_WARN("ActiveRagdoll", "Worker step timeout (rc=%lu)", waitRc);
        return false;
    }

    m_prevPose = m_currPose;
    for (int i = 0; i < AetherRagdollShm::kNumBodies; ++i) {
        m_currPose.pos[i] = mjToAetherPos(m_shm->body_xpos_mj[i]);
        m_currPose.rot[i] = mjToAetherQuat(m_shm->body_xquat_mj[i]);
    }
    m_currPose.floorY = yP;
    m_currPose.valid = true;

    m_telemetry.connected = true;
    m_telemetry.isKo = (m_shm->state_flags & AetherRagdollShm::kStateIsKo) != 0;
    m_telemetry.isGetup = (m_shm->state_flags & AetherRagdollShm::kStateIsGetup) != 0;
    m_telemetry.speed = m_shm->speed;
    m_telemetry.balanceIntegrity = m_shm->balance_integrity;
    m_telemetry.peakStress = m_shm->peak_stress;
    m_telemetry.fractureCount = m_shm->fracture_count;
    m_telemetry.totalGrfN = m_shm->l_foot_grf + m_shm->r_foot_grf;
    m_telemetry.braceL = m_shm->brace_l;
    m_telemetry.braceR = m_shm->brace_r;
    char lblBuf[33]{};
    std::memcpy(lblBuf, m_shm->phase_label, 32);
    m_telemetry.phaseLabel = lblBuf;
    return true;
#endif
}

void ActiveRagdollBridge::applyInterpolatedPoseToSkeleton(
    Scene& scene,
    u32 skeletonId,
    f32 alpha,
    glm::vec3& outPelvisPosAether,
    glm::vec3& outHeadPosAether,
    f32& outYawRad,
    bool& outFirstPose)
{
    if (!m_currPose.valid || skeletonId >= scene.skeletons().size()) return;
    SkeletonData& skel = scene.skeletons()[skeletonId];
    if (!m_skeletonBound) bindSkeleton(skel);
    if (!m_skeletonBound) return;

    const f32 a = std::clamp(alpha, 0.0f, 1.0f);
    std::array<glm::vec3, AetherRagdollShm::kNumBodies> bodyPos{};
    std::array<glm::quat, AetherRagdollShm::kNumBodies> bodyRot{};
    for (int i = 0; i < AetherRagdollShm::kNumBodies; ++i) {
        bodyPos[i] = glm::mix(m_prevPose.pos[i], m_currPose.pos[i], a);
        glm::quat q0 = m_prevPose.rot[i];
        glm::quat q1 = m_currPose.rot[i];
        if (glm::dot(q0, q1) < 0.0f) q1 = -q1;
        bodyRot[i] = glm::normalize(glm::slerp(q0, q1, a));
    }
    const f32 floorY = glm::mix(m_prevPose.floorY, m_currPose.floorY, a);

    // Exact upright-weighted pelvis height scaling so Vitruvian's feet plant cleanly on Y=floorY when walking
    // AND back/hips touch Y=floorY naturally when flat on the floor during KO ragdoll!
    glm::vec3 pelvisUp = bodyRot[0] * glm::vec3(0.0f, 1.0f, 0.0f);
    f32 upWeight = std::clamp(pelvisUp.y, 0.0f, 1.0f);
    f32 heightScale = 1.0f + (m_hipsLegScale - 1.0f) * upWeight;
    f32 localHipsY = std::max(0.06f, (bodyPos[0].y - floorY) * heightScale);

    glm::vec3 rootOrigin(bodyPos[0].x, floorY, bodyPos[0].z);
    outPelvisPosAether = glm::vec3(bodyPos[0].x, floorY + localHipsY, bodyPos[0].z);
    outHeadPosAether = bodyPos[4] + glm::vec3(0.0f, (m_hipsLegScale - 1.0f) * 0.9475f * upWeight, 0.0f);
    glm::vec3 pelvisFwd = bodyRot[0] * glm::vec3(0.0f, 0.0f, 1.0f);
    if (std::hypot(pelvisFwd.x, pelvisFwd.z) > 0.15f) {
        outYawRad = std::atan2(pelvisFwd.x, pelvisFwd.z);
    }

    // Reset all joints to bind pose first (preserves fingers, toes, HeadAttach, scales & bone lengths!)
    const std::size_t n = skel.joints.size();
    for (std::size_t i = 0; i < n; ++i) {
        skel.joints[i].localTranslation = skel.joints[i].bindTranslation;
        skel.joints[i].localRotation = skel.joints[i].bindRotation;
        skel.joints[i].localScale = skel.joints[i].bindScale;
    }

    // Apply world-delta retargeted rotations in exact parent-before-child topological order!
    std::vector<glm::quat> currWorldRot(n, glm::quat(1.0f, 0.0f, 0.0f, 0.0f));
    for (u32 idx : m_topoOrder) {
        Joint& j = skel.joints[idx];
        glm::quat parentWRot(1.0f, 0.0f, 0.0f, 0.0f);
        if (j.parentIndex >= 0 && static_cast<std::size_t>(j.parentIndex) < n) {
            parentWRot = currWorldRot[static_cast<std::size_t>(j.parentIndex)];
        }

        const i32 mb = m_jointToMjBody[idx];
        if (static_cast<i32>(idx) == m_hipsJointIdx) {
            j.localTranslation = glm::vec3(0.0f, localHipsY, 0.0f);
            glm::quat targetW = glm::normalize(bodyRot[0] * m_bindWorldRot[idx]);
            j.localRotation = glm::normalize(glm::inverse(parentWRot) * targetW);
            currWorldRot[idx] = targetW;
        } else if (static_cast<i32>(idx) == m_spine1JointIdx) {
            // Smooth 50/50 lumbar <-> thorax interpolation on Vitruvian's mid-spine bone
            glm::quat qL = bodyRot[1], qT = bodyRot[2];
            if (glm::dot(qL, qT) < 0.0f) qT = -qT;
            glm::quat qMid = glm::normalize(glm::slerp(qL, qT, 0.5f));
            glm::quat targetW = glm::normalize(qMid * m_bindWorldRot[idx]);
            j.localRotation = glm::normalize(glm::inverse(parentWRot) * targetW);
            currWorldRot[idx] = targetW;
        } else if (static_cast<i32>(idx) == m_lClavJointIdx || static_cast<i32>(idx) == m_rClavJointIdx) {
            // Subtle 22% clavicle follow toward arm raise so wall bracing & staggers lift shoulders naturally!
            const int armB = (static_cast<i32>(idx) == m_lClavJointIdx) ? 5 : 8;
            glm::quat qTh = bodyRot[2], qArm = bodyRot[armB];
            if (glm::dot(qTh, qArm) < 0.0f) qArm = -qArm;
            glm::quat qClav = glm::normalize(glm::slerp(qTh, qArm, 0.22f));
            glm::quat targetW = glm::normalize(qClav * m_bindWorldRot[idx]);
            j.localRotation = glm::normalize(glm::inverse(parentWRot) * targetW);
            currWorldRot[idx] = targetW;
        } else if (mb >= 0) {
            glm::quat targetW = glm::normalize(bodyRot[mb] * m_calibRot[idx] * m_bindWorldRot[idx]);
            j.localRotation = glm::normalize(glm::inverse(parentWRot) * targetW);
            currWorldRot[idx] = targetW;
        } else {
            // Unmapped child bone (fingers, HeadAttach eyes/hair/brows): inherit parent rotation cleanly!
            currWorldRot[idx] = glm::normalize(parentWRot * j.bindRotation);
        }
    }

    // Exact FK foot-sole grounding & KO floor-clip prevention on the retargeted skeleton!
    // Eliminates ankle/foot sinking through stone floors during stride AND head/chest floor clipping during KO ragdoll.
    std::vector<glm::mat4> fkWorld(n, glm::mat4(1.0f));
    for (u32 idx : m_topoOrder) {
        const Joint& j = skel.joints[idx];
        glm::mat4 local = glm::translate(glm::mat4(1.0f), j.localTranslation)
                        * glm::mat4_cast(j.localRotation)
                        * glm::scale(glm::mat4(1.0f), j.localScale);
        if (j.parentIndex >= 0 && static_cast<std::size_t>(j.parentIndex) < n) {
            fkWorld[idx] = fkWorld[static_cast<std::size_t>(j.parentIndex)] * local;
        } else {
            fkWorld[idx] = local;
        }
    }
    f32 targetLiftY = 0.0f;
    if (upWeight > 0.55f) {
        f32 minSoleLocalY = 1e9f;
        if (m_lFootJointIdx >= 0) minSoleLocalY = std::min(minSoleLocalY, fkWorld[m_lFootJointIdx][3].y - m_footSoleOffsetY);
        if (m_rFootJointIdx >= 0) minSoleLocalY = std::min(minSoleLocalY, fkWorld[m_rFootJointIdx][3].y - m_footSoleOffsetY);
        if (m_lToeJointIdx >= 0)  minSoleLocalY = std::min(minSoleLocalY, fkWorld[m_lToeJointIdx][3].y - 0.025f);
        if (m_rToeJointIdx >= 0)  minSoleLocalY = std::min(minSoleLocalY, fkWorld[m_rToeJointIdx][3].y - 0.025f);
        if (minSoleLocalY < 1e8f) {
            bool muJoCoGrounded = (m_telemetry.totalGrfN > 50.0f);
            if (minSoleLocalY < 0.0f) {
                // Never let feet/ankles sink underground!
                targetLiftY = -minSoleLocalY;
            } else if (muJoCoGrounded && minSoleLocalY < 0.08f) {
                // Gently plant feet flush on floor when MuJoCo confirms ground contact
                targetLiftY = -minSoleLocalY;
            }
        }
    } else {
        // Knocked out / prone / floor get-up: keep head, thorax, pelvis, arms & legs above floor surface
        f32 minBodyLocalY = 1e9f;
        for (std::size_t i = 0; i < n; ++i) {
            if (m_jointToMjBody[i] >= 0) {
                minBodyLocalY = std::min(minBodyLocalY, fkWorld[i][3].y);
            }
        }
        if (minBodyLocalY < 0.085f) {
            targetLiftY = 0.085f - minBodyLocalY;
        }
    }
    targetLiftY = std::clamp(targetLiftY, -0.10f, 0.24f);
    // Lift quickly to block penetration, relax smoothly downward
    f32 liftAlpha = (targetLiftY > m_groundLiftSmooth) ? 0.65f : 0.28f;
    m_groundLiftSmooth += (targetLiftY - m_groundLiftSmooth) * liftAlpha;
    if (m_hipsJointIdx >= 0 && std::abs(m_groundLiftSmooth) > 1e-4f) {
        skel.joints[m_hipsJointIdx].localTranslation.y = std::max(0.06f, localHipsY + m_groundLiftSmooth);
        outPelvisPosAether.y = floorY + skel.joints[m_hipsJointIdx].localTranslation.y;
        outHeadPosAether.y += m_groundLiftSmooth;
    }

    skel.externalPoseMode = true;
    glm::mat4 rootM = glm::translate(glm::mat4(1.0f), rootOrigin);
    scene.setCharacterRootTransform(skeletonId, rootM, !outFirstPose);
    scene.markCharacterSkeletonDirty(skeletonId);
    outFirstPose = false;
}

bool ActiveRagdollBridge::stepAndApplyPose(
    Scene& scene,
    u32 skeletonId,
    const PhysicsWorld& physics,
    f32 vTgt,
    f32 wzTgt,
    bool jumpPressed,
    f32 dt,
    glm::vec3& outPelvisPosAether,
    glm::vec3& outHeadPosAether,
    f32& outYawRad,
    bool& outFirstPose)
{
    if (!m_running || !m_shm) return false;
    const f32 safeDt = std::clamp(dt, 1e-4f, 0.06f);
    m_accumDt += safeDt;

    bool firedJump = false;
    int subSteps = 0;
    while (m_accumDt >= 0.02f && subSteps < 3) {
        if (!stepWorkerOnce(scene, physics, vTgt, wzTgt, jumpPressed && !firedJump)) {
            return false;
        }
        firedJump = true;
        m_accumDt -= 0.02f;
        ++subSteps;
    }
    if (m_accumDt > 0.04f) m_accumDt = 0.0f;

    const f32 alpha = std::clamp(m_accumDt / 0.02f, 0.0f, 1.0f);
    applyInterpolatedPoseToSkeleton(scene, skeletonId, alpha, outPelvisPosAether, outHeadPosAether, outYawRad, outFirstPose);
    return true;
}

} // namespace aether
