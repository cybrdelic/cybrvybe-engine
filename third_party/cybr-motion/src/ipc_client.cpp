#include "cybr_motion/ipc_client.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace cybr::motion {

namespace {

#ifdef _WIN32
std::wstring getEnvWide(const wchar_t* name) {
    DWORD len = GetEnvironmentVariableW(name, nullptr, 0);
    if (len == 0) return L"";
    std::wstring buf(len, L'\0');
    DWORD got = GetEnvironmentVariableW(name, buf.data(), len);
    buf.resize(got);
    return buf;
}

std::wstring discoverPython312Exe() {
    namespace fs = std::filesystem;
    if (auto envPy = getEnvWide(L"CYBR_MOTION_PYTHON"); !envPy.empty() && fs::exists(fs::path(envPy))) {
        return envPy;
    }
    if (auto envPy = getEnvWide(L"AETHER_PYTHON_EXE"); !envPy.empty() && fs::exists(fs::path(envPy))) {
        return envPy;
    }
    std::vector<fs::path> cands;
    if (auto localApp = getEnvWide(L"LOCALAPPDATA"); !localApp.empty()) {
        cands.push_back(fs::path(localApp) / "Programs/Python/Python312/python.exe");
        cands.push_back(fs::path(localApp) / "Programs/Python/Python311/python.exe");
    }
    cands.push_back(fs::path("C:/Python312/python.exe"));
    for (const auto& p : cands) {
        if (fs::exists(p)) return p.wstring();
    }
    return L"python.exe";
}

std::wstring discoverWorkerScript() {
    namespace fs = std::filesystem;
    if (auto envScr = getEnvWide(L"CYBR_MOTION_WORKER"); !envScr.empty() && fs::exists(fs::path(envScr))) {
        return envScr;
    }
    if (auto envDir = getEnvWide(L"CYBR_MOTION_DIR"); !envDir.empty()) {
        fs::path p = fs::path(envDir) / "python/cybr_motion/worker.py";
        if (fs::exists(p)) return p.wstring();
    }
    std::vector<fs::path> cands;
    cands.push_back(fs::current_path() / "python/cybr_motion/worker.py");
    cands.push_back(fs::current_path() / "../cybr-motion/python/cybr_motion/worker.py");
#ifdef CYBR_MOTION_ROOT_DIR
    cands.push_back(fs::path(CYBR_MOTION_ROOT_DIR) / "python/cybr_motion/worker.py");
#endif
    for (const auto& p : cands) {
        if (fs::exists(p)) return p.wstring();
    }
    return L"";
}
#endif

} // namespace

MotionWorkerClient::~MotionWorkerClient() {
    shutdown();
}

bool MotionWorkerClient::start(const glm::vec3& spawnPosYUp, float spawnYawRad, const WorkerLaunchConfig& cfg) {
    if (m_running) {
        resetPose(spawnPosYUp, spawnYawRad);
        return true;
    }
    m_lastError.clear();
#ifndef _WIN32
    m_lastError = "CYBR MOTION Win32 shared-memory IPC client currently supports Windows only.";
    return false;
#else
    std::wstring scriptPath = cfg.workerScriptPath.empty() ? discoverWorkerScript() : cfg.workerScriptPath;
    if (scriptPath.empty()) {
        m_lastError = "Could not locate cybr_motion/worker.py (set CYBR_MOTION_WORKER or CYBR_MOTION_DIR).";
        return false;
    }
    std::wstring pyExe = cfg.pythonExePath.empty() ? discoverPython312Exe() : cfg.pythonExePath;

    static uint32_t s_instanceCounter = 0;
    const DWORD pid = GetCurrentProcessId();
    const uint32_t instId = ++s_instanceCounter;
    std::wstring suffix  = std::to_wstring(pid) + L"_" + std::to_wstring(instId);
    std::wstring shmName = L"Local\\CybrMotionShm_" + suffix;
    std::wstring cmdName = L"Local\\CybrMotionCmd_" + suffix;
    std::wstring ackName = L"Local\\CybrMotionAck_" + suffix;

    HANDLE hMap = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0,
                                     static_cast<DWORD>(sizeof(RagdollShmPacket)), shmName.c_str());
    if (!hMap) {
        m_lastError = "CreateFileMappingW failed (err=" + std::to_string(GetLastError()) + ")";
        return false;
    }
    auto* shm = static_cast<RagdollShmPacket*>(MapViewOfFile(hMap, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(RagdollShmPacket)));
    if (!shm) {
        CloseHandle(hMap);
        m_lastError = "MapViewOfFile failed (err=" + std::to_string(GetLastError()) + ")";
        return false;
    }
    std::memset(shm, 0, sizeof(RagdollShmPacket));
    shm->magic = RagdollShmPacket::kMagic;
    glm::vec3 spMj = yUpToMjPos(spawnPosYUp);
    shm->reset_pos_mj[0] = spMj.x;
    shm->reset_pos_mj[1] = spMj.y;
    shm->reset_pos_mj[2] = spMj.z;
    shm->reset_yaw_mj = spawnYawRad;
    for (int i = 0; i < 6; ++i) shm->terrain_z_mj[i] = spawnPosYUp.y;
    shm->floor_normal_mj[2] = 1.0f;

    HANDLE hCmd = CreateEventW(nullptr, FALSE, FALSE, cmdName.c_str());
    HANDLE hAck = CreateEventW(nullptr, FALSE, FALSE, ackName.c_str());
    if (!hCmd || !hAck) {
        if (hCmd) CloseHandle(hCmd);
        if (hAck) CloseHandle(hAck);
        UnmapViewOfFile(shm);
        CloseHandle(hMap);
        m_lastError = "CreateEventW failed";
        return false;
    }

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
    std::wstring workDir = std::filesystem::path(scriptPath).parent_path().parent_path().parent_path().wstring();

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
        m_lastError = "Failed to spawn cybr_motion worker (err=" + std::to_string(GetLastError()) + ")";
        if (hJob) CloseHandle(hJob);
        CloseHandle(hCmd);
        CloseHandle(hAck);
        UnmapViewOfFile(shm);
        CloseHandle(hMap);
        return false;
    }
    if (hJob) AssignProcessToJobObject(hJob, pi.hProcess);
    CloseHandle(pi.hThread);

    DWORD waitRc = WaitForSingleObject(hAck, cfg.startupTimeoutMs);
    if (waitRc != WAIT_OBJECT_0 || (shm->state_flags & RagdollShmPacket::kStateReady) == 0) {
        m_lastError = "CYBR MOTION worker timed out waiting for READY (rc=" + std::to_string(waitRc) + ")";
        TerminateProcess(pi.hProcess, 1);
        CloseHandle(pi.hProcess);
        if (hJob) CloseHandle(hJob);
        CloseHandle(hCmd);
        CloseHandle(hAck);
        UnmapViewOfFile(shm);
        CloseHandle(hMap);
        return false;
    }

    m_shmHandle  = hMap;
    m_cmdEvent   = hCmd;
    m_ackEvent   = hAck;
    m_jobHandle  = hJob;
    m_procHandle = pi.hProcess;
    m_workerPid  = static_cast<uint32_t>(pi.dwProcessId);
    m_shm        = shm;
    m_running    = true;
    m_cmdSeq     = 0;
    m_accumDt    = 0.0f;
    m_lastFloorY = spawnPosYUp.y;

    for (int i = 0; i < kNumBodies; ++i) {
        m_currPose.pos[i] = mjToYUpPos(m_shm->body_xpos_mj[i]);
        m_currPose.rot[i] = mjToYUpQuat(m_shm->body_xquat_mj[i]);
    }
    m_currPose.floorY = m_currPose.leftGroundY = m_currPose.rightGroundY = spawnPosYUp.y;
    m_currPose.valid = true;
    m_prevPose = m_currPose;

    m_telemetry.connected = true;
    m_telemetry.phaseLabel = "BREATHING IDLE";
    return true;
#endif
}

void MotionWorkerClient::shutdown() {
#ifdef _WIN32
    if (m_shm && m_cmdEvent) {
        m_shm->cmd_flags = RagdollShmPacket::kCmdShutdown;
        SetEvent(static_cast<HANDLE>(m_cmdEvent));
    }
    if (m_procHandle) {
        WaitForSingleObject(static_cast<HANDLE>(m_procHandle), 400);
        TerminateProcess(static_cast<HANDLE>(m_procHandle), 0);
        CloseHandle(static_cast<HANDLE>(m_procHandle));
        m_procHandle = nullptr;
    }
    if (m_jobHandle) { CloseHandle(static_cast<HANDLE>(m_jobHandle)); m_jobHandle = nullptr; }
    if (m_cmdEvent)  { CloseHandle(static_cast<HANDLE>(m_cmdEvent));  m_cmdEvent  = nullptr; }
    if (m_ackEvent)  { CloseHandle(static_cast<HANDLE>(m_ackEvent));  m_ackEvent  = nullptr; }
    if (m_shm)       { UnmapViewOfFile(m_shm); m_shm = nullptr; }
    if (m_shmHandle) { CloseHandle(static_cast<HANDLE>(m_shmHandle)); m_shmHandle = nullptr; }
#endif
    m_running = false;
    m_workerPid = 0;
    m_telemetry = Telemetry{};
}

void MotionWorkerClient::resetPose(const glm::vec3& posYUp, float yawRad) {
    if (!m_running || !m_shm) return;
#ifdef _WIN32
    glm::vec3 spMj = yUpToMjPos(posYUp);
    m_shm->reset_pos_mj[0] = spMj.x;
    m_shm->reset_pos_mj[1] = spMj.y;
    m_shm->reset_pos_mj[2] = spMj.z;
    m_shm->reset_yaw_mj = yawRad;
    for (int i = 0; i < 6; ++i) m_shm->terrain_z_mj[i] = posYUp.y;
    m_shm->floor_normal_mj[0] = 0.0f;
    m_shm->floor_normal_mj[1] = 0.0f;
    m_shm->floor_normal_mj[2] = 1.0f;
    m_shm->wall_count = 0;
    m_shm->push_body_idx = -1;
    m_shm->push_force_mj[0] = m_shm->push_force_mj[1] = m_shm->push_force_mj[2] = 0.0f;
    m_shm->cmd_flags = RagdollShmPacket::kCmdReset | RagdollShmPacket::kCmdAllowKo;
    m_shm->cmd_seq = ++m_cmdSeq;
    SetEvent(static_cast<HANDLE>(m_cmdEvent));
    WaitForSingleObject(static_cast<HANDLE>(m_ackEvent), 2000);

    for (int i = 0; i < kNumBodies; ++i) {
        m_currPose.pos[i] = mjToYUpPos(m_shm->body_xpos_mj[i]);
        m_currPose.rot[i] = mjToYUpQuat(m_shm->body_xquat_mj[i]);
    }
    m_currPose.floorY = m_currPose.leftGroundY = m_currPose.rightGroundY = posYUp.y;
    m_currPose.valid = true;
    m_prevPose = m_currPose;
    m_lastFloorY = posYUp.y;
    m_accumDt = 0.0f;
    m_pendingPushTimer = 0.0f;
    m_pendingKoHit = false;
#endif
}

void MotionWorkerClient::queueImpulse(int32_t bodyIdx, const glm::vec3& forceYUp, bool isKoHit, float durationSec) {
    if (!std::isfinite(forceYUp.x) || !std::isfinite(forceYUp.y) || !std::isfinite(forceYUp.z)) return;
    if (m_pendingPushTimer > 0.0f) {
        // Accumulate concurrent impulses instead of overwriting active hit!
        m_pendingPushForce += forceYUp;
        if (isKoHit) m_pendingPushBody = std::clamp(bodyIdx, 0, kNumBodies - 1);
        m_pendingKoHit = m_pendingKoHit || isKoHit;
        m_pendingPushTimer = std::max(m_pendingPushTimer, std::max(0.04f, durationSec));
    } else {
        m_pendingPushBody = std::clamp(bodyIdx, 0, kNumBodies - 1);
        m_pendingPushForce = forceYUp;
        m_pendingKoHit = isKoHit;
        m_pendingPushTimer = std::max(0.04f, durationSec);
    }
}

TerrainSample MotionWorkerClient::queryWorldTerrain(const StaticRaycastFn& raycast) const {
    TerrainSample ts{};
    ts.groundY = ts.leftFootY = ts.rightFootY = ts.aheadNearY = ts.aheadFarY = ts.backY = m_lastFloorY;
    ts.floorNormal = glm::vec3(0.0f, 1.0f, 0.0f);
    ts.wallCount = 0;
    if (!raycast) return ts;

    glm::vec3 pPelvis = m_currPose.valid ? m_currPose.pos[0] : glm::vec3(0.0f, 0.95f, 0.0f);
    glm::vec3 fwd = m_currPose.valid ? (m_currPose.rot[0] * glm::vec3(0.0f, 0.0f, 1.0f)) : glm::vec3(0.0f, 0.0f, 1.0f);
    fwd.y = 0.0f;
    if (glm::length(fwd) < 1e-4f) fwd = glm::vec3(0.0f, 0.0f, 1.0f);
    else fwd = glm::normalize(fwd);

    auto sampleY = [&](const glm::vec3& xz, glm::vec3* outNorm) -> float {
        glm::vec3 orig(xz.x, pPelvis.y + 0.85f, xz.z);
        RayHit h = raycast(orig, glm::vec3(0.0f, -1.0f, 0.0f), 4.5f);
        if (h.hit) {
            if (outNorm) *outNorm = h.normal;
            return h.point.y;
        }
        if (outNorm) *outNorm = glm::vec3(0.0f, 1.0f, 0.0f);
        return m_lastFloorY;
    };

    ts.groundY    = sampleY(pPelvis, &ts.floorNormal);
    glm::vec3 lF  = m_currPose.valid ? m_currPose.pos[static_cast<int>(BodyId::LFoot)] : pPelvis;
    glm::vec3 rF  = m_currPose.valid ? m_currPose.pos[static_cast<int>(BodyId::RFoot)] : pPelvis;
    ts.leftFootY  = sampleY(lF, nullptr);
    ts.rightFootY = sampleY(rF, nullptr);
    ts.aheadNearY = sampleY(pPelvis + fwd * 0.48f, nullptr);
    ts.aheadFarY  = sampleY(pPelvis + fwd * 0.85f, nullptr);
    ts.backY      = sampleY(pPelvis - fwd * 0.28f, nullptr);

    glm::vec3 chestOrig(pPelvis.x, std::max(pPelvis.y + 0.36f, ts.groundY + 0.95f), pPelvis.z);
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

bool MotionWorkerClient::stepWorkerOnce(const MotionCommand& cmd, const TerrainSample& terrain) {
#ifndef _WIN32
    return false;
#else
    if (!m_running || !m_shm) return false;

    m_lastFloorY = terrain.groundY;
    m_shm->terrain_z_mj[0] = terrain.groundY;
    m_shm->terrain_z_mj[1] = terrain.leftFootY;
    m_shm->terrain_z_mj[2] = terrain.rightFootY;
    m_shm->terrain_z_mj[3] = terrain.aheadNearY;
    m_shm->terrain_z_mj[4] = terrain.aheadFarY;
    m_shm->terrain_z_mj[5] = terrain.backY;

    glm::vec3 fnMj = yUpToMjPos(terrain.floorNormal);
    m_shm->floor_normal_mj[0] = fnMj.x;
    m_shm->floor_normal_mj[1] = fnMj.y;
    m_shm->floor_normal_mj[2] = fnMj.z;

    int32_t wc = std::clamp(terrain.wallCount, 0, kNumWalls);
    m_shm->wall_count = wc;
    for (int32_t wi = 0; wi < wc; ++wi) {
        glm::vec3 wpMj = yUpToMjPos(terrain.walls[wi].point);
        glm::vec3 wnMj = yUpToMjPos(terrain.walls[wi].normal);
        m_shm->wall_pos_mj[wi][0] = wpMj.x;
        m_shm->wall_pos_mj[wi][1] = wpMj.y;
        m_shm->wall_pos_mj[wi][2] = wpMj.z;
        m_shm->wall_normal_mj[wi][0] = wnMj.x;
        m_shm->wall_normal_mj[wi][1] = wnMj.y;
        m_shm->wall_normal_mj[wi][2] = wnMj.z;
    }

    uint32_t flags = cmd.allowKo ? RagdollShmPacket::kCmdAllowKo : 0u;
    if (cmd.jumpPressed) flags |= RagdollShmPacket::kCmdJump;
    if (m_pendingPushTimer > 0.0f) {
        m_pendingPushTimer = std::max(0.0f, m_pendingPushTimer - 0.02f);
        m_shm->push_body_idx = m_pendingPushBody;
        glm::vec3 pfMj = yUpToMjPos(m_pendingPushForce);
        m_shm->push_force_mj[0] = pfMj.x;
        m_shm->push_force_mj[1] = pfMj.y;
        m_shm->push_force_mj[2] = pfMj.z;
        if (m_pendingKoHit) {
            flags |= RagdollShmPacket::kCmdKoHit;
            m_pendingKoHit = false;
        }
    } else {
        m_shm->push_body_idx = -1;
        m_shm->push_force_mj[0] = m_shm->push_force_mj[1] = m_shm->push_force_mj[2] = 0.0f;
    }

    m_shm->v_tgt = cmd.forwardSpeedMps;
    m_shm->vy_tgt = cmd.lateralSpeedMps;
    m_shm->wz_tgt = cmd.yawRateRadSec;
    m_shm->cmd_flags = flags;
    m_shm->cmd_seq = ++m_cmdSeq;

    SetEvent(static_cast<HANDLE>(m_cmdEvent));
    DWORD waitRc = WaitForSingleObject(static_cast<HANDLE>(m_ackEvent), 500);
    if (waitRc != WAIT_OBJECT_0) {
        m_lastError = "CYBR MOTION worker step timeout (rc=" + std::to_string(waitRc) + ")";
        return false;
    }

    m_prevPose = m_currPose;
    for (int i = 0; i < kNumBodies; ++i) {
        m_currPose.pos[i] = mjToYUpPos(m_shm->body_xpos_mj[i]);
        m_currPose.rot[i] = mjToYUpQuat(m_shm->body_xquat_mj[i]);
    }
    m_currPose.floorY       = terrain.groundY;
    m_currPose.leftGroundY  = terrain.leftFootY;
    m_currPose.rightGroundY = terrain.rightFootY;
    m_currPose.valid        = true;

    m_telemetry.connected        = true;
    m_telemetry.isKo             = (m_shm->state_flags & RagdollShmPacket::kStateIsKo) != 0;
    m_telemetry.isGetup          = (m_shm->state_flags & RagdollShmPacket::kStateIsGetup) != 0;
    m_telemetry.getupDone        = (m_shm->state_flags & RagdollShmPacket::kStateGetupDone) != 0;
    m_telemetry.simTime          = m_shm->sim_time;
    m_telemetry.speed            = m_shm->speed;
    m_telemetry.balanceIntegrity = m_shm->balance_integrity;
    m_telemetry.peakStress       = m_shm->peak_stress;
    m_telemetry.fractureCount    = m_shm->fracture_count;
    m_telemetry.leftFootGrfN     = m_shm->l_foot_grf;
    m_telemetry.rightFootGrfN    = m_shm->r_foot_grf;
    m_telemetry.totalGrfN        = m_shm->l_foot_grf + m_shm->r_foot_grf;
    m_telemetry.braceL           = m_shm->brace_l;
    m_telemetry.braceR           = m_shm->brace_r;
    char lblBuf[33]{};
    std::memcpy(lblBuf, m_shm->phase_label, 32);
    m_telemetry.phaseLabel = lblBuf;
    return true;
#endif
}

bool MotionWorkerClient::step(
    float dt,
    const MotionCommand& cmd,
    const TerrainSample& terrain,
    BodyPoseSnapshot& outInterpolatedPose)
{
    if (!m_running || !m_shm) return false;
    const float safeDt = std::clamp(dt, 1e-4f, 0.06f);
    m_accumDt += safeDt;

    MotionCommand stepCmd = cmd;
    int subSteps = 0;
    while (m_accumDt >= 0.02f && subSteps < 3) {
        if (!stepWorkerOnce(stepCmd, terrain)) return false;
        stepCmd.jumpPressed = false;
        m_accumDt -= 0.02f;
        ++subSteps;
    }
    if (m_accumDt > 0.04f) m_accumDt = 0.0f;

    const float a = std::clamp(m_accumDt / 0.02f, 0.0f, 1.0f);
    for (int i = 0; i < kNumBodies; ++i) {
        outInterpolatedPose.pos[i] = glm::mix(m_prevPose.pos[i], m_currPose.pos[i], a);
        glm::quat q0 = m_prevPose.rot[i];
        glm::quat q1 = m_currPose.rot[i];
        if (glm::dot(q0, q1) < 0.0f) q1 = -q1;
        outInterpolatedPose.rot[i] = glm::normalize(glm::slerp(q0, q1, a));
    }
    outInterpolatedPose.floorY       = glm::mix(m_prevPose.floorY,       m_currPose.floorY,       a);
    outInterpolatedPose.leftGroundY  = glm::mix(m_prevPose.leftGroundY,  m_currPose.leftGroundY,  a);
    outInterpolatedPose.rightGroundY = glm::mix(m_prevPose.rightGroundY, m_currPose.rightGroundY, a);
    outInterpolatedPose.valid        = m_currPose.valid;
    return outInterpolatedPose.valid;
}

} // namespace cybr::motion
