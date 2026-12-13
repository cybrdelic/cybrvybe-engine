#include "gameplay/camera.hpp"
#include <algorithm>
#include <cmath>

namespace aether {

f32 PhysicalCamera::computeManualEV100() const {
    f32 n = std::max(1.0f, fStop);
    f32 invT = std::max(1.0f, shutterSpeedInv);
    f32 s = std::max(25.0f, iso);
    return std::log2(n * n * invT) - std::log2(s / 100.0f);
}

void PhysicalCamera::setSensorFormat(SensorFormat fmt) {
    sensorFormat = fmt;
    if (fmt == SensorFormat::FullFrame35mm) sensorHeightMm = 24.0f;
    else if (fmt == SensorFormat::Super35Cinema) sensorHeightMm = 18.66f;
    else sensorHeightMm = 33.0f;
    markMoved();
}

void PhysicalCamera::applyExposurePreset(int presetIdx) {
    if (presetIdx == 0) { // Sunny-16
        fStop = 16.0f; shutterSpeedInv = 125.0f; iso = 100.0f; exposureCompensation = 0.0f;
    } else if (presetIdx == 1) { // Golden Hour
        fStop = 5.6f; shutterSpeedInv = 125.0f; iso = 100.0f; exposureCompensation = 0.0f;
    } else if (presetIdx == 2) { // Indoor Studio
        fStop = 2.8f; shutterSpeedInv = 60.0f; iso = 200.0f; exposureCompensation = 0.0f;
    } else { // Shallow Bokeh
        fStop = 1.4f; shutterSpeedInv = 1000.0f; iso = 100.0f; exposureCompensation = 0.0f;
    }
    markMoved();
}

namespace {
SensorFormat inferSensorFormat(f32 sensorH) {
    if (std::abs(sensorH - 18.66f) < 1.8f) return SensorFormat::Super35Cinema;
    if (sensorH > 28.0f) return SensorFormat::MediumFormat;
    return SensorFormat::FullFrame35mm;
}
} // namespace

void PhysicalCamera::applySceneDefaults(const SceneEnvironment& env) {
    position = env.defaultCamPos;
    yawDeg = env.defaultYawDeg;
    pitchDeg = env.defaultPitchDeg;
    rollDeg = env.defaultRollDeg;
    focalLengthMm = env.defaultFocalMm;
    defaultSensorHeightMm = (env.defaultSensorHeightMm > 1.0f) ? env.defaultSensorHeightMm : 24.0f;
    sensorHeightMm = defaultSensorHeightMm;
    sensorFormat = inferSensorFormat(sensorHeightMm);
    lensShiftUpNdc = 0.0f;
    fStop = env.defaultFStop;
    shutterSpeedInv = env.defaultShutterInv;
    iso = env.defaultISO;
    exposureCompensation = env.defaultExpComp;
    focusDistance = env.defaultFocusDist;

    orbitTarget = env.defaultOrbitTarget;
    targetOrbitPoint = env.defaultOrbitTarget;

    glm::vec3 offset = position - orbitTarget;
    orbitDistance = std::max(0.12f, glm::length(offset));
    targetOrbitDist = orbitDistance;
    glm::vec3 dir = offset / orbitDistance;
    orbitPitchDeg = glm::degrees(std::asin(std::clamp(dir.y, -0.98f, 0.98f)));
    orbitYawDeg = glm::degrees(std::atan2(dir.x, dir.z));
    targetOrbitPitchDeg = orbitPitchDeg;
    targetOrbitYawDeg = orbitYawDeg;

    droneVelocity = glm::vec3(0.0f);
    droneRollDeg = 0.0f;
    dronePitchTiltDeg = 0.0f;
    m_hasPrev = false;
    m_dirtyMotion = true;
}

void PhysicalCamera::applyCameraPreset(const CameraPreset& preset) {
    mode = CameraMode::Orbit;
    position = preset.position;
    orbitTarget = preset.target;
    targetOrbitPoint = preset.target;
    focalLengthMm = preset.focalMm;
    const f32 prevFStop = fStop;
    fStop = preset.fStop;
    if (prevFStop > 0.05f && fStop > 0.05f && std::abs(prevFStop - fStop) > 1e-4f) {
        shutterSpeedInv *= (prevFStop * prevFStop) / (fStop * fStop);
    }
    rollDeg = preset.rollDeg;
    sensorHeightMm = (preset.sensorHeightMm > 1.0f) ? preset.sensorHeightMm : defaultSensorHeightMm;
    sensorFormat = inferSensorFormat(sensorHeightMm);
    lensShiftUpNdc = 0.0f;

    glm::vec3 offset = position - orbitTarget;
    orbitDistance = std::max(0.12f, glm::length(offset));
    targetOrbitDist = orbitDistance;
    focusDistance = (preset.focusDist > 0.05f) ? preset.focusDist : orbitDistance;

    glm::vec3 dir = offset / orbitDistance;
    orbitPitchDeg = glm::degrees(std::asin(std::clamp(dir.y, -0.98f, 0.98f)));
    orbitYawDeg = glm::degrees(std::atan2(dir.x, dir.z));
    targetOrbitPitchDeg = orbitPitchDeg;
    targetOrbitYawDeg = orbitYawDeg;

    glm::vec3 fwd = glm::normalize(orbitTarget - position);
    yawDeg = glm::degrees(std::atan2(fwd.z, fwd.x));
    pitchDeg = glm::degrees(std::asin(std::clamp(fwd.y, -0.98f, 0.98f)));

    droneVelocity = glm::vec3(0.0f);
    droneRollDeg = 0.0f;
    dronePitchTiltDeg = 0.0f;
    m_hasPrev = false;
    m_dirtyMotion = true;
}

void PhysicalCamera::setMode(CameraMode newMode) {
    if (mode == newMode) return;
    if (newMode == CameraMode::Orbit) {
        // Anchor orbit target in front of current camera at focusDistance (preserving 0.25m close-ups & 45m wides)
        f32 dist = std::clamp(focusDistance, 0.25f, 45.0f);
        orbitTarget = position + m_forward * dist;
        targetOrbitPoint = orbitTarget;
        orbitDistance = dist;
        targetOrbitDist = dist;
        glm::vec3 offset = position - orbitTarget;
        glm::vec3 dir = glm::normalize(offset);
        orbitPitchDeg = glm::degrees(std::asin(std::clamp(dir.y, -0.98f, 0.98f)));
        orbitYawDeg = glm::degrees(std::atan2(dir.x, dir.z));
        targetOrbitPitchDeg = orbitPitchDeg;
        targetOrbitYawDeg = orbitYawDeg;
        droneRollDeg = 0.0f;
        dronePitchTiltDeg = 0.0f;
    } else if (newMode == CameraMode::Drone) {
        droneVelocity = glm::vec3(0.0f);
        droneRollDeg = 0.0f;
        dronePitchTiltDeg = 0.0f;
    } else {
        droneRollDeg = 0.0f;
        dronePitchTiltDeg = 0.0f;
    }
    mode = newMode;
    markMoved();
}

void PhysicalCamera::stepOrbitDamping(f32 dt) {
    if (mode != CameraMode::Orbit) return;
    f32 alpha = 1.0f - std::exp(-14.0f * std::min(dt, 0.05f));

    bool moved = false;
    auto dampScalar = [&](f32& val, f32 target) {
        if (std::abs(target - val) <= 1e-4f) {
            val = target;
        } else {
            val += (target - val) * alpha;
            moved = true;
        }
    };
    dampScalar(orbitYawDeg, targetOrbitYawDeg);
    dampScalar(orbitPitchDeg, targetOrbitPitchDeg);
    const f32 prevOrbitDist = orbitDistance;
    dampScalar(orbitDistance, targetOrbitDist);
    if (std::abs(orbitDistance - prevOrbitDist) > 1e-5f) {
        focusDistance = std::max(0.12f, focusDistance + (orbitDistance - prevOrbitDist));
    }
    if (glm::length(targetOrbitPoint - orbitTarget) <= 1e-4f) {
        orbitTarget = targetOrbitPoint;
    } else {
        orbitTarget += (targetOrbitPoint - orbitTarget) * alpha;
        moved = true;
    }

    if (moved) {
        markMoved();
    }

    f32 ry = glm::radians(orbitYawDeg);
    f32 rp = glm::radians(std::clamp(orbitPitchDeg, -85.0f, 85.0f));
    glm::vec3 offset(
        orbitDistance * std::cos(rp) * std::sin(ry),
        orbitDistance * std::sin(rp),
        orbitDistance * std::cos(rp) * std::cos(ry)
    );
    position = orbitTarget + offset;
    glm::vec3 fwd = glm::normalize(orbitTarget - position);
    yawDeg = glm::degrees(std::atan2(fwd.z, fwd.x));
    pitchDeg = glm::degrees(std::asin(std::clamp(fwd.y, -0.99f, 0.99f)));
}

void PhysicalCamera::updateBasis(u32 width, u32 height) {
    f32 yaw = glm::radians(yawDeg);
    f32 pitch = glm::radians(std::clamp(pitchDeg + (mode == CameraMode::Drone ? dronePitchTiltDeg : 0.0f), -89.0f, 89.0f));

    m_forward = glm::normalize(glm::vec3(
        std::cos(yaw) * std::cos(pitch),
        std::sin(pitch),
        std::sin(yaw) * std::cos(pitch)
    ));
    glm::vec3 worldUp(0.0f, 1.0f, 0.0f);
    m_right = glm::normalize(glm::cross(m_forward, worldUp));
    m_up = glm::normalize(glm::cross(m_right, m_forward));

    f32 totalRollDeg = rollDeg + (mode == CameraMode::Drone ? droneRollDeg : 0.0f);
    if (std::abs(totalRollDeg) > 0.001f) {
        f32 roll = glm::radians(totalRollDeg);
        glm::vec3 r0 = m_right;
        glm::vec3 u0 = m_up;
        m_right = glm::normalize(r0 * std::cos(roll) + u0 * std::sin(roll));
        m_up = glm::normalize(u0 * std::cos(roll) - r0 * std::sin(roll));
    }

    f32 aspect = static_cast<f32>(std::max(1u, width)) / static_cast<f32>(std::max(1u, height));
    f32 fovY = 2.0f * std::atan(sensorHeightMm / (2.0f * std::max(10.0f, focalLengthMm)));

    glm::mat4 prevVP = m_proj * m_view;
    m_view = glm::lookAt(position, position + m_forward, m_up);
    m_proj = glm::perspective(fovY, aspect, 0.05f, 1000.0f);
    m_proj[1][1] *= -1.0f;
    m_proj[2][1] = -lensShiftUpNdc;

    if (!m_hasPrev) {
        m_prevViewProj = m_proj * m_view;
        m_prevPosition = position;
        m_hasPrev = true;
    } else {
        m_prevViewProj = prevVP;
        m_prevPosition = m_currBasisPos;
    }
    m_currBasisPos = position;
}

void PhysicalCamera::fillUBO(CameraUBO& out) const {
    out.view = m_view;
    out.proj = m_proj;
    out.invView = glm::inverse(m_view);
    out.invProj = glm::inverse(m_proj);
    out.prevViewProj = m_prevViewProj;

    out.position = glm::vec4(position, focalLengthMm);
    out.forward = glm::vec4(m_forward, fStop);
    out.right = glm::vec4(m_right, focusDistance);
    out.up = glm::vec4(m_up, sensorHeightMm);
    out.prevPosition = glm::vec4(m_prevPosition, 0.0f);
}

} // namespace aether
