#pragma once

#include "core/types.hpp"
#include "scene/scene.hpp"

namespace aether {

enum class CameraMode : u32 {
    Orbit = 0,
    Drone = 1,
    Play  = 2
};

enum class SensorFormat : u32 {
    FullFrame35mm = 0, // 24.0 mm vertical
    Super35Cinema = 1, // 18.66 mm vertical
    MediumFormat  = 2  // 33.0 mm vertical
};

class PhysicalCamera {
public:
    CameraMode mode = CameraMode::Orbit;

    // World pose
    glm::vec3 position{0.0f, 2.45f, 9.0f};
    f32 yawDeg = -90.0f;
    f32 pitchDeg = -7.5f;
    f32 rollDeg = 0.0f;

    // Orbit target & damped interpolation state
    glm::vec3 orbitTarget{0.0f, 1.35f, -0.3f};
    f32 orbitDistance = 9.4f;
    f32 orbitYawDeg = 0.0f;   // 0 = looking from +Z toward -Z
    f32 orbitPitchDeg = 7.5f;

    glm::vec3 targetOrbitPoint{0.0f, 1.35f, -0.3f};
    f32 targetOrbitDist = 9.4f;
    f32 targetOrbitYawDeg = 0.0f;
    f32 targetOrbitPitchDeg = 7.5f;

    // Cinema / FPV Drone physics state
    glm::vec3 droneVelocity{0.0f};
    f32 droneRollDeg = 0.0f;
    f32 dronePitchTiltDeg = 0.0f;
    f32 droneCruiseSpeed = 7.5f;
    f32 droneDrag = 4.2f;
    bool droneCinemaStabilizer = true;

    // Calibrated ISO 2720 Photography Parameters
    f32 focalLengthMm = 36.0f;
    f32 sensorHeightMm = 24.0f;
    f32 defaultSensorHeightMm = 24.0f;
    f32 lensShiftUpNdc = 0.0f; // positive slides the central ray along camera up
    SensorFormat sensorFormat = SensorFormat::FullFrame35mm;
    f32 fStop = 5.6f;            // Aperture f-number
    f32 shutterSpeedInv = 125.0f;// 1 / shutterSpeedInv seconds
    f32 iso = 100.0f;
    f32 exposureCompensation = 0.0f;
    f32 focusDistance = 9.3f;
    bool autoExposure = false;

    f32 moveSpeed = 6.0f;
    f32 mouseSensitivity = 0.14f;

    f32 computeManualEV100() const;
    void setSensorFormat(SensorFormat fmt);
    void applyExposurePreset(int presetIdx); // 0=Sunny-16, 1=GoldenHour, 2=Studio, 3=ShallowBokeh

    void applySceneDefaults(const SceneEnvironment& env);
    void applyCameraPreset(const CameraPreset& preset);
    void setMode(CameraMode newMode);
    void stepOrbitDamping(f32 dt);
    void updateBasis(u32 width, u32 height);
    void fillUBO(CameraUBO& out) const;

    glm::vec3 forward() const { return m_forward; }
    glm::vec3 right() const { return m_right; }
    glm::vec3 up() const { return m_up; }
    glm::mat4 viewMatrix() const { return m_view; }
    glm::mat4 projMatrix() const { return m_proj; }
    bool movedSinceLastFrame() const { return m_dirtyMotion; }
    void clearMotionFlag() { m_dirtyMotion = false; }
    void markMoved() { m_dirtyMotion = true; }

private:
    glm::vec3 m_forward{0.0f, 0.0f, -1.0f};
    glm::vec3 m_right{1.0f, 0.0f, 0.0f};
    glm::vec3 m_up{0.0f, 1.0f, 0.0f};
    glm::mat4 m_view{1.0f};
    glm::mat4 m_proj{1.0f};
    glm::mat4 m_prevViewProj{1.0f};
    glm::vec3 m_prevPosition{0.0f};
    glm::vec3 m_currBasisPos{0.0f};
    bool m_hasPrev = false;
    bool m_dirtyMotion = true;
};

} // namespace aether
