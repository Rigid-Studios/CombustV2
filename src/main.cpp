#include <array>
#include <atomic>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#define GLFW_INCLUDE_VULKAN
#include <GLFW/glfw3.h>

#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_vulkan.h"
#include "implot.h"

#define MINIAUDIO_IMPLEMENTATION
#include "miniaudio.h"

#ifndef VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME
#define VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME "VK_KHR_portability_enumeration"
#endif

#ifndef VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR
#define VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR 0x00000001
#endif

namespace {

constexpr uint32_t kNumCyl = 10;
constexpr uint32_t kLowResCells = 128;
constexpr uint32_t kHighResCells = 256;
constexpr uint32_t kMaxCells = kHighResCells;
constexpr uint32_t kAudioSampleRate = 48000;
constexpr uint32_t kBlockSamples = 512;
constexpr uint32_t kSubstepsPerSample = 4;
constexpr uint32_t kCylDelaySamples = 256;
constexpr uint32_t kCollectorDelaySamples = 1024;
constexpr uint32_t kTailModeCount = 8;
constexpr uint32_t kOutletChannels = 3;
constexpr float kPi = 3.14159265359f;
constexpr float kAmbientPressure = 101325.0f;
constexpr float kAmbientTemp = 293.0f;
constexpr uint32_t kFramesInFlight = 2;

struct CellState {
    float rho;
    float mom;
    float energy;
    float pad;
};

struct EnginePush {
    float dt;
    float dx;
    float gammaGas;
    float ambientPressure;

    float ambientTemp;
    float throttle;
    float rpm;
    float crankDeg;

    float friction;
    float heatTransfer;
    float wallTemp;
    float reflection;

    float intakeArea;
    float exhaustArea;
    float fuelEnergy;
    float reserved;

    uint32_t steps;
    uint32_t sampleStride;
    uint32_t sampleCount;
    uint32_t frameIndex;

    uint32_t activeCells;
    uint32_t pcPad0;
    uint32_t pcPad1;
    uint32_t pcPad2;
};

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
};

struct QueueFamilyIndices {
    std::optional<uint32_t> graphics;
    std::optional<uint32_t> present;
    std::optional<uint32_t> compute;

    bool complete() const {
        return graphics.has_value() && present.has_value() && compute.has_value();
    }
};

struct SwapchainFrame {
    VkImage image = VK_NULL_HANDLE;
    VkImageView imageView = VK_NULL_HANDLE;
    VkFramebuffer framebuffer = VK_NULL_HANDLE;
};

struct SyncObjects {
    VkSemaphore imageAvailable = VK_NULL_HANDLE;
    VkSemaphore renderFinished = VK_NULL_HANDLE;
    VkFence inFlight = VK_NULL_HANDLE;
};

struct AudioRingBuffer {
    std::vector<float> data;
    std::atomic<uint32_t> writeIndex{0};
    std::atomic<uint32_t> readIndex{0};
    uint32_t mask = 0;

    void init(uint32_t powerOfTwoSize) {
        data.assign(powerOfTwoSize, 0.0f);
        mask = powerOfTwoSize - 1;
        writeIndex.store(0, std::memory_order_relaxed);
        readIndex.store(0, std::memory_order_relaxed);
    }

    uint32_t availableRead() const {
        uint32_t w = writeIndex.load(std::memory_order_acquire);
        uint32_t r = readIndex.load(std::memory_order_acquire);
        return w - r;
    }

    uint32_t availableWrite() const {
        return static_cast<uint32_t>(data.size()) - availableRead() - 1;
    }

    uint32_t write(const float* src, uint32_t count) {
        uint32_t w = writeIndex.load(std::memory_order_relaxed);
        uint32_t r = readIndex.load(std::memory_order_acquire);
        uint32_t free = static_cast<uint32_t>(data.size()) - (w - r) - 1;
        uint32_t n = std::min(count, free);
        for (uint32_t i = 0; i < n; ++i) {
            data[(w + i) & mask] = src[i];
        }
        writeIndex.store(w + n, std::memory_order_release);
        return n;
    }

    uint32_t read(float* dst, uint32_t count) {
        uint32_t w = writeIndex.load(std::memory_order_acquire);
        uint32_t r = readIndex.load(std::memory_order_relaxed);
        uint32_t avail = w - r;
        uint32_t n = std::min(count, avail);
        for (uint32_t i = 0; i < n; ++i) {
            dst[i] = data[(r + i) & mask];
        }
        for (uint32_t i = n; i < count; ++i) {
            dst[i] = 0.0f;
        }
        readIndex.store(r + n, std::memory_order_release);
        return n;
    }
};

struct ControlState {
    float throttleTarget = 0.02f;
    float throttle = 0.02f;
    bool ignition = true;
    bool starter = false;
    int gear = 1;
    float starterLatch = 0.0f;
};

struct EngineStateCpu {
    float rpm = 1250.0f;
    float crankDeg = 0.0f;
    float torqueNm = 0.0f;
    float exhaustTemp = 700.0f;
    float throttleEffective = 0.10f;
    float clutch = 0.35f;
    float wheelOmega = 0.0f;
    float vehicleSpeedMps = 0.0f;
    float flywheelInertia = 0.22f;
    float drivelineLoadScale = 1.0f;
    float dynoBrakeNm = 0.0f;
    float vehicleMassKg = 1380.0f;
    float wheelDriveTorqueNm = 0.0f;
    float engineLoadTorqueNm = 0.0f;
    float shiftTimer = 0.0f;
    float loadFactor = 0.0f;
    float manifoldKPa = 45.0f;
    float lambda = 1.00f;
    float combustionSharpness = 0.0f;
};

struct EnginePreset {
    const char* label;
    std::array<uint32_t, kNumCyl> firingOrder;
    uint32_t activeCylinders;
    float idleRpm;
    float redlineRpm;
    float displacementScale;
    float intakeArea;
    float exhaustArea;
    float baseFuelEnergy;
    float flywheelInertia;
    std::array<float, 7> gearRatio;
    float finalDrive;
    float tailpipeLengthM;
    float tailpipeRadiusM;
    int materialIndex;
};

struct MaterialPreset {
    const char* key;
    const char* label;
    float reflectScale;
    float lossScale;
    float modalQScale;
    float boomHpScale;
    float shellFreqHz;
    float shellQ;
    float shellGain;
    float modalGainScale;
    float honkTargetHz;
    float honkQ;
    float honkGain;
    float modeFreqScale;
};

struct VulkanApp {
    GLFWwindow* window = nullptr;

    VkInstance instance = VK_NULL_HANDLE;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;

    VkQueue graphicsQueue = VK_NULL_HANDLE;
    VkQueue presentQueue = VK_NULL_HANDLE;
    VkQueue computeQueue = VK_NULL_HANDLE;

    QueueFamilyIndices queueFamilies;

    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    VkFormat swapchainFormat = VK_FORMAT_B8G8R8A8_UNORM;
    VkExtent2D swapchainExtent{};
    std::vector<SwapchainFrame> swapchainFrames;

    VkRenderPass renderPass = VK_NULL_HANDLE;

    VkCommandPool graphicsCommandPool = VK_NULL_HANDLE;
    VkCommandPool computeCommandPool = VK_NULL_HANDLE;

    std::array<VkCommandBuffer, kFramesInFlight> graphicsCmd{};
    VkCommandBuffer computeCmd = VK_NULL_HANDLE;

    std::array<SyncObjects, kFramesInFlight> sync{};
    uint32_t frameIndex = 0;

    VkDescriptorPool imguiDescriptorPool = VK_NULL_HANDLE;

    VkDescriptorSetLayout computeSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout computePipelineLayout = VK_NULL_HANDLE;
    VkPipeline computePipeline = VK_NULL_HANDLE;
    VkDescriptorPool computeDescriptorPool = VK_NULL_HANDLE;
    VkDescriptorSet computeDescriptorSet = VK_NULL_HANDLE;
    VkFence computeFence = VK_NULL_HANDLE;

    Buffer stateBuffer;
    Buffer outletBuffer;
    Buffer phaseBuffer;

    std::array<float, kNumCyl> phaseDeg{};
    std::array<float, kNumCyl> phaseScale{};

    AudioRingBuffer audioRing;
    ma_device audioDevice{};

    ControlState control;
    EngineStateCpu engine;

    std::array<float, kNumCyl> prevOutletNorm{};
    std::array<float, kNumCyl> prevIntakeNorm{};
    std::array<float, kNumCyl> prevChamberNorm{};
    std::array<float, kNumCyl> prevExhLift{};
    std::array<float, kNumCyl> prevIntLift{};
    std::vector<float> outletScratch;
    std::vector<float> monoScratch;
    std::array<std::array<float, kCylDelaySamples>, kNumCyl> cylDelay{};
    std::array<std::array<float, kCylDelaySamples>, kNumCyl> intakeDelay{};
    std::array<uint32_t, kNumCyl> cylDelayWrite{};
    std::array<uint32_t, kNumCyl> intakeDelayWrite{};
    std::array<float, kCollectorDelaySamples> collectorDelay{};
    std::array<float, kCollectorDelaySamples> intakeCollectorDelay{};
    uint32_t collectorDelayWrite = 0;
    uint32_t intakeCollectorDelayWrite = 0;
    std::array<float, kTailModeCount> tailModeY1{};
    std::array<float, kTailModeCount> tailModeY2{};
    float tailHonkY1 = 0.0f;
    float tailHonkY2 = 0.0f;
    float tailShellY1 = 0.0f;
    float tailShellY2 = 0.0f;
    float tailSourceLP = 0.0f;
    float tailThermalLP = 0.0f;
    float tailRadiationPrev = 0.0f;
    float boomHpX1 = 0.0f;
    float boomHpY1 = 0.0f;
    float reflectLP = 0.0f;
    float intakeReflectLP = 0.0f;
    float intakeModeY1 = 0.0f;
    float intakeModeY2 = 0.0f;
    float intakeShellY1 = 0.0f;
    float intakeShellY2 = 0.0f;
    float turbLP = 0.0f;
    float audioGate = 0.0f;
    std::array<float, kNumCyl> cylCycleMod{};
    std::array<float, kNumCyl> cylFuelTrim{};
    std::array<float, kNumCyl> cylFlowBias{};
    std::array<float, kNumCyl> cylInjectorBias{};
    std::array<float, kNumCyl> cylValveBias{};
    std::array<float, kNumCyl> cylResidualGas{};
    std::array<float, kNumCyl> cylWallTempK{};
    std::array<float, kNumCyl> cylCombustLagDeg{};
    uint32_t randState = 0x1234abcd;
    float dcState = 0.0f;
    float audioGain = 14.0f;
    float audioMeter = 0.0f;
    float tailpipeLengthM = 1.20f;
    float tailpipeRadiusM = 0.026f;
    float honkFreqTrimHz = 0.0f;
    float honkGainTrim = 1.0f;
    int enginePresetIndex = 0;
    int exhaustMaterialIndex = 0;
    float engineIdleRpm = 980.0f;
    float engineRedlineRpm = 12500.0f;
    float engineDisplacementScale = 1.0f;
    float engineBaseFuelEnergy = 1.85e7f;
    float engineIntakeArea = 2.0e-4f;
    float engineExhaustArea = 2.6e-4f;
    float engineFinalDrive = 3.60f;
    std::array<float, 7> engineGearRatio = {0.0f, 3.09f, 2.29f, 1.80f, 1.50f, 1.26f, 1.08f};
    bool highResolutionSolver = true;
    uint32_t solverCells = kHighResCells;

    std::vector<float> waveform;
    size_t waveformHead = 0;

    bool keyUpPrev = false;
    bool keyDownPrev = false;
    bool keySpacePrev = false;

    bool framebufferResized = false;
    bool imguiContextCreated = false;
    bool implotContextCreated = false;
    bool imguiBackendInitialized = false;
    bool audioInitialized = false;
};

static void vkCheck(VkResult result, const char* what) {
    if (result != VK_SUCCESS) {
        throw std::runtime_error(std::string(what) + " failed with VkResult " + std::to_string(result));
    }
}

static void configureMacMoltenVKFallback() {
#ifdef __APPLE__
    const char* icdEnv = std::getenv("VK_ICD_FILENAMES");
    if (icdEnv != nullptr && icdEnv[0] != '\0') {
        return;
    }

    constexpr std::array<const char*, 4> icdCandidates = {
        "/opt/homebrew/share/vulkan/icd.d/MoltenVK_icd.json",
        "/usr/local/share/vulkan/icd.d/MoltenVK_icd.json",
        "/usr/share/vulkan/icd.d/MoltenVK_icd.json",
        "/Applications/VulkanSDK/macOS/etc/vulkan/icd.d/MoltenVK_icd.json"
    };

    for (const char* path : icdCandidates) {
        if (std::filesystem::exists(path)) {
            setenv("VK_ICD_FILENAMES", path, 1);
            return;
        }
    }
#endif
}

static std::vector<char> readBinary(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        throw std::runtime_error(std::string("Unable to open file: ") + path);
    }
    std::streamsize size = f.tellg();
    f.seekg(0, std::ios::beg);
    std::vector<char> bytes(static_cast<size_t>(size));
    if (!f.read(bytes.data(), size)) {
        throw std::runtime_error(std::string("Unable to read file: ") + path);
    }
    return bytes;
}

static uint32_t findMemoryType(VkPhysicalDevice gpu, uint32_t typeFilter, VkMemoryPropertyFlags properties) {
    VkPhysicalDeviceMemoryProperties memProps{};
    vkGetPhysicalDeviceMemoryProperties(gpu, &memProps);
    for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
        if ((typeFilter & (1u << i)) && (memProps.memoryTypes[i].propertyFlags & properties) == properties) {
            return i;
        }
    }
    throw std::runtime_error("No compatible Vulkan memory type found");
}

static void createBuffer(
    VulkanApp& app,
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    VkMemoryPropertyFlags memoryFlags,
    Buffer& out
) {
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    vkCheck(vkCreateBuffer(app.device, &bci, nullptr, &out.buffer), "vkCreateBuffer");

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(app.device, out.buffer, &req);

    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = findMemoryType(app.physicalDevice, req.memoryTypeBits, memoryFlags);
    vkCheck(vkAllocateMemory(app.device, &mai, nullptr, &out.memory), "vkAllocateMemory");
    vkCheck(vkBindBufferMemory(app.device, out.buffer, out.memory, 0), "vkBindBufferMemory");

    out.size = size;
    if ((memoryFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0) {
        vkCheck(vkMapMemory(app.device, out.memory, 0, size, 0, &out.mapped), "vkMapMemory");
    }
}

static void destroyBuffer(VulkanApp& app, Buffer& b) {
    if (b.mapped) {
        vkUnmapMemory(app.device, b.memory);
        b.mapped = nullptr;
    }
    if (b.buffer) {
        vkDestroyBuffer(app.device, b.buffer, nullptr);
        b.buffer = VK_NULL_HANDLE;
    }
    if (b.memory) {
        vkFreeMemory(app.device, b.memory, nullptr);
        b.memory = VK_NULL_HANDLE;
    }
}

static std::array<float, kNumCyl> buildPhaseMap(const std::array<uint32_t, kNumCyl>& firingOrder, uint32_t activeCyl) {
    std::array<float, kNumCyl> phases{};
    phases.fill(0.0f);
    uint32_t n = std::clamp(activeCyl, 1u, kNumCyl);
    float spacing = 720.0f / static_cast<float>(n);
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t cyl1 = firingOrder[i];
        if (cyl1 == 0u || cyl1 > kNumCyl) continue;
        phases[cyl1 - 1u] = static_cast<float>(i) * spacing;
    }
    return phases;
}

static float wrap720(float deg) {
    float v = std::fmod(deg, 720.0f);
    if (v < 0.0f) v += 720.0f;
    return v;
}

static float shortest720Distance(float a, float b) {
    float d = std::fabs(a - b);
    return std::min(d, 720.0f - d);
}

static float valveLift720(float angleDeg, float openDeg, float closeDeg) {
    float len = closeDeg - openDeg;
    float x = (angleDeg - openDeg) / std::max(len, 1.0f);
    x = std::clamp(x, 0.0f, 1.0f);
    return std::sin(x * kPi);
}

static float pressureFromCell(const CellState& c) {
    const float gamma = 1.36f;
    float rho = std::max(c.rho, 0.15f);
    float u = c.mom / rho;
    float eint = std::max(c.energy - 0.5f * rho * u * u, 1000.0f);
    return std::max((gamma - 1.0f) * eint, 1000.0f);
}

static float temperatureFromCell(const CellState& c) {
    float p = pressureFromCell(c);
    float rho = std::max(c.rho, 0.15f);
    return p / (rho * 287.0f);
}

static float resonatorStep(float x, float freqHz, float q, float& y1, float& y2) {
    float f = std::clamp(freqHz, 40.0f, 8000.0f);
    float bw = std::max(f / std::max(q, 0.2f), 8.0f);
    float r = std::exp(-kPi * bw / static_cast<float>(kAudioSampleRate));
    float w = 2.0f * kPi * f / static_cast<float>(kAudioSampleRate);
    float y = (1.0f - r) * x + 2.0f * r * std::cos(w) * y1 - r * r * y2;
    y2 = y1;
    y1 = y;
    return y;
}

static float onePoleHP(float x, float cutoffHz, float& x1, float& y1) {
    float c = std::clamp(cutoffHz, 15.0f, static_cast<float>(kAudioSampleRate) * 0.20f);
    float a = std::exp(-2.0f * kPi * c / static_cast<float>(kAudioSampleRate));
    float y = a * (y1 + x - x1);
    x1 = x;
    y1 = y;
    return y;
}

static float nextRandSigned(uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    uint32_t bits = (state >> 8u) & 0x00ffffffu;
    return static_cast<float>(bits) / 8388607.5f - 1.0f;
}

static const std::array<EnginePreset, 4>& enginePresets() {
    static const std::array<EnginePreset, 4> kPresets = {{
        {
            "5.2L V10 NA (Road)",
            {1, 6, 5, 10, 2, 7, 3, 8, 4, 9},
            10u,
            980.0f,
            9100.0f,
            1.00f,
            2.0e-4f,
            2.6e-4f,
            1.85e7f,
            0.22f,
            {0.0f, 3.09f, 2.29f, 1.80f, 1.50f, 1.26f, 1.08f},
            3.60f,
            1.20f,
            0.026f,
            0
        },
        {
            "6.2L V8 Crossplane",
            {1, 8, 4, 3, 6, 5, 7, 2, 0, 0},
            8u,
            820.0f,
            7200.0f,
            1.18f,
            2.35e-4f,
            2.95e-4f,
            2.05e7f,
            0.30f,
            {0.0f, 2.97f, 2.07f, 1.43f, 1.00f, 0.84f, 0.67f},
            3.42f,
            1.42f,
            0.030f,
            1
        },
        {
            "3.0L I6 Turbo (Pulse Split)",
            {1, 5, 3, 6, 2, 4, 0, 0, 0, 0},
            6u,
            760.0f,
            6800.0f,
            0.82f,
            1.75e-4f,
            2.20e-4f,
            1.65e7f,
            0.19f,
            {0.0f, 4.10f, 2.35f, 1.52f, 1.14f, 0.87f, 0.70f},
            3.15f,
            1.55f,
            0.028f,
            2
        },
        {
            "4.5L V10 GT (High Rev)",
            {1, 6, 5, 10, 2, 7, 3, 8, 4, 9},
            10u,
            1120.0f,
            9800.0f,
            0.92f,
            1.9e-4f,
            2.45e-4f,
            1.92e7f,
            0.17f,
            {0.0f, 3.30f, 2.35f, 1.78f, 1.42f, 1.18f, 1.02f},
            3.78f,
            0.98f,
            0.024f,
            3
        }
    }};
    return kPresets;
}

struct PhasePack {
    float phaseDeg;
    float scale;
};

static void uploadPhaseBuffer(VulkanApp& app) {
    std::array<PhasePack, kNumCyl> packed{};
    for (uint32_t i = 0; i < kNumCyl; ++i) {
        packed[i].phaseDeg = app.phaseDeg[i];
        packed[i].scale = app.phaseScale[i];
    }
    std::memcpy(app.phaseBuffer.mapped, packed.data(), sizeof(packed));
}

static void applyEnginePreset(VulkanApp& app, int presetIndex, bool keepVehicleState) {
    const auto& presets = enginePresets();
    int idx = std::clamp(presetIndex, 0, static_cast<int>(presets.size()) - 1);
    const EnginePreset& p = presets[static_cast<size_t>(idx)];
    app.enginePresetIndex = idx;
    app.engineIdleRpm = p.idleRpm;
    app.engineRedlineRpm = p.redlineRpm;
    app.engineDisplacementScale = p.displacementScale;
    app.engineBaseFuelEnergy = p.baseFuelEnergy;
    app.engineIntakeArea = p.intakeArea;
    app.engineExhaustArea = p.exhaustArea;
    app.engineFinalDrive = p.finalDrive;
    app.engineGearRatio = p.gearRatio;
    app.tailpipeLengthM = p.tailpipeLengthM;
    app.tailpipeRadiusM = p.tailpipeRadiusM;
    app.exhaustMaterialIndex = std::clamp(p.materialIndex, 0, 3);
    app.engine.flywheelInertia = p.flywheelInertia;
    app.phaseDeg = buildPhaseMap(p.firingOrder, p.activeCylinders);
    app.phaseScale.fill(0.0f);
    for (uint32_t i = 0; i < p.activeCylinders; ++i) {
        uint32_t cyl1 = p.firingOrder[i];
        if (cyl1 == 0u || cyl1 > kNumCyl) continue;
        app.phaseScale[cyl1 - 1u] = 1.0f;
    }
    if (!keepVehicleState) {
        app.control.gear = 1;
        app.control.ignition = true;
        app.control.starter = false;
        app.control.starterLatch = 0.0f;
        app.control.throttleTarget = 0.02f;
        app.control.throttle = 0.02f;
        app.engine.rpm = std::max(600.0f, p.idleRpm + 180.0f);
        app.engine.crankDeg = 0.0f;
        app.engine.wheelOmega = 0.0f;
        app.engine.vehicleSpeedMps = 0.0f;
    }
    if (app.phaseBuffer.mapped != nullptr) {
        uploadPhaseBuffer(app);
    }
}

static const std::array<MaterialPreset, 4>& materialPresets() {
    static const std::array<MaterialPreset, 4> kPresets = {{
        {"stainless", "Stainless Exhaust", 1.00f, 1.00f, 1.05f, 1.08f, 1850.0f, 11.0f, 0.07f, 0.98f, 520.0f, 8.2f, 0.20f, 1.85f},
        {"aluminized", "Aluminized Steel Exhaust", 0.98f, 1.12f, 0.92f, 1.10f, 1450.0f, 8.5f, 0.045f, 0.90f, 500.0f, 7.6f, 0.18f, 1.80f},
        {"titanium", "Titanium", 1.02f, 0.92f, 1.18f, 1.18f, 2550.0f, 14.0f, 0.10f, 1.04f, 620.0f, 9.2f, 0.23f, 1.95f},
        {"pvc", "PVC (Schedule 40)", 0.93f, 1.45f, 0.70f, 1.28f, 820.0f, 6.0f, 0.030f, 0.70f, 450.0f, 5.8f, 0.13f, 1.70f}
    }};
    return kPresets;
}

static void framebufferResizeCallback(GLFWwindow* win, int, int) {
    auto* app = reinterpret_cast<VulkanApp*>(glfwGetWindowUserPointer(win));
    if (app) {
        app->framebufferResized = true;
    }
}

static std::vector<const char*> buildInstanceExtensions() {
    uint32_t count = 0;
    const char** glfwExt = glfwGetRequiredInstanceExtensions(&count);
    if (!glfwExt || count == 0) {
        throw std::runtime_error("GLFW failed to provide Vulkan instance extensions");
    }

    uint32_t availCount = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &availCount, nullptr);
    std::vector<VkExtensionProperties> availProps(availCount);
    vkEnumerateInstanceExtensionProperties(nullptr, &availCount, availProps.data());
    std::set<std::string> available;
    for (const auto& p : availProps) {
        available.insert(p.extensionName);
    }

    std::vector<const char*> extensions(glfwExt, glfwExt + count);
    for (uint32_t i = 0; i < count; ++i) {
        if (available.count(glfwExt[i]) == 0) {
            throw std::runtime_error(std::string("Required Vulkan instance extension missing: ") + glfwExt[i]);
        }
    }

    auto pushIfMissing = [&](const char* name) {
        if (available.count(name) == 0) {
            return false;
        }
        for (const char* ext : extensions) {
            if (std::strcmp(ext, name) == 0) return true;
        }
        extensions.push_back(name);
        return true;
    };

    pushIfMissing(VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME);
    pushIfMissing(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
    return extensions;
}

static QueueFamilyIndices findQueueFamilies(VkPhysicalDevice gpu, VkSurfaceKHR surface) {
    QueueFamilyIndices out;

    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, nullptr);
    std::vector<VkQueueFamilyProperties> props(count);
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, props.data());

    for (uint32_t i = 0; i < count; ++i) {
        if ((props[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && !out.graphics.has_value()) {
            out.graphics = i;
        }
        if ((props[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && !out.compute.has_value()) {
            out.compute = i;
        }

        VkBool32 present = VK_FALSE;
        vkGetPhysicalDeviceSurfaceSupportKHR(gpu, i, surface, &present);
        if (present && !out.present.has_value()) {
            out.present = i;
        }
    }

    if (!out.compute.has_value() && out.graphics.has_value()) {
        out.compute = out.graphics;
    }

    return out;
}

static bool checkDeviceExtensions(VkPhysicalDevice gpu, std::vector<const char*>& enabled) {
    uint32_t count = 0;
    vkEnumerateDeviceExtensionProperties(gpu, nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> props(count);
    vkEnumerateDeviceExtensionProperties(gpu, nullptr, &count, props.data());

    std::set<std::string> extSet;
    for (const auto& p : props) extSet.insert(p.extensionName);

    if (extSet.count(VK_KHR_SWAPCHAIN_EXTENSION_NAME) == 0) {
        return false;
    }

    enabled.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
#ifdef VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME
    if (extSet.count(VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME) != 0) {
        enabled.push_back(VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME);
    }
#endif
    return true;
}

static VkSurfaceFormatKHR chooseSurfaceFormat(const std::vector<VkSurfaceFormatKHR>& formats) {
    for (const auto& f : formats) {
        if (f.format == VK_FORMAT_B8G8R8A8_UNORM && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            return f;
        }
    }
    return formats.front();
}

static VkPresentModeKHR choosePresentMode(const std::vector<VkPresentModeKHR>& modes) {
    for (auto m : modes) {
        if (m == VK_PRESENT_MODE_MAILBOX_KHR) {
            return m;
        }
    }
    return VK_PRESENT_MODE_FIFO_KHR;
}

static VkExtent2D chooseExtent(const VkSurfaceCapabilitiesKHR& caps, GLFWwindow* window) {
    if (caps.currentExtent.width != std::numeric_limits<uint32_t>::max()) {
        return caps.currentExtent;
    }

    int w = 0;
    int h = 0;
    glfwGetFramebufferSize(window, &w, &h);

    VkExtent2D ext{};
    ext.width = static_cast<uint32_t>(w);
    ext.height = static_cast<uint32_t>(h);

    ext.width = std::clamp(ext.width, caps.minImageExtent.width, caps.maxImageExtent.width);
    ext.height = std::clamp(ext.height, caps.minImageExtent.height, caps.maxImageExtent.height);
    return ext;
}

static void createInstanceAndSurface(VulkanApp& app) {
    if (glfwVulkanSupported() != GLFW_TRUE) {
        throw std::runtime_error(
            "GLFW reports Vulkan unavailable. On Apple Silicon, install MoltenVK and ensure "
            "the Vulkan ICD is visible to the loader (e.g. VK_ICD_FILENAMES pointing to MoltenVK_icd.json)."
        );
    }

    auto extensions = buildInstanceExtensions();
    bool hasPortabilityEnumeration = false;
    for (const char* ext : extensions) {
        if (std::strcmp(ext, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME) == 0) {
            hasPortabilityEnumeration = true;
        }
    }

    uint32_t loaderApi = VK_API_VERSION_1_0;
    auto enumInstanceVersion = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
        vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkEnumerateInstanceVersion")
    );
    if (enumInstanceVersion) {
        enumInstanceVersion(&loaderApi);
    }
    uint32_t appApi = std::min(loaderApi, VK_API_VERSION_1_1);

    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.pApplicationName = "V10 Vulkan Engine Sim";
    ai.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    ai.pEngineName = "RealitySim";
    ai.engineVersion = VK_MAKE_VERSION(1, 0, 0);
    ai.apiVersion = appApi;

    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &ai;
    ici.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
    ici.ppEnabledExtensionNames = extensions.data();
    if (hasPortabilityEnumeration) {
        ici.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
    }

    VkResult instanceResult = vkCreateInstance(&ici, nullptr, &app.instance);
    if (instanceResult == VK_ERROR_INCOMPATIBLE_DRIVER) {
        throw std::runtime_error(
            "vkCreateInstance failed with VK_ERROR_INCOMPATIBLE_DRIVER. "
            "This usually means the Vulkan loader cannot find a compatible driver/ICD. "
            "On macOS, verify MoltenVK is installed and visible to the loader."
        );
    }
    vkCheck(instanceResult, "vkCreateInstance");

    vkCheck(
        static_cast<VkResult>(glfwCreateWindowSurface(app.instance, app.window, nullptr, &app.surface)),
        "glfwCreateWindowSurface"
    );
}

static void pickPhysicalAndCreateDevice(VulkanApp& app) {
    uint32_t gpuCount = 0;
    vkEnumeratePhysicalDevices(app.instance, &gpuCount, nullptr);
    if (gpuCount == 0) {
        throw std::runtime_error("No Vulkan GPU found");
    }
    std::vector<VkPhysicalDevice> gpus(gpuCount);
    vkEnumeratePhysicalDevices(app.instance, &gpuCount, gpus.data());

    for (VkPhysicalDevice gpu : gpus) {
        QueueFamilyIndices q = findQueueFamilies(gpu, app.surface);
        if (!q.complete()) continue;

        std::vector<const char*> exts;
        if (!checkDeviceExtensions(gpu, exts)) continue;

        app.physicalDevice = gpu;
        app.queueFamilies = q;

        std::set<uint32_t> uniqueFamilies = {*q.graphics, *q.present, *q.compute};
        std::vector<VkDeviceQueueCreateInfo> qcis;
        qcis.reserve(uniqueFamilies.size());

        float priority = 1.0f;
        for (uint32_t fam : uniqueFamilies) {
            VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
            qci.queueFamilyIndex = fam;
            qci.queueCount = 1;
            qci.pQueuePriorities = &priority;
            qcis.push_back(qci);
        }

        VkPhysicalDeviceFeatures features{};

        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.queueCreateInfoCount = static_cast<uint32_t>(qcis.size());
        dci.pQueueCreateInfos = qcis.data();
        dci.pEnabledFeatures = &features;
        dci.enabledExtensionCount = static_cast<uint32_t>(exts.size());
        dci.ppEnabledExtensionNames = exts.data();

        if (vkCreateDevice(app.physicalDevice, &dci, nullptr, &app.device) == VK_SUCCESS) {
            vkGetDeviceQueue(app.device, *q.graphics, 0, &app.graphicsQueue);
            vkGetDeviceQueue(app.device, *q.present, 0, &app.presentQueue);
            vkGetDeviceQueue(app.device, *q.compute, 0, &app.computeQueue);
            return;
        }
    }

    throw std::runtime_error("Failed to create a Vulkan logical device with required capabilities");
}

static void destroySwapchain(VulkanApp& app) {
    for (auto& f : app.swapchainFrames) {
        if (f.framebuffer) {
            vkDestroyFramebuffer(app.device, f.framebuffer, nullptr);
            f.framebuffer = VK_NULL_HANDLE;
        }
        if (f.imageView) {
            vkDestroyImageView(app.device, f.imageView, nullptr);
            f.imageView = VK_NULL_HANDLE;
        }
    }
    app.swapchainFrames.clear();

    if (app.swapchain) {
        vkDestroySwapchainKHR(app.device, app.swapchain, nullptr);
        app.swapchain = VK_NULL_HANDLE;
    }
}

static void createRenderPass(VulkanApp& app) {
    if (app.renderPass) return;

    VkAttachmentDescription color{};
    color.format = app.swapchainFormat;
    color.samples = VK_SAMPLE_COUNT_1_BIT;
    color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    color.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    color.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    color.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    color.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

    VkAttachmentReference colorRef{};
    colorRef.attachment = 0;
    colorRef.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &colorRef;

    VkSubpassDependency dep{};
    dep.srcSubpass = VK_SUBPASS_EXTERNAL;
    dep.dstSubpass = 0;
    dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;

    VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    rpci.attachmentCount = 1;
    rpci.pAttachments = &color;
    rpci.subpassCount = 1;
    rpci.pSubpasses = &sub;
    rpci.dependencyCount = 1;
    rpci.pDependencies = &dep;

    vkCheck(vkCreateRenderPass(app.device, &rpci, nullptr, &app.renderPass), "vkCreateRenderPass");
}

static void createSwapchain(VulkanApp& app) {
    VkSurfaceCapabilitiesKHR caps{};
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(app.physicalDevice, app.surface, &caps);

    uint32_t fmtCount = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(app.physicalDevice, app.surface, &fmtCount, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(fmtCount);
    vkGetPhysicalDeviceSurfaceFormatsKHR(app.physicalDevice, app.surface, &fmtCount, formats.data());

    uint32_t modeCount = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(app.physicalDevice, app.surface, &modeCount, nullptr);
    std::vector<VkPresentModeKHR> modes(modeCount);
    vkGetPhysicalDeviceSurfacePresentModesKHR(app.physicalDevice, app.surface, &modeCount, modes.data());

    VkSurfaceFormatKHR format = chooseSurfaceFormat(formats);
    VkPresentModeKHR presentMode = choosePresentMode(modes);
    VkExtent2D extent = chooseExtent(caps, app.window);

    uint32_t imageCount = caps.minImageCount + 1;
    if (caps.maxImageCount > 0 && imageCount > caps.maxImageCount) {
        imageCount = caps.maxImageCount;
    }

    std::array<uint32_t, 2> families = {*app.queueFamilies.graphics, *app.queueFamilies.present};
    bool shared = app.queueFamilies.graphics != app.queueFamilies.present;

    VkSwapchainCreateInfoKHR sci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    sci.surface = app.surface;
    sci.minImageCount = imageCount;
    sci.imageFormat = format.format;
    sci.imageColorSpace = format.colorSpace;
    sci.imageExtent = extent;
    sci.imageArrayLayers = 1;
    sci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    sci.imageSharingMode = shared ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE;
    sci.queueFamilyIndexCount = shared ? 2u : 0u;
    sci.pQueueFamilyIndices = shared ? families.data() : nullptr;
    sci.preTransform = caps.currentTransform;
    sci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    sci.presentMode = presentMode;
    sci.clipped = VK_TRUE;
    sci.oldSwapchain = VK_NULL_HANDLE;

    vkCheck(vkCreateSwapchainKHR(app.device, &sci, nullptr, &app.swapchain), "vkCreateSwapchainKHR");

    app.swapchainFormat = format.format;
    app.swapchainExtent = extent;

    uint32_t swapImageCount = 0;
    vkGetSwapchainImagesKHR(app.device, app.swapchain, &swapImageCount, nullptr);
    std::vector<VkImage> images(swapImageCount);
    vkGetSwapchainImagesKHR(app.device, app.swapchain, &swapImageCount, images.data());

    app.swapchainFrames.resize(swapImageCount);

    for (uint32_t i = 0; i < swapImageCount; ++i) {
        app.swapchainFrames[i].image = images[i];

        VkImageViewCreateInfo iv{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        iv.image = images[i];
        iv.viewType = VK_IMAGE_VIEW_TYPE_2D;
        iv.format = app.swapchainFormat;
        iv.components.r = VK_COMPONENT_SWIZZLE_IDENTITY;
        iv.components.g = VK_COMPONENT_SWIZZLE_IDENTITY;
        iv.components.b = VK_COMPONENT_SWIZZLE_IDENTITY;
        iv.components.a = VK_COMPONENT_SWIZZLE_IDENTITY;
        iv.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        iv.subresourceRange.levelCount = 1;
        iv.subresourceRange.layerCount = 1;

        vkCheck(vkCreateImageView(app.device, &iv, nullptr, &app.swapchainFrames[i].imageView), "vkCreateImageView");
    }

    createRenderPass(app);

    for (auto& f : app.swapchainFrames) {
        VkImageView attachments[] = {f.imageView};

        VkFramebufferCreateInfo fb{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fb.renderPass = app.renderPass;
        fb.attachmentCount = 1;
        fb.pAttachments = attachments;
        fb.width = app.swapchainExtent.width;
        fb.height = app.swapchainExtent.height;
        fb.layers = 1;

        vkCheck(vkCreateFramebuffer(app.device, &fb, nullptr, &f.framebuffer), "vkCreateFramebuffer");
    }
}

static void recreateSwapchain(VulkanApp& app) {
    int w = 0;
    int h = 0;
    while (w == 0 || h == 0) {
        glfwGetFramebufferSize(app.window, &w, &h);
        glfwWaitEvents();
    }

    vkDeviceWaitIdle(app.device);

    ImGui_ImplVulkan_SetMinImageCount(2);

    destroySwapchain(app);
    createSwapchain(app);
}

static void createCommandPoolsAndBuffers(VulkanApp& app) {
    VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cp.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;

    cp.queueFamilyIndex = *app.queueFamilies.graphics;
    vkCheck(vkCreateCommandPool(app.device, &cp, nullptr, &app.graphicsCommandPool), "vkCreateCommandPool(graphics)");

    cp.queueFamilyIndex = *app.queueFamilies.compute;
    vkCheck(vkCreateCommandPool(app.device, &cp, nullptr, &app.computeCommandPool), "vkCreateCommandPool(compute)");

    VkCommandBufferAllocateInfo cba{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cba.commandPool = app.graphicsCommandPool;
    cba.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cba.commandBufferCount = kFramesInFlight;
    vkCheck(vkAllocateCommandBuffers(app.device, &cba, app.graphicsCmd.data()), "vkAllocateCommandBuffers(graphics)");

    cba.commandPool = app.computeCommandPool;
    cba.commandBufferCount = 1;
    vkCheck(vkAllocateCommandBuffers(app.device, &cba, &app.computeCmd), "vkAllocateCommandBuffers(compute)");
}

static void createSync(VulkanApp& app) {
    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;

    for (auto& s : app.sync) {
        vkCheck(vkCreateSemaphore(app.device, &sci, nullptr, &s.imageAvailable), "vkCreateSemaphore(imageAvailable)");
        vkCheck(vkCreateSemaphore(app.device, &sci, nullptr, &s.renderFinished), "vkCreateSemaphore(renderFinished)");
        vkCheck(vkCreateFence(app.device, &fci, nullptr, &s.inFlight), "vkCreateFence(inFlight)");
    }

    VkFenceCreateInfo cfi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    cfi.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    vkCheck(vkCreateFence(app.device, &cfi, nullptr, &app.computeFence), "vkCreateFence(compute)");
}

static void createImGui(VulkanApp& app) {
    std::array<VkDescriptorPoolSize, 11> poolSizes = {{
        {VK_DESCRIPTOR_TYPE_SAMPLER, 1000},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1000},
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1000},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1000},
        {VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1000},
        {VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 1000},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1000},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1000},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1000},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 1000},
        {VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1000},
    }};

    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    dpci.maxSets = 1000 * static_cast<uint32_t>(poolSizes.size());
    dpci.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
    dpci.pPoolSizes = poolSizes.data();

    vkCheck(vkCreateDescriptorPool(app.device, &dpci, nullptr, &app.imguiDescriptorPool), "vkCreateDescriptorPool(imgui)");

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    app.imguiContextCreated = true;
    ImPlot::CreateContext();
    app.implotContextCreated = true;

    ImGui::StyleColorsDark();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;

    ImGui_ImplGlfw_InitForVulkan(app.window, true);

    ImGui_ImplVulkan_InitInfo initInfo{};
    initInfo.Instance = app.instance;
    initInfo.PhysicalDevice = app.physicalDevice;
    initInfo.Device = app.device;
    initInfo.QueueFamily = *app.queueFamilies.graphics;
    initInfo.Queue = app.graphicsQueue;
    initInfo.DescriptorPool = app.imguiDescriptorPool;
    initInfo.RenderPass = app.renderPass;
    initInfo.Subpass = 0;
    initInfo.MinImageCount = 2;
    initInfo.ImageCount = static_cast<uint32_t>(app.swapchainFrames.size());
    initInfo.MSAASamples = VK_SAMPLE_COUNT_1_BIT;

    ImGui_ImplVulkan_Init(&initInfo);
    app.imguiBackendInitialized = true;

    ImGui_ImplVulkan_CreateFontsTexture();
    ImGui_ImplVulkan_DestroyFontsTexture();
}

static VkShaderModule createShaderModule(VulkanApp& app, const std::vector<char>& spv) {
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = spv.size();
    smci.pCode = reinterpret_cast<const uint32_t*>(spv.data());

    VkShaderModule mod = VK_NULL_HANDLE;
    vkCheck(vkCreateShaderModule(app.device, &smci, nullptr, &mod), "vkCreateShaderModule");
    return mod;
}

static void resetSolverState(VulkanApp& app, uint32_t cellCount) {
    app.solverCells = std::clamp(cellCount, kLowResCells, kMaxCells);
    std::vector<CellState> init(kNumCyl * kMaxCells);
    for (auto& c : init) {
        c.rho = 1.18f;
        c.mom = 0.0f;
        c.energy = kAmbientPressure / (1.36f - 1.0f);
        c.pad = 0.0f;
    }
    std::memcpy(app.stateBuffer.mapped, init.data(), init.size() * sizeof(CellState));
    std::fill(app.prevOutletNorm.begin(), app.prevOutletNorm.end(), 0.0f);
    std::fill(app.prevIntakeNorm.begin(), app.prevIntakeNorm.end(), 0.0f);
    std::fill(app.prevChamberNorm.begin(), app.prevChamberNorm.end(), 0.0f);
    std::fill(app.prevExhLift.begin(), app.prevExhLift.end(), 0.0f);
    std::fill(app.prevIntLift.begin(), app.prevIntLift.end(), 0.0f);
    for (auto& cyl : app.cylDelay) {
        cyl.fill(0.0f);
    }
    for (auto& cyl : app.intakeDelay) {
        cyl.fill(0.0f);
    }
    app.collectorDelay.fill(0.0f);
    app.intakeCollectorDelay.fill(0.0f);
    app.cylDelayWrite.fill(0u);
    app.intakeDelayWrite.fill(0u);
    app.collectorDelayWrite = 0u;
    app.intakeCollectorDelayWrite = 0u;
    app.tailModeY1.fill(0.0f);
    app.tailModeY2.fill(0.0f);
    app.tailHonkY1 = 0.0f;
    app.tailHonkY2 = 0.0f;
    app.tailShellY1 = 0.0f;
    app.tailShellY2 = 0.0f;
    app.intakeModeY1 = 0.0f;
    app.intakeModeY2 = 0.0f;
    app.intakeShellY1 = 0.0f;
    app.intakeShellY2 = 0.0f;
    app.tailSourceLP = 0.0f;
    app.tailThermalLP = 0.0f;
    app.tailRadiationPrev = 0.0f;
    app.boomHpX1 = 0.0f;
    app.boomHpY1 = 0.0f;
    app.reflectLP = 0.0f;
    app.intakeReflectLP = 0.0f;
    app.turbLP = 0.0f;
    app.audioGate = 0.0f;
    app.cylCycleMod.fill(0.0f);
    for (uint32_t c = 0; c < kNumCyl; ++c) {
        float trim = nextRandSigned(app.randState);
        float flow = nextRandSigned(app.randState);
        float inj = nextRandSigned(app.randState);
        float val = nextRandSigned(app.randState);
        if (app.phaseScale[c] > 0.5f) {
            app.cylFuelTrim[c] = std::clamp(1.0f + trim * 0.028f, 0.94f, 1.06f);
            app.cylFlowBias[c] = std::clamp(1.0f + flow * 0.030f, 0.93f, 1.07f);
            app.cylInjectorBias[c] = std::clamp(1.0f + inj * 0.022f, 0.94f, 1.06f);
            app.cylValveBias[c] = std::clamp(1.0f + val * 0.025f, 0.93f, 1.07f);
        } else {
            app.cylFuelTrim[c] = 0.0f;
            app.cylFlowBias[c] = 0.0f;
            app.cylInjectorBias[c] = 0.0f;
            app.cylValveBias[c] = 0.0f;
        }
        app.cylResidualGas[c] = 0.10f;
        app.cylWallTempK[c] = kAmbientTemp + 40.0f;
        app.cylCombustLagDeg[c] = 2.5f;
    }
    app.dcState = 0.0f;
    app.audioRing.readIndex.store(app.audioRing.writeIndex.load(std::memory_order_relaxed), std::memory_order_relaxed);
}

static void createComputePipeline(VulkanApp& app) {
    createBuffer(
        app,
        sizeof(CellState) * kNumCyl * kMaxCells,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        app.stateBuffer
    );

    createBuffer(
        app,
        sizeof(float) * kBlockSamples * kNumCyl * kOutletChannels,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        app.outletBuffer
    );

    createBuffer(
        app,
        sizeof(PhasePack) * kNumCyl,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        app.phaseBuffer
    );

    app.phaseScale.fill(1.0f);
    applyEnginePreset(app, app.enginePresetIndex, false);

    std::array<VkDescriptorSetLayoutBinding, 3> bindings{};
    bindings[0].binding = 0;
    bindings[0].descriptorCount = 1;
    bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    bindings[1].binding = 1;
    bindings[1].descriptorCount = 1;
    bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    bindings[2].binding = 2;
    bindings[2].descriptorCount = 1;
    bindings[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[2].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    VkDescriptorSetLayoutCreateInfo slci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    slci.bindingCount = static_cast<uint32_t>(bindings.size());
    slci.pBindings = bindings.data();
    vkCheck(vkCreateDescriptorSetLayout(app.device, &slci, nullptr, &app.computeSetLayout), "vkCreateDescriptorSetLayout");

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = sizeof(EnginePush);

    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &app.computeSetLayout;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    vkCheck(vkCreatePipelineLayout(app.device, &plci, nullptr, &app.computePipelineLayout), "vkCreatePipelineLayout");

    auto shaderBytes = readBinary(ENGINE_SHADER_PATH);
    VkShaderModule shader = createShaderModule(app, shaderBytes);

    VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = shader;
    stage.pName = "main";

    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage = stage;
    cpci.layout = app.computePipelineLayout;

    vkCheck(
        vkCreateComputePipelines(app.device, VK_NULL_HANDLE, 1, &cpci, nullptr, &app.computePipeline),
        "vkCreateComputePipelines"
    );

    vkDestroyShaderModule(app.device, shader, nullptr);

    VkDescriptorPoolSize poolSize{};
    poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    poolSize.descriptorCount = 3;

    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &poolSize;
    dpci.maxSets = 1;

    vkCheck(vkCreateDescriptorPool(app.device, &dpci, nullptr, &app.computeDescriptorPool), "vkCreateDescriptorPool(compute)");

    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = app.computeDescriptorPool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &app.computeSetLayout;
    vkCheck(vkAllocateDescriptorSets(app.device, &dsai, &app.computeDescriptorSet), "vkAllocateDescriptorSets(compute)");

    VkDescriptorBufferInfo stateInfo{app.stateBuffer.buffer, 0, app.stateBuffer.size};
    VkDescriptorBufferInfo outInfo{app.outletBuffer.buffer, 0, app.outletBuffer.size};
    VkDescriptorBufferInfo phaseInfo{app.phaseBuffer.buffer, 0, app.phaseBuffer.size};

    std::array<VkWriteDescriptorSet, 3> writes{};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = app.computeDescriptorSet;
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[0].pBufferInfo = &stateInfo;

    writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstSet = app.computeDescriptorSet;
    writes[1].dstBinding = 1;
    writes[1].descriptorCount = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[1].pBufferInfo = &outInfo;

    writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[2].dstSet = app.computeDescriptorSet;
    writes[2].dstBinding = 2;
    writes[2].descriptorCount = 1;
    writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[2].pBufferInfo = &phaseInfo;

    vkUpdateDescriptorSets(app.device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);

    app.outletScratch.resize(kBlockSamples * kNumCyl * kOutletChannels);
    app.monoScratch.resize(kBlockSamples);
    resetSolverState(app, app.solverCells);
}

static void audioCallback(ma_device* device, void* output, const void*, ma_uint32 frameCount) {
    auto* app = static_cast<VulkanApp*>(device->pUserData);
    float* out = static_cast<float*>(output);
    if (!app) {
        std::fill(out, out + frameCount, 0.0f);
        return;
    }
    app->audioRing.read(out, frameCount);
}

static void initAudio(VulkanApp& app) {
    app.audioRing.init(1u << 17); // 131072 samples

    ma_device_config cfg = ma_device_config_init(ma_device_type_playback);
    cfg.playback.format = ma_format_f32;
    cfg.playback.channels = 1;
    cfg.sampleRate = kAudioSampleRate;
    cfg.dataCallback = audioCallback;
    cfg.pUserData = &app;

    if (ma_device_init(nullptr, &cfg, &app.audioDevice) != MA_SUCCESS) {
        throw std::runtime_error("Failed to initialize miniaudio playback device");
    }
    if (ma_device_start(&app.audioDevice) != MA_SUCCESS) {
        throw std::runtime_error("Failed to start miniaudio playback device");
    }
    app.audioInitialized = true;
}

static void shutdownAudio(VulkanApp& app) {
    if (app.audioInitialized) {
        ma_device_uninit(&app.audioDevice);
        app.audioInitialized = false;
    }
}

static void updateControls(VulkanApp& app, float dt) {
    int keyW = glfwGetKey(app.window, GLFW_KEY_W);
    int keyS = glfwGetKey(app.window, GLFW_KEY_S);
    int keyUp = glfwGetKey(app.window, GLFW_KEY_UP);
    int keyDown = glfwGetKey(app.window, GLFW_KEY_DOWN);
    int keySpace = glfwGetKey(app.window, GLFW_KEY_SPACE);

    if (keyW == GLFW_PRESS) {
        app.control.throttleTarget += dt * 0.9f;
    }
    if (keyS == GLFW_PRESS) {
        app.control.throttleTarget -= dt * 1.2f;
    }
    if (keyW != GLFW_PRESS && keyS != GLFW_PRESS) {
        app.control.throttleTarget = std::max(0.0f, app.control.throttleTarget - dt * 0.25f);
    }

    app.control.throttleTarget = std::clamp(app.control.throttleTarget, 0.0f, 1.0f);
    app.control.throttle += (app.control.throttleTarget - app.control.throttle) * std::min(1.0f, dt * 8.0f);

    bool upNow = keyUp == GLFW_PRESS;
    bool downNow = keyDown == GLFW_PRESS;
    bool spaceNow = keySpace == GLFW_PRESS;
    int prevGear = app.control.gear;

    if (upNow && !app.keyUpPrev) {
        app.control.gear = std::min(app.control.gear + 1, 6);
    }
    if (downNow && !app.keyDownPrev) {
        app.control.gear = std::max(app.control.gear - 1, 0);
    }
    if (app.control.gear != prevGear) {
        app.engine.shiftTimer = 0.11f;
    }
    if (spaceNow && !app.keySpacePrev) {
        app.control.ignition = !app.control.ignition;
        app.control.starterLatch = 0.35f;
    }

    app.control.starter = spaceNow || app.control.starterLatch > 0.0f;
    app.control.starterLatch = std::max(0.0f, app.control.starterLatch - dt);
    app.engine.shiftTimer = std::max(0.0f, app.engine.shiftTimer - dt);

    app.keyUpPrev = upNow;
    app.keyDownPrev = downNow;
    app.keySpacePrev = spaceNow;
}

static void updateDynamicsFromPressure(VulkanApp& app, float blockDt) {
    const auto* cells = static_cast<const CellState*>(app.stateBuffer.mapped);

    constexpr float pistonArea = 0.0032f;
    constexpr float crankRadius = 0.043f;
    constexpr float gearboxInertia = 0.12f;
    constexpr float wheelInertia = 2.6f;
    constexpr float wheelRadius = 0.335f;
    constexpr float g = 9.81f;
    constexpr float airDensity = 1.20f;
    constexpr float cdA = 0.62f;
    constexpr float drivelineEff = 0.93f;

    float pressureTorque = 0.0f;
    float exTemp = 0.0f;

    float activeCylSum = 0.0f;
    for (uint32_t cyl = 0; cyl < kNumCyl; ++cyl) {
        float cylScale = app.phaseScale[cyl];
        if (cylScale <= 0.001f) {
            continue;
        }
        uint32_t base = cyl * kMaxCells;
        const CellState& chamber = cells[base + 2];
        const CellState& tail = cells[base + (app.solverCells - 1)];

        float p = pressureFromCell(chamber);
        float phase = (app.engine.crankDeg + app.phaseDeg[cyl]) * (kPi / 180.0f);
        float force = (p - kAmbientPressure) * pistonArea;
        pressureTorque += cylScale * force * crankRadius * std::sin(phase);
        exTemp += cylScale * temperatureFromCell(tail);
        activeCylSum += cylScale;
    }

    exTemp /= std::max(activeCylSum, 1.0f);

    float gear = app.engineGearRatio[static_cast<size_t>(app.control.gear)];
    float totalRatio = gear * app.engineFinalDrive;

    float idleTargetRpm = app.engineIdleRpm;
    float idleAssist = app.control.ignition
        ? std::clamp((idleTargetRpm - app.engine.rpm) / 1500.0f, 0.0f, 0.40f)
        : 0.0f;
    float throttleEff = std::max(app.control.throttle, idleAssist);
    app.engine.throttleEffective += (throttleEff - app.engine.throttleEffective) * std::min(1.0f, blockDt * 12.0f);
    throttleEff = app.engine.throttleEffective;

    float omegaE = std::max(app.engine.rpm, 0.0f) * (2.0f * kPi / 60.0f);
    float syncOmega = (totalRatio > 0.01f) ? (app.engine.wheelOmega * totalRatio) : 0.0f;
    float slip = omegaE - syncOmega;
    float slipRpm = std::abs(slip) * 60.0f / (2.0f * kPi);

    float clutchTarget = 0.0f;
    if (app.control.ignition && app.control.gear > 0) {
        float launchSlipTargetRpm = 850.0f + 2300.0f * throttleEff;
        float speedLock = std::clamp((app.engine.vehicleSpeedMps - 2.0f) / 10.0f, 0.0f, 1.0f);
        float slipControl = std::clamp((slipRpm - launchSlipTargetRpm) / 2200.0f, -1.0f, 1.0f);
        clutchTarget = std::clamp(0.24f + 0.30f * throttleEff + 0.25f * speedLock + 0.18f * slipControl, 0.12f, 1.0f);
        if (app.engine.rpm < 750.0f) clutchTarget = std::min(clutchTarget, 0.20f);
        if (app.engine.shiftTimer > 0.0f) clutchTarget = std::min(clutchTarget, 0.20f);
    }
    if (app.control.starter || app.control.gear == 0 || !app.control.ignition) {
        clutchTarget = 0.0f;
    }
    app.engine.clutch += (clutchTarget - app.engine.clutch) * std::min(1.0f, blockDt * 9.5f);

    float clutchCapacity = app.engine.clutch * (140.0f + 420.0f * throttleEff);
    float clutchTorque = 0.0f;
    if (totalRatio > 0.01f) {
        clutchTorque = std::clamp(slip * (5.5f + 3.0f * app.engine.clutch), -clutchCapacity, clutchCapacity);
    }

    float driveTorqueWheel = clutchTorque * totalRatio * drivelineEff;
    float speed = app.engine.wheelOmega * wheelRadius;
    float rollingForce = app.engine.drivelineLoadScale * (0.0135f * app.engine.vehicleMassKg * g + 11.0f * speed);
    float aeroForce = app.engine.drivelineLoadScale * (0.5f * airDensity * cdA * speed * speed);
    float dynoBrakeForce = app.engine.dynoBrakeNm / std::max(wheelRadius, 0.1f);
    float roadForce = rollingForce + aeroForce + dynoBrakeForce;
    float roadTorque = roadForce * wheelRadius;
    float wheelNetTorque = driveTorqueWheel - roadTorque;

    float vehicleRefInertia = app.engine.vehicleMassKg * wheelRadius * wheelRadius;
    float coupledWheelInertia = wheelInertia + vehicleRefInertia + gearboxInertia;

    float mapTargetKPa = 22.0f + 79.0f * std::pow(std::clamp(throttleEff, 0.0f, 1.0f), 0.62f);
    float pumpingVacKPa = std::clamp((app.engine.rpm / 12000.0f) * 26.0f * (1.0f - throttleEff), 0.0f, 26.0f);
    float loadFillKPa = std::clamp(std::abs(clutchTorque) / 500.0f * 18.0f, 0.0f, 18.0f);
    mapTargetKPa = std::clamp(mapTargetKPa - pumpingVacKPa + loadFillKPa, 18.0f, 100.0f);
    app.engine.manifoldKPa += (mapTargetKPa - app.engine.manifoldKPa) * std::min(1.0f, blockDt * (7.5f + 3.0f * throttleEff));
    app.engine.manifoldKPa = std::clamp(app.engine.manifoldKPa, 15.0f, 101.0f);

    float reflectedRoadTorque = (totalRatio > 0.01f) ? (roadTorque / totalRatio) : 0.0f;
    float loadTarget = (std::abs(clutchTorque) + reflectedRoadTorque) / 340.0f;
    app.engine.loadFactor += (std::clamp(loadTarget, 0.0f, 1.6f) - app.engine.loadFactor) * std::min(1.0f, blockDt * 8.0f);

    bool overrunFuelCut = app.control.gear > 0 && throttleEff < 0.07f && app.engine.rpm > 2200.0f;
    float lambdaTarget = overrunFuelCut ? 1.35f : (1.03f - 0.16f * throttleEff - 0.20f * app.engine.loadFactor);
    app.engine.lambda += (lambdaTarget - app.engine.lambda) * std::min(1.0f, blockDt * 10.0f);
    app.engine.lambda = std::clamp(app.engine.lambda, 0.78f, 1.50f);

    float chargeRatio = std::clamp(app.engine.manifoldKPa / 101.325f, 0.20f, 1.08f);
    float lambdaPower = std::clamp(1.05f - 0.55f * std::abs(app.engine.lambda - 0.92f), 0.58f, 1.08f);
    float maxCombTorque =
        (125.0f + 585.0f * std::exp(-std::pow((app.engine.rpm - 8800.0f) / 3900.0f, 2.0f)))
        * chargeRatio
        * lambdaPower
        * app.engineDisplacementScale;
    float combustionTorque = (app.control.ignition && !overrunFuelCut) ? throttleEff * maxCombTorque : 0.0f;
    float pressureAssistTorque = 0.030f * pressureTorque;
    float starterTorque = app.control.starter ? 120.0f * std::max(0.0f, 1.0f - app.engine.rpm / 1800.0f) : 0.0f;
    float antiStallTorque =
        (app.control.ignition && app.control.gear > 0) ? std::clamp((920.0f - app.engine.rpm) * 0.22f, 0.0f, 95.0f) : 0.0f;
    float frictionScale = std::clamp(0.62f + 0.48f * app.engineDisplacementScale, 0.45f, 1.45f);
    float frictionTorque = frictionScale * (26.0f + 0.020f * app.engine.rpm + 0.0000035f * app.engine.rpm * app.engine.rpm);
    float accessoryTorque = frictionScale * (9.0f + 16.0f * app.engine.drivelineLoadScale);

    float lockFromSlip = std::clamp(1.0f - std::abs(slip) / 55.0f, 0.0f, 1.0f);
    float speedCoupling = std::clamp(app.engine.vehicleSpeedMps / 6.0f, 0.0f, 1.0f);
    float clutchLock =
        (totalRatio > 0.01f) ? (app.engine.clutch * lockFromSlip * (0.35f + 0.65f * speedCoupling)) : 0.0f;
    float reflectedInertia = clutchLock * coupledWheelInertia * totalRatio * totalRatio * 0.00085f;
    float engineEqInertia = std::max(0.06f, app.engine.flywheelInertia + reflectedInertia);

    float engineNetTorque =
        combustionTorque + pressureAssistTorque + starterTorque + antiStallTorque
        - frictionTorque - accessoryTorque - clutchTorque;
    omegaE += (engineNetTorque / engineEqInertia) * blockDt;
    omegaE = std::max(0.0f, omegaE);

    app.engine.combustionSharpness = std::clamp(0.30f + 0.95f * app.engine.loadFactor + 0.6f * (1.02f - app.engine.lambda), 0.0f, 2.2f);

    if (app.engine.wheelOmega < 0.5f && wheelNetTorque < 0.0f) {
        wheelNetTorque = 0.0f;
    }
    app.engine.wheelOmega += (wheelNetTorque / coupledWheelInertia) * blockDt;
    app.engine.wheelOmega = std::max(0.0f, app.engine.wheelOmega);
    app.engine.vehicleSpeedMps = app.engine.wheelOmega * wheelRadius;

    app.engine.rpm = omegaE * (60.0f / (2.0f * kPi));
    if (!app.control.ignition && !app.control.starter) {
        app.engine.rpm = std::max(0.0f, app.engine.rpm - blockDt * 600.0f);
    }
    app.engine.rpm = std::clamp(app.engine.rpm, 0.0f, app.engineRedlineRpm + 500.0f);
    app.engine.crankDeg = wrap720(app.engine.crankDeg + app.engine.rpm * 6.0f * blockDt);
    app.engine.torqueNm = combustionTorque + pressureAssistTorque - frictionTorque - accessoryTorque;
    app.engine.wheelDriveTorqueNm = driveTorqueWheel;
    app.engine.engineLoadTorqueNm = clutchTorque + reflectedRoadTorque;
    bool thermalActive = app.control.ignition || app.control.starter || app.engine.rpm > 350.0f;
    float tempTarget = thermalActive ? exTemp : kAmbientTemp;
    float tempRate = thermalActive ? 8.0f : 3.5f;
    app.engine.exhaustTemp += (tempTarget - app.engine.exhaustTemp) * std::min(1.0f, blockDt * tempRate);
    app.engine.exhaustTemp = std::clamp(app.engine.exhaustTemp, kAmbientTemp, 2400.0f);
}

static void pushWaveform(VulkanApp& app, const float* data, size_t count) {
    if (app.waveform.empty()) return;
    for (size_t i = 0; i < count; ++i) {
        app.waveform[app.waveformHead] = data[i];
        app.waveformHead = (app.waveformHead + 1) % app.waveform.size();
    }
}

static void runPhysicsBlock(VulkanApp& app, uint32_t samples) {
    EnginePush push{};
    uint32_t substeps = app.highResolutionSolver ? 6u : kSubstepsPerSample;
    push.dt = 1.0f / (static_cast<float>(kAudioSampleRate) * static_cast<float>(substeps));
    constexpr float kPipeLength = 2.688f;
    push.dx = kPipeLength / static_cast<float>(app.solverCells);
    push.gammaGas = 1.36f;
    push.ambientPressure = kAmbientPressure;
    push.ambientTemp = kAmbientTemp;
    float loadCombustionGain = 0.48f + 0.82f * app.engine.loadFactor;
    push.throttle = std::clamp(app.engine.throttleEffective * loadCombustionGain, 0.0f, 1.25f);
    float spinRpm = std::max(0.0f, app.engine.rpm);
    push.rpm = spinRpm;
    push.crankDeg = app.engine.crankDeg;
    push.friction = 0.013f;
    push.heatTransfer = 0.34f;
    push.wallTemp = 510.0f + app.engine.throttleEffective * 130.0f + app.engine.loadFactor * 130.0f;
    push.reflection = -0.62f;
    push.intakeArea = app.engineIntakeArea;
    push.exhaustArea = app.engineExhaustArea;
    float lambdaEnrichment = std::clamp(1.06f - app.engine.lambda, -0.22f, 0.25f);
    push.fuelEnergy = app.engineBaseFuelEnergy * (1.0f + 0.75f * app.engine.loadFactor + 0.55f * lambdaEnrichment);
    if (!app.control.ignition) {
        push.fuelEnergy = 0.0f;
    }
    push.reserved = app.control.ignition ? 1.0f : 0.0f;
    push.steps = samples * substeps;
    push.sampleStride = substeps;
    push.sampleCount = samples;
    push.frameIndex = app.frameIndex;
    push.activeCells = app.solverCells;
    push.pcPad0 = 0u;
    push.pcPad1 = 0u;
    push.pcPad2 = 0u;

    vkCheck(vkWaitForFences(app.device, 1, &app.computeFence, VK_TRUE, UINT64_MAX), "vkWaitForFences(compute)");
    vkCheck(vkResetFences(app.device, 1, &app.computeFence), "vkResetFences(compute)");

    vkCheck(vkResetCommandBuffer(app.computeCmd, 0), "vkResetCommandBuffer(compute)");

    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkCheck(vkBeginCommandBuffer(app.computeCmd, &bi), "vkBeginCommandBuffer(compute)");

    vkCmdBindPipeline(app.computeCmd, VK_PIPELINE_BIND_POINT_COMPUTE, app.computePipeline);
    vkCmdBindDescriptorSets(
        app.computeCmd,
        VK_PIPELINE_BIND_POINT_COMPUTE,
        app.computePipelineLayout,
        0,
        1,
        &app.computeDescriptorSet,
        0,
        nullptr
    );
    vkCmdPushConstants(
        app.computeCmd,
        app.computePipelineLayout,
        VK_SHADER_STAGE_COMPUTE_BIT,
        0,
        sizeof(EnginePush),
        &push
    );

    vkCmdDispatch(app.computeCmd, 1, kNumCyl, 1);

    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(
        app.computeCmd,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_HOST_BIT,
        0,
        1,
        &mb,
        0,
        nullptr,
        0,
        nullptr
    );

    vkCheck(vkEndCommandBuffer(app.computeCmd), "vkEndCommandBuffer(compute)");

    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &app.computeCmd;
    vkCheck(vkQueueSubmit(app.computeQueue, 1, &si, app.computeFence), "vkQueueSubmit(compute)");
    vkCheck(vkWaitForFences(app.device, 1, &app.computeFence, VK_TRUE, UINT64_MAX), "vkWaitForFences(compute done)");

    const float* outlet = static_cast<const float*>(app.outletBuffer.mapped);
    float peak = 0.0f;
    float crankDeg = app.engine.crankDeg;
    float crankStep = std::max(0.0f, app.engine.rpm) * 6.0f / static_cast<float>(kAudioSampleRate);
    float soundSpeed = std::sqrt(std::max(1.32f * 287.0f * app.engine.exhaustTemp, 10000.0f));
    const auto& presets = materialPresets();
    int matIndex = std::clamp(app.exhaustMaterialIndex, 0, static_cast<int>(presets.size()) - 1);
    const MaterialPreset& mat = presets[static_cast<size_t>(matIndex)];

    float tailpipeLength = std::clamp(app.tailpipeLengthM, 0.35f, 2.40f);
    float primaryLength = std::clamp(tailpipeLength * 0.62f, 0.24f, 1.28f);
    float collectorLength = std::max(0.18f, tailpipeLength - primaryLength);
    float intakeLength = std::clamp(0.30f + 0.56f * tailpipeLength, 0.24f, 1.80f);
    float intakeCollectorLength = std::clamp(0.22f + 0.38f * tailpipeLength, 0.18f, 1.20f);
    float effectiveLength = std::max(0.25f, tailpipeLength + 0.35f * std::clamp(app.tailpipeRadiusM, 0.010f, 0.060f));
    float loadAcousticGain = 0.56f + 1.08f * app.engine.loadFactor;
    float prrGain = 0.65f + 0.55f * app.engine.combustionSharpness;
    float manifoldNorm = std::clamp(app.engine.manifoldKPa / 101.325f, 0.20f, 1.0f);
    float rpmNorm = std::clamp(app.engine.rpm / 12000.0f, 0.0f, 1.0f);
    bool overrun = app.engine.lambda > 1.24f;

    float thermalCutoff = 11500.0f / (1.0f + 1.3f * tailpipeLength * mat.lossScale);
    float sourceCutoff = 12500.0f / (1.0f + 1.1f * tailpipeLength * mat.lossScale);
    float thermalAlpha = 1.0f - std::exp(-2.0f * kPi * std::clamp(thermalCutoff, 40.0f, 18000.0f) / static_cast<float>(kAudioSampleRate));
    float sourceAlpha = 1.0f - std::exp(-2.0f * kPi * std::clamp(sourceCutoff, 40.0f, 18000.0f) / static_cast<float>(kAudioSampleRate));
    float boomHpCutoff = (190.0f / (1.0f + 0.65f * tailpipeLength)) * mat.boomHpScale;

    float halfFund = mat.modeFreqScale * soundSpeed / (2.0f * effectiveLength);
    float honkTarget = mat.honkTargetHz + app.honkFreqTrimHz;
    if (std::string_view(mat.key) == "pvc" && tailpipeLength > 0.95f) {
        honkTarget = 500.0f + app.honkFreqTrimHz;
    }
    float bestMode = halfFund;
    float bestDist = std::fabs(bestMode - honkTarget);
    for (int m = 2; m < 14; ++m) {
        float f = static_cast<float>(m) * halfFund;
        if (f >= static_cast<float>(kAudioSampleRate) * 0.45f) break;
        float d = std::fabs(f - honkTarget);
        if (d < bestDist) {
            bestDist = d;
            bestMode = f;
        }
    }

    float honkFreq = std::clamp(0.70f * honkTarget + 0.30f * bestMode, 80.0f, 9000.0f);
    float honkQ = std::max(1.0f, mat.honkQ * (0.85f + 0.30f * app.engine.loadFactor));
    float honkGain = std::max(0.0f, mat.honkGain * app.honkGainTrim)
                   * std::exp(-0.016f * mat.lossScale * tailpipeLength * std::sqrt(std::max(bestMode, 20.0f)));
    float shellGain = mat.shellGain * (0.85f + 0.45f * app.engine.loadFactor);
    float modalGainScale = mat.modalGainScale * (0.30f + 0.40f * app.engine.loadFactor);
    float drive = 0.28f * app.audioGain * (0.94f + 0.12f * app.engine.loadFactor);
    float combustionGate = app.control.ignition ? std::clamp((spinRpm - 180.0f) / 950.0f, 0.0f, 1.0f) : 0.0f;
    float flowGate = std::clamp(spinRpm / 450.0f, 0.0f, 1.0f);
    float gateTarget = std::clamp(
        0.88f * combustionGate
        + 0.22f * flowGate
        + (app.control.starter ? 0.18f : 0.0f),
        0.0f,
        1.0f
    );

    float intakeFund = std::clamp(soundSpeed / (4.0f * intakeLength), 110.0f, 1400.0f);
    float intakeModeQ = 3.4f + 1.8f * rpmNorm;

    for (uint32_t s = 0; s < samples; ++s) {
        float bankL = 0.0f;
        float bankR = 0.0f;
        float intakeL = 0.0f;
        float intakeR = 0.0f;
        float valveTick = 0.0f;

        for (uint32_t c = 0; c < kNumCyl; ++c) {
            if (app.phaseScale[c] < 0.01f) {
                uint32_t w = app.cylDelayWrite[c];
                app.cylDelay[c][w] = 0.0f;
                app.cylDelayWrite[c] = (w + 1) % kCylDelaySamples;
                uint32_t iw = app.intakeDelayWrite[c];
                app.intakeDelay[c][iw] = 0.0f;
                app.intakeDelayWrite[c] = (iw + 1) % kCylDelaySamples;
                continue;
            }

            uint32_t base = (s * kNumCyl + c) * kOutletChannels;
            float pExNormTarget = std::clamp((outlet[base + 0] - kAmbientPressure) / kAmbientPressure, -0.25f, 0.25f);
            float pInNormTarget = std::clamp((outlet[base + 1] - kAmbientPressure) / kAmbientPressure, -0.25f, 0.25f);
            float pCylNormTarget = std::clamp((outlet[base + 2] - kAmbientPressure) / kAmbientPressure, -0.35f, 0.35f);
            float pExPrev = app.prevOutletNorm[c];
            float pInPrev = app.prevIntakeNorm[c];
            float pCylPrev = app.prevChamberNorm[c];
            float pExNorm = pExPrev + 0.42f * (pExNormTarget - pExPrev);
            float pInNorm = pInPrev + 0.38f * (pInNormTarget - pInPrev);
            float pCylNorm = pCylPrev + 0.36f * (pCylNormTarget - pCylPrev);
            float hpEx = std::clamp(pExNorm - pExPrev, -0.14f, 0.14f);
            float hpIn = std::clamp(pInNorm - pInPrev, -0.14f, 0.14f);
            app.prevOutletNorm[c] = pExNorm;
            app.prevIntakeNorm[c] = pInNorm;
            app.prevChamberNorm[c] = pCylNorm;

            float cylAngle = wrap720(crankDeg + app.phaseDeg[c]);
            float exhLift = valveLift720(cylAngle, 120.0f, 400.0f);
            float intLift = valveLift720(cylAngle, 320.0f, 580.0f);
            float dExh = exhLift - app.prevExhLift[c];
            float dInt = intLift - app.prevIntLift[c];
            app.prevExhLift[c] = exhLift;
            app.prevIntLift[c] = intLift;
            valveTick += std::fabs(dExh) + 0.75f * std::fabs(dInt);

            // Cycle-to-cycle imperfection from physical states:
            // residual-gas carryover, wall temperature, and flow-driven burn lag.
            float residualTarget = std::clamp(
                0.08f
                + 0.55f * exhLift
                + 0.18f * std::max(0.0f, pExNorm - pInNorm)
                + 0.12f * app.engine.loadFactor
                - 0.28f * intLift,
                0.02f,
                0.95f
            );
            app.cylResidualGas[c] += (residualTarget - app.cylResidualGas[c]) * 0.025f;

            float wallTargetK = 520.0f + 360.0f * app.engine.loadFactor + 65.0f * std::fabs(pExNorm);
            app.cylWallTempK[c] += (wallTargetK - app.cylWallTempK[c]) * 0.0025f;

            float burnLagTargetDeg = std::clamp(
                2.0f
                + 10.0f * app.cylResidualGas[c]
                + 3.5f * std::max(0.0f, app.engine.lambda - 1.0f)
                + 1.4f * std::fabs(hpIn)
                + 0.0010f * app.engine.rpm
                - 3.0f * app.engine.loadFactor,
                -4.0f,
                18.0f
            );
            app.cylCombustLagDeg[c] += (burnLagTargetDeg - app.cylCombustLagDeg[c]) * 0.035f;

            float flowDrive = std::clamp(3.0f * hpIn + 2.1f * hpEx + 0.24f * std::sin((cylAngle + 24.0f * c) * (kPi / 180.0f)), -1.5f, 1.5f);
            app.cylCycleMod[c] += (flowDrive - app.cylCycleMod[c]) * 0.08f;

            float cfdPulse =
                hpEx * (8.4f + 3.8f * loadAcousticGain) * app.cylFlowBias[c]
                + pExNorm * (2.3f + 1.3f * manifoldNorm) * (0.15f + 0.85f * flowGate);
            float cfdEnergy = std::fabs(hpEx) + 0.5f * std::fabs(pExNorm);

            float sparkCenter = 360.0f + app.cylCombustLagDeg[c] * app.cylValveBias[c];
            float flameSigma = 4.0f + 6.5f * app.cylResidualGas[c] + 1.6f * std::max(0.0f, app.engine.lambda - 1.0f);
            float sparkDistance = shortest720Distance(cylAngle, sparkCenter);
            float sparkPulse = std::exp(-0.5f * (sparkDistance * sparkDistance) / (flameSigma * flameSigma));

            float thermalEff = std::clamp(1.0f - 0.00075f * std::max(0.0f, app.cylWallTempK[c] - 820.0f), 0.72f, 1.02f);
            float residualEff = std::clamp(1.0f - 0.55f * app.cylResidualGas[c], 0.42f, 1.0f);
            float cylTrim = app.cylFuelTrim[c] * app.cylInjectorBias[c] * (1.0f + 0.10f * app.cylCycleMod[c]);
            float sparkBlend = std::clamp(0.44f + (0.020f - cfdEnergy) * 28.0f, 0.12f, 1.0f);
            float combustionSource = sparkPulse
                                   * prrGain
                                   * (0.10f + 0.34f * manifoldNorm + 0.24f * app.engine.loadFactor)
                                   * sparkBlend
                                   * cylTrim
                                   * thermalEff
                                   * residualEff
                                   * combustionGate;

            float valveRelease = std::max(dExh, 0.0f) * std::clamp((pCylNorm - pExNorm) * 22.0f + 0.10f, 0.0f, 2.8f);
            float blowdownDistance = shortest720Distance(cylAngle, 136.0f);
            float blowdownPulse = std::exp(-0.5f * (blowdownDistance * blowdownDistance) / (5.2f * 5.2f));
            float blowdownSource = (blowdownPulse * 0.70f + valveRelease * 1.35f)
                                 * (0.04f + 0.30f * manifoldNorm + 0.42f * app.engine.loadFactor)
                                 * cylTrim
                                 * app.cylValveBias[c]
                                 * (0.15f + 0.85f * flowGate);

            if (overrun) {
                combustionSource *= 0.03f;
                blowdownSource *= 0.42f;
            }

            float source = cfdPulse + combustionSource + blowdownSource;

            float lengthJitter = (static_cast<float>(c % 5) - 2.0f) * 0.024f;
            float effLength = primaryLength + lengthJitter;
            uint32_t delay = static_cast<uint32_t>(std::clamp(
                effLength / std::max(soundSpeed, 250.0f) * static_cast<float>(kAudioSampleRate),
                8.0f,
                static_cast<float>(kCylDelaySamples - 2)
            ));
            uint32_t w = app.cylDelayWrite[c];
            app.cylDelay[c][w] = source;
            uint32_t r = (w + kCylDelaySamples - delay) % kCylDelaySamples;
            float delayed = app.cylDelay[c][r];
            app.cylDelayWrite[c] = (w + 1) % kCylDelaySamples;

            float intakeGasp = hpIn * (3.8f + 2.0f * rpmNorm) + pInNorm * (1.4f + 0.8f * manifoldNorm);
            float intakeGate = std::max(dInt, 0.0f) * std::clamp((pInNorm - pCylNorm) * 14.0f + 0.10f, 0.0f, 2.0f);
            float intakeSource = (intakeGasp + intakeGate * (0.08f + 0.20f * rpmNorm)) * app.cylFlowBias[c];

            float intakeLenJitter = (static_cast<float>((c + 2u) % 5u) - 2.0f) * 0.020f;
            float intakeEffLength = std::max(0.20f, intakeLength + intakeLenJitter);
            uint32_t intakeDelay = static_cast<uint32_t>(std::clamp(
                intakeEffLength / std::max(soundSpeed, 250.0f) * static_cast<float>(kAudioSampleRate),
                6.0f,
                static_cast<float>(kCylDelaySamples - 2)
            ));
            uint32_t iw = app.intakeDelayWrite[c];
            app.intakeDelay[c][iw] = intakeSource;
            uint32_t ir = (iw + kCylDelaySamples - intakeDelay) % kCylDelaySamples;
            float intakeDelayed = app.intakeDelay[c][ir];
            app.intakeDelayWrite[c] = (iw + 1) % kCylDelaySamples;

            if (c < 5) {
                bankL += delayed;
                intakeL += intakeDelayed;
            } else {
                bankR += delayed;
                intakeR += intakeDelayed;
            }
        }

        float bankMix = 0.58f * bankL + 0.58f * bankR + 0.17f * (bankL - bankR);
        float intakeMix = 0.60f * intakeL + 0.60f * intakeR - 0.15f * (intakeL - intakeR);

        uint32_t collectorDelay = static_cast<uint32_t>(std::clamp(
            collectorLength / std::max(soundSpeed, 250.0f) * static_cast<float>(kAudioSampleRate),
            10.0f,
            static_cast<float>(kCollectorDelaySamples - 4)
        ));
        uint32_t cw = app.collectorDelayWrite;
        uint32_t cr = (cw + kCollectorDelaySamples - collectorDelay) % kCollectorDelaySamples;
        float reflected = app.collectorDelay[cr];
        float reflectionBase = std::clamp(
            (-0.62f + 0.20f * manifoldNorm + 0.11f * app.engine.loadFactor) * mat.reflectScale,
            -0.96f,
            0.08f
        );
        float reflectionDyn = 1.0f - 0.28f * std::tanh(std::fabs(bankMix) * 2.4f);
        app.reflectLP += 0.14f * (reflected - app.reflectLP);
        float reflectedLow = app.reflectLP;
        float reflectedHigh = reflected - reflectedLow;
        float reflectedMix = reflectedLow * (reflectionBase * reflectionDyn)
                          + reflectedHigh * (0.20f * reflectionBase * reflectionDyn);
        float scattering = 0.13f * std::tanh(bankMix * 1.8f) * (0.28f + 0.75f * app.engine.loadFactor);
        float collectorOut = bankMix + reflectedMix + scattering;
        app.collectorDelay[cw] = collectorOut;
        app.collectorDelayWrite = (cw + 1) % kCollectorDelaySamples;

        uint32_t intakeCollectorDelay = static_cast<uint32_t>(std::clamp(
            intakeCollectorLength / std::max(soundSpeed, 250.0f) * static_cast<float>(kAudioSampleRate),
            8.0f,
            static_cast<float>(kCollectorDelaySamples - 4)
        ));
        uint32_t icw = app.intakeCollectorDelayWrite;
        uint32_t icr = (icw + kCollectorDelaySamples - intakeCollectorDelay) % kCollectorDelaySamples;
        float intakeReflected = app.intakeCollectorDelay[icr];
        app.intakeReflectLP += 0.18f * (intakeReflected - app.intakeReflectLP);
        float intakeRefLow = app.intakeReflectLP;
        float intakeRefHigh = intakeReflected - intakeRefLow;
        float intakeCollectorOut = intakeMix + 0.36f * intakeRefLow + 0.08f * intakeRefHigh;
        app.intakeCollectorDelay[icw] = intakeCollectorOut;
        app.intakeCollectorDelayWrite = (icw + 1) % kCollectorDelaySamples;

        app.dcState += 0.0016f * (collectorOut - app.dcState);
        float acoustic = collectorOut - app.dcState;

        app.tailSourceLP += sourceAlpha * (acoustic - app.tailSourceLP);
        app.tailThermalLP += thermalAlpha * (app.tailSourceLP - app.tailThermalLP);
        float thermalAcoustic = app.tailThermalLP;

        float radiation = collectorOut - 0.90f * app.tailRadiationPrev;
        app.tailRadiationPrev = collectorOut;

        float modalExcite = 0.74f * thermalAcoustic + 0.24f * acoustic + 0.33f * reflectedLow;
        float modalOut = 0.0f;
        uint32_t modeCount = 5u;
        for (uint32_t m = 0; m < modeCount; ++m) {
            float harmonic = static_cast<float>(m + 1);
            float fn = std::clamp(harmonic * halfFund, 65.0f, static_cast<float>(kAudioSampleRate) * 0.45f);
            float q = ((8.2f + 1.2f * static_cast<float>(m))
                     / (1.0f + 0.34f * mat.lossScale * tailpipeLength * harmonic))
                    * mat.modalQScale * (0.74f + 0.18f * app.engine.loadFactor);
            float lowTrim = fn / (fn + 980.0f);
            float viscothermalDamp = std::exp(-0.031f * mat.lossScale * tailpipeLength * std::sqrt(fn));
            float gain = modalGainScale * std::pow(harmonic, -1.0f) * lowTrim * viscothermalDamp;
            float mode = resonatorStep(modalExcite, fn, std::max(q, 1.6f), app.tailModeY1[m], app.tailModeY2[m]);
            modalOut += mode * gain;
        }
        for (uint32_t m = modeCount; m < kTailModeCount; ++m) {
            app.tailModeY1[m] *= 0.96f;
            app.tailModeY2[m] *= 0.96f;
        }

        float shellOut = resonatorStep(
            radiation,
            mat.shellFreqHz,
            std::max(1.2f, mat.shellQ * 0.85f),
            app.tailShellY1,
            app.tailShellY2
        ) * (0.45f * shellGain);
        float honkOut = resonatorStep(
            0.75f * modalExcite + 0.52f * radiation,
            honkFreq,
            honkQ,
            app.tailHonkY1,
            app.tailHonkY2
        ) * (0.72f * honkGain);
        float tubeOut = 0.58f * thermalAcoustic + 0.28f * radiation + 0.50f * modalOut + shellOut + honkOut;
        tubeOut = onePoleHP(tubeOut, boomHpCutoff, app.boomHpX1, app.boomHpY1);

        float intakeMode = resonatorStep(intakeCollectorOut, intakeFund, intakeModeQ, app.intakeModeY1, app.intakeModeY2);
        float intakeShell = resonatorStep(
            intakeCollectorOut,
            std::clamp(intakeFund * 2.8f, 220.0f, 4500.0f),
            std::max(2.0f, intakeModeQ * 1.2f),
            app.intakeShellY1,
            app.intakeShellY2
        );
        float intakePath = 0.66f * intakeCollectorOut + 0.42f * intakeMode + 0.20f * intakeShell;

        float loadTone = std::clamp(0.18f + 0.82f * app.engine.loadFactor, 0.12f, 1.45f);
        float directPath = 0.88f * acoustic + 0.56f * radiation + 0.24f * bankMix;
        float resonantPath = (0.36f * modalOut + 0.18f * honkOut + 0.10f * shellOut + 0.12f * tubeOut) * (0.2f + 0.8f * flowGate);
        float intakeMixGain = (0.22f + 0.16f * (1.0f - app.engine.loadFactor)) * flowGate;
        float valveNoise = valveTick
                         * (0.002f + 0.014f * rpmNorm)
                         * std::tanh(4.0f * (acoustic - 0.4f * intakeCollectorOut))
                         * flowGate;

        float raw = (0.96f + 0.22f * loadTone) * directPath
                  + (0.30f + 0.12f * loadTone) * resonantPath
                  + intakeMixGain * intakePath
                  + valveNoise;
        float sample = std::tanh(raw * drive);
        float gateRate = (gateTarget > app.audioGate) ? 0.010f : 0.0025f;
        app.audioGate += (gateTarget - app.audioGate) * gateRate;
        sample *= app.audioGate;
        app.monoScratch[s] = sample;
        peak = std::max(peak, std::abs(sample));
        crankDeg = wrap720(crankDeg + crankStep);
    }

    app.audioRing.write(app.monoScratch.data(), samples);
    pushWaveform(app, app.monoScratch.data(), samples);
    app.audioMeter += (peak - app.audioMeter) * 0.16f;

    float blockDt = static_cast<float>(samples) / static_cast<float>(kAudioSampleRate);
    updateDynamicsFromPressure(app, blockDt);
}

static void renderGauge(const VulkanApp& app) {
    ImGui::TextUnformatted("RPM Gauge");
    ImVec2 avail = ImGui::GetContentRegionAvail();
    ImVec2 size{std::min(avail.x, 420.0f), 240.0f};
    if (size.x < 200.0f) size.x = 200.0f;

    ImVec2 cursor = ImGui::GetCursorScreenPos();
    ImGui::InvisibleButton("rpm_gauge", size);
    ImDrawList* draw = ImGui::GetWindowDrawList();

    ImVec2 center{cursor.x + size.x * 0.5f, cursor.y + size.y * 0.85f};
    float r = size.y * 0.72f;
    float start = kPi * 0.80f;
    float end = kPi * 2.20f;

    draw->AddCircleFilled(center, r + 18.0f, IM_COL32(255, 80, 40, 20), 128);
    draw->AddCircleFilled(center, r + 8.0f, IM_COL32(255, 140, 80, 24), 128);

    draw->PathArcTo(center, r, start, end, 96);
    draw->PathStroke(IM_COL32(65, 65, 70, 255), false, 18.0f);

    float rpmNorm = std::clamp(app.engine.rpm / std::max(1000.0f, app.engineRedlineRpm), 0.0f, 1.0f);
    ImU32 rpmColor = IM_COL32(
        static_cast<int>(80 + rpmNorm * 175.0f),
        static_cast<int>(120 + (1.0f - rpmNorm) * 80.0f),
        static_cast<int>(220 - rpmNorm * 140.0f),
        255
    );

    draw->PathArcTo(center, r, start, start + (end - start) * rpmNorm, 96);
    draw->PathStroke(rpmColor, false, 14.0f);

    for (int i = 0; i <= 12; ++i) {
        float t = static_cast<float>(i) / 12.0f;
        float a = start + (end - start) * t;
        ImVec2 p0{center.x + std::cos(a) * (r - 14.0f), center.y + std::sin(a) * (r - 14.0f)};
        ImVec2 p1{center.x + std::cos(a) * (r + 10.0f), center.y + std::sin(a) * (r + 10.0f)};
        draw->AddLine(p0, p1, IM_COL32(230, 230, 240, 180), 2.0f);
    }

    float needleA = start + (end - start) * rpmNorm;
    ImVec2 n{center.x + std::cos(needleA) * (r - 28.0f), center.y + std::sin(needleA) * (r - 28.0f)};
    draw->AddLine(center, n, IM_COL32(255, 70, 60, 255), 4.0f);
    draw->AddCircleFilled(center, 8.0f, IM_COL32(250, 250, 250, 255), 24);

    char rpmText[64];
    std::snprintf(rpmText, sizeof(rpmText), "%.0f RPM", app.engine.rpm);
    ImVec2 textSize = ImGui::CalcTextSize(rpmText);
    draw->AddText(
        ImVec2(center.x - textSize.x * 0.5f, center.y - r * 0.35f),
        IM_COL32(255, 210, 180, 255),
        rpmText
    );
}

static void renderDashboard(VulkanApp& app) {
    ImGui::SetNextWindowSize(ImVec2(1080.0f, 760.0f), ImGuiCond_FirstUseEver);
    ImGui::Begin("Engine Performance Dashboard");

    ImGui::Text("Controls: W/S Throttle | Up/Down Shift | Space Ignition/Starter");
    const auto& ePresets = enginePresets();
    std::array<const char*, 4> engineLabels{};
    for (size_t i = 0; i < ePresets.size(); ++i) {
        engineLabels[i] = ePresets[i].label;
    }
    int presetIndex = std::clamp(app.enginePresetIndex, 0, static_cast<int>(ePresets.size()) - 1);
    if (ImGui::Combo("Engine Preset", &presetIndex, engineLabels.data(), static_cast<int>(engineLabels.size()))) {
        applyEnginePreset(app, presetIndex, false);
        resetSolverState(app, app.solverCells);
    }
    const EnginePreset& activePreset = ePresets[static_cast<size_t>(app.enginePresetIndex)];
    ImGui::Text("Active Cylinders: %u | Idle: %.0f RPM | Redline: %.0f RPM", activePreset.activeCylinders, app.engineIdleRpm, app.engineRedlineRpm);

    bool highRes = app.highResolutionSolver;
    if (ImGui::Checkbox("High Resolution Solver / Mesh (256 cells)", &highRes)) {
        app.highResolutionSolver = highRes;
        resetSolverState(app, highRes ? kHighResCells : kLowResCells);
    }
    ImGui::SameLine();
    ImGui::Text("Active Cells: %u", app.solverCells);
    ImGui::Separator();

    const char* gearLabel = (app.control.gear == 0) ? "N" : "";
    if (app.control.gear == 0) {
        ImGui::Text("Gear: %s", gearLabel);
    } else {
        ImGui::Text("Gear: %d", app.control.gear);
    }
    ImGui::SameLine();
    ImGui::Text("Throttle: %3.0f%%", app.control.throttle * 100.0f);
    ImGui::SameLine();
    ImGui::Text("Ignition: %s", app.control.ignition ? "ON" : "OFF");
    ImGui::SameLine();
    ImGui::Text("Torque: %.1f Nm", app.engine.torqueNm);
    ImGui::Text("Effective Throttle: %3.0f%%", app.engine.throttleEffective * 100.0f);
    ImGui::SameLine();
    ImGui::Text("Clutch: %3.0f%%", app.engine.clutch * 100.0f);
    ImGui::SameLine();
    ImGui::Text("Speed: %.1f km/h", app.engine.vehicleSpeedMps * 3.6f);
    ImGui::Text("Wheel Drive Torque: %.1f Nm", app.engine.wheelDriveTorqueNm);
    ImGui::SameLine();
    ImGui::Text("Engine Load Torque: %.1f Nm", app.engine.engineLoadTorqueNm);
    ImGui::Text("Load Factor: %.2f", app.engine.loadFactor);
    ImGui::SameLine();
    ImGui::Text("MAP: %.1f kPa", app.engine.manifoldKPa);
    ImGui::SameLine();
    ImGui::Text("Lambda: %.2f", app.engine.lambda);
    ImGui::Text("Combustion Sharpness: %.2f", app.engine.combustionSharpness);
    ImGui::SliderFloat("Flywheel Inertia (kg*m^2)", &app.engine.flywheelInertia, 0.08f, 0.55f, "%.3f");
    ImGui::SliderFloat("Load Scale", &app.engine.drivelineLoadScale, 0.5f, 2.2f, "%.2f");
    ImGui::SliderFloat("Dyno Brake (Nm)", &app.engine.dynoBrakeNm, 0.0f, 420.0f, "%.1f");
    ImGui::SliderFloat("Vehicle Mass (kg)", &app.engine.vehicleMassKg, 900.0f, 2200.0f, "%.0f");
    ImGui::SliderFloat("Audio Gain", &app.audioGain, 6.0f, 48.0f, "%.1f");
    ImGui::SameLine();
    ImGui::ProgressBar(std::clamp(app.audioMeter, 0.0f, 1.0f), ImVec2(120, 0), "Level");
    const auto& mats = materialPresets();
    std::array<const char*, 4> materialLabels{};
    for (size_t i = 0; i < mats.size(); ++i) {
        materialLabels[i] = mats[i].label;
    }
    app.exhaustMaterialIndex = std::clamp(app.exhaustMaterialIndex, 0, static_cast<int>(mats.size()) - 1);
    ImGui::Combo("Exhaust Material", &app.exhaustMaterialIndex, materialLabels.data(), static_cast<int>(materialLabels.size()));
    ImGui::SliderFloat("Tailpipe Length (m)", &app.tailpipeLengthM, 0.35f, 2.40f, "%.2f");
    ImGui::SliderFloat("Tailpipe Radius (m)", &app.tailpipeRadiusM, 0.010f, 0.060f, "%.3f");
    ImGui::SliderFloat("Honk Freq Trim (Hz)", &app.honkFreqTrimHz, -220.0f, 220.0f, "%.0f");
    ImGui::SliderFloat("Honk Gain Trim", &app.honkGainTrim, 0.20f, 2.40f, "%.2f");
    if (ImGui::Button("Reset Acoustic States")) {
        resetSolverState(app, app.solverCells);
    }

    float soundSpeed = std::sqrt(std::max(1.32f * 287.0f * app.engine.exhaustTemp, 10000.0f));
    float effectiveLength = std::max(0.25f, app.tailpipeLengthM + 0.35f * std::clamp(app.tailpipeRadiusM, 0.010f, 0.060f));
    float halfFund = mats[static_cast<size_t>(app.exhaustMaterialIndex)].modeFreqScale * soundSpeed / (2.0f * effectiveLength);
    ImGui::Text("Predicted Half-Wave Resonance: %.0f Hz", halfFund);

    renderGauge(app);

    std::vector<float> ordered(app.waveform.size());
    for (size_t i = 0; i < app.waveform.size(); ++i) {
        ordered[i] = app.waveform[(app.waveformHead + i) % app.waveform.size()];
    }

    if (ImPlot::BeginPlot("Tailpipe Waveform", ImVec2(-1, 220))) {
        ImPlot::SetupAxes(nullptr, nullptr, ImPlotAxisFlags_NoTickLabels, ImPlotAxisFlags_AutoFit);
        ImPlot::SetNextLineStyle(ImVec4(0.95f, 0.35f, 0.15f, 1.0f), 1.6f);
        ImPlot::PlotLine("Pressure Pulse", ordered.data(), static_cast<int>(ordered.size()));
        ImPlot::EndPlot();
    }

    float tempNorm = std::clamp((app.engine.exhaustTemp - 450.0f) / 700.0f, 0.0f, 1.0f);
    ImVec4 c{
        0.2f + tempNorm * 0.8f,
        0.7f - tempNorm * 0.55f,
        0.2f,
        1.0f
    };
    ImGui::TextUnformatted("Thermal Monitor");
    ImGui::PushStyleColor(ImGuiCol_PlotHistogram, c);
    ImGui::ProgressBar(tempNorm, ImVec2(-1, 28), "");
    ImGui::PopStyleColor();
    ImGui::Text("Exhaust Gas Temp: %.1f K", app.engine.exhaustTemp);

    ImGui::End();
}

static void renderFrame(VulkanApp& app) {
    SyncObjects& sync = app.sync[app.frameIndex];

    vkCheck(vkWaitForFences(app.device, 1, &sync.inFlight, VK_TRUE, UINT64_MAX), "vkWaitForFences(render)");
    vkCheck(vkResetFences(app.device, 1, &sync.inFlight), "vkResetFences(render)");

    uint32_t imageIndex = 0;
    VkResult acq = vkAcquireNextImageKHR(
        app.device,
        app.swapchain,
        UINT64_MAX,
        sync.imageAvailable,
        VK_NULL_HANDLE,
        &imageIndex
    );

    if (acq == VK_ERROR_OUT_OF_DATE_KHR) {
        recreateSwapchain(app);
        return;
    }
    if (acq != VK_SUCCESS && acq != VK_SUBOPTIMAL_KHR) {
        throw std::runtime_error("vkAcquireNextImageKHR failed");
    }

    VkCommandBuffer cmd = app.graphicsCmd[app.frameIndex];
    vkCheck(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer(render)");

    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vkCheck(vkBeginCommandBuffer(cmd, &bi), "vkBeginCommandBuffer(render)");

    VkClearValue clear{};
    clear.color = {{0.025f, 0.027f, 0.033f, 1.0f}};

    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    rpbi.renderPass = app.renderPass;
    rpbi.framebuffer = app.swapchainFrames[imageIndex].framebuffer;
    rpbi.renderArea.offset = {0, 0};
    rpbi.renderArea.extent = app.swapchainExtent;
    rpbi.clearValueCount = 1;
    rpbi.pClearValues = &clear;

    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
    ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cmd);
    vkCmdEndRenderPass(cmd);

    vkCheck(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(render)");

    VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;

    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.waitSemaphoreCount = 1;
    si.pWaitSemaphores = &sync.imageAvailable;
    si.pWaitDstStageMask = &waitStage;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &sync.renderFinished;

    vkCheck(vkQueueSubmit(app.graphicsQueue, 1, &si, sync.inFlight), "vkQueueSubmit(render)");

    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &sync.renderFinished;
    pi.swapchainCount = 1;
    pi.pSwapchains = &app.swapchain;
    pi.pImageIndices = &imageIndex;

    VkResult pres = vkQueuePresentKHR(app.presentQueue, &pi);
    if (pres == VK_ERROR_OUT_OF_DATE_KHR || pres == VK_SUBOPTIMAL_KHR || app.framebufferResized) {
        app.framebufferResized = false;
        recreateSwapchain(app);
    } else if (pres != VK_SUCCESS) {
        throw std::runtime_error("vkQueuePresentKHR failed");
    }

    app.frameIndex = (app.frameIndex + 1) % kFramesInFlight;
}

static void initWindow(VulkanApp& app) {
    if (!glfwInit()) {
        throw std::runtime_error("glfwInit failed");
    }
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    glfwWindowHint(GLFW_RESIZABLE, GLFW_TRUE);
    app.window = glfwCreateWindow(1400, 900, "Vulkan V10 Engine Simulator", nullptr, nullptr);
    if (!app.window) {
        throw std::runtime_error("glfwCreateWindow failed");
    }
    glfwSetWindowUserPointer(app.window, &app);
    glfwSetFramebufferSizeCallback(app.window, framebufferResizeCallback);
}

static void cleanup(VulkanApp& app) {
    if (app.device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(app.device);
    }

    shutdownAudio(app);

    if (app.imguiBackendInitialized) {
        ImGui_ImplVulkan_Shutdown();
        ImGui_ImplGlfw_Shutdown();
        app.imguiBackendInitialized = false;
    }
    if (app.implotContextCreated) {
        ImPlot::DestroyContext();
        app.implotContextCreated = false;
    }
    if (app.imguiContextCreated) {
        ImGui::DestroyContext();
        app.imguiContextCreated = false;
    }

    destroyBuffer(app, app.phaseBuffer);
    destroyBuffer(app, app.outletBuffer);
    destroyBuffer(app, app.stateBuffer);

    if (app.computePipeline) vkDestroyPipeline(app.device, app.computePipeline, nullptr);
    if (app.computePipelineLayout) vkDestroyPipelineLayout(app.device, app.computePipelineLayout, nullptr);
    if (app.computeSetLayout) vkDestroyDescriptorSetLayout(app.device, app.computeSetLayout, nullptr);
    if (app.computeDescriptorPool) vkDestroyDescriptorPool(app.device, app.computeDescriptorPool, nullptr);

    if (app.computeFence) vkDestroyFence(app.device, app.computeFence, nullptr);

    for (auto& s : app.sync) {
        if (s.imageAvailable) vkDestroySemaphore(app.device, s.imageAvailable, nullptr);
        if (s.renderFinished) vkDestroySemaphore(app.device, s.renderFinished, nullptr);
        if (s.inFlight) vkDestroyFence(app.device, s.inFlight, nullptr);
    }

    if (app.imguiDescriptorPool) vkDestroyDescriptorPool(app.device, app.imguiDescriptorPool, nullptr);

    if (app.graphicsCommandPool) vkDestroyCommandPool(app.device, app.graphicsCommandPool, nullptr);
    if (app.computeCommandPool) vkDestroyCommandPool(app.device, app.computeCommandPool, nullptr);

    destroySwapchain(app);

    if (app.renderPass) vkDestroyRenderPass(app.device, app.renderPass, nullptr);

    if (app.device) vkDestroyDevice(app.device, nullptr);
    if (app.surface) vkDestroySurfaceKHR(app.instance, app.surface, nullptr);
    if (app.instance) vkDestroyInstance(app.instance, nullptr);

    if (app.window) glfwDestroyWindow(app.window);
    glfwTerminate();
}

} // namespace

int main() {
    VulkanApp app;

    try {
        configureMacMoltenVKFallback();
        initWindow(app);
        createInstanceAndSurface(app);
        pickPhysicalAndCreateDevice(app);
        createSwapchain(app);
        createCommandPoolsAndBuffers(app);
        createSync(app);
        createImGui(app);
        createComputePipeline(app);
        initAudio(app);

        app.waveform.assign(4096, 0.0f);

        auto prev = std::chrono::high_resolution_clock::now();

        while (!glfwWindowShouldClose(app.window)) {
            glfwPollEvents();

            auto now = std::chrono::high_resolution_clock::now();
            float dt = std::chrono::duration<float>(now - prev).count();
            prev = now;
            dt = std::clamp(dt, 1.0f / 300.0f, 0.05f);

            updateControls(app, dt);

            while (app.audioRing.availableRead() < kAudioSampleRate / 4) {
                runPhysicsBlock(app, kBlockSamples);
            }

            ImGui_ImplVulkan_NewFrame();
            ImGui_ImplGlfw_NewFrame();
            ImGui::NewFrame();

            renderDashboard(app);

            ImGui::Render();
            renderFrame(app);
        }

        vkDeviceWaitIdle(app.device);
        cleanup(app);
    } catch (const std::exception& e) {
        std::cerr << "Fatal error: " << e.what() << std::endl;
        cleanup(app);
        return 1;
    }

    return 0;
}
