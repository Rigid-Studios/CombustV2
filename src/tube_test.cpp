#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#define MINIAUDIO_IMPLEMENTATION
#include "miniaudio.h"

namespace {

constexpr uint32_t kTargetSampleRate = 48000;
constexpr uint32_t kChannels = 1;
constexpr float kPi = 3.14159265359f;

struct OnePoleLP {
    float a = 0.0f;
    float y = 0.0f;

    void setCutoff(float cutoffHz, float fs) {
        float c = std::clamp(cutoffHz, 30.0f, fs * 0.45f);
        a = std::exp(-2.0f * kPi * c / fs);
    }

    float process(float x) {
        y = (1.0f - a) * x + a * y;
        return y;
    }
};

struct OnePoleHP {
    float a = 0.0f;
    float x1 = 0.0f;
    float y1 = 0.0f;

    void setCutoff(float cutoffHz, float fs) {
        float c = std::clamp(cutoffHz, 15.0f, fs * 0.2f);
        a = std::exp(-2.0f * kPi * c / fs);
    }

    float process(float x) {
        float y = a * (y1 + x - x1);
        x1 = x;
        y1 = y;
        return y;
    }
};

struct ModalResonator {
    float y1 = 0.0f;
    float y2 = 0.0f;
    float freqHz = 200.0f;
    float q = 12.0f;
    float gain = 0.25f;

    float process(float x, float fs) {
        float f = std::clamp(freqHz, 20.0f, fs * 0.48f);
        float qq = std::max(q, 0.3f);
        float r = std::exp(-kPi * f / (qq * fs));
        float w = 2.0f * kPi * f / fs;
        float y = (1.0f - r) * x + 2.0f * r * std::cos(w) * y1 - r * r * y2;
        y2 = y1;
        y1 = y;
        return y * gain;
    }
};

struct FractionalDelay {
    std::vector<float> buffer;
    size_t writeIndex = 0;

    explicit FractionalDelay(size_t maxDelaySamples)
        : buffer(maxDelaySamples + 8, 0.0f) {}

    void push(float x) {
        buffer[writeIndex] = x;
        writeIndex = (writeIndex + 1) % buffer.size();
    }

    float read(float delaySamples) const {
        float d = std::clamp(delaySamples, 1.0f, static_cast<float>(buffer.size() - 4));
        float idx = static_cast<float>(writeIndex) - d;
        while (idx < 0.0f) idx += static_cast<float>(buffer.size());

        size_t i0 = static_cast<size_t>(idx) % buffer.size();
        size_t i1 = (i0 + 1) % buffer.size();
        float frac = idx - std::floor(idx);
        return buffer[i0] + (buffer[i1] - buffer[i0]) * frac;
    }
};

struct TubeConfig {
    float lengthM = 0.3f;
    float radiusM = 0.026f;
    float temperatureC = 20.0f;
    float sourceReflect = 0.45f;
    float openEndReflect = 0.93f;
    float driveGain = 1.0f;
    float modalBlend = 0.85f;
    float resonanceGain = 1.0f;
    float lossScale = 1.0f;
    float modalQScale = 1.0f;
    float boomHpCutoffScale = 1.0f;
    float shellFreqHz = 1600.0f;
    float shellQ = 10.0f;
    float shellGain = 0.0f;
    float honkTargetHz = 950.0f;
    float honkQ = 7.5f;
    float honkGain = 0.15f;
    float modeFreqScale = 1.0f;
};

struct MaterialPreset {
    const char* key = "";
    const char* label = "";
    float reflectScale = 1.0f;
    float lossScale = 1.0f;
    float modalQScale = 1.0f;
    float boomHpScale = 1.0f;
    float shellFreqHz = 1500.0f;
    float shellQ = 9.0f;
    float shellGain = 0.0f;
    float modalGainScale = 1.0f;
    float honkTargetHz = 900.0f;
    float honkQ = 7.0f;
    float honkGain = 0.15f;
    float modeFreqScale = 1.0f;
};

float speedOfSound(float temperatureC) {
    return 331.3f + 0.606f * temperatureC;
}

std::vector<float> loadMonoWav(const std::string& path, uint32_t sampleRate) {
    ma_decoder_config cfg = ma_decoder_config_init(ma_format_f32, 1, sampleRate);
    ma_decoder decoder{};
    if (ma_decoder_init_file(path.c_str(), &cfg, &decoder) != MA_SUCCESS) {
        throw std::runtime_error("Failed to open input wav: " + path);
    }

    std::vector<float> out;
    out.reserve(sampleRate * 8);

    constexpr ma_uint64 kChunk = 4096;
    std::vector<float> chunk(kChunk);

    while (true) {
        ma_uint64 framesRead = 0;
        ma_result r = ma_decoder_read_pcm_frames(&decoder, chunk.data(), kChunk, &framesRead);
        if (r != MA_SUCCESS && r != MA_AT_END) {
            ma_decoder_uninit(&decoder);
            throw std::runtime_error("Decoder read failed for input wav");
        }
        if (framesRead > 0) {
            out.insert(out.end(), chunk.begin(), chunk.begin() + static_cast<size_t>(framesRead));
        }
        if (framesRead == 0 || r == MA_AT_END) break;
    }

    ma_decoder_uninit(&decoder);

    if (out.empty()) {
        throw std::runtime_error("Input wav has no audio frames: " + path);
    }

    // Remove DC offset so resonance is easier to inspect.
    double mean = 0.0;
    for (float s : out) mean += static_cast<double>(s);
    mean /= static_cast<double>(out.size());
    for (float& s : out) s -= static_cast<float>(mean);

    return out;
}

void writeMonoWav(const std::string& path, const std::vector<float>& data, uint32_t sampleRate) {
    ma_encoder_config ecfg = ma_encoder_config_init(ma_encoding_format_wav, ma_format_f32, 1, sampleRate);
    ma_encoder encoder{};
    if (ma_encoder_init_file(path.c_str(), &ecfg, &encoder) != MA_SUCCESS) {
        throw std::runtime_error("Failed to create output wav: " + path);
    }

    ma_uint64 totalWritten = 0;
    while (totalWritten < data.size()) {
        ma_uint64 justWritten = 0;
        ma_result r = ma_encoder_write_pcm_frames(
            &encoder,
            data.data() + totalWritten,
            static_cast<ma_uint64>(data.size() - totalWritten),
            &justWritten
        );
        if (r != MA_SUCCESS || justWritten == 0) {
            ma_encoder_uninit(&encoder);
            throw std::runtime_error("Failed to write all output frames");
        }
        totalWritten += static_cast<size_t>(justWritten);
    }

    ma_encoder_uninit(&encoder);
}

std::vector<float> processTube(const std::vector<float>& in, uint32_t fs, const TubeConfig& cfg) {
    float c = speedOfSound(cfg.temperatureC);
    float effectiveLength = cfg.lengthM + 0.35f * cfg.radiusM;
    float oneWayDelay = std::max(4.0f, effectiveLength / c * static_cast<float>(fs));
    size_t maxDelay = static_cast<size_t>(std::ceil(oneWayDelay + 6.0f));

    FractionalDelay fwd(maxDelay);
    FractionalDelay bwd(maxDelay);

    OnePoleLP thermalLP;
    OnePoleLP sourceLP;

    // Longer tubes lose more high-frequency content from viscothermal boundary layers.
    float thermalCutoff = 11500.0f / (1.0f + 1.3f * cfg.lengthM * cfg.lossScale);
    thermalLP.setCutoff(thermalCutoff, static_cast<float>(fs));
    sourceLP.setCutoff(12500.0f / (1.0f + 1.1f * cfg.lengthM * cfg.lossScale), static_cast<float>(fs));
    OnePoleHP boomHP;
    boomHP.setCutoff((180.0f / (1.0f + 0.65f * cfg.lengthM)) * cfg.boomHpCutoffScale, static_cast<float>(fs));

    float lengthLoss = std::exp(-0.14f * cfg.lengthM * cfg.lossScale);
    float prevOutEnd = 0.0f;

    constexpr size_t kModeCount = 12;
    std::vector<ModalResonator> modes;
    modes.reserve(kModeCount);
    for (size_t m = 0; m < kModeCount; ++m) {
        float harmonic = static_cast<float>(m + 1);
        float fn = cfg.modeFreqScale * harmonic * c / (2.0f * effectiveLength);
        if (fn >= static_cast<float>(fs) * 0.46f) break;

        float viscothermalDamp = std::exp(-0.028f * cfg.lossScale * cfg.lengthM * std::sqrt(fn));
        float q = ((10.0f + 1.8f * static_cast<float>(m)) / (1.0f + 0.30f * cfg.lossScale * cfg.lengthM * harmonic))
                * cfg.modalQScale;
        float lowTrim = fn / (fn + 980.0f);
        float gain = cfg.resonanceGain * std::pow(harmonic, -0.86f) * viscothermalDamp * lowTrim;

        ModalResonator res{};
        res.freqHz = fn;
        res.q = std::max(q, 2.0f);
        res.gain = gain;
        modes.push_back(res);
    }
    ModalResonator shellRes{};
    shellRes.freqHz = cfg.shellFreqHz;
    shellRes.q = cfg.shellQ;
    shellRes.gain = cfg.shellGain;

    float halfFundHz = cfg.modeFreqScale * c / (2.0f * effectiveLength);
    float bestMode = halfFundHz;
    float bestDist = std::abs(halfFundHz - cfg.honkTargetHz);
    for (int m = 2; m < 14; ++m) {
        float f = static_cast<float>(m) * halfFundHz;
        float d = std::abs(f - cfg.honkTargetHz);
        if (d < bestDist && f < static_cast<float>(fs) * 0.45f) {
            bestDist = d;
            bestMode = f;
        }
    }
    ModalResonator honkRes{};
    honkRes.freqHz = 0.70f * cfg.honkTargetHz + 0.30f * bestMode;
    honkRes.q = cfg.honkQ;
    honkRes.gain = cfg.honkGain * std::exp(-0.016f * cfg.lossScale * cfg.lengthM * std::sqrt(bestMode));

    size_t tail = static_cast<size_t>(fs * 1.0f);
    std::vector<float> out(in.size() + tail, 0.0f);

    for (size_t n = 0; n < out.size(); ++n) {
        float x = (n < in.size()) ? in[n] : 0.0f;

        float fwdAtOut = fwd.read(oneWayDelay);
        float bwdAtIn = bwd.read(oneWayDelay);

        // Source boundary: finite impedance coupling.
        float sourceTerm = sourceLP.process(x * cfg.driveGain + bwdAtIn * cfg.sourceReflect);
        fwd.push(sourceTerm);

        // Open end boundary with inversion and heat/viscous losses.
        float reflected = -cfg.openEndReflect * lengthLoss * thermalLP.process(fwdAtOut);
        bwd.push(reflected);

        // Radiation model: pressure release behaves like a weak high-pass differentiator.
        float radiation = fwdAtOut - prevOutEnd * 0.92f;
        prevOutEnd = fwdAtOut;

        float modalExcite = sourceTerm + 0.45f * reflected;
        float modalOut = 0.0f;
        for (auto& mode : modes) {
            modalOut += mode.process(modalExcite, static_cast<float>(fs));
        }
        float shellOut = shellRes.process(radiation, static_cast<float>(fs));
        float honkOut = honkRes.process(0.8f * modalExcite + 0.6f * radiation, static_cast<float>(fs));

        float tubeOut = 0.66f * fwdAtOut + 0.32f * radiation + cfg.modalBlend * modalOut + shellOut + honkOut;
        tubeOut = boomHP.process(tubeOut);
        out[n] = std::tanh(tubeOut * 1.15f);
    }

    return out;
}

void normalize(std::vector<float>& s, float peakTarget) {
    float peak = 0.0f;
    for (float v : s) peak = std::max(peak, std::abs(v));
    if (peak < 1e-6f) return;
    float g = peakTarget / peak;
    for (float& v : s) v *= g;
}

void appendWithGap(std::vector<float>& out, const std::vector<float>& section, size_t gap) {
    out.insert(out.end(), section.begin(), section.end());
    out.insert(out.end(), gap, 0.0f);
}

std::string toLower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

TubeConfig applyMaterial(const TubeConfig& base, const MaterialPreset& m) {
    TubeConfig c = base;
    c.sourceReflect = std::clamp(c.sourceReflect * m.reflectScale, 0.10f, 0.99f);
    c.openEndReflect = std::clamp(c.openEndReflect * m.reflectScale, 0.10f, 0.995f);
    c.lossScale *= m.lossScale;
    c.modalQScale *= m.modalQScale;
    c.boomHpCutoffScale *= m.boomHpScale;
    c.resonanceGain *= m.modalGainScale;
    c.shellFreqHz = m.shellFreqHz;
    c.shellQ = m.shellQ;
    c.shellGain = m.shellGain;
    c.honkTargetHz = m.honkTargetHz;
    c.honkQ = m.honkQ;
    c.honkGain = m.honkGain;
    c.modeFreqScale = m.modeFreqScale;
    return c;
}

float predictedHalfFundHz(const TubeConfig& cfg) {
    float c = speedOfSound(cfg.temperatureC);
    float effectiveLength = cfg.lengthM + 0.35f * cfg.radiusM;
    return cfg.modeFreqScale * c / (2.0f * effectiveLength);
}

const std::vector<MaterialPreset>& materialPresets() {
    static const std::vector<MaterialPreset> kPresets = {
        // Typical automotive stainless exhaust tubing (304/409 behavior).
        {"stainless", "Stainless Exhaust", 1.00f, 1.00f, 1.05f, 1.08f, 1850.0f, 11.0f, 0.07f, 0.98f, 520.0f, 8.2f, 0.20f, 1.85f},
        // Common OEM aluminized steel exhaust tubing.
        {"aluminized", "Aluminized Steel Exhaust", 0.98f, 1.12f, 0.92f, 1.10f, 1450.0f, 8.5f, 0.045f, 0.90f, 500.0f, 7.6f, 0.18f, 1.80f},
        // Thin-wall titanium tubing: brighter and ringier.
        {"titanium", "Titanium", 1.02f, 0.92f, 1.18f, 1.18f, 2550.0f, 14.0f, 0.10f, 1.04f, 620.0f, 9.2f, 0.23f, 1.95f},
        // PVC schedule-40 style consumer pipe.
        {"pvc", "PVC (Schedule 40)", 0.93f, 1.45f, 0.70f, 1.28f, 820.0f, 6.0f, 0.030f, 0.70f, 450.0f, 5.8f, 0.13f, 1.70f}
    };
    return kPresets;
}

std::vector<float> buildOutput(
    const std::vector<float>& dry,
    uint32_t fs,
    const std::vector<MaterialPreset>& selected
) {
    size_t shortGap = static_cast<size_t>(0.30f * fs);
    size_t longGap = static_cast<size_t>(0.60f * fs);
    std::vector<float> out;
    out.reserve((dry.size() + fs) * selected.size() * 2);

    for (size_t mi = 0; mi < selected.size(); ++mi) {
        const MaterialPreset& mat = selected[mi];

        TubeConfig base30{};
        base30.lengthM = 0.30f;
        base30.radiusM = 0.026f;
        base30.temperatureC = 20.0f;
        base30.sourceReflect = 0.58f;
        base30.openEndReflect = 0.945f;
        base30.driveGain = 1.10f;
        base30.modalBlend = 0.62f;
        base30.resonanceGain = 0.82f;
        base30.lossScale = 1.05f;
        base30.modalQScale = 1.0f;
        base30.boomHpCutoffScale = 1.0f;

        TubeConfig base120{};
        base120.lengthM = 1.20f;
        base120.radiusM = 0.026f;
        base120.temperatureC = 20.0f;
        base120.sourceReflect = 0.64f;
        base120.openEndReflect = 0.955f;
        base120.driveGain = 1.08f;
        base120.modalBlend = 0.58f;
        base120.resonanceGain = 0.76f;
        base120.lossScale = 1.28f;
        base120.modalQScale = 1.0f;
        base120.boomHpCutoffScale = 1.0f;

        TubeConfig t30 = applyMaterial(base30, mat);
        TubeConfig t120 = applyMaterial(base120, mat);

        // Calibrate PVC 120cm separately: user-measured real pipe honk ~500 Hz.
        if (std::string(mat.key) == "pvc") {
            t120.honkTargetHz = 500.0f;
            t120.honkQ = 8.4f;
            t120.honkGain = 0.22f;
            t120.modeFreqScale = 1.75f;
            t120.modalBlend = 0.60f;
            t120.lossScale = 1.10f;
            t120.boomHpCutoffScale = 1.30f;
        }

        std::cout
            << mat.key
            << " 30cm: target=" << t30.honkTargetHz << "Hz"
            << " halfFund=" << predictedHalfFundHz(t30) << "Hz | "
            << "120cm: target=" << t120.honkTargetHz << "Hz"
            << " halfFund=" << predictedHalfFundHz(t120) << "Hz\n";

        std::vector<float> wet30 = processTube(dry, fs, t30);
        std::vector<float> wet120 = processTube(dry, fs, t120);

        appendWithGap(out, wet30, shortGap);
        appendWithGap(out, wet120, (mi + 1 < selected.size()) ? longGap : 0);
    }

    normalize(out, 0.93f);
    return out;
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string inPath = (argc > 1) ? argv[1] : "test1.wav";
        std::string outPath = (argc > 2) ? argv[2] : "tube_test_output.wav";
        std::string materialArg = (argc > 3) ? argv[3] : "all";

        if (!std::filesystem::exists(inPath)) {
            throw std::runtime_error("Input file not found: " + inPath);
        }

        std::vector<float> dry = loadMonoWav(inPath, kTargetSampleRate);
        std::vector<MaterialPreset> selected;
        std::string key = toLower(materialArg);
        const auto& presets = materialPresets();
        if (key == "all") {
            selected = presets;
        } else {
            auto it = std::find_if(
                presets.begin(),
                presets.end(),
                [&](const MaterialPreset& p) { return key == p.key || key == toLower(p.label); }
            );
            if (it == presets.end()) {
                std::string valid = "all";
                for (const auto& p : presets) valid += std::string(", ") + p.key;
                throw std::runtime_error("Unknown material '" + materialArg + "'. Valid: " + valid);
            }
            selected.push_back(*it);
        }

        std::vector<float> out = buildOutput(dry, kTargetSampleRate, selected);
        writeMonoWav(outPath, out, kTargetSampleRate);

        std::cout << "Tube test render complete\n";
        std::cout << "Input:  " << inPath << "\n";
        std::cout << "Output: " << outPath << "\n";
        std::cout << "Format: 48kHz mono float32 WAV\n";
        std::cout << "Materials:";
        for (const auto& m : selected) std::cout << " " << m.key;
        std::cout << "\n";
        std::cout << "Layout per material: [30cm tube] + 0.30s gap + [120cm tube]\n";
        std::cout << "Material groups separated by 0.60s gap\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "tube_test error: " << e.what() << "\n";
        return 1;
    }
}
