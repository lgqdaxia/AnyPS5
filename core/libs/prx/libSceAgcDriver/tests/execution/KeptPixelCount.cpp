#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/ColorTargetLayout.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Draw.hpp"
#include "prx/libSceAgcDriver/Graphics/include/KeptPixelCounter.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Pipeline.hpp"
#include "prx/libSceAgcDriver/Graphics/include/PipelineLibrary.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Resources.hpp"
#include "prx/libSceAgcDriver/Graphics/include/ShaderInputState.hpp"
#include "prx/libSceAgcDriver/Graphics/include/State.hpp"
#include "Recompiler.hpp"
#include "VulkanTestDevice.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>
#if ANYPS5_ENABLE_SPIRV_TOOLS
#include <spirv-tools/libspirv.hpp>
#endif

namespace {

using AgcDriver::Graphics::Require;
using ShaderRecompiler::PixelInput;
using ShaderRecompiler::PixelInputBit;
using ShaderRecompiler::ShaderStage;
using Masks = std::array<std::uint16_t, 4>;

constexpr std::uint32_t Width = 64;
constexpr std::uint32_t Height = 16;
constexpr std::uint32_t WaveSize = 64;
constexpr std::uint32_t EarlyZThenLateZ = 0x10u;
constexpr std::uint32_t DepthBeforeShader = 0x1000u;
constexpr std::uint32_t KillEnable = 0x40u;
constexpr std::uint8_t Reference = 0x5au;
constexpr std::uint32_t Positions = 0x300u;
alignas(4096) std::array<std::byte, 65536> RecordedPixels{};
alignas(256) std::array<std::byte, Width * Height * 4> Pixels{};
alignas(256) std::array<std::byte, 128 * 128 * 4> DepthMemory{};
alignas(256) std::array<std::byte, 256 * 256> StencilMemory{};
alignas(256) std::array<std::byte, 256 * 1024> MultisampleDepth{};
alignas(256) std::array<std::uint32_t, Width * Height * 4> Stores{};

alignas(256) constexpr std::array<std::uint32_t, 6> VertexCode{
    0xe0382000, 0x80000005, 0xbf8c3f70, 0xf80008cf, 0x03020100, 0xbf810000,
};

alignas(256) constexpr std::array<std::uint32_t, 12> StoringPixelCode{
    0x7e040f00, 0x7e060f01, 0x34060686, 0x4a040702, 0x34040482, 0x7e080281, 0xe0705000, 0x80000402,
    0x7e0e02f2, 0xf800180f, 0x07070707, 0xbf810000,
};

alignas(256) constexpr std::array<std::uint32_t, 13> KillingStoringCode{
    0x7c280080, 0x7e040f00, 0x7e060f01, 0x34060686, 0x4a040702, 0x34040482, 0x7e080281, 0xe0705000,
    0x80000402, 0x7e0e02f2, 0xf800180f, 0x07070707, 0xbf810000,
};

alignas(256) constexpr std::array<std::uint32_t, 14> FoldedKillCode{
    0x7e0a0281, 0x7da40a80, 0x7e040f00, 0x7e060f01, 0x34060686, 0x4a040702, 0x34040482, 0x7e080281,
    0xe0705000, 0x80000402, 0x7e0e02f2, 0xf800180f, 0x07070707, 0xbf810000,
};

alignas(256) constexpr std::array<std::uint32_t, 11> StoringNullCode{
    0x7e040f00, 0x7e060f01, 0x34060686, 0x4a040702, 0x34040482, 0x7e080281, 0xe0705000, 0x80000402,
    0xf8001890, 0x00000000, 0xbf810000,
};

alignas(256) constexpr std::array<std::uint32_t, 11> CoverageStoringCode{
    0x7e080302, 0x7e040f00, 0x7e060f01, 0x34060686, 0x4a040702, 0x34040482, 0xe0705000, 0x80000402,
    0xf8001890, 0x00000000, 0xbf810000,
};

alignas(256) constexpr std::array<std::uint32_t, 17> SampleStoreCode{
    0x7e100f04, 0x7e120f05, 0x34121286, 0x4a101308, 0x34101082, 0xd548000a, 0x02111106, 0x4a101508,
    0x34101082, 0x7e160281, 0xe0705000, 0x80000b08, 0xbf8c3f70, 0xf8001890, 0x00000000, 0xbf810000,
    0xbf810000,
};

alignas(256) constexpr std::array<std::uint32_t, 3> NullExportCode{0xf8001890, 0x00000000, 0xbf810000};

using Vertex = std::array<float, 4>;
using Triangle = std::array<Vertex, 3>;
alignas(256) constexpr Triangle Middle{{{-1.0f, -1.0f, 0.5f, 1.0f}, {3.0f, -1.0f, 0.5f, 1.0f}, {-1.0f, 3.0f, 0.5f, 1.0f}}};
alignas(256) constexpr Triangle Near{{{-1.0f, -1.0f, 0.25f, 1.0f}, {3.0f, -1.0f, 0.25f, 1.0f}, {-1.0f, 3.0f, 0.25f, 1.0f}}};
alignas(256) constexpr Triangle FarCorner{{{-1.0f, -1.0f, 0.75f, 1.0f}, {1.0f, -1.0f, 0.75f, 1.0f}, {-1.0f, 1.0f, 0.75f, 1.0f}}};
alignas(256) constexpr Triangle Slanted{{{-1.0f, -1.0f, 0.75f, 1.0f}, {1.37f, -1.0f, 0.75f, 1.0f}, {-1.0f, 1.21f, 0.75f, 1.0f}}};
alignas(256) constexpr std::array<Vertex, 6> MiddleThenNearer{{{-1.0f, -1.0f, 0.5f, 1.0f}, {3.0f, -1.0f, 0.5f, 1.0f}, {-1.0f, 3.0f, 0.5f, 1.0f}, {-1.0f, -1.0f, 0.6f, 1.0f}, {3.0f, -1.0f, 0.6f, 1.0f}, {-1.0f, 3.0f, 0.6f, 1.0f}}};

std::array<std::uint32_t, 4> BufferDescriptor(const void* data, std::uint32_t stride, std::uint32_t count) {
    const auto address = reinterpret_cast<std::uintptr_t>(data);
    return {static_cast<std::uint32_t>(address), static_cast<std::uint32_t>((address >> 32u) & 0xffffu) | (stride << 16u), count, stride == 0u ? 0x31016facu : 0x01016facu};
}

struct Pass {
    Masks quadSampleMask{1, 1, 1, 1};
    std::span<const Vertex> vertices = Middle;
    std::span<const std::uint32_t> pixelCode = StoringPixelCode;
    std::uint32_t shaderControl = EarlyZThenLateZ;
    bool depthTest = false;
    bool depthWrite = false;
    VkCompareOp depthCompare = VK_COMPARE_OP_ALWAYS;
    VkStencilOpState stencil{VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS, 0xffu, 0u, 0u};
    std::uint32_t samples = 1;
    bool perSample = false;
    bool coverageInput = false;
    bool depthBounds = false;
    bool alphaToCoverage = false;
    bool resident = true;
};

struct Built {
    ShaderRecompiler::RecompileResult vertex;
    ShaderRecompiler::RecompileResult pixel;
    AgcDriver::Graphics::State state;
    AgcDriver::Pm4::DrawParameters draw{};
    std::uint32_t pixelPushOffset = 0;

    std::array<AgcDriver::Graphics::CompiledShader, 2> Shaders() const {
        return {{{ShaderStage::Vertex, &vertex, 0}, {ShaderStage::Fragment, &pixel, pixelPushOffset}}};
    }
};

std::unique_ptr<Built> Build(AgcDriver::VulkanDevice& device, const AgcDriver::Graphics::Context& context, const Pass& pass) {
    auto built = std::make_unique<Built>();
    const auto target = device.Target();
    std::vector<std::uint32_t> vertexUserData(4, 0u);
    const auto vertexBuffer = BufferDescriptor(pass.vertices.data(), 16u, static_cast<std::uint32_t>(pass.vertices.size()));
    std::copy(vertexBuffer.begin(), vertexBuffer.end(), vertexUserData.begin());
    const std::array<ShaderRecompiler::MemoryRegion, 1> vertexMemory{{{reinterpret_cast<std::uintptr_t>(VertexCode.data()), std::as_bytes(std::span(VertexCode))}}};
    ShaderRecompiler::RecompileRequest vertex{
        {ShaderStage::Vertex, reinterpret_cast<std::uintptr_t>(VertexCode.data()), VertexCode, 0, {}},
        {WaveSize, 0, vertexUserData, std::nullopt, std::nullopt, ShaderRecompiler::ShaderVertexStageInfo{}, vertexMemory},
        target,
        {0, 0, 0, 64}
    };
    vertex.useCache = false;
    built->vertex = ShaderRecompiler::Recompile(vertex);
    const auto vertexPush = static_cast<std::uint32_t>(built->vertex.pushConstants.size());
    auto& state = built->state;
    state.stages = {AgcDriver::Graphics::ShaderPath::Vertex, 0u, WaveSize, WaveSize, std::nullopt, std::nullopt};
    state.renderExtent = {Width, Height};
    state.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    state.viewport = {0, static_cast<float>(Height), static_cast<float>(Width), -static_cast<float>(Height), 0, 1};
    state.negativeOneToOne = false;
    state.scissor = {{0, 0}, {Width, Height}};
    state.cullMode = VK_CULL_MODE_NONE;
    state.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    state.blendConstants = {};
    state.samples = pass.samples;
    state.perSampleShading = pass.perSample;
    state.quadSampleMask = pass.quadSampleMask;
    state.pixelEarlyZ = AgcDriver::Graphics::PixelEarlyZ(pass.shaderControl);
    state.pixelKill = (pass.shaderControl & KillEnable) != 0u;
    state.alphaToCoverage = pass.alphaToCoverage;
    if (pass.samples == 1u) {
        state.color = {reinterpret_cast<std::uintptr_t>(Pixels.data()), {Width, Height}, VK_FORMAT_R8G8B8A8_UNORM, Pixels.size(), 0xe4u};
        if (pass.resident) {
            const AgcDriver::Graphics::ColorTargetLayout layout(Width, Height, AgcDriver::Graphics::ColorTileMode::RenderTarget, 4);
            Require(layout.Bytes() <= RecordedPixels.size(), "the tiled color target does not fit its backing");
            state.color = {reinterpret_cast<std::uintptr_t>(RecordedPixels.data()), {Width, Height}, VK_FORMAT_R8G8B8A8_UNORM, layout.Bytes(), 0xe4u};
            state.color.surfaceAddress = state.color.address;
            state.color.surfaceExtent = state.color.extent;
            state.color.tileMode = AgcDriver::Graphics::ColorTileMode::RenderTarget;
        }
        state.colors = {state.color};
        state.hasColorTarget = true;
        state.blend.colorWriteMask = 15;
        state.blends = {state.blend};
        state.depth = AgcDriver::Graphics::DepthTarget{reinterpret_cast<std::uintptr_t>(DepthMemory.data()), reinterpret_cast<std::uintptr_t>(StencilMemory.data()), {Width, Height}, VK_FORMAT_D32_SFLOAT_S8_UINT, 0.0f, 0};
        state.stencilTest = true;
        state.stencilFront = pass.stencil;
        state.stencilBack = pass.stencil;
    } else {
        state.hasColorTarget = false;
        state.depth = AgcDriver::Graphics::DepthTarget{reinterpret_cast<std::uintptr_t>(MultisampleDepth.data()), 0u, {Width, Height}, VK_FORMAT_D32_SFLOAT, 0.0f, 0};
        state.depth->samples = pass.samples;
    }
    state.depthTest = pass.depthTest;
    state.depthWrite = pass.depthWrite;
    state.depthCompare = pass.depthCompare;
    state.depthBoundsTest = pass.depthBounds;
    state.minDepthBounds = 0.0f;
    state.maxDepthBounds = 1.0f;
    std::uint32_t inputs = Positions;
    if (pass.perSample) inputs = PixelInputBit(PixelInput::PerspectiveSample) | PixelInputBit(PixelInput::LinearSample) | PixelInputBit(PixelInput::PositionX) | PixelInputBit(PixelInput::PositionY) | PixelInputBit(PixelInput::Ancillary);
    if (pass.coverageInput) inputs |= PixelInputBit(PixelInput::SampleCoverage);
    const AgcDriver::Registers registers{{0x1b3, inputs}, {0x1b4, inputs}, {0x1b6, 0u}, {0x1c5, pass.samples == 1u ? 9u : 0u}, {0x203, pass.shaderControl}};
    auto pixel = AgcDriver::Graphics::DecodePixelStageInfo(registers, AgcDriver::Graphics::ExportMappings(state));
    Require(pixel.earlyZ == state.pixelEarlyZ, "the pixel stage and the decoded state disagree on early Z");
    pixel.quadPixelMask = AgcDriver::Graphics::QuadPixelMask(state);
    pixel.quadSampleMask = AgcDriver::Graphics::QuadSampleMasks(state, {}, context.staticSampleMaskStopsShading);
    pixel.alphaToCoverage = pass.alphaToCoverage;
    if (pass.samples > 1u) {
        pixel.iteratesSamples = state.perSampleShading;
        pixel.sampleLocations = AgcDriver::Graphics::PixelSampleLocations(state, pixel);
    }
    std::vector<std::uint32_t> pixelUserData(4, 0u);
    const auto stores = BufferDescriptor(Stores.data(), 0u, static_cast<std::uint32_t>(sizeof(Stores)));
    std::copy(stores.begin(), stores.end(), pixelUserData.begin());
    const std::array<ShaderRecompiler::MemoryRegion, 1> pixelMemory{{{reinterpret_cast<std::uintptr_t>(pass.pixelCode.data()), std::as_bytes(pass.pixelCode)}}};
    ShaderRecompiler::RecompileRequest fragment{
        {ShaderStage::Fragment, reinterpret_cast<std::uintptr_t>(pass.pixelCode.data()), pass.pixelCode, 0, {}},
        {WaveSize, 0, pixelUserData, std::nullopt, pixel, std::nullopt, pixelMemory},
        target,
        PixelPushLayout(vertexPush, target)
    };
    fragment.useCache = false;
    built->pixel = ShaderRecompiler::Recompile(fragment);
    built->pixelPushOffset = PixelPushOffset(vertexPush, target);
    built->draw = {0, static_cast<std::uint32_t>(pass.vertices.size()), 0, 1, 0, false};
    return built;
}

void Draw(AgcDriver::VulkanDevice& device, const Pass& pass) {
    auto unrecorded = pass;
    unrecorded.resident = false;
    const auto built = Build(device, device.graphicsContext(), unrecorded);
    device.Draw(built->state, built->draw, built->Shaders());
    device.WaitIdle();
}

#if ANYPS5_ENABLE_SPIRV_TOOLS
std::size_t keptModulesValidated = 0;

void ValidateKeptPixelModule(const AgcDriver::Graphics::Context& context, const AgcDriver::Graphics::State& state, std::span<const AgcDriver::Graphics::CompiledShader> shaders, const ShaderRecompiler::RecompileResult& pixel) {
    const auto patch = AgcDriver::Graphics::KeptPixelPatchFor(context, state, shaders);
    if (!patch.counted) return;
    const auto words = AgcDriver::Graphics::WithKeptPixelCounter(pixel.spirv.Words(), patch);
    std::string diagnostics;
    spvtools::SpirvTools validator(words[1] >= 0x00010400u ? SPV_ENV_VULKAN_1_1_SPIRV_1_4 : SPV_ENV_VULKAN_1_1);
    validator.SetMessageConsumer([&](spv_message_level_t, const char*, const spv_position_t&, const char* message) {
        if (message != nullptr) diagnostics += std::string(message) + '\n';
    });
    Require(validator.Validate(words.data(), words.size()), "a pixel program patched to count its samples is invalid SPIR-V:\n" + diagnostics);
    ++keptModulesValidated;
}
#endif

struct Count {
    std::string refusal;
    std::uint64_t samples = 0;
    std::uint64_t before = 0;
};

Count Counted(AgcDriver::VulkanDevice& device, std::span<const Pass> passes, const std::function<void(AgcDriver::Graphics::Context&)>& alter = {}, const std::function<void(AgcDriver::Graphics::Recorder&, std::size_t)>& between = {}, bool count = true) {
    auto context = device.graphicsContext();
    if (alter) alter(context);
    std::vector<std::unique_ptr<Built>> built;
    for (const auto& pass : passes) built.push_back(Build(device, context, pass));
#if ANYPS5_ENABLE_SPIRV_TOOLS
    for (const auto& one : built) ValidateKeptPixelModule(context, one->state, one->Shaders(), one->pixel);
#endif
    device.WaitIdle();
    Stores.fill(0);
    const std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
    AgcDriver::Graphics::Recorder recorder(context);
    recorder.Activate();
    context.recorder = &recorder;
    if (count) recorder.CountSamples();
    const auto before = recorder.SamplesTotal();
    Count result;
    try {
        for (std::size_t index = 0; index < built.size(); ++index) {
            AgcDriver::Graphics::Draw(context, built[index]->state, built[index]->draw, built[index]->Shaders());
            if (between) between(recorder, index);
        }
    } catch (const std::exception& error) {
        result.refusal = error.what();
    }
    recorder.Submit();
    recorder.Sync();
    result.samples = recorder.SamplesTotal() - before;
    result.before = before;
    return result;
}

Count Counted(AgcDriver::VulkanDevice& device, const Pass& pass, const std::function<void(AgcDriver::Graphics::Context&)>& alter = {}) {
    return Counted(device, std::span<const Pass>(&pass, 1), alter);
}

bool Covered(std::uint8_t quadPixelMask, std::uint32_t x, std::uint32_t y) {
    return ((quadPixelMask >> ((x & 1u) | ((y & 1u) << 1u))) & 1u) != 0u;
}

std::uint64_t CountWhere(const std::function<bool(std::uint32_t, std::uint32_t)>& where) {
    std::uint64_t count = 0;
    for (std::uint32_t y = 0; y < Height; ++y) {
        for (std::uint32_t x = 0; x < Width; ++x) count += where(x, y) ? 1u : 0u;
    }
    return count;
}

std::uint64_t StoresWhere(std::uint32_t value) {
    return static_cast<std::uint64_t>(std::count(Stores.begin(), Stores.begin() + Width * Height, value));
}

void RequireCount(const Count& count, std::uint64_t expected, const std::string& what) {
    Require(count.refusal.empty(), what + " was refused: " + count.refusal);
    Require(count.samples == expected, what + " counted " + std::to_string(count.samples) + " samples, expected " + std::to_string(expected));
}

void RequireRefused(const Count& count, std::string_view reason, const std::string& what) {
    Require(count.refusal.find("while occlusion queries count samples") != std::string::npos && count.refusal.find(reason) != std::string::npos, what + " was not refused for '" + std::string(reason) + "' while samples are counted: " + (count.refusal.empty() ? std::string("it drew") : count.refusal));
}

}

int main() {
    try {
        const auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        const auto context = device->graphicsContext();
        if (!context.bufferDeviceAddress || !context.pushDescriptors || context.limits.maxBoundDescriptorSets <= AgcDriver::Graphics::KeptPixelDescriptorSet) {
            std::puts("skipped, the device cannot count samples in a pixel program");
            return VulkanTestSkipped;
        }
        const VkStencilOpState replace{VK_STENCIL_OP_KEEP, VK_STENCIL_OP_REPLACE, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS, 0xffu, 0xffu, Reference};
        const VkStencilOpState equal{VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_EQUAL, 0xffu, 0u, Reference};
        const VkStencilOpState always{VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS, 0xffu, 0u, 0u};
        const VkStencilOpState zero{VK_STENCIL_OP_ZERO, VK_STENCIL_OP_ZERO, VK_STENCIL_OP_ZERO, VK_COMPARE_OP_ALWAYS, 0xffu, 0xffu, 0u};
        const auto prepare = [&] {
            Pass reset;
            reset.vertices = Near;
            reset.depthTest = true;
            reset.depthWrite = true;
            reset.stencil = zero;
            reset.pixelCode = std::span<const std::uint32_t>(StoringPixelCode);
            reset.shaderControl = 0u;
            Draw(*device, reset);
            Pass corner = reset;
            corner.vertices = FarCorner;
            corner.stencil = replace;
            Draw(*device, corner);
        };
        prepare();
        std::array<bool, Width * Height> region{};
        for (std::uint32_t pixel = 0; pixel < Width * Height; ++pixel) region[pixel] = Pixels[pixel * 4u] == std::byte{255};
        std::fill(Pixels.begin(), Pixels.end(), std::byte{0});
        Pass corner;
        corner.vertices = FarCorner;
        corner.pixelCode = StoringPixelCode;
        corner.shaderControl = 0u;
        corner.stencil = always;
        corner.resident = false;
        Draw(*device, corner);
        for (std::uint32_t pixel = 0; pixel < Width * Height; ++pixel) region[pixel] = Pixels[pixel * 4u] != std::byte{0};
        const auto inside = [&](std::uint32_t x, std::uint32_t y) { return region[y * Width + x]; };
        const auto insideCount = CountWhere(inside);
        Require(insideCount != 0u && insideCount != Width * Height, "the corner triangle did not split the target");
        prepare();
        std::size_t checks = 0;
        for (const std::uint8_t quadPixelMask : {std::uint8_t{0x1}, std::uint8_t{0x2}, std::uint8_t{0x6}, std::uint8_t{0x9}, std::uint8_t{0xe}}) {
            const auto mask = "quad pixel mask " + std::to_string(quadPixelMask);
            const auto kept = [&](std::uint32_t x, std::uint32_t y) { return Covered(quadPixelMask, x, y); };
            Pass storing;
            for (std::uint32_t pixel = 0; pixel < 4; ++pixel) storing.quadSampleMask[pixel] = static_cast<std::uint16_t>((quadPixelMask >> pixel) & 1u);
            storing.depthTest = true;
            storing.depthCompare = VK_COMPARE_OP_LESS;
            storing.stencil = always;
            const auto passing = CountWhere([&](std::uint32_t x, std::uint32_t y) { return kept(x, y) && inside(x, y); });
            RequireCount(Counted(*device, storing), passing, mask + ", the storing early-Z program under a LESS test");
            Require(StoresWhere(1u) == passing, mask + ", the storing early-Z program under a LESS test stored at " + std::to_string(StoresWhere(1u)) + " pixels while counted");
            {
                auto late = storing;
                late.shaderControl = 0u;
                RequireCount(Counted(*device, late), passing, mask + ", the same program under late tests, as the oracle");
            }
            checks += 2;
            storing.depthTest = false;
            storing.stencil = equal;
            RequireCount(Counted(*device, storing), passing, mask + ", the storing early-Z program under a stencil EQUAL test alone");
            auto late = storing;
            late.shaderControl = 0u;
            RequireCount(Counted(*device, late), passing, mask + ", the same program late under a stencil EQUAL test");
            const auto outside = CountWhere([&](std::uint32_t x, std::uint32_t y) { return kept(x, y) && !inside(x, y); });
            storing.vertices = MiddleThenNearer;
            storing.depthTest = true;
            storing.depthCompare = VK_COMPARE_OP_GREATER_OR_EQUAL;
            storing.stencil = always;
            RequireCount(Counted(*device, storing), 2u * outside, mask + ", two overlapping triangles of the storing early-Z program under a GEQUAL test");
            late = storing;
            late.shaderControl = 0u;
            RequireCount(Counted(*device, late), 2u * outside, mask + ", the same overlapping triangles under late tests");
            Pass killing = storing;
            killing.vertices = Middle;
            killing.depthCompare = VK_COMPARE_OP_LESS;
            killing.stencil = always;
            killing.pixelCode = KillingStoringCode;
            killing.shaderControl = DepthBeforeShader | KillEnable;
            RequireCount(Counted(*device, killing), passing, mask + ", a storing program that kills every pixel after early tests (DEPTH_BEFORE_SHADER): the console counts the kept pixels that pass before the kill");
            Require(StoresWhere(1u) == 0u, mask + ", the program that kills every pixel stored");
            auto folded = killing;
            folded.pixelCode = FoldedKillCode;
            const auto inexactBefore = AgcDriver::Graphics::Recorder::SampleDumpCounts().inexactDraws;
            RequireCount(Counted(*device, folded), 0u, mask + ", a program whose kill of every pixel leaves no store, so the host runs it with late tests");
            Require(AgcDriver::Graphics::Recorder::SampleDumpCounts().inexactDraws == inexactBefore + 1u, mask + ", a quad-masked DEPTH_BEFORE_SHADER draw that kills under the host's late tests was not counted as inexact");
            checks += 6;
        }
        {
            Pass storing;
            storing.quadSampleMask = {1, 0, 0, 1};
            storing.depthTest = true;
            storing.depthCompare = VK_COMPARE_OP_LESS;
            storing.stencil = always;
            const auto passing = CountWhere([&](std::uint32_t x, std::uint32_t y) { return Covered(0x9u, x, y) && inside(x, y); });
            const auto vkDevice = context.device;
            const auto librariesBefore = AgcDriver::Graphics::PipelineLibraryCountersOf(vkDevice).built;
            const auto uncounted = Counted(*device, std::span<const Pass>(&storing, 1), {}, {}, false);
            Require(uncounted.refusal.empty() && StoresWhere(1u) == passing, "the storing program drawn before samples were counted stored at " + std::to_string(StoresWhere(1u)) + " pixels" + (uncounted.refusal.empty() ? std::string() : ": " + uncounted.refusal));
            const auto missesBefore = AgcDriver::Graphics::PipelineStoreTotals().misses;
            RequireCount(Counted(*device, storing), passing, "the same draw once samples are counted");
            Require(AgcDriver::Graphics::PipelineStoreTotals().misses == missesBefore, "the draw built another pipeline once samples were counted");
            Require(AgcDriver::Graphics::PipelineLibraryCountersOf(vkDevice).built[2] == librariesBefore[2], "a pipeline whose program counts its samples was built from a fragment shader library");
            const std::array<Pass, 3> repeated{storing, storing, storing};
            RequireCount(Counted(*device, repeated), 3u * passing, "the counted draw repeated three times in one batch");
            Pass unmasked = storing;
            unmasked.quadSampleMask = {1, 1, 1, 1};
            const auto unmaskedPassing = insideCount;
            const std::array<Pass, 5> interleaved{unmasked, storing, storing, unmasked, storing};
            const auto dumpsInPass = AgcDriver::Graphics::Recorder::SampleDumpCounts().queuedInPass;
            auto dump = std::make_shared<AgcDriver::Graphics::Buffer>(context, 256 * 8, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
            std::memset(dump->Bytes().data(), 0, dump->Bytes().size());
            const auto result = Counted(*device, interleaved, {}, [&](AgcDriver::Graphics::Recorder& recorder, std::size_t index) {
                if (index == 0u || index == 2u || index == 4u) Require(recorder.DumpSamples(dump->DeviceAddress() + 256 * index, 0x7f0000000000ull + 256 * index), "a dump between counted draws was not made on the GPU");
            });
            RequireCount(result, 2u * unmaskedPassing + 3u * passing, "unmasked and counted draws in one batch with dumps between them");
            const auto dumped = [&](std::size_t index) {
                std::uint64_t word = 0;
                std::memcpy(&word, dump->Bytes().data() + 256 * index, sizeof(word));
                return (word & ~(1ull << 63u)) - result.before;
            };
            if (context.occlusionQueryPrecise) Require(dumped(0) == unmaskedPassing && dumped(2) == unmaskedPassing + 2u * passing && dumped(4) == 2u * unmaskedPassing + 3u * passing, "dumps between unmasked and counted draws read " + std::to_string(dumped(0)) + ", " + std::to_string(dumped(2)) + " and " + std::to_string(dumped(4)) + " samples");
            std::printf("dumps queued inside an open pass during the interleaved draws: %llu\n", static_cast<unsigned long long>(AgcDriver::Graphics::Recorder::SampleDumpCounts().queuedInPass - dumpsInPass));
            auto uniform = storing;
            uniform.quadSampleMask = {0, 0, 0, 0};
            uniform.perSample = true;
            const auto stopsNot = [](AgcDriver::Graphics::Context& changed) { changed.staticSampleMaskStopsShading = false; };
            RequireCount(Counted(*device, uniform, stopsNot), 0u, "a uniform empty mask the pixel program applies (a device whose static sample mask does not stop shading)");
            auto unrecorded = storing;
            unrecorded.resident = false;
            RequireRefused(Counted(*device, unrecorded), "not recorded into the recorder's batch", "a quad-masked storing draw into a target that is not resident");
            checks += 1;
            auto alpha = storing;
            alpha.alphaToCoverage = true;
            RequireRefused(Counted(*device, alpha), "writes a sample mask", "a quad-masked storing program with alpha-to-coverage");
            checks += 7;
        }
        const bool multisampled = (context.limits.framebufferDepthSampleCounts & VK_SAMPLE_COUNT_4_BIT) != 0 && (context.limits.framebufferNoAttachmentsSampleCounts & VK_SAMPLE_COUNT_4_BIT) != 0;
        if (multisampled) {
            Pass reset;
            reset.samples = 4;
            reset.vertices = Near;
            reset.pixelCode = NullExportCode;
            reset.shaderControl = 0u;
            reset.depthTest = true;
            reset.depthWrite = true;
            reset.quadSampleMask = {0xf, 0xf, 0xf, 0xf};
            const auto prepareMultisample = [&] {
                Draw(*device, reset);
                auto slanted = reset;
                slanted.vertices = Slanted;
                Draw(*device, slanted);
            };
            prepareMultisample();
            Pass probe;
            probe.samples = 4;
            probe.quadSampleMask = {0xf, 0xf, 0xf, 0xf};
            probe.pixelCode = StoringNullCode;
            probe.shaderControl = 0u;
            probe.depthTest = true;
            probe.depthCompare = VK_COMPARE_OP_LESS;
            const auto all = Counted(*device, probe);
            Require(all.refusal.empty() && all.samples != 0u && all.samples % 4u != 0u, "the slanted depth edge did not split the samples of a pixel (" + std::to_string(all.samples) + " samples passed)");
            for (const bool perSample : {false, true}) {
                for (const Masks masks : {Masks{0xf, 0, 0, 0xf}, Masks{0, 0xf, 0xf, 0xf}}) {
                    auto counted = probe;
                    counted.quadSampleMask = masks;
                    counted.shaderControl = EarlyZThenLateZ;
                    counted.perSample = perSample;
                    counted.pixelCode = perSample ? std::span<const std::uint32_t>(SampleStoreCode) : std::span<const std::uint32_t>(StoringNullCode);
                    const auto what = std::string("4x") + (perSample ? " per-sample" : "") + " storing early-Z draw under the quad masks " + std::to_string(masks[0]) + "/" + std::to_string(masks[1]) + "/" + std::to_string(masks[2]) + "/" + std::to_string(masks[3]) + " across a depth edge inside pixels";
                    auto late = counted;
                    late.shaderControl = 0u;
                    const auto oracle = Counted(*device, late);
                    Require(oracle.refusal.empty() && oracle.samples != 0u, what + ": the late-test oracle drew nothing or was refused: " + oracle.refusal);
                    RequireCount(Counted(*device, counted), oracle.samples, what);
                    checks += 1;
                }
            }
            auto counted = probe;
            counted.quadSampleMask = {0xf, 0, 0, 0xf};
            counted.shaderControl = EarlyZThenLateZ;
            auto bounded = counted;
            bounded.depthBounds = true;
            RequireRefused(Counted(*device, bounded), "depth bounds", "a 4x counted draw with a depth bounds test");
            auto coverage = counted;
            coverage.coverageInput = true;
            coverage.pixelCode = CoverageStoringCode;
            RequireRefused(Counted(*device, coverage), "reads its coverage", "a 4x counted draw whose program reads its coverage");
            RequireRefused(Counted(*device, counted, [](AgcDriver::Graphics::Context& changed) { changed.postDepthCoverage = false; }), "VK_EXT_post_depth_coverage", "a 4x counted draw on a device without post-depth coverage");
            if (!context.postDepthCoverage) std::puts("the device lacks VK_EXT_post_depth_coverage: 4x counts refused");
            checks += 3;
        } else {
            std::puts("4x depth targets without color attachments are unsupported: 4x counts not tested");
        }
#if ANYPS5_ENABLE_SPIRV_TOOLS
        std::printf("spirv-val checked %zu patched pixel programs\n", keptModulesValidated);
#endif
        std::printf("kept-pixel count tests passed: %zu checks\n", checks);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
