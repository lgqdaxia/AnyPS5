#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/ColorTargetLayout.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Draw.hpp"
#include "prx/libSceAgcDriver/Graphics/include/KeptPixelCounter.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Resources.hpp"
#include "prx/libSceAgcDriver/Graphics/include/ShaderInputState.hpp"
#include "prx/libSceAgcDriver/Graphics/include/State.hpp"
#include "Recompiler.hpp"
#include "VulkanTestDevice.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

namespace {

using AgcDriver::Graphics::Require;
using ShaderRecompiler::ShaderStage;
using Masks = std::array<std::uint16_t, 4>;

constexpr std::uint32_t Width = 64;
constexpr std::uint32_t Height = 16;
constexpr std::uint32_t WaveSize = 64;
constexpr std::uint32_t EarlyZThenLateZ = 0x10u;
constexpr std::uint32_t StencilExport = 0x52u;
constexpr std::uint32_t Positions = 0x300u;
constexpr std::uint8_t Reference = 0x5au;
constexpr std::uint64_t DumpAddress = 0x7f0000000000ull;
alignas(4096) std::array<std::byte, 65536> RecordedPixels{};
alignas(4096) std::array<std::byte, 65536> SplitPixels{};
alignas(256) std::array<std::byte, Width * Height * 4> Pixels{};
alignas(256) std::array<std::byte, 128 * 128 * 4> DepthMemory{};
alignas(256) std::array<std::byte, 256 * 256> StencilMemory{};
alignas(256) std::array<std::uint32_t, Width * Height * 4> Stores{};

alignas(256) constexpr std::array<std::uint32_t, 6> VertexCode{
    0xe0382000, 0x80000005, 0xbf8c3f70, 0xf80008cf, 0x03020100, 0xbf810000,
};

alignas(256) constexpr std::array<std::uint32_t, 4> PlainPixelCode{
    0x7e0e02f2, 0xf800180f, 0x07070707, 0xbf810000,
};

alignas(256) constexpr std::array<std::uint32_t, 12> StoringPixelCode{
    0x7e040f00, 0x7e060f01, 0x34060686, 0x4a040702, 0x34040482, 0x7e080281, 0xe0705000, 0x80000402,
    0x7e0e02f2, 0xf800180f, 0x07070707, 0xbf810000,
};

alignas(256) constexpr std::array<std::uint32_t, 7> ColumnPixelCode{
    0x7e040f00, 0x7e0e02f2, 0xf8000082, 0x00000200, 0xf800180f, 0x07070707, 0xbf810000,
};

using Vertex = std::array<float, 4>;
using Triangle = std::array<Vertex, 3>;
alignas(256) constexpr Triangle Middle{{{-1.0f, -1.0f, 0.5f, 1.0f}, {3.0f, -1.0f, 0.5f, 1.0f}, {-1.0f, 3.0f, 0.5f, 1.0f}}};
alignas(256) constexpr Triangle Near{{{-1.0f, -1.0f, 0.25f, 1.0f}, {3.0f, -1.0f, 0.25f, 1.0f}, {-1.0f, 3.0f, 0.25f, 1.0f}}};
alignas(256) constexpr Triangle FarCorner{{{-1.0f, -1.0f, 0.75f, 1.0f}, {1.0f, -1.0f, 0.75f, 1.0f}, {-1.0f, 1.0f, 0.75f, 1.0f}}};

std::array<std::uint32_t, 4> BufferDescriptor(const void* data, std::uint32_t stride, std::uint32_t count) {
    const auto address = reinterpret_cast<std::uintptr_t>(data);
    return {static_cast<std::uint32_t>(address), static_cast<std::uint32_t>((address >> 32u) & 0xffffu) | (stride << 16u), count, stride == 0u ? 0x31016facu : 0x01016facu};
}

VkPipelineColorBlendAttachmentState Blend(VkBlendFactor source, VkBlendFactor destination, VkBlendFactor sourceAlpha, VkBlendFactor destinationAlpha) {
    VkPipelineColorBlendAttachmentState blend{};
    blend.blendEnable = VK_TRUE;
    blend.srcColorBlendFactor = source;
    blend.dstColorBlendFactor = destination;
    blend.colorBlendOp = VK_BLEND_OP_ADD;
    blend.srcAlphaBlendFactor = sourceAlpha;
    blend.dstAlphaBlendFactor = destinationAlpha;
    blend.alphaBlendOp = VK_BLEND_OP_ADD;
    blend.colorWriteMask = 0xf;
    return blend;
}

AgcDriver::Graphics::ColorTarget SwapAltTarget() {
    const AgcDriver::Graphics::ColorTargetLayout layout(Width, Height, AgcDriver::Graphics::ColorTileMode::RenderTarget, 2);
    Require(layout.Bytes() <= SplitPixels.size(), "the two-channel color target does not fit its backing");
    const auto address = reinterpret_cast<std::uintptr_t>(SplitPixels.data());
    AgcDriver::Registers cx;
    cx[0x318] = static_cast<std::uint32_t>(address >> 8u);
    cx[0x31b] = 0;
    cx[0x31c] = (3u << 2u) | (1u << 11u) | 0x8000u;
    cx[0x31d] = 0;
    cx[0x3b0] = ((Width - 1u) << 14u) | (Height - 1u);
    cx[0x3b8] = 0x4dc6c000u;
    cx[0x390] = static_cast<std::uint32_t>(address >> 40u);
    const auto color = AgcDriver::Graphics::DecodeColorBuffer(cx, 0);
    Require(color.format == VK_FORMAT_R8G8_UNORM && color.componentMapping == 0xecu && color.elementBytes == 2u && color.bytes == layout.Bytes(), "the 8_8 SWAP_ALT target did not decode as a two-channel surface holding the x and w exports");
    return color;
}

enum class Target { Rgba, SwapAlt };

struct Pass {
    Masks quadSampleMask{1, 1, 1, 1};
    std::span<const Vertex> vertices = Middle;
    std::span<const std::uint32_t> pixelCode = PlainPixelCode;
    std::uint32_t shaderControl = 0u;
    bool depthTest = false;
    bool depthWrite = false;
    VkCompareOp depthCompare = VK_COMPARE_OP_ALWAYS;
    VkStencilOpState stencil{VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS, 0xffu, 0u, 0u};
    Target target = Target::Rgba;
    bool splitBlend = false;
    bool resident = true;
    bool replayStencil = false;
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
    state.samples = 1;
    state.quadSampleMask = pass.quadSampleMask;
    state.pixelEarlyZ = AgcDriver::Graphics::PixelEarlyZ(pass.shaderControl);
    state.pixelKill = (pass.shaderControl & 0x40u) != 0u;
    state.blend.colorWriteMask = 15;
    if (pass.target == Target::SwapAlt) {
        state.color = SwapAltTarget();
        state.blend = pass.splitBlend ? Blend(VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO) : Blend(VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA);
    } else if (pass.resident) {
        const AgcDriver::Graphics::ColorTargetLayout layout(Width, Height, AgcDriver::Graphics::ColorTileMode::RenderTarget, 4);
        Require(layout.Bytes() <= RecordedPixels.size(), "the tiled color target does not fit its backing");
        state.color = {reinterpret_cast<std::uintptr_t>(RecordedPixels.data()), {Width, Height}, VK_FORMAT_R8G8B8A8_UNORM, layout.Bytes(), 0xe4u};
        state.color.surfaceAddress = state.color.address;
        state.color.surfaceExtent = state.color.extent;
        state.color.tileMode = AgcDriver::Graphics::ColorTileMode::RenderTarget;
    } else {
        state.color = {reinterpret_cast<std::uintptr_t>(Pixels.data()), {Width, Height}, VK_FORMAT_R8G8B8A8_UNORM, Pixels.size(), 0xe4u};
    }
    state.colors = {state.color};
    state.hasColorTarget = true;
    state.blends = {state.blend};
    state.depth = AgcDriver::Graphics::DepthTarget{reinterpret_cast<std::uintptr_t>(DepthMemory.data()), reinterpret_cast<std::uintptr_t>(StencilMemory.data()), {Width, Height}, VK_FORMAT_D32_SFLOAT_S8_UINT, 0.0f, 0};
    state.stencilTest = true;
    state.stencilFront = pass.stencil;
    state.stencilBack = pass.stencil;
    state.depthTest = pass.depthTest;
    state.depthWrite = pass.depthWrite;
    state.depthCompare = pass.depthCompare;
    const AgcDriver::Registers registers{{0x1b3, Positions}, {0x1b4, Positions}, {0x1b6, 0u}, {0x1c5, 9u}, {0x203, pass.shaderControl}};
    auto pixel = AgcDriver::Graphics::DecodePixelStageInfo(registers, AgcDriver::Graphics::ExportMappings(state));
    Require(pixel.earlyZ == state.pixelEarlyZ, "the pixel stage and the decoded state disagree on early Z");
    pixel.quadPixelMask = AgcDriver::Graphics::QuadPixelMask(state);
    pixel.quadSampleMask = AgcDriver::Graphics::QuadSampleMasks(state, {}, context.staticSampleMaskStopsShading);
    std::vector<std::uint32_t> pixelUserData(4, 0u);
    const auto stores = BufferDescriptor(Stores.data(), 0u, static_cast<std::uint32_t>(sizeof(Stores)));
    std::copy(stores.begin(), stores.end(), pixelUserData.begin());
    auto pixelTarget = target;
    if (pass.replayStencil) {
        std::vector<std::uint32_t> capabilities(pixelTarget.supportedCapabilities.begin(), pixelTarget.supportedCapabilities.end());
        std::erase(capabilities, static_cast<std::uint32_t>(spv::CapabilityStencilExportEXT));
        pixelTarget.supportedCapabilities = capabilities;
    }
    const std::array<ShaderRecompiler::MemoryRegion, 1> pixelMemory{{{reinterpret_cast<std::uintptr_t>(pass.pixelCode.data()), std::as_bytes(pass.pixelCode)}}};
    ShaderRecompiler::RecompileRequest fragment{
        {ShaderStage::Fragment, reinterpret_cast<std::uintptr_t>(pass.pixelCode.data()), pass.pixelCode, 0, {}},
        {WaveSize, 0, pixelUserData, std::nullopt, pixel, std::nullopt, pixelMemory},
        pixelTarget,
        PixelPushLayout(vertexPush, pixelTarget)
    };
    fragment.useCache = false;
    built->pixel = ShaderRecompiler::Recompile(fragment);
    Require(built->pixel.stencilReferences.empty() != pass.replayStencil, pass.replayStencil ? "the stencil-exporting program was not replayed per reference" : "a program without a stencil export was replayed per reference");
    built->pixelPushOffset = PixelPushOffset(vertexPush, pixelTarget);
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

struct Count {
    std::string refusal;
    std::uint64_t samples = 0;
    std::uint64_t before = 0;
};

Count Counted(AgcDriver::VulkanDevice& device, std::span<const Pass> passes, const std::function<void(AgcDriver::Graphics::Context&)>& alter = {}, const std::function<void(AgcDriver::Graphics::Recorder&, std::size_t)>& between = {}) {
    auto context = device.graphicsContext();
    if (alter) alter(context);
    std::vector<std::unique_ptr<Built>> built;
    for (const auto& pass : passes) built.push_back(Build(device, context, pass));
    device.WaitIdle();
    Stores.fill(0);
    const std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
    AgcDriver::Graphics::Recorder recorder(context);
    recorder.Activate();
    context.recorder = &recorder;
    recorder.CountSamples();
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

void RequireCount(const Count& count, std::uint64_t expected, const std::string& what) {
    Require(count.refusal.empty(), what + " was refused: " + count.refusal);
    Require(count.samples == expected, what + " counted " + std::to_string(count.samples) + " samples, expected " + std::to_string(expected));
}

void RequireDumps(const AgcDriver::Graphics::Context& context, AgcDriver::VulkanDevice& device, std::span<const Pass> passes, std::span<const std::uint64_t> expected, const std::string& what) {
    auto dump = std::make_shared<AgcDriver::Graphics::Buffer>(context, 256 * passes.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
    std::memset(dump->Bytes().data(), 0, dump->Bytes().size());
    const auto result = Counted(device, passes, {}, [&](AgcDriver::Graphics::Recorder& recorder, std::size_t index) {
        Require(recorder.DumpSamples(dump->DeviceAddress() + 256 * index, DumpAddress + 256 * index), what + ": a dump after draw " + std::to_string(index) + " was not made on the GPU");
    });
    RequireCount(result, expected.back(), what);
    if (!context.occlusionQueryPrecise) return;
    for (std::size_t index = 0; index < passes.size(); ++index) {
        std::uint64_t word = 0;
        std::memcpy(&word, dump->Bytes().data() + 256 * index, sizeof(word));
        const auto dumped = (word & ~(1ull << 63u)) - result.before;
        Require(dumped == expected[index], what + ": the dump after draw " + std::to_string(index) + " read " + std::to_string(dumped) + " samples, expected " + std::to_string(expected[index]));
    }
}

}

int main() {
    try {
        const auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        const auto context = device->graphicsContext();
        const VkStencilOpState replace{VK_STENCIL_OP_KEEP, VK_STENCIL_OP_REPLACE, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS, 0xffu, 0xffu, Reference};
        const VkStencilOpState zero{VK_STENCIL_OP_ZERO, VK_STENCIL_OP_ZERO, VK_STENCIL_OP_ZERO, VK_COMPARE_OP_ALWAYS, 0xffu, 0xffu, 0u};
        const auto prepare = [&] {
            Pass reset;
            reset.vertices = Near;
            reset.depthTest = true;
            reset.depthWrite = true;
            reset.stencil = zero;
            Draw(*device, reset);
            Pass corner = reset;
            corner.vertices = FarCorner;
            corner.stencil = replace;
            Draw(*device, corner);
        };
        prepare();
        Pixels.fill(std::byte{0});
        Pass probe;
        probe.vertices = FarCorner;
        Draw(*device, probe);
        std::array<bool, Width * Height> region{};
        for (std::uint32_t pixel = 0; pixel < Width * Height; ++pixel) region[pixel] = Pixels[pixel * 4u] != std::byte{0};
        const auto inside = [&](std::uint32_t x, std::uint32_t y) { return region[y * Width + x]; };
        const auto insideCount = CountWhere(inside);
        Require(insideCount != 0u && insideCount != Width * Height, "the corner triangle did not split the target");
        prepare();
        std::size_t checks = 0;
        Pass single;
        single.target = Target::SwapAlt;
        single.depthTest = true;
        single.depthCompare = VK_COMPARE_OP_LESS;
        Pass split = single;
        split.splitBlend = true;
        Require(!AgcDriver::Graphics::SplitsAlternateAlpha(Build(*device, context, single)->state) && AgcDriver::Graphics::SplitsAlternateAlpha(Build(*device, context, split)->state), "the blends of the two-channel target do not split as the test expects");
        RequireCount(Counted(*device, single), insideCount, "a blend of one equation into an 8_8 SWAP_ALT target under a LESS test");
        RequireCount(Counted(*device, split), insideCount, "a separate alpha blend into an 8_8 SWAP_ALT target under a LESS test, drawn in a pass per channel");
        checks += 2;
        {
            const std::array<Pass, 3> passes{split, single, split};
            const std::array<std::uint64_t, 3> expected{insideCount, 2u * insideCount, 3u * insideCount};
            RequireDumps(context, *device, passes, expected, "split and unsplit draws into an 8_8 SWAP_ALT target with a dump after each");
            checks += 1;
        }
        const bool keptCounts = context.bufferDeviceAddress && context.pushDescriptors && context.limits.maxBoundDescriptorSets > AgcDriver::Graphics::KeptPixelDescriptorSet;
        if (keptCounts) {
            Pass kept;
            kept.quadSampleMask = {1, 0, 0, 1};
            kept.pixelCode = StoringPixelCode;
            kept.shaderControl = EarlyZThenLateZ;
            kept.depthTest = true;
            kept.depthCompare = VK_COMPARE_OP_LESS;
            const auto keptPassing = CountWhere([&](std::uint32_t x, std::uint32_t y) { return Covered(0x9u, x, y) && inside(x, y); });
            const auto cellsBefore = AgcDriver::Graphics::Recorder::SampleDumpCounts().keptPixelCells;
            const std::array<Pass, 4> passes{kept, split, kept, split};
            const std::array<std::uint64_t, 4> expected{keptPassing, keptPassing + insideCount, 2u * keptPassing + insideCount, 2u * keptPassing + 2u * insideCount};
            RequireDumps(context, *device, passes, expected, "quad-masked storing draws counted in their pixel program between split draws into an 8_8 SWAP_ALT target, with a dump after each");
            Require(AgcDriver::Graphics::Recorder::SampleDumpCounts().keptPixelCells >= cellsBefore + 2u, "the quad-masked storing draws were not counted in their pixel program");
            auto keptSplit = kept;
            keptSplit.target = Target::SwapAlt;
            keptSplit.splitBlend = true;
            const auto refused = Counted(*device, keptSplit);
            Require(refused.refusal.find("whose shaders write memory is not implemented") != std::string::npos && refused.samples == 0u, "a quad-masked storing draw counted in its pixel program was drawn once per channel of an 8_8 SWAP_ALT target, so its program would count twice: " + (refused.refusal.empty() ? std::to_string(refused.samples) + " samples" : refused.refusal));
            checks += 2;
        } else {
            std::puts("the device cannot count samples in a pixel program: quad-masked draws beside split draws not tested");
        }
        {
            const auto inexactBefore = AgcDriver::Graphics::Recorder::SampleDumpCounts().inexactDraws;
            const auto batchWide = Counted(*device, split, [](AgcDriver::Graphics::Context& changed) { changed.bufferDeviceAddress = false; });
            Require(batchWide.refusal.empty() && batchWide.samples != 0u, "a split draw counted by one query per batch was refused or counted nothing: " + batchWide.refusal);
            Require(AgcDriver::Graphics::Recorder::SampleDumpCounts().inexactDraws == inexactBefore + 1u, "a split draw whose second pass one query per batch counts again was not counted as inexact");
            checks += 1;
        }
        {
            Pass replayed;
            replayed.pixelCode = ColumnPixelCode;
            replayed.shaderControl = StencilExport;
            replayed.stencil = {VK_STENCIL_OP_KEEP, VK_STENCIL_OP_REPLACE, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS, 0xffu, 0xffu, 0u};
            replayed.replayStencil = true;
            Pass column;
            column.stencil = {VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_EQUAL, 0xffu, 0u, 5u};
            const std::array<Pass, 2> passes{replayed, column};
            const std::array<std::uint64_t, 2> expected{static_cast<std::uint64_t>(Width) * Height, static_cast<std::uint64_t>(Width) * Height + Height};
            RequireDumps(context, *device, passes, expected, "a stencil export of each pixel's column replayed per reference, then a draw under an EQUAL test of column 5");
            if (!context.graphicsPipelineLibrary || !context.dynamicColorWriteMask) std::puts("the device draws no stencil replay one bit per pass");
            checks += 1;
            prepare();
        }
        std::printf("split draw sample tests passed: %zu checks\n", checks);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
