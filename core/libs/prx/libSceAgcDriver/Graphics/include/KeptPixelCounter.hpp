#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_KEPTPIXELCOUNTER_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_KEPTPIXELCOUNTER_HPP

#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Shaders.hpp"
#include "prx/libSceAgcDriver/Graphics/include/State.hpp"
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace AgcDriver::Graphics {

// The set after the bindless image heap's (set 4), which a pixel program may use alongside the count.
inline constexpr std::uint32_t KeptPixelDescriptorSet = 5u;

struct KeptPixelPatch {
    bool counted = false;
    std::uint8_t keptPixels = 0xfu;
    bool coverage = false;
    bool perSample = false;
    bool subgroupSum = false;
    bool operator==(const KeptPixelPatch&) const = default;
};

struct KeptPixelModule {
    std::string problem;
    std::uint32_t version = 0;
    bool earlyFragmentTests = false;
    bool sampleMaskInput = false;
    bool sampleMaskOutput = false;
    bool shadesPerSample = false;
    bool demote = false;
};

[[nodiscard]] KeptPixelModule ScanKeptPixelModule(std::span<const std::uint32_t> words);
[[nodiscard]] KeptPixelModule FragmentModuleFacts(std::span<const CompiledShader> shaders);
[[nodiscard]] std::uint8_t KeptPixelBits(const State& state);
[[nodiscard]] bool NeedsKeptPixelCount(const Context& context, const State& state, std::span<const CompiledShader> shaders);
[[nodiscard]] std::string KeptPixelCounterRefusal(const Context& context, const State& state, std::span<const CompiledShader> shaders);
[[nodiscard]] KeptPixelPatch KeptPixelPatchFor(const Context& context, const State& state, std::span<const CompiledShader> shaders);
[[nodiscard]] std::vector<std::uint32_t> WithKeptPixelCounter(std::span<const std::uint32_t> words, const KeptPixelPatch& patch);
[[nodiscard]] std::string KeptPixelModuleProblem(std::span<const std::uint32_t> words, const KeptPixelPatch& patch);
[[nodiscard]] std::string KeptPixelState(const State& state, std::span<const CompiledShader> shaders);
VkDescriptorSetLayout KeptPixelSetLayout(const Context& context);
std::shared_ptr<Buffer> KeptPixelSink(const Context& context);
void PushKeptPixelCell(const Context& context, VkCommandBuffer commands, VkPipelineLayout layout, KeptPixelCell cell);
void ReleaseKeptPixelCounter(VkDevice device);

}

#endif
