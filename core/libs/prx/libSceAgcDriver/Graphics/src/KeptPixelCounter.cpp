#define SPV_ENABLE_UTILITY_CODE
#include <spirv/unified1/spirv.hpp>
#undef SPV_ENABLE_UTILITY_CODE
#include "prx/libSceAgcDriver/Graphics/include/KeptPixelCounter.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Draw.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Pipeline.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Resources.hpp"
#include "SpirvBackend/SpirvAnalysis.hpp"
#include "BindlessImageAbi.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace AgcDriver::Graphics {

static_assert(KeptPixelDescriptorSet == ShaderRecompiler::BindlessImageAbi::HeapDescriptorSet + 1u && KeptPixelDescriptorSet > ShaderRecompiler::MeshWindowDescriptorSet && KeptPixelDescriptorSet > ShaderRecompiler::PixelFunctionLdsDescriptorSet);

namespace {

struct Instruction {
    std::size_t at;
    std::uint32_t count;
    spv::Op op;
};

std::vector<Instruction> instructionsOf(std::span<const std::uint32_t> words, std::string& problem) {
    std::vector<Instruction> list;
    if (words.size() < 5 || words[0] != spv::MagicNumber) {
        problem = "its SPIR-V has no valid header";
        return list;
    }
    for (std::size_t cursor = 5; cursor < words.size();) {
        const auto count = words[cursor] >> 16u;
        if (count == 0 || count > words.size() - cursor) {
            problem = "its SPIR-V has a truncated instruction";
            list.clear();
            return list;
        }
        list.push_back({cursor, count, static_cast<spv::Op>(words[cursor] & 0xffffu)});
        cursor += count;
    }
    return list;
}

std::size_t stringWords(std::span<const std::uint32_t> words, std::size_t first, std::size_t end) {
    for (std::size_t word = first; word < end; ++word) {
        const auto value = words[word];
        if ((value & 0xffu) == 0u || (value & 0xff00u) == 0u || (value & 0xff0000u) == 0u || (value & 0xff000000u) == 0u) return word + 1 - first;
    }
    return end - first;
}

bool annotationOrEarlier(spv::Op op) {
    switch (op) {
    case spv::OpCapability:
    case spv::OpExtension:
    case spv::OpExtInstImport:
    case spv::OpMemoryModel:
    case spv::OpEntryPoint:
    case spv::OpExecutionMode:
    case spv::OpExecutionModeId:
    case spv::OpString:
    case spv::OpSourceExtension:
    case spv::OpSource:
    case spv::OpSourceContinued:
    case spv::OpName:
    case spv::OpMemberName:
    case spv::OpModuleProcessed:
    case spv::OpDecorate:
    case spv::OpMemberDecorate:
    case spv::OpDecorationGroup:
    case spv::OpGroupDecorate:
    case spv::OpGroupMemberDecorate:
    case spv::OpDecorateId:
    case spv::OpDecorateString:
    case spv::OpMemberDecorateString:
        return true;
    default:
        return false;
    }
}

std::string literalOf(const std::uint32_t* at, std::size_t words) {
    std::string text;
    for (std::size_t index = 0; index < words * 4u; ++index) {
        const auto character = static_cast<char>((at[index / 4u] >> ((index % 4u) * 8u)) & 0xffu);
        if (character == '\0') break;
        text.push_back(character);
    }
    return text;
}

std::uint32_t word(spv::Op op, std::uint32_t count) {
    return (count << 16u) | static_cast<std::uint32_t>(op);
}

const CompiledShader* fragmentOf(std::span<const CompiledShader> shaders) {
    for (const auto& shader : shaders) {
        if (shader.stage == ShaderRecompiler::ShaderStage::Fragment && shader.program != nullptr) return &shader;
    }
    return nullptr;
}

struct ModuleMemo {
    std::mutex mutex;
    std::map<std::pair<std::uint64_t, std::uint64_t>, KeptPixelModule> modules;
};

ModuleMemo& moduleMemo() {
    static ModuleMemo memo;
    return memo;
}

KeptPixelModule moduleFacts(const ShaderRecompiler::RecompileResult& program) {
    const auto identity = program.Identity();
    if (identity.Empty()) return ScanKeptPixelModule(program.spirv.Words());
    auto& memo = moduleMemo();
    const std::pair key{identity.low, identity.high};
    {
        std::lock_guard lock(memo.mutex);
        const auto found = memo.modules.find(key);
        if (found != memo.modules.end()) return found->second;
    }
    auto facts = ScanKeptPixelModule(program.spirv.Words());
    std::lock_guard lock(memo.mutex);
    if (memo.modules.size() >= 4096) memo.modules.clear();
    memo.modules.emplace(key, facts);
    return facts;
}

std::uint64_t storageBuffers(const ShaderRecompiler::RecompileResult& program) {
    std::uint64_t count = program.functionLdsBuffer ? 1u : 0u;
    for (const auto& binding : program.bindings) {
        if (binding.kind == ShaderRecompiler::DescriptorKind::StorageBuffer) count += binding.count;
    }
    return count;
}

std::uint64_t resourcesOf(const ShaderRecompiler::RecompileResult& program) {
    std::uint64_t count = program.functionLdsBuffer ? 1u : 0u;
    for (const auto& binding : program.bindings) {
        if (binding.kind != ShaderRecompiler::DescriptorKind::Sampler) count += binding.count;
    }
    return count;
}

std::string refusalAt(const Context& context, const State& state, std::span<const CompiledShader> shaders, const KeptPixelModule& facts) {
    static const bool disabled = std::getenv("APS5_NO_KEPT_PIXEL_COUNTER") != nullptr;
    if (disabled) return "APS5_NO_KEPT_PIXEL_COUNTER is set";
    const auto* fragment = fragmentOf(shaders);
    if (fragment == nullptr) return "the draw has no pixel program to count in";
    if (!context.pushDescriptors) return "the device lacks VK_KHR_push_descriptor, which binds the count";
    if (context.limits.maxBoundDescriptorSets <= KeptPixelDescriptorSet) return "the device binds " + std::to_string(context.limits.maxBoundDescriptorSets) + " descriptor sets, and the count takes set " + std::to_string(KeptPixelDescriptorSet);
    std::uint64_t allStorage = 1;
    for (const auto& shader : shaders) {
        if (shader.program != nullptr) allStorage += storageBuffers(*shader.program);
    }
    if (UsesMeshWindow(shaders)) ++allStorage;
    if (storageBuffers(*fragment->program) + 1u > context.limits.maxPerStageDescriptorStorageBuffers || allStorage > context.limits.maxDescriptorSetStorageBuffers) return "the count's storage buffer exceeds the device's storage buffer limits";
    if (resourcesOf(*fragment->program) + state.colors.size() + 1u > context.limits.maxPerStageResources) return "the count's storage buffer exceeds the device's pixel stage resource limit";
    if (!fragment->program->stencilReferences.empty()) return "the pixel program replays stencil references, drawing every primitive once per reference";
    if (!facts.problem.empty()) return "the pixel program's module cannot take the count: " + facts.problem;
    if (state.mergedCoverage || state.truncatedCoverage) return "the draw reduces a multisampled coverage to fewer color samples";
    const auto full = (1u << state.samples) - 1u;
    if (!std::ranges::all_of(state.quadSampleMask, [&](std::uint16_t mask) { return (mask & full) == 0u || (mask & full) == full; })) return "a pixel of the sample mask keeps some but not all of its samples";
    const bool counts = KeptPixelBits(state) != 0u;
    if (counts && state.samples > 1u) {
        if (!context.postDepthCoverage) return "counting the passing samples of a multisampled draw needs VK_EXT_post_depth_coverage, which the device lacks";
        if (facts.sampleMaskInput) return "the pixel program reads its coverage, which the post-depth coverage the count needs would change (the console gives it before the depth tests)";
        if (state.depth.has_value() && state.depthBoundsTest) return "the depth bounds test of a multisampled draw is not known to be part of the post-depth coverage the count reads";
        if ((state.perSampleShading || facts.shadesPerSample) && !context.sampleRateShading) return "counting per sample needs the sampleRateShading feature, which the device lacks";
    }
    if (counts && facts.sampleMaskOutput) return "the pixel program writes a sample mask (a mask export or alpha-to-coverage), whose effect on the console's count is not measured";
    return {};
}

struct KeptPixelDevice {
    Context context;
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    std::shared_ptr<Buffer> sink;
    PFN_vkCmdPushDescriptorSetKHR push = nullptr;
};

std::mutex& keptPixelMutex() {
    static std::mutex mutex;
    return mutex;
}

std::unordered_map<VkDevice, KeptPixelDevice>& keptPixelDevices() {
    static std::unordered_map<VkDevice, KeptPixelDevice> devices;
    return devices;
}

}

KeptPixelModule ScanKeptPixelModule(std::span<const std::uint32_t> words) {
    KeptPixelModule facts;
    std::string problem;
    const auto list = instructionsOf(words, problem);
    if (!problem.empty()) {
        facts.problem = problem;
        return facts;
    }
    facts.version = words[1];
    std::uint32_t entryPoints = 0;
    std::uint32_t model = ~0u;
    std::uint32_t entry = 0;
    std::uint32_t memoryModel = ~0u;
    bool memberBuiltin = false;
    bool functions = false;
    std::unordered_map<std::uint32_t, std::uint32_t> builtins;
    std::unordered_map<std::uint32_t, std::uint32_t> storage;
    std::unordered_set<std::uint32_t> interface;
    std::vector<std::uint32_t> sampled;
    for (const auto& instruction : list) {
        const auto* at = words.data() + instruction.at;
        switch (instruction.op) {
        case spv::OpCapability:
            if (instruction.count >= 2 && at[1] == spv::CapabilityDemoteToHelperInvocation) facts.demote = true;
            break;
        case spv::OpMemoryModel:
            if (instruction.count >= 3) memoryModel = at[2];
            break;
        case spv::OpEntryPoint:
            ++entryPoints;
            if (instruction.count >= 3) {
                model = at[1];
                entry = at[2];
                const auto name = stringWords(words, instruction.at + 3, instruction.at + instruction.count);
                interface.insert(at + 3 + name, at + instruction.count);
            }
            break;
        case spv::OpExecutionMode:
            if (instruction.count >= 3 && at[1] == entry && at[2] == spv::ExecutionModeEarlyFragmentTests) facts.earlyFragmentTests = true;
            break;
        case spv::OpDecorate:
            if (instruction.count >= 4 && at[2] == spv::DecorationBuiltIn) builtins[at[1]] = at[3];
            else if (instruction.count >= 3 && at[2] == spv::DecorationSample) sampled.push_back(at[1]);
            break;
        case spv::OpMemberDecorate:
            if (instruction.count >= 5 && at[3] == spv::DecorationBuiltIn) memberBuiltin = true;
            break;
        case spv::OpFunction:
            functions = true;
            break;
        case spv::OpVariable:
            if (!functions && instruction.count >= 4) storage[at[2]] = at[3];
            break;
        default:
            break;
        }
    }
    for (const auto variable : sampled) {
        const auto found = storage.find(variable);
        if (found != storage.end() && found->second == spv::StorageClassInput && interface.contains(variable)) facts.shadesPerSample = true;
    }
    for (const auto& [variable, builtin] : builtins) {
        const auto found = storage.find(variable);
        if (found == storage.end()) continue;
        const bool input = found->second == spv::StorageClassInput;
        const bool output = found->second == spv::StorageClassOutput;
        if (builtin == spv::BuiltInSampleMask) {
            facts.sampleMaskInput = facts.sampleMaskInput || input;
            facts.sampleMaskOutput = facts.sampleMaskOutput || output;
        } else if ((builtin == spv::BuiltInSampleId || builtin == spv::BuiltInSamplePosition) && input && interface.contains(variable)) {
            facts.shadesPerSample = true;
        }
    }
    if (facts.version < 0x00010300u) facts.problem = "its SPIR-V is older than 1.3";
    else if (entryPoints != 1u) facts.problem = "it has " + std::to_string(entryPoints) + " entry points";
    else if (model != spv::ExecutionModelFragment) facts.problem = "its entry point is not a fragment one";
    else if (memoryModel != spv::MemoryModelGLSL450) facts.problem = "it does not use the GLSL450 memory model";
    else if (memberBuiltin) facts.problem = "it declares a built-in as a block member";
    return facts;
}

KeptPixelModule FragmentModuleFacts(std::span<const CompiledShader> shaders) {
    const auto* fragment = fragmentOf(shaders);
    return fragment != nullptr ? moduleFacts(*fragment->program) : KeptPixelModule{"there is no pixel program"};
}

std::uint8_t KeptPixelBits(const State& state) {
    const auto full = (1u << state.samples) - 1u;
    std::uint8_t bits = 0;
    for (std::uint32_t pixel = 0; pixel < state.quadSampleMask.size(); ++pixel) {
        if ((state.quadSampleMask[pixel] & full) != 0u) bits = static_cast<std::uint8_t>(bits | (1u << pixel));
    }
    return bits;
}

bool NeedsKeptPixelCount(const Context& context, const State& state, std::span<const CompiledShader> shaders) {
    return !state.rasterizerDiscard && SampleMaskAfterEarlyTests(context, state, shaders);
}

std::string KeptPixelCounterRefusal(const Context& context, const State& state, std::span<const CompiledShader> shaders) {
    if (!NeedsKeptPixelCount(context, state, shaders)) return "the draw's host tests count its samples as the console's do";
    return refusalAt(context, state, shaders, FragmentModuleFacts(shaders));
}

KeptPixelPatch KeptPixelPatchFor(const Context& context, const State& state, std::span<const CompiledShader> shaders) {
    if (!NeedsKeptPixelCount(context, state, shaders)) return {};
    const auto* fragment = fragmentOf(shaders);
    if (fragment == nullptr) return {};
    const auto facts = moduleFacts(*fragment->program);
    if (!refusalAt(context, state, shaders, facts).empty()) return {};
    KeptPixelPatch patch;
    patch.counted = true;
    patch.keptPixels = KeptPixelBits(state);
    const bool counts = patch.keptPixels != 0u;
    patch.coverage = counts && state.samples > 1u;
    patch.perSample = patch.coverage && (state.perSampleShading || facts.shadesPerSample);
    const auto operations = static_cast<VkSubgroupFeatureFlags>(VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT);
    patch.subgroupSum = counts && (context.subgroup.supportedStages & VK_SHADER_STAGE_FRAGMENT_BIT) != 0 && (context.subgroup.supportedOperations & operations) == operations;
    return patch;
}

std::vector<std::uint32_t> WithKeptPixelCounter(std::span<const std::uint32_t> words, const KeptPixelPatch& patch) {
    Require(patch.counted, "a kept-pixel counter patch that counts nothing");
    std::string problem;
    const auto list = instructionsOf(words, problem);
    Require(problem.empty(), "the kept-pixel counter cannot patch the fragment module: " + problem);
    const auto facts = ScanKeptPixelModule(words);
    Require(facts.problem.empty(), "the kept-pixel counter cannot patch the fragment module: " + facts.problem);
    const bool counts = patch.keptPixels != 0u;
    const bool parity = patch.keptPixels != 0xfu && counts;
    const auto none = list.size();
    std::size_t lastCapability = none, lastExtension = none, entryPoint = none, firstFunction = none, firstDeclaration = none;
    std::set<std::uint32_t> capabilities;
    std::unordered_set<std::string> extensions;
    std::uint32_t entryFunction = 0;
    bool earlyTests = false, postDepth = false;
    std::uint32_t boolType = 0, u32Type = 0, i32Type = 0, f32Type = 0, v4f32Type = 0;
    std::map<std::pair<std::uint32_t, std::uint32_t>, std::uint32_t> pointers;
    std::unordered_map<std::uint32_t, std::uint32_t> builtins;
    std::unordered_map<std::uint32_t, std::pair<std::uint32_t, std::uint32_t>> variables;
    std::unordered_map<std::uint32_t, std::uint32_t> pointees;
    for (std::size_t index = 0; index < list.size(); ++index) {
        const auto& instruction = list[index];
        const auto* at = words.data() + instruction.at;
        if (firstDeclaration == none && !annotationOrEarlier(instruction.op)) firstDeclaration = index;
        switch (instruction.op) {
        case spv::OpCapability:
            lastCapability = index;
            capabilities.insert(at[1]);
            break;
        case spv::OpExtension: {
            lastExtension = index;
            extensions.insert(literalOf(at + 1, instruction.count - 1u));
            break;
        }
        case spv::OpEntryPoint:
            entryPoint = index;
            entryFunction = at[2];
            break;
        case spv::OpExecutionMode:
            if (at[1] == entryFunction && at[2] == spv::ExecutionModeEarlyFragmentTests) earlyTests = true;
            if (at[1] == entryFunction && at[2] == spv::ExecutionModePostDepthCoverage) postDepth = true;
            break;
        case spv::OpDecorate:
            if (instruction.count >= 4 && at[2] == spv::DecorationBuiltIn) builtins[at[1]] = at[3];
            break;
        case spv::OpTypeBool:
            boolType = at[1];
            break;
        case spv::OpTypeInt:
            if (at[2] == 32u && at[3] == 0u) u32Type = at[1];
            if (at[2] == 32u && at[3] == 1u) i32Type = at[1];
            break;
        case spv::OpTypeFloat:
            if (instruction.count == 3 && at[2] == 32u) f32Type = at[1];
            break;
        case spv::OpTypeVector:
            if (f32Type != 0 && at[2] == f32Type && at[3] == 4u) v4f32Type = at[1];
            break;
        case spv::OpTypePointer:
            pointers.emplace(std::pair{at[2], at[3]}, at[1]);
            pointees[at[1]] = at[3];
            break;
        case spv::OpVariable:
            if (firstFunction == none) variables[at[2]] = {at[1], at[3]};
            break;
        case spv::OpFunction:
            if (firstFunction == none) firstFunction = index;
            break;
        default:
            break;
        }
    }
    Require(entryPoint != none && firstFunction != none && firstDeclaration != none, "the kept-pixel counter found no entry point or function in the fragment module");
    auto next = words[3];
    const auto fresh = [&] { return next++; };
    std::vector<std::uint32_t> types, decorations, interface;
    std::vector<std::uint32_t> newCapabilities;
    const auto typeOf = [&](std::uint32_t& id, std::initializer_list<std::uint32_t> body, spv::Op op) {
        if (id != 0) return;
        id = fresh();
        types.push_back(word(op, static_cast<std::uint32_t>(body.size()) + 2u));
        types.push_back(id);
        types.insert(types.end(), body.begin(), body.end());
    };
    typeOf(boolType, {}, spv::OpTypeBool);
    typeOf(u32Type, {32u, 0u}, spv::OpTypeInt);
    if (parity) {
        typeOf(f32Type, {32u}, spv::OpTypeFloat);
        if (v4f32Type == 0) {
            v4f32Type = fresh();
            types.insert(types.end(), {word(spv::OpTypeVector, 4), v4f32Type, f32Type, 4u});
        }
    }
    const auto constant = [&](std::uint32_t value) {
        const auto id = fresh();
        types.insert(types.end(), {word(spv::OpConstant, 4), u32Type, id, value});
        return id;
    };
    const auto zero = constant(0u);
    const auto one = constant(1u);
    const auto two = constant(2u);
    const auto subgroupScope = constant(spv::ScopeSubgroup);
    const auto deviceScope = constant(spv::ScopeDevice);
    const auto keptConstant = constant(patch.keptPixels);
    const auto pointer = [&](std::uint32_t storageClass, std::uint32_t pointee) {
        const auto found = pointers.find({storageClass, pointee});
        if (found != pointers.end()) return found->second;
        const auto id = fresh();
        types.insert(types.end(), {word(spv::OpTypePointer, 4), id, storageClass, pointee});
        pointers.emplace(std::pair{storageClass, pointee}, id);
        pointees[id] = pointee;
        return id;
    };
    const auto cellType = fresh();
    types.insert(types.end(), {word(spv::OpTypeStruct, 6), cellType, u32Type, u32Type, u32Type, u32Type});
    const auto cellPointer = fresh();
    types.insert(types.end(), {word(spv::OpTypePointer, 4), cellPointer, spv::StorageClassStorageBuffer, cellType});
    const auto cellWord = pointer(spv::StorageClassStorageBuffer, u32Type);
    const auto cell = fresh();
    types.insert(types.end(), {word(spv::OpVariable, 4), cellPointer, cell, spv::StorageClassStorageBuffer});
    decorations.insert(decorations.end(), {word(spv::OpDecorate, 3), cellType, spv::DecorationBlock});
    for (std::uint32_t member = 0; member < 4u; ++member) decorations.insert(decorations.end(), {word(spv::OpMemberDecorate, 5), cellType, member, spv::DecorationOffset, member * 4u});
    decorations.insert(decorations.end(), {word(spv::OpDecorate, 4), cell, spv::DecorationDescriptorSet, KeptPixelDescriptorSet, word(spv::OpDecorate, 4), cell, spv::DecorationBinding, 0u});
    if (facts.version >= 0x00010400u) interface.push_back(cell);
    const auto inputBuiltin = [&](spv::BuiltIn builtin, std::uint32_t type, bool flat) {
        for (const auto& [variable, decorated] : builtins) {
            if (decorated != static_cast<std::uint32_t>(builtin)) continue;
            const auto found = variables.find(variable);
            if (found == variables.end() || found->second.second != spv::StorageClassInput) continue;
            interface.push_back(variable);
            return variable;
        }
        const auto pointerType = pointer(spv::StorageClassInput, type);
        const auto variable = fresh();
        types.insert(types.end(), {word(spv::OpVariable, 4), pointerType, variable, spv::StorageClassInput});
        decorations.insert(decorations.end(), {word(spv::OpDecorate, 4), variable, spv::DecorationBuiltIn, static_cast<std::uint32_t>(builtin)});
        if (flat) decorations.insert(decorations.end(), {word(spv::OpDecorate, 3), variable, spv::DecorationFlat});
        interface.push_back(variable);
        builtins[variable] = builtin;
        variables[variable] = {pointerType, spv::StorageClassInput};
        return variable;
    };
    const bool helperQuery = counts && facts.demote;
    const auto fragCoord = parity ? inputBuiltin(spv::BuiltInFragCoord, v4f32Type, false) : 0u;
    const auto helper = counts && !helperQuery ? inputBuiltin(spv::BuiltInHelperInvocation, boolType, false) : 0u;
    std::uint32_t sampleMask = 0, sampleMaskWord = 0;
    if (patch.coverage) {
        Require(!facts.sampleMaskInput, "the kept-pixel counter's post-depth coverage would change the pixel program's own coverage input");
        const auto array = fresh();
        types.insert(types.end(), {word(spv::OpTypeArray, 4), array, u32Type, one});
        sampleMask = inputBuiltin(spv::BuiltInSampleMask, array, true);
        sampleMaskWord = pointer(spv::StorageClassInput, u32Type);
    }
    std::uint32_t sampleId = 0, sampleIdType = u32Type;
    if (patch.perSample) {
        sampleId = inputBuiltin(spv::BuiltInSampleId, u32Type, true);
        sampleIdType = pointees.at(variables.at(sampleId).first);
        Require(sampleIdType == u32Type || (i32Type != 0 && sampleIdType == i32Type), "the fragment module's sample index is not a 32-bit integer");
    }
    const auto require = [&](spv::Capability capability) {
        if (capabilities.insert(capability).second) newCapabilities.insert(newCapabilities.end(), {word(spv::OpCapability, 2), static_cast<std::uint32_t>(capability)});
    };
    if (patch.coverage) require(spv::CapabilitySampleMaskPostDepthCoverage);
    if (patch.perSample) require(spv::CapabilitySampleRateShading);
    if (helperQuery) require(spv::CapabilityDemoteToHelperInvocation);
    if (patch.subgroupSum) {
        require(spv::CapabilityGroupNonUniform);
        require(spv::CapabilityGroupNonUniformArithmetic);
    }
    std::vector<std::uint32_t> newExtensions;
    const auto extension = [&](const std::string& name) {
        if (!extensions.insert(name).second) return;
        const auto count = static_cast<std::uint32_t>(name.size() / 4u + 1u);
        newExtensions.push_back(word(spv::OpExtension, count + 1u));
        std::vector<std::uint32_t> text(count, 0u);
        std::memcpy(text.data(), name.data(), name.size());
        newExtensions.insert(newExtensions.end(), text.begin(), text.end());
    };
    if (patch.coverage) extension("SPV_KHR_post_depth_coverage");
    if (helperQuery && facts.version < 0x00010600u) extension("SPV_EXT_demote_to_helper_invocation");
    std::vector<std::uint32_t> modes;
    if (!earlyTests) modes.insert(modes.end(), {word(spv::OpExecutionMode, 3), entryFunction, spv::ExecutionModeEarlyFragmentTests});
    if (patch.coverage && !postDepth) modes.insert(modes.end(), {word(spv::OpExecutionMode, 3), entryFunction, spv::ExecutionModePostDepthCoverage});
    const auto emitCount = [&](std::vector<std::uint32_t>& out, std::uint32_t merge) {
        const auto value = [&](spv::Op op, std::uint32_t type, std::initializer_list<std::uint32_t> operands) {
            const auto id = fresh();
            out.insert(out.end(), {word(op, static_cast<std::uint32_t>(operands.size()) + 3u), type, id});
            out.insert(out.end(), operands.begin(), operands.end());
            return id;
        };
        const auto label = [&](std::uint32_t id) { out.insert(out.end(), {word(spv::OpLabel, 2), id}); };
        const auto armed = value(spv::OpLoad, u32Type, {value(spv::OpAccessChain, cellWord, {cell, two})});
        auto go = value(spv::OpINotEqual, boolType, {armed, zero});
        if (!counts) go = value(spv::OpLogicalAnd, boolType, {go, value(spv::OpINotEqual, boolType, {zero, zero})});
        if (parity) {
            const auto coordinate = value(spv::OpLoad, v4f32Type, {fragCoord});
            const auto axis = [&](std::uint32_t component) { return value(spv::OpBitwiseAnd, u32Type, {value(spv::OpConvertFToU, u32Type, {value(spv::OpCompositeExtract, f32Type, {coordinate, component})}), one}); };
            const auto x = axis(0u);
            const auto y = axis(1u);
            const auto quad = value(spv::OpBitwiseOr, u32Type, {x, value(spv::OpShiftLeftLogical, u32Type, {y, one})});
            const auto bit = value(spv::OpBitwiseAnd, u32Type, {value(spv::OpShiftRightLogical, u32Type, {keptConstant, quad}), one});
            go = value(spv::OpLogicalAnd, boolType, {go, value(spv::OpINotEqual, boolType, {bit, zero})});
        }
        if (counts) {
            const auto isHelper = helperQuery ? value(spv::OpIsHelperInvocationEXT, boolType, {}) : value(spv::OpLoad, boolType, {helper});
            go = value(spv::OpLogicalAnd, boolType, {go, value(spv::OpLogicalNot, boolType, {isHelper})});
        }
        const auto counted = fresh();
        out.insert(out.end(), {word(spv::OpSelectionMerge, 3), merge, spv::SelectionControlMaskNone, word(spv::OpBranchConditional, 4), go, counted, merge});
        label(counted);
        auto samples = one;
        if (patch.coverage) {
            const auto mask = value(spv::OpLoad, u32Type, {value(spv::OpAccessChain, sampleMaskWord, {sampleMask, zero})});
            if (patch.perSample) {
                auto index = value(spv::OpLoad, sampleIdType, {sampleId});
                if (sampleIdType != u32Type) index = value(spv::OpBitcast, u32Type, {index});
                samples = value(spv::OpBitwiseAnd, u32Type, {value(spv::OpShiftRightLogical, u32Type, {mask, index}), one});
            } else {
                samples = value(spv::OpBitCount, u32Type, {mask});
            }
        }
        const auto add = [&](std::uint32_t amount) {
            const auto old = value(spv::OpAtomicIAdd, u32Type, {value(spv::OpAccessChain, cellWord, {cell, zero}), deviceScope, zero, amount});
            const auto carry = value(spv::OpULessThan, boolType, {value(spv::OpIAdd, u32Type, {old, amount}), old});
            const auto high = fresh();
            const auto carried = fresh();
            out.insert(out.end(), {word(spv::OpSelectionMerge, 3), carried, spv::SelectionControlMaskNone, word(spv::OpBranchConditional, 4), carry, high, carried});
            label(high);
            static_cast<void>(value(spv::OpAtomicIAdd, u32Type, {value(spv::OpAccessChain, cellWord, {cell, one}), deviceScope, zero, one}));
            out.insert(out.end(), {word(spv::OpBranch, 2), carried});
            label(carried);
        };
        if (patch.subgroupSum) {
            const auto total = value(spv::OpGroupNonUniformIAdd, u32Type, {subgroupScope, spv::GroupOperationReduce, samples});
            const auto lead = value(spv::OpGroupNonUniformElect, boolType, {subgroupScope});
            const auto adding = fresh();
            const auto done = fresh();
            out.insert(out.end(), {word(spv::OpSelectionMerge, 3), done, spv::SelectionControlMaskNone, word(spv::OpBranchConditional, 4), lead, adding, done});
            label(adding);
            add(total);
            out.insert(out.end(), {word(spv::OpBranch, 2), done});
            label(done);
        } else {
            add(samples);
        }
        out.insert(out.end(), {word(spv::OpBranch, 2), merge});
        label(merge);
    };
    std::vector<std::uint32_t> out;
    out.reserve(words.size() + 256u);
    out.insert(out.end(), words.begin(), words.begin() + 5);
    bool inEntry = false;
    bool waitingForBody = false;
    bool entryCounted = false;
    std::uint32_t entryLabel = 0;
    std::uint32_t entryMerge = 0;
    for (std::size_t index = 0; index < list.size(); ++index) {
        const auto& instruction = list[index];
        const auto* at = words.data() + instruction.at;
        if (index == firstDeclaration) out.insert(out.end(), decorations.begin(), decorations.end());
        if (index == firstFunction) out.insert(out.end(), types.begin(), types.end());
        if (instruction.op == spv::OpFunction) inEntry = at[2] == entryFunction;
        if (inEntry) {
            if (instruction.op == spv::OpLabel && entryLabel == 0) {
                entryLabel = at[1];
                waitingForBody = true;
            } else if (waitingForBody && instruction.op != spv::OpVariable && instruction.op != spv::OpLine && instruction.op != spv::OpNoLine) {
                waitingForBody = false;
                entryMerge = fresh();
                emitCount(out, entryMerge);
                entryCounted = true;
            }
            if (instruction.op == spv::OpPhi && entryLabel != 0) {
                const auto start = out.size();
                out.insert(out.end(), at, at + instruction.count);
                for (std::size_t operand = 4; operand < instruction.count; operand += 2) {
                    if (out[start + operand] == entryLabel) out[start + operand] = entryMerge;
                }
                continue;
            }
        }
        if (instruction.op == spv::OpFunctionEnd) inEntry = false;
        if (instruction.op == spv::OpEntryPoint) {
            const auto name = stringWords(words, instruction.at + 3, instruction.at + instruction.count);
            std::vector<std::uint32_t> listed(at + 3 + name, at + instruction.count);
            std::vector<std::uint32_t> added;
            for (const auto variable : interface) {
                if (std::ranges::find(listed, variable) == listed.end() && std::ranges::find(added, variable) == added.end()) added.push_back(variable);
            }
            out.push_back(word(spv::OpEntryPoint, instruction.count + static_cast<std::uint32_t>(added.size())));
            out.insert(out.end(), at + 1, at + instruction.count);
            out.insert(out.end(), added.begin(), added.end());
            out.insert(out.end(), modes.begin(), modes.end());
            continue;
        }
        out.insert(out.end(), at, at + instruction.count);
        if (index == lastCapability) {
            out.insert(out.end(), newCapabilities.begin(), newCapabilities.end());
            if (lastExtension == none) out.insert(out.end(), newExtensions.begin(), newExtensions.end());
        }
        if (index == lastExtension) out.insert(out.end(), newExtensions.begin(), newExtensions.end());
    }
    Require(entryCounted, "the kept-pixel counter found no entry block body in the fragment module");
    out[3] = next;
    return out;
}

std::string KeptPixelModuleProblem(std::span<const std::uint32_t> words, const KeptPixelPatch& patch) {
    std::string problem;
    const auto list = instructionsOf(words, problem);
    if (!problem.empty()) return problem;
    const auto bound = words[3];
    std::unordered_set<std::uint32_t> results;
    std::set<std::vector<std::uint32_t>> scalarTypes;
    std::set<std::uint32_t> capabilities;
    std::unordered_set<std::string> extensions;
    std::uint32_t entryFunction = 0;
    std::vector<std::uint32_t> listed;
    std::uint32_t earlyTests = 0, postDepth = 0;
    std::unordered_map<std::uint32_t, std::uint32_t> builtins;
    std::unordered_map<std::uint32_t, std::uint32_t> sets;
    std::unordered_map<std::uint32_t, std::uint32_t> storage;
    bool helperQuery = false, groupOperations = false, groupArithmetic = false, functions = false;
    std::unordered_set<std::uint32_t> forward;
    for (const auto& instruction : list) {
        const auto* at = words.data() + instruction.at;
        bool hasResult = false, hasType = false;
        spv::HasResultAndType(instruction.op, &hasResult, &hasType);
        functions = functions || instruction.op == spv::OpFunction;
        if (!functions) {
            const auto defined = [&](std::uint32_t id) { return results.contains(id) || forward.contains(id); };
            std::vector<std::uint32_t> uses;
            if (hasType) uses.push_back(at[1]);
            switch (instruction.op) {
            case spv::OpTypeForwardPointer:
                forward.insert(at[1]);
                break;
            case spv::OpTypeVector:
            case spv::OpTypeMatrix:
            case spv::OpTypeImage:
            case spv::OpTypeSampledImage:
            case spv::OpTypeRuntimeArray:
                uses.push_back(at[2]);
                break;
            case spv::OpTypeArray:
                uses.insert(uses.end(), {at[2], at[3]});
                break;
            case spv::OpTypePointer:
                uses.push_back(at[3]);
                break;
            case spv::OpTypeStruct:
            case spv::OpTypeFunction:
                uses.insert(uses.end(), at + 2, at + instruction.count);
                break;
            case spv::OpConstantComposite:
            case spv::OpSpecConstantComposite:
                uses.insert(uses.end(), at + 3, at + instruction.count);
                break;
            case spv::OpVariable:
                if (instruction.count >= 5) uses.push_back(at[4]);
                break;
            default:
                break;
            }
            for (const auto id : uses) {
                if (!defined(id)) return "id " + std::to_string(id) + " is used by a declaration before it is defined";
            }
        }
        if (hasResult) {
            const auto id = at[hasType ? 2 : 1];
            if (id == 0 || id >= bound) return "id " + std::to_string(id) + " is outside the bound " + std::to_string(bound);
            if (!results.insert(id).second) return "id " + std::to_string(id) + " is defined twice";
        }
        switch (instruction.op) {
        case spv::OpCapability:
            capabilities.insert(at[1]);
            break;
        case spv::OpExtension: {
            extensions.insert(literalOf(at + 1, instruction.count - 1u));
            break;
        }
        case spv::OpEntryPoint: {
            entryFunction = at[2];
            const auto name = stringWords(words, instruction.at + 3, instruction.at + instruction.count);
            listed.assign(at + 3 + name, at + instruction.count);
            break;
        }
        case spv::OpExecutionMode:
            if (at[1] == entryFunction && at[2] == spv::ExecutionModeEarlyFragmentTests) ++earlyTests;
            if (at[1] == entryFunction && at[2] == spv::ExecutionModePostDepthCoverage) ++postDepth;
            break;
        case spv::OpDecorate:
            if (instruction.count >= 4 && at[2] == spv::DecorationBuiltIn) builtins[at[1]] = at[3];
            if (instruction.count >= 4 && at[2] == spv::DecorationDescriptorSet) sets[at[1]] = at[3];
            break;
        case spv::OpTypeVoid:
        case spv::OpTypeBool:
        case spv::OpTypeInt:
        case spv::OpTypeFloat:
        case spv::OpTypeVector: {
            std::vector<std::uint32_t> shape{static_cast<std::uint32_t>(instruction.op)};
            shape.insert(shape.end(), at + 2, at + instruction.count);
            if (!scalarTypes.insert(shape).second) return "a non-aggregate type is declared twice";
            break;
        }
        case spv::OpVariable:
            if (instruction.count >= 4) storage[at[2]] = at[3];
            break;
        case spv::OpIsHelperInvocationEXT:
            helperQuery = true;
            break;
        case spv::OpGroupNonUniformElect:
            groupOperations = true;
            break;
        case spv::OpGroupNonUniformIAdd:
            groupOperations = true;
            groupArithmetic = true;
            break;
        default:
            break;
        }
    }
    if (earlyTests != 1u) return "the entry point declares EarlyFragmentTests " + std::to_string(earlyTests) + " times";
    if (postDepth != (patch.coverage ? 1u : 0u)) return patch.coverage ? "the entry point does not declare PostDepthCoverage once" : "the entry point declares PostDepthCoverage without the counter reading coverage";
    if (postDepth != 0u && (!capabilities.contains(spv::CapabilitySampleMaskPostDepthCoverage) || !extensions.contains("SPV_KHR_post_depth_coverage"))) return "PostDepthCoverage lacks its capability or extension";
    if (helperQuery && !capabilities.contains(spv::CapabilityDemoteToHelperInvocation)) return "OpIsHelperInvocationEXT lacks the DemoteToHelperInvocation capability";
    if (helperQuery && words[1] < 0x00010600u && !extensions.contains("SPV_EXT_demote_to_helper_invocation")) return "OpIsHelperInvocationEXT lacks the SPV_EXT_demote_to_helper_invocation extension";
    if (groupOperations && !capabilities.contains(spv::CapabilityGroupNonUniform)) return "a subgroup operation lacks the GroupNonUniform capability";
    if (groupArithmetic && !capabilities.contains(spv::CapabilityGroupNonUniformArithmetic)) return "a subgroup sum lacks the GroupNonUniformArithmetic capability";
    const bool listsAll = words[1] >= 0x00010400u;
    std::uint32_t cells = 0;
    for (const auto& [variable, set] : sets) {
        if (set != KeptPixelDescriptorSet) continue;
        ++cells;
        if (listsAll && std::ranges::find(listed, variable) == listed.end()) return "the count's storage buffer is missing from the entry point's interface";
    }
    if (cells != 1u) return "the module declares " + std::to_string(cells) + " count storage buffers";
    bool inEntry = false;
    bool entryBlock = false;
    std::uint32_t entryLabel = 0;
    std::uint32_t entryMerge = 0;
    bool mergeReached = false;
    std::unordered_set<std::uint32_t> labels;
    std::vector<std::uint32_t> merges;
    for (std::size_t index = 0; index < list.size(); ++index) {
        const auto& instruction = list[index];
        const auto* at = words.data() + instruction.at;
        if (instruction.op == spv::OpFunction) {
            inEntry = at[2] == entryFunction;
            labels.clear();
            merges.clear();
            continue;
        }
        if (instruction.op == spv::OpFunctionEnd) {
            for (const auto merge : merges) {
                if (!labels.contains(merge)) return "a selection merges at label " + std::to_string(merge) + ", which its function does not define";
            }
            inEntry = false;
            continue;
        }
        if (instruction.op == spv::OpLabel) {
            labels.insert(at[1]);
            if (inEntry && entryLabel == 0) {
                entryLabel = at[1];
                entryBlock = true;
            } else {
                entryBlock = false;
            }
            if (inEntry && at[1] == entryMerge && entryMerge != 0) mergeReached = true;
        }
        if (instruction.op == spv::OpSelectionMerge) {
            if (index + 1 >= list.size() || (list[index + 1].op != spv::OpBranchConditional && list[index + 1].op != spv::OpSwitch)) return "a selection merge is not followed by a conditional branch";
            merges.push_back(at[1]);
            if (inEntry && entryBlock) entryMerge = at[1];
        }
        if (!inEntry) continue;
        if (instruction.op == spv::OpPhi) {
            for (std::size_t operand = 4; operand < instruction.count; operand += 2) {
                if (at[operand] == entryLabel) return "a phi still names the split entry block as its parent";
            }
        }
        if (instruction.op == spv::OpBeginInvocationInterlockEXT && !mergeReached) return "the interlock begins inside the count's selection";
        if (instruction.op == spv::OpLoad || instruction.op == spv::OpAccessChain) {
            const auto base = at[3];
            const auto found = storage.find(base);
            if (found != storage.end() && builtins.contains(base) && (found->second == spv::StorageClassInput || listsAll) && std::ranges::find(listed, base) == listed.end()) return "built-in " + std::to_string(builtins.at(base)) + " is read but missing from the entry point's interface";
        }
    }
    if (entryMerge == 0) return "the entry block does not branch around the count";
    if (patch.perSample && !capabilities.contains(spv::CapabilitySampleRateShading)) return "the sample index lacks the SampleRateShading capability";
    return {};
}

std::string KeptPixelState(const State& state, std::span<const CompiledShader> shaders) {
    const auto facts = FragmentModuleFacts(shaders);
    char text[320];
    std::snprintf(text, sizeof(text), "samples %u, per-sample shading %d, depth bounds test %d, early Z %d, kill %d, quad sample masks 0x%x/0x%x/0x%x/0x%x (kept pixels 0x%x), the pixel program %s its coverage and %s a sample mask", state.samples, state.perSampleShading ? 1 : 0, state.depth.has_value() && state.depthBoundsTest ? 1 : 0, state.pixelEarlyZ ? 1 : 0, state.pixelKill ? 1 : 0, static_cast<unsigned>(state.quadSampleMask[0]), static_cast<unsigned>(state.quadSampleMask[1]), static_cast<unsigned>(state.quadSampleMask[2]), static_cast<unsigned>(state.quadSampleMask[3]), static_cast<unsigned>(KeptPixelBits(state)), facts.sampleMaskInput ? "reads" : "does not read", facts.sampleMaskOutput ? "writes" : "does not write");
    std::string result = text;
    if (!facts.problem.empty()) result += " (" + facts.problem + ")";
    return result;
}

VkDescriptorSetLayout KeptPixelSetLayout(const Context& context) {
    std::lock_guard lock(keptPixelMutex());
    auto& device = keptPixelDevices()[context.device];
    if (device.layout == VK_NULL_HANDLE) {
        device.context = context;
        device.context.bufferPool.reset();
        const VkDescriptorSetLayoutBinding binding{0u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        info.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
        info.bindingCount = 1u;
        info.pBindings = &binding;
        Check(context.Function<PFN_vkCreateDescriptorSetLayout>("vkCreateDescriptorSetLayout")(context.device, &info, nullptr, &device.layout), "vkCreateDescriptorSetLayout kept-pixel count");
    }
    return device.layout;
}

std::shared_ptr<Buffer> KeptPixelSink(const Context& context) {
    std::lock_guard lock(keptPixelMutex());
    auto& device = keptPixelDevices()[context.device];
    if (device.sink == nullptr) {
        auto sink = std::make_shared<Buffer>(context, 16u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        std::memset(sink->Bytes().data(), 0, 16u);
        device.sink = std::move(sink);
    }
    return device.sink;
}

void PushKeptPixelCell(const Context& context, VkCommandBuffer commands, VkPipelineLayout layout, KeptPixelCell cell) {
    PFN_vkCmdPushDescriptorSetKHR push = nullptr;
    {
        std::lock_guard lock(keptPixelMutex());
        auto& device = keptPixelDevices()[context.device];
        if (device.push == nullptr) device.push = context.Function<PFN_vkCmdPushDescriptorSetKHR>("vkCmdPushDescriptorSetKHR");
        push = device.push;
    }
    Require(push != nullptr && cell.buffer != VK_NULL_HANDLE, "the kept-pixel count has no cell to push");
    const VkDescriptorBufferInfo buffer{cell.buffer, cell.offset, 16u};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstBinding = 0u;
    write.descriptorCount = 1u;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &buffer;
    push(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, KeptPixelDescriptorSet, 1u, &write);
}

void ReleaseKeptPixelCounter(VkDevice device) {
    std::lock_guard lock(keptPixelMutex());
    const auto found = keptPixelDevices().find(device);
    if (found == keptPixelDevices().end()) return;
    found->second.sink.reset();
    if (found->second.layout != VK_NULL_HANDLE) found->second.context.Function<PFN_vkDestroyDescriptorSetLayout>("vkDestroyDescriptorSetLayout")(device, found->second.layout, nullptr);
    keptPixelDevices().erase(found);
}

}
