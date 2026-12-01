#ifndef CORE_SHADER_RECOMPILER_THREADTIMES_HPP
#define CORE_SHADER_RECOMPILER_THREADTIMES_HPP

#include <cstdint>

namespace ShaderRecompiler {

struct ThreadTimes {
    std::uint64_t userNanoseconds = 0;
    std::uint64_t kernelNanoseconds = 0;
    std::uint64_t minorFaults = 0;
    std::uint64_t majorFaults = 0;
    bool faults = false;
};

[[nodiscard]] ThreadTimes CurrentThreadTimes() noexcept;

}

#endif
