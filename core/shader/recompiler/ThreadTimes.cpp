#include "ThreadTimes.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__linux__)
#include <sys/resource.h>
#else
#include <ctime>
#endif

namespace ShaderRecompiler {

ThreadTimes CurrentThreadTimes() noexcept {
    ThreadTimes times;
#ifdef _WIN32
    FILETIME creation{};
    FILETIME exited{};
    FILETIME kernel{};
    FILETIME user{};
    if (!GetThreadTimes(GetCurrentThread(), &creation, &exited, &kernel, &user)) return times;
    const auto ticks = [](const FILETIME& time) { return (static_cast<std::uint64_t>(time.dwHighDateTime) << 32u) | time.dwLowDateTime; };
    times.userNanoseconds = ticks(user) * 100u;
    times.kernelNanoseconds = ticks(kernel) * 100u;
#elif defined(__linux__)
    rusage usage{};
    if (getrusage(RUSAGE_THREAD, &usage) != 0) return times;
    const auto nanoseconds = [](const timeval& time) { return static_cast<std::uint64_t>(time.tv_sec) * 1000000000u + static_cast<std::uint64_t>(time.tv_usec) * 1000u; };
    times.userNanoseconds = nanoseconds(usage.ru_utime);
    times.kernelNanoseconds = nanoseconds(usage.ru_stime);
    times.minorFaults = static_cast<std::uint64_t>(usage.ru_minflt);
    times.majorFaults = static_cast<std::uint64_t>(usage.ru_majflt);
    times.faults = true;
#else
    timespec now{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &now) != 0) return times;
    times.userNanoseconds = static_cast<std::uint64_t>(now.tv_sec) * 1000000000u + static_cast<std::uint64_t>(now.tv_nsec);
#endif
    return times;
}

}
