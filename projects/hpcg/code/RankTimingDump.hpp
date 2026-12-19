#ifndef HPCG_RESEARCH_RANK_TIMING_DUMP_HPP
#define HPCG_RESEARCH_RANK_TIMING_DUMP_HPP
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <sys/resource.h>
#include <sched.h>

// Called only in ReportResults AFTER all benchmark timers have stopped.
inline void WriteResearchRankTiming(int rank, int processes, int sets,
                                   int iterations_per_set, int failure,
                                   bool quick_path, const double *times) {
    const char *directory=std::getenv("HPCG_RANK_TIMING_DIR");
    if (!directory) return;
    std::ostringstream filename;
    filename << directory << "/rank-" << rank << ".json";
    std::ofstream output(filename.str().c_str());
    struct rusage usage = {};
    getrusage(RUSAGE_SELF,&usage);
    output << std::setprecision(17)
           << "{\"rank\":" << rank << ",\"mpi\":" << processes
           << ",\"iterations\":" << (static_cast<long long>(sets)*iterations_per_set)
           << ",\"sets\":" << sets << ",\"global_failure\":" << failure
           << ",\"quick_path\":" << (quick_path ? "true" : "false")
           << ",\"timings_seconds\":{\"Total\":" << times[0]
           << ",\"DDOT\":" << times[1] << ",\"WAXPBY\":" << times[2]
           << ",\"SpMV\":" << times[3] << ",\"Allreduce\":" << times[4]
           << ",\"MG\":" << times[5] << "}"
           << ",\"cpu_at_report\":" << sched_getcpu()
           << ",\"process_lifetime_rusage\":{\"user_seconds\":"
           << usage.ru_utime.tv_sec+usage.ru_utime.tv_usec*1e-6
           << ",\"system_seconds\":" << usage.ru_stime.tv_sec+usage.ru_stime.tv_usec*1e-6
           << ",\"voluntary_context_switches\":" << usage.ru_nvcsw
           << ",\"involuntary_context_switches\":" << usage.ru_nivcsw << "}}\n";
}
#endif
