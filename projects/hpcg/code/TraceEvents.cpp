#include "TraceEvents.hpp"
#include <mpi.h>
#include <time.h>
#include <sys/resource.h>
#include <unistd.h>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace {
struct Event { int kind,call; unsigned long long wall,cpu; long nv,ni; };
struct State {
    bool active=false,record=false,in_dot=false;
    int rank=0,size=0,call=-1,yield=-1;
    unsigned long dropped=0;
    double event_ns=0;
    std::string directory;
    std::vector<Event> events;
} state;
unsigned long long ns(clockid_t clock) {
    struct timespec t;
    if (clock_gettime(clock,&t)) MPI_Abort(MPI_COMM_WORLD,91);
    return static_cast<unsigned long long>(t.tv_sec)*1000000000ULL+t.tv_nsec;
}
void point(int kind) {
    if (!state.record) return;
    if (state.events.size()>=65536) { ++state.dropped; return; }
    struct rusage usage={};
    getrusage(RUSAGE_THREAD,&usage);
    Event e;
    e.kind=kind; e.call=state.call;
    e.cpu=ns(CLOCK_THREAD_CPUTIME_ID); e.wall=ns(CLOCK_MONOTONIC);
    e.nv=usage.ru_nvcsw; e.ni=usage.ru_nivcsw;
    state.events.push_back(e);
}
int read_yield_setting() {
    int provided=0;
    if (MPI_T_init_thread(MPI_THREAD_SINGLE,&provided)!=MPI_SUCCESS) return -1;
    int n=0,value=-1;
    MPI_T_cvar_get_num(&n);
    for (int i=0;i<n;++i) {
        char name[256],description[2048];
        int name_len=256,description_len=2048,verbosity,binding,scope;
        MPI_Datatype datatype; MPI_T_enum enumerator;
        if (MPI_T_cvar_get_info(i,name,&name_len,&verbosity,&datatype,&enumerator,
                               description,&description_len,&binding,&scope)!=MPI_SUCCESS) continue;
        if (std::strcmp(name,"mpi_yield_when_idle")) continue;
        MPI_T_cvar_handle handle;
        int count=0;
        if (MPI_T_cvar_handle_alloc(i,0,&handle,&count)!=MPI_SUCCESS) break;
        alignas(16) unsigned char buffer[64]={};
        if (count==1 && MPI_T_cvar_read(handle,buffer)==MPI_SUCCESS) {
            if (datatype==MPI_INT) std::memcpy(&value,buffer,sizeof(int));
            else if (datatype==MPI_C_BOOL) { bool b; std::memcpy(&b,buffer,sizeof(bool)); value=b ? 1:0; }
            else value=buffer[0];
        }
        MPI_T_cvar_handle_free(&handle);
        break;
    }
    MPI_T_finalize();
    return value;
}
}

void HpcgTraceBegin(int rank,int processes) {
    const char* directory=std::getenv("HPCG_TRACE_DIR");
    if (!directory) return;
    state.rank=rank;state.size=processes;state.directory=directory;
    state.yield=read_yield_setting();
    const char* enabled=std::getenv("HPCG_TRACE_ENABLED");
    state.record=enabled && std::atoi(enabled)==1;
    if (state.record) {
        state.events.reserve(65536);
        unsigned long long begin=ns(CLOCK_MONOTONIC);
        for (int i=0;i<2048;++i) point(99);
        state.event_ns=(ns(CLOCK_MONOTONIC)-begin)/2048.0;
        state.events.clear();
    }
    state.active=true;
    point(0);
}
void HpcgTraceEnd() { if (state.active) point(5);state.active=false; }
void HpcgTraceDotBegin() {
    if (!state.active) return;
    ++state.call;state.in_dot=true;point(1);
}
void HpcgTraceDotEnd() {
    if (!state.active) return;
    point(4);state.in_dot=false;
}

extern "C" int MPI_Allreduce(const void* sendbuf,void* recvbuf,int count,
                             MPI_Datatype datatype,MPI_Op op,MPI_Comm comm) {
    bool capture=state.active && state.in_dot && state.record;
    if (capture) point(2);
    int status=PMPI_Allreduce(sendbuf,recvbuf,count,datatype,op,comm);
    if (capture) point(3);
    return status;
}

void HpcgTraceFlush() {
    if (state.directory.empty()) return;
    char host[256]={},time_namespace[256]={};
    gethostname(host,sizeof(host)-1);
    ssize_t length=readlink("/proc/self/ns/time",time_namespace,sizeof(time_namespace)-1);
    if (length<0) time_namespace[0]=0;
    else time_namespace[length]=0;
    std::ostringstream path;path<<state.directory<<"/events-"<<state.rank<<".json";
    std::ofstream out(path.str().c_str());
    out<<std::setprecision(17)<<"{\"rank\":"<<state.rank<<",\"mpi\":"<<state.size
       <<",\"actual_mpi_yield_when_idle\":"<<state.yield
       <<",\"trace_enabled\":"<<(state.record?"true":"false")
       <<",\"dot_calls\":"<<state.call+1<<",\"dropped\":"<<state.dropped
       <<",\"event_calibration_ns\":"<<state.event_ns
       <<",\"host\":\""<<host<<"\",\"time_namespace\":\""<<time_namespace
       <<"\",\"clock\":\"CLOCK_MONOTONIC\",\"cpu_clock\":\"CLOCK_THREAD_CPUTIME_ID\","
       <<"\"schema\":[\"kind\",\"call\",\"wall_ns\",\"thread_cpu_ns\",\"nvcsw\",\"nivcsw\"],\"events\":[";
    bool first=true;
    for (const auto& e:state.events) {
        if (!first) out<<',';
        first=false;
        out<<'['<<e.kind<<','<<e.call<<','<<e.wall<<','<<e.cpu<<','<<e.nv<<','<<e.ni<<']';
    }
    out<<"]}\n";
}
