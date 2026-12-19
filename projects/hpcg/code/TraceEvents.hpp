#ifndef HPCG_RESEARCH_TRACE_EVENTS_HPP
#define HPCG_RESEARCH_TRACE_EVENTS_HPP
void HpcgTraceBegin(int rank, int processes);
void HpcgTraceEnd();
void HpcgTraceDotBegin();
void HpcgTraceDotEnd();
void HpcgTraceFlush();
#endif
