/* Single-thread throughput probe used to classify logical CPUs.
 * Bounded serial FP dependency chain (no auto-vectorization possible);
 * taskset(1) pins it to one CPU. Prints the running CPU and elapsed time. */
#define _GNU_SOURCE
#include <sched.h>
#include <stdio.h>
#include <time.h>

static volatile double sink;

static double run(long iters) {
    /* factors alternate above/below 1 so the product stays bounded */
    const double f[4] = {1.0000005, 0.9999995, 1.0000010, 0.9999990};
    double acc = 1.0;
    for (long i = 0; i < iters; ++i) {
        acc = acc * f[i & 3] + 1e-9;
        acc = acc * f[(i + 1) & 3] - 1e-9;
    }
    return acc;
}

int main(void) {
    const long ITERS = 40L * 1000 * 1000;
    struct timespec t0, t1;
    int cpu = sched_getcpu();
    clock_gettime(CLOCK_MONOTONIC, &t0);
    double acc = run(ITERS);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    sink = acc; /* defeats dead-code elimination */
    printf("cpu=%d iters=%ld seconds=%.6f\n", cpu, ITERS, sec);
    return 0;
}
