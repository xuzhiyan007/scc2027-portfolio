/* Balanced, back-to-back scalar Allreduce latency reference, not app waiting. */
#include <mpi.h>
#include <stdio.h>
#include <math.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    double input = 1., output = 0.;
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    for (int i=0; i<64; ++i) MPI_Allreduce(&input,&output,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
    double elapsed = MPI_Wtime()-start, slowest;
    MPI_Allreduce(&elapsed,&slowest,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
    int count = (int)(.25*64./fmax(slowest,1e-9));
    if (count<64) count=64;
    if (count>8192) count=8192;
    for (int repeat=0; repeat<3; ++repeat) {
        MPI_Barrier(MPI_COMM_WORLD);
        start=MPI_Wtime();
        for (int i=0;i<count;++i) MPI_Allreduce(&input,&output,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
        elapsed=MPI_Wtime()-start;
        double lo,hi,sum;
        MPI_Reduce(&elapsed,&lo,1,MPI_DOUBLE,MPI_MIN,0,MPI_COMM_WORLD);
        MPI_Reduce(&elapsed,&hi,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
        MPI_Reduce(&elapsed,&sum,1,MPI_DOUBLE,MPI_SUM,0,MPI_COMM_WORLD);
        if (fabs(output-size)>1e-12) MPI_Abort(MPI_COMM_WORLD,2);
        if (rank==0) {
            printf("{\"mpi\":%d,\"repeat\":%d,\"calls\":%d,\"message_bytes\":8,\"rank_min_us\":%.9f,\"rank_mean_us\":%.9f,\"rank_max_us\":%.9f,\"valid\":true}\n",
                   size,repeat,count,lo/count*1e6,sum/size/count*1e6,hi/count*1e6);
            fflush(stdout);
        }
    }
    MPI_Finalize();
    return 0;
}
