#include <mpi.h>
#include <stdio.h>

int main(int argc, char **argv) {
    int rank, size, sum = 0, value, got;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    for (int i = 0; i < 10; ++i) {
        MPI_Allreduce(&rank, &sum, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        if (sum != size*(size-1)/2) MPI_Abort(MPI_COMM_WORLD, 1);
    }
    for (int i = 0; i < 5; ++i) {
        value = rank == 0 ? 42 : 0;
        MPI_Bcast(&value, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (value != 42) MPI_Abort(MPI_COMM_WORLD, 2);
    }
    for (int i = 0; i < 3; ++i) {
        MPI_Sendrecv(&rank, 1, MPI_INT, (rank+1)%size, 7,
                     &got, 1, MPI_INT, (rank+size-1)%size, 7,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        if (got != (rank+size-1)%size) MPI_Abort(MPI_COMM_WORLD, 3);
    }
    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0) printf("MPI smoke passed: %d ranks, expected calls Allreduce=%d Bcast=%d Sendrecv=%d Barrier=%d\n",
                          size, 10*size, 5*size, 3*size, size);
    MPI_Finalize();
    return 0;
}
