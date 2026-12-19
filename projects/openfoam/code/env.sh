# Source this file in a bash shell before using the compiled tools.
source /opt/OpenFOAM/OpenFOAM-v2412/etc/bashrc \
    WM_COMPILER=Gcc WM_MPLIB=SYSTEMOPENMPI WM_LABEL_SIZE=32 WM_COMPILE_OPTION=Opt || return $?
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPIP_LIBRARY=/opt/mpiP/3.6.0/lib/libmpiP.so
