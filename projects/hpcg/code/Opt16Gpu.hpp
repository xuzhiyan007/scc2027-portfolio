#ifndef HPCG_OPT16_GPU_HPP
#define HPCG_OPT16_GPU_HPP
void *Opt16GpuCreate(int rows,int columns,int nnz,const int *rowptr,const int *indices,const double *values,const double *diagonal);
void Opt16GpuDestroy(void *data);
void Opt16GpuMultiply(void *data,const double *x,double *y);
void Opt16GpuDiagonal(void *data,const double *diagonal);
long long Opt16GpuBytes(void *data);
#endif
