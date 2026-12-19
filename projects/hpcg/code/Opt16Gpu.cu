// General CSR FP64 SpMV feasibility backend. One context per MPI process.
#include "Opt16Gpu.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <stdexcept>
#include <string>
namespace {
void check(cudaError_t code){if(code!=cudaSuccess)throw std::runtime_error(std::string("Opt16 CUDA: ")+cudaGetErrorString(code));}
struct GPU {int n,ncol,nnz;int *ptr,*col;double *val,*diag,*x,*y;cudaStream_t stream;};
__global__ void csr_spmv(int n,const int *ptr,const int *col,const double *val,const double *diag,const double *x,double *y){
  int lane=threadIdx.x&31;
  int row=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
  if(row<n){
    double sum=0;
    for(int j=ptr[row]+lane;j<ptr[row+1];j+=32){int c=col[j];double v=c==row?diag[row]:val[j];sum=fma(v,x[c],sum);}
    for(int offset=16;offset;offset>>=1)sum+=__shfl_down_sync(0xffffffff,sum,offset);
    if(lane==0)y[row]=sum;
  }
}
}
void *Opt16GpuCreate(int rows,int columns,int nnz,const int *rowptr,const int *indices,const double *values,const double *diagonal){
  check(cudaSetDevice(0));GPU *g=new GPU;g->n=rows;g->ncol=columns;g->nnz=nnz;
  check(cudaStreamCreateWithFlags(&g->stream,cudaStreamNonBlocking));
  check(cudaMalloc(&g->ptr,(rows+1)*sizeof(int)));check(cudaMalloc(&g->col,nnz*sizeof(int)));
  check(cudaMalloc(&g->val,nnz*sizeof(double)));check(cudaMalloc(&g->diag,rows*sizeof(double)));
  check(cudaMalloc(&g->x,columns*sizeof(double)));check(cudaMalloc(&g->y,rows*sizeof(double)));
  check(cudaMemcpy(g->ptr,rowptr,(rows+1)*sizeof(int),cudaMemcpyHostToDevice));
  check(cudaMemcpy(g->col,indices,nnz*sizeof(int),cudaMemcpyHostToDevice));
  check(cudaMemcpy(g->val,values,nnz*sizeof(double),cudaMemcpyHostToDevice));
  check(cudaMemcpy(g->diag,diagonal,rows*sizeof(double),cudaMemcpyHostToDevice));
  return g;
}
void Opt16GpuMultiply(void *data,const double *x,double *y){
  GPU *g=static_cast<GPU*>(data);
  check(cudaMemcpyAsync(g->x,x,g->ncol*sizeof(double),cudaMemcpyHostToDevice,g->stream));
  csr_spmv<<<(g->n+3)/4,128,0,g->stream>>>(g->n,g->ptr,g->col,g->val,g->diag,g->x,g->y);
  check(cudaGetLastError());
  check(cudaMemcpyAsync(y,g->y,g->n*sizeof(double),cudaMemcpyDeviceToHost,g->stream));
  check(cudaStreamSynchronize(g->stream));
}
void Opt16GpuDiagonal(void *data,const double *diagonal){
  GPU *g=static_cast<GPU*>(data);check(cudaMemcpy(g->diag,diagonal,g->n*sizeof(double),cudaMemcpyHostToDevice));
}
long long Opt16GpuBytes(void *data){GPU *g=static_cast<GPU*>(data);return (g->n+1LL)*sizeof(int)+g->nnz*(sizeof(int)+sizeof(double))+(g->ncol+2LL*g->n)*sizeof(double);}
void Opt16GpuDestroy(void *data){
  if(!data)return;GPU *g=static_cast<GPU*>(data);cudaStreamSynchronize(g->stream);
  cudaFree(g->ptr);cudaFree(g->col);cudaFree(g->val);cudaFree(g->diag);cudaFree(g->x);cudaFree(g->y);cudaStreamDestroy(g->stream);delete g;
}
