#ifndef HPCG_OPT16_KERNELS_HPP
#define HPCG_OPT16_KERNELS_HPP
#include "SparseMatrix.hpp"
#include "CGData.hpp"
#include "Vector.hpp"
int Opt16Prepare(SparseMatrix &A);
void Opt16Free(SparseMatrix &A);
double Opt16Memory(const SparseMatrix &A);
int Opt16Spmv(const SparseMatrix &A,Vector &x,Vector &y);
int Opt16OuterSpmv(const SparseMatrix &A,Vector &x,Vector &y);
void Opt16NotifyDiagonal(SparseMatrix &A);
int Opt16Symgs(const SparseMatrix &A,const Vector &r,Vector &x);
int Opt16MG(const SparseMatrix &A,const Vector &r,Vector &x);
int Opt16Dot(local_int_t n,const Vector &x,const Vector &y,double &result,double &allreduce);
int Opt16Wax(local_int_t n,double alpha,const Vector &x,double beta,const Vector &y,Vector &w);
#endif
