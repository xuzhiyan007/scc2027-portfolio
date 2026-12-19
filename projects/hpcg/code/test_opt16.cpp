// Numerical checks on a non-stencil SPD pattern, nonzero initial guesses and
// post-setup diagonal changes. Run with the authorized 16 MPI ranks / 1 thread.
#include "Opt16Kernels.hpp"
#include "ComputeSPMV_ref.hpp"
#include "ComputeSYMGS_ref.hpp"
#include "ComputeMG_ref.hpp"
#include <mpi.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

int main(int argc,char **argv){
  MPI_Init(&argc,&argv);int rank,size;MPI_Comm_rank(MPI_COMM_WORLD,&rank);MPI_Comm_size(MPI_COMM_WORLD,&size);
  const int n=13;Geometry geom={};geom.rank=rank;geom.size=size;SparseMatrix A;InitializeSparseMatrix(A,&geom);
  A.localNumberOfRows=n;A.localNumberOfColumns=n;A.totalNumberOfRows=n*size;
  std::vector<std::vector<double> > dense(n,std::vector<double>(n,0));
  const int edges[][2]={{0,4},{0,9},{1,6},{1,8},{2,5},{2,10},{3,7},{3,11},{4,6},{4,12},{5,9},{6,10},{7,12},{8,11},{9,12},{10,11}};
  for(const auto &e:edges)dense[e[0]][e[1]]=dense[e[1]][e[0]]=-.07*(1+(e[0]+2*e[1])%9);
  for(int i=0;i<n;++i){dense[i][i]=2.0;for(int j=0;j<n;++j)if(i!=j)dense[i][i]+=std::abs(dense[i][j]);}
  int nnz=0;for(const auto &row:dense)for(double v:row)nnz+=v!=0;
  A.localNumberOfNonzeros=nnz;A.totalNumberOfNonzeros=nnz*size;
  A.nonzerosInRow=new char[n];A.matrixValues=new double*[n];A.mtxIndL=new local_int_t*[n];A.mtxIndG=new global_int_t*[n];A.matrixDiagonal=new double*[n];
  #ifdef HPCG_CONTIGUOUS_ARRAYS
  double *values=new double[nnz];local_int_t *cols=new local_int_t[nnz];global_int_t *global=new global_int_t[nnz];
  #endif
  int offset=0;
  for(int i=0;i<n;++i){
    int count=0;for(double v:dense[i])count+=v!=0;A.nonzerosInRow[i]=count;
    #ifdef HPCG_CONTIGUOUS_ARRAYS
    A.matrixValues[i]=values+offset;A.mtxIndL[i]=cols+offset;A.mtxIndG[i]=global+offset;
    #else
    A.matrixValues[i]=new double[count];A.mtxIndL[i]=new local_int_t[count];A.mtxIndG[i]=new global_int_t[count];
    #endif
    int k=0;for(int jj=0;jj<n;++jj){int j=i%2?n-1-jj:jj;if(dense[i][j]!=0){
      A.matrixValues[i][k]=dense[i][j];A.mtxIndL[i][k]=j;A.mtxIndG[i][k]=j+rank*n;
      if(i==j)A.matrixDiagonal[i]=&A.matrixValues[i][k];++k;
    }}
    offset+=count;
  }
  Vector r,x,y,ref,prod,diag;InitializeVector(r,n);InitializeVector(x,n);InitializeVector(y,n);InitializeVector(ref,n);InitializeVector(prod,n);InitializeVector(diag,n);
  Opt16Prepare(A);double max_error=0;
  #ifdef HPCG_LAYOUT_ROUTE
  // Check against the independent input matrix, not only a reference kernel
  // that would read the same potentially corrupted post-conversion storage.
  for(int i=0;i<n;++i){
    int expected=0;for(int j=0;j<n;++j)expected+=dense[i][j]!=0;
    if(A.nonzerosInRow[i]!=expected || *A.matrixDiagonal[i]!=dense[i][i])max_error=INFINITY;
    for(int j=0;j<A.nonzerosInRow[i];++j){
      int col=A.mtxIndL[i][j];
      if(col<0||col>=n)max_error=INFINITY;
      else if(A.matrixValues[i][j]!=dense[i][col] || A.mtxIndG[i][j]!=col+rank*n)max_error=INFINITY;
    }
  }
  #endif
  auto record=[&](double a,double b){if(!std::isfinite(a)||!std::isfinite(b))max_error=INFINITY;else max_error=std::max(max_error,std::abs(a-b));};
  for(int trial=0;trial<6;++trial){
    for(int i=0;i<n;++i){r.values[i]=std::sin(.3*i+rank*.1);x.values[i]=std::cos(.7*i+trial);ref.values[i]=x.values[i];diag.values[i]=dense[i][i]*(trial+1.17);}
    ReplaceMatrixDiagonal(A,diag);
    ComputeSPMV_ref(A,x,y);Opt16OuterSpmv(A,x,prod);
    for(int i=0;i<n;++i)record(y.values[i],prod.values[i]);
    ComputeSYMGS_ref(A,r,ref);Opt16Symgs(A,r,x);
    for(int i=0;i<n;++i)record(x.values[i],ref.values[i]);
    ComputeMG_ref(A,r,ref);Opt16MG(A,r,x);
    for(int i=0;i<n;++i)record(x.values[i],ref.values[i]);
  }
  double global_error=0;MPI_Allreduce(&max_error,&global_error,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
  if(rank==0)std::cout<<"Generic-SPD relative-scale absolute error: "<<global_error<<std::endl;
  DeleteVector(r);DeleteVector(x);DeleteVector(y);DeleteVector(ref);DeleteVector(prod);DeleteVector(diag);A.geom=0;DeleteMatrix(A);
  MPI_Finalize();return global_error<1e-11?0:2;
}
