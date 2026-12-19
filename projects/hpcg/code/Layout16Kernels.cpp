// General sparse layout experiments; FP64 and the original triangular dependencies.
#include "Opt16Kernels.hpp"
#include "ExchangeHalo.hpp"
#include "ComputeRestriction_ref.hpp"
#include "ComputeProlongation_ref.hpp"
#include <mpi.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <vector>
#include <utility>
#ifndef HPCG_CONTIGUOUS_ARRAYS
#error "Layout16 requires HPCG_ENABLE_CONTIGUOUS_ARRAYS=ON for allocation ownership"
#endif
#ifndef HPCG_LAYOUT_ROUTE
#define HPCG_LAYOUT_ROUTE 1
#endif
#ifndef HPCG_LAYOUT_ROWS
#define HPCG_LAYOUT_ROWS 256
#endif
#ifndef HPCG_LAYOUT_COLS
#define HPCG_LAYOUT_COLS 8192
#endif
#ifndef HPCG_LAYOUT_SCHED_ROWS
#define HPCG_LAYOUT_SCHED_ROWS 128
#endif
namespace {
struct Run {int row,begin,end;};
struct Tile {std::vector<Run> runs;};
struct Data {
  std::vector<int> ptr,diag,order;
  std::vector<Tile> tiles;
  double *rawV=0,*v=0;
  local_int_t *rawL=0,*col=0;
  global_int_t *rawG=0;
  double globalBytes=0;
  long long extra() const {
    long long n=sizeof(Data)+(ptr.capacity()+diag.capacity()+order.capacity())*sizeof(int)
      +tiles.capacity()*sizeof(Tile)+3*64;
    for(const auto &t:tiles)n+=t.runs.capacity()*sizeof(Run);
    return n;
  }
};
Data &get(const SparseMatrix &A){return *static_cast<Data*>(A.optimizationData);}
template<class T>T *allocate(int n,T *&raw){
  raw=new T[static_cast<size_t>(n)+64/sizeof(T)];
  return reinterpret_cast<T*>((reinterpret_cast<uintptr_t>(raw)+63)&~uintptr_t(63));
}
void compact(SparseMatrix &A){
  static_assert(sizeof(local_int_t)==sizeof(int),"local indices must be 32-bit");
  Data *d=new Data;int n=A.localNumberOfRows;d->ptr.resize(n+1);d->diag.resize(n);
  for(int i=0;i<n;++i){
    d->ptr[i+1]=d->ptr[i]+A.nonzerosInRow[i];d->diag[i]=-1;
    for(int j=0;j<A.nonzerosInRow[i];++j)if(A.mtxIndL[i][j]==i)d->diag[i]=d->ptr[i]+j;
    if(d->diag[i]<0)throw std::runtime_error("Missing diagonal");
  }
  int nz=d->ptr[n];
  // Replace one allocation at a time to limit temporary peak memory.
  d->v=allocate(nz,d->rawV);
  for(int i=0;i<n;++i)std::memcpy(d->v+d->ptr[i],A.matrixValues[i],A.nonzerosInRow[i]*sizeof(double));
  delete[] A.matrixValues[0];
  for(int i=0;i<n;++i){A.matrixValues[i]=d->v+d->ptr[i];A.matrixDiagonal[i]=d->v+d->diag[i];}
  d->col=allocate(nz,d->rawL);
  for(int i=0;i<n;++i)std::memcpy(d->col+d->ptr[i],A.mtxIndL[i],A.nonzerosInRow[i]*sizeof(local_int_t));
  delete[] A.mtxIndL[0];
  for(int i=0;i<n;++i)A.mtxIndL[i]=d->col+d->ptr[i];
  global_int_t *g=allocate(nz,d->rawG);
  for(int i=0;i<n;++i)std::memcpy(g+d->ptr[i],A.mtxIndG[i],A.nonzerosInRow[i]*sizeof(global_int_t));
  delete[] A.mtxIndG[0];
  for(int i=0;i<n;++i)A.mtxIndG[i]=g+d->ptr[i];
  A.optimizationData=d;
}
void tile_spmv(const SparseMatrix &A){
  Data &d=get(A);int n=A.localNumberOfRows;
  for(int first=0;first<n;first+=HPCG_LAYOUT_ROWS){
    std::map<int,std::vector<Run> > blocks;
    for(int i=first;i<std::min(n,first+HPCG_LAYOUT_ROWS);++i){
      int j=d.ptr[i];
      while(j<d.ptr[i+1]){
        int b=d.col[j]/HPCG_LAYOUT_COLS,end=j+1;
        while(end<d.ptr[i+1]&&d.col[end]/HPCG_LAYOUT_COLS==b)++end;
        blocks[b].push_back({i,j,end});j=end;
      }
    }
    for(auto &b:blocks){Tile t;t.runs.swap(b.second);d.tiles.push_back(std::move(t));}
  }
}
void local_schedule(const SparseMatrix &A){
  Data &d=get(A);int n=A.localNumberOfRows;d.order.reserve(n);
  std::vector<int> level(HPCG_LAYOUT_SCHED_ROWS),inverse(n);
  for(int first=0;first<n;first+=HPCG_LAYOUT_SCHED_ROWS){
    int end=std::min(n,first+HPCG_LAYOUT_SCHED_ROWS),maximum=0;
    std::fill(level.begin(),level.end(),0);
    for(int i=first;i<end;++i){
      int l=0;for(int j=d.ptr[i];j<d.ptr[i+1];++j){int c=d.col[j];if(c>=first&&c<i)l=std::max(l,level[c-first]+1);}
      level[i-first]=l;maximum=std::max(maximum,l);
    }
    for(int l=0;l<=maximum;++l)for(int i=first;i<end;++i)if(level[i-first]==l)d.order.push_back(i);
  }
  for(int i=0;i<n;++i)inverse[d.order[i]]=i;
  for(int i=0;i<n;++i)for(int j=d.ptr[i];j<d.ptr[i+1];++j){int c=d.col[j];
    if(c>=0&&c<n&&((c<i&&inverse[c]>=inverse[i])||(c>i&&inverse[c]<=inverse[i])))
      throw std::runtime_error("Schedule changes triangular dependencies");
  }
}
inline void smooth(const Data &d,int i,const double *r,double *x){
  double diagonal=d.v[d.diag[i]],sum=r[i];
  for(int j=d.ptr[i];j<d.ptr[i+1];++j)sum-=d.v[j]*x[d.col[j]];
  sum+=x[i]*diagonal;x[i]=sum/diagonal;
}
}
int Opt16Prepare(SparseMatrix &A){
  long long local=0,global=0;
  for(SparseMatrix *p=&A;p;p=p->Ac){
    compact(*p);
    if(HPCG_LAYOUT_ROUTE==2&&p==&A)tile_spmv(*p);
    if(HPCG_LAYOUT_ROUTE==3)local_schedule(*p);
    local+=get(*p).extra();
  }
  MPI_Allreduce(&local,&global,1,MPI_LONG_LONG,MPI_SUM,MPI_COMM_WORLD);get(A).globalBytes=global;
  return 0;
}
void Opt16Free(SparseMatrix &A){
  if(!A.optimizationData)return;Data &d=get(A);
  // The original contiguous-array destructor owns these new[] base pointers.
  A.matrixValues[0]=d.rawV;A.mtxIndL[0]=d.rawL;A.mtxIndG[0]=d.rawG;
  delete &d;A.optimizationData=0;
}
double Opt16Memory(const SparseMatrix &A){return A.optimizationData?get(A).globalBytes:0;}
void Opt16NotifyDiagonal(SparseMatrix &){/* MatrixDiagonal aliases the current CSR values. */}
int Opt16Symgs(const SparseMatrix &A,const Vector &r,Vector &x){
  ExchangeHalo(A,x);const Data &d=get(A);int n=A.localNumberOfRows;
  if(d.order.empty()){
    for(int i=0;i<n;++i)smooth(d,i,r.values,x.values);
    for(int i=n-1;i>=0;--i)smooth(d,i,r.values,x.values);
  }else{
    for(int k=0;k<n;++k)smooth(d,d.order[k],r.values,x.values);
    for(int k=n-1;k>=0;--k)smooth(d,d.order[k],r.values,x.values);
  }
  return 0;
}
int Opt16Spmv(const SparseMatrix &A,Vector &x,Vector &y){
  ExchangeHalo(A,x);const Data &d=get(A);int n=A.localNumberOfRows;
  if(d.tiles.empty()){
    for(int i=0;i<n;++i){double sum=0;for(int j=d.ptr[i];j<d.ptr[i+1];++j)sum+=d.v[j]*x.values[d.col[j]];y.values[i]=sum;}
  }else{
    std::fill(y.values,y.values+n,0.0);
    for(const auto &t:d.tiles)for(const auto &run:t.runs){
      double sum=0;for(int j=run.begin;j<run.end;++j)sum+=d.v[j]*x.values[d.col[j]];y.values[run.row]+=sum;
    }
  }
  return 0;
}
int Opt16OuterSpmv(const SparseMatrix &A,Vector &x,Vector &y){return Opt16Spmv(A,x,y);}
int Opt16MG(const SparseMatrix &A,const Vector &r,Vector &x){
  ZeroVector(x);int error=0;
  if(A.mgData){
    for(int i=0;i<A.mgData->numberOfPresmootherSteps;++i)error+=Opt16Symgs(A,r,x);
    if(error)return error;
    error=Opt16Spmv(A,x,*A.mgData->Axf);if(error)return error;
    error=ComputeRestriction_ref(A,r);if(error)return error;
    error=Opt16MG(*A.Ac,*A.mgData->rc,*A.mgData->xc);if(error)return error;
    error=ComputeProlongation_ref(A,x);if(error)return error;
    for(int i=0;i<A.mgData->numberOfPostsmootherSteps;++i)error+=Opt16Symgs(A,r,x);
  }else error=Opt16Symgs(A,r,x);
  return error;
}
