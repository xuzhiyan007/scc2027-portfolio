// General sparse, full FP64 implementation. No stencil/constant/symmetry compression.
#include "Opt16Kernels.hpp"
#include "ExchangeHalo.hpp"
#include "ComputeRestriction_ref.hpp"
#include "ComputeProlongation_ref.hpp"
#include "mytimer.hpp"
#include <immintrin.h>
#include <mpi.h>
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <vector>
#ifdef HPCG_OPT16_GPU_SPMV
#include "Opt16Gpu.hpp"
#endif

namespace {
#ifdef HPCG_OPT16_ROW_ILP
__attribute__((optimize("no-tree-vectorize")))
#endif
inline double vector_row_dot(const SparseMatrix &A,int row,const double *x){
  const double *v=A.matrixValues[row];const local_int_t *col=A.mtxIndL[row];
  const int n=A.nonzerosInRow[row];int j=0;
  #ifdef HPCG_OPT16_ROW_ILP
  // Four scalar dependency chains; retain the general indexed sparse row.
  // Volatile is deliberately avoided: keep values in registers and use FP64.
  double s0=0.0,s1=0.0,s2=0.0,s3=0.0;
  for(;j+3<n;j+=4){
    s0+=v[j]*x[col[j]];s1+=v[j+1]*x[col[j+1]];
    s2+=v[j+2]*x[col[j+2]];s3+=v[j+3]*x[col[j+3]];
  }
  double sum=(s0+s1)+(s2+s3);
  for(;j<n;++j)sum+=v[j]*x[col[j]];
  return sum;
  #else
  __m256d a=_mm256_setzero_pd(),b=_mm256_setzero_pd();
  for(;j+7<n;j+=8){
    __m128i c0=_mm_loadu_si128(reinterpret_cast<const __m128i*>(col+j));
    __m128i c1=_mm_loadu_si128(reinterpret_cast<const __m128i*>(col+j+4));
    a=_mm256_fmadd_pd(_mm256_loadu_pd(v+j),_mm256_i32gather_pd(x,c0,8),a);
    b=_mm256_fmadd_pd(_mm256_loadu_pd(v+j+4),_mm256_i32gather_pd(x,c1,8),b);
  }
  a=_mm256_add_pd(a,b);
  __m128d halves=_mm_add_pd(_mm256_castpd256_pd128(a),_mm256_extractf128_pd(a,1));
  double sum=_mm_cvtsd_f64(_mm_add_sd(halves,_mm_unpackhi_pd(halves,halves)));
  for(;j<n;++j)sum+=v[j]*x[col[j]];
  return sum;
  #endif
}
struct Group {
  local_int_t row[4];
  int diagonal_slot[4];
  int valid,width;
  size_t offset;
};
struct Data {
  std::vector<Group> groups;
  std::vector<size_t> level_begin;
  std::vector<double> values;
  std::vector<int> indices;
  std::vector<int> lower_end;
  double global_bytes=0;
  void *gpu=0;
  long long bytes() const {
    return sizeof(Data)+groups.capacity()*sizeof(Group)+level_begin.capacity()*sizeof(size_t)
      +values.capacity()*sizeof(double)+indices.capacity()*sizeof(int)+lower_end.capacity()*sizeof(int);
  }
};
Data &get(const SparseMatrix &A){
  if(!A.optimizationData)throw std::runtime_error("Opt16 data not initialized");
  return *static_cast<Data*>(A.optimizationData);
}
#ifdef HPCG_OPT16_GPU_SPMV
void prepare_gpu(SparseMatrix &A){
  Data &d=get(A);int n=A.localNumberOfRows;std::vector<int> ptr(n+1,0);
  for(int i=0;i<n;++i)ptr[i+1]=ptr[i]+A.nonzerosInRow[i];
  std::vector<int> col(ptr[n]);std::vector<double> val(ptr[n]),diag(n);
  for(int i=0;i<n;++i){diag[i]=*A.matrixDiagonal[i];for(int j=0;j<A.nonzerosInRow[i];++j){col[ptr[i]+j]=A.mtxIndL[i][j];val[ptr[i]+j]=A.matrixValues[i][j];}}
  d.gpu=Opt16GpuCreate(n,A.localNumberOfColumns,ptr[n],ptr.data(),col.data(),val.data(),diag.data());
}
#endif
void prepare_level(SparseMatrix &A){
  static_assert(sizeof(local_int_t)==sizeof(int),"AVX2 gather requires int32 local indices");
  const int n=A.localNumberOfRows;
  std::vector<int> level(n,0);int level_count=0;
  for(int i=0;i<n;++i){
    int next=0;
    for(int j=0;j<A.nonzerosInRow[i];++j){
      const int c=A.mtxIndL[i][j];
      if(c>=0&&c<i)next=std::max(next,level[c]+1);
    }
    level[i]=next;level_count=std::max(level_count,next+1);
  }
  // Check BOTH directions of every local dependency. This must not assume a grid.
  for(int i=0;i<n;++i)for(int j=0;j<A.nonzerosInRow[i];++j){
    int c=A.mtxIndL[i][j];
    if(c>=0&&c<n&&c!=i){
      if((c<i && level[c]>=level[i])||(c>i && level[c]<=level[i]))
        throw std::runtime_error("Input pattern does not support dependency-preserving levels");
    }
  }
  std::vector<std::vector<int> > rows(level_count);
  for(int i=0;i<n;++i)rows[level[i]].push_back(i);
  Data *d=new Data;
  size_t group_count=0,slots=0;
  for(int l=0;l<level_count;++l)group_count+=(rows[l].size()+3)/4;
  d->groups.reserve(group_count);d->level_begin.reserve(level_count+1);
  for(int l=0;l<level_count;++l){
    d->level_begin.push_back(d->groups.size());
    for(size_t k=0;k<rows[l].size();k+=4){
      Group g={};g.valid=std::min<size_t>(4,rows[l].size()-k);g.offset=slots;
      for(int lane=0;lane<4;++lane){
        g.row[lane]=lane<g.valid?rows[l][k+lane]:0;g.diagonal_slot[lane]=-1;
        if(lane<g.valid)g.width=std::max<int>(g.width,A.nonzerosInRow[g.row[lane]]);
      }
      slots+=4*g.width;d->groups.push_back(g);
    }
  }
  d->level_begin.push_back(d->groups.size());
  d->values.resize(slots,0.0);d->indices.resize(slots,0);
  for(Group &g:d->groups)for(int lane=0;lane<g.valid;++lane){
    int r=g.row[lane];
    for(int j=0;j<A.nonzerosInRow[r];++j){
      size_t z=g.offset+4*j+lane;
      d->values[z]=A.matrixValues[r][j];d->indices[z]=A.mtxIndL[r][j];
      if(A.mtxIndL[r][j]==r)g.diagonal_slot[lane]=j;
    }
    if(g.diagonal_slot[lane]<0)throw std::runtime_error("Missing diagonal");
  }
  A.optimizationData=d;
}
inline __m256d lane_values(const double *v,const Group &g){
  return _mm256_setr_pd(v[g.row[0]],v[g.row[1]],v[g.row[2]],v[g.row[3]]);
}
inline __m256d refresh_diagonal(const SparseMatrix &A,Data &d,const Group &g){
  double diag[4]={1,1,1,1};
  for(int lane=0;lane<g.valid;++lane){
    diag[lane]=*A.matrixDiagonal[g.row[lane]];
    // TestCG changes diagonals AFTER OptimizeProblem; always use current values.
    d.values[g.offset+4*g.diagonal_slot[lane]+lane]=diag[lane];
  }
  return _mm256_loadu_pd(diag);
}
inline void scatter(double *x,const Group &g,__m256d value){
  double lane[4];_mm256_storeu_pd(lane,value);
  for(int k=0;k<g.valid;++k)x[g.row[k]]=lane[k];
}
inline void smooth_group(const SparseMatrix &A,Data &d,const Group &g,const double *r,double *x){
  __m256d diag=refresh_diagonal(A,d,g);
  __m256d old=lane_values(x,g),sum=lane_values(r,g);
  for(int j=0;j<g.width;++j){
    size_t z=g.offset+4*j;
    __m128i index=_mm_loadu_si128(reinterpret_cast<const __m128i*>(&d.indices[z]));
    __m256d v=_mm256_loadu_pd(&d.values[z]);
    __m256d xv=_mm256_i32gather_pd(x,index,8);
    sum=_mm256_fnmadd_pd(v,xv,sum);
  }
  sum=_mm256_fmadd_pd(old,diag,sum);
  scatter(x,g,_mm256_div_pd(sum,diag));
}
}

int Opt16Prepare(SparseMatrix &A){
  #ifdef HPCG_OPT16_ROW_SIMD
  #ifdef HPCG_OPT16_ZERO_START
  long long local_extra=0,global_extra=0;
  for(SparseMatrix *p=&A;p;p=p->Ac){
    Data *d=new Data;d->lower_end.resize(p->localNumberOfRows);
    for(int i=0;i<p->localNumberOfRows;++i){
      int j=0;while(j<p->nonzerosInRow[i] && p->mtxIndL[i][j]<i)++j;
      int end=j;
      // Fast path only after inspecting the actual local column indices.
      // Unpartitioned sparse rows use a general filtered traversal instead.
      for(;j<p->nonzerosInRow[i];++j)if(p->mtxIndL[i][j]<i){end=-1;break;}
      d->lower_end[i]=end;
    }
    p->optimizationData=d;local_extra+=d->bytes();
  }
  MPI_Allreduce(&local_extra,&global_extra,1,MPI_LONG_LONG,MPI_SUM,MPI_COMM_WORLD);
  get(A).global_bytes=global_extra;
  #endif
  #ifdef HPCG_OPT16_GPU_SPMV
  if(!A.optimizationData)A.optimizationData=new Data;
  prepare_gpu(A);long long local=Opt16GpuBytes(get(A).gpu),global=0;
  for(SparseMatrix *p=&A;p;p=p->Ac)if(p->optimizationData)local+=get(*p).bytes();
  MPI_Allreduce(&local,&global,1,MPI_LONG_LONG,MPI_SUM,MPI_COMM_WORLD);get(A).global_bytes=global;
  #endif
  return 0;
  #endif
  long long local_bytes=0;int level=0;
  std::ostringstream description;description<<"{\"rank\":"<<A.geom->rank<<",\"levels\":[";
  for(SparseMatrix *p=&A;p;p=p->Ac,++level){
    prepare_level(*p);Data &d=get(*p);local_bytes+=d.bytes();
    if(level)description<<",";
    description<<"{\"level\":"<<level<<",\"rows\":"<<p->localNumberOfRows
      <<",\"nonzeros\":"<<p->localNumberOfNonzeros<<",\"dependency_levels\":"<<d.level_begin.size()-1
      <<",\"groups4\":"<<d.groups.size()<<",\"stored_slots\":"<<d.values.size()<<",\"local_bytes\":"<<d.bytes()<<"}";
  }
  long long global_bytes=0;
  #ifdef HPCG_OPT16_GPU_SPMV
  prepare_gpu(A);local_bytes+=Opt16GpuBytes(get(A).gpu);
  #endif
  MPI_Allreduce(&local_bytes,&global_bytes,1,MPI_LONG_LONG,MPI_SUM,MPI_COMM_WORLD);
  get(A).global_bytes=static_cast<double>(global_bytes);
  description<<"],\"global_extra_bytes\":"<<global_bytes<<"}\n";
  const char *out=std::getenv("HPCG_OPT16_REPORT_DIR");
  if(out){std::ostringstream name;name<<out<<"/layout-rank-"<<A.geom->rank<<".json";std::ofstream f(name.str().c_str());f<<description.str();}
  return 0;
}
void Opt16Free(SparseMatrix &A){
  #ifdef HPCG_OPT16_GPU_SPMV
  if(A.optimizationData)Opt16GpuDestroy(get(A).gpu);
  #endif
  delete static_cast<Data*>(A.optimizationData);A.optimizationData=0;
}
double Opt16Memory(const SparseMatrix &A){return A.optimizationData?get(A).global_bytes:0.0;}
void Opt16NotifyDiagonal(SparseMatrix &A){
  #ifdef HPCG_OPT16_GPU_SPMV
  if(A.optimizationData&&get(A).gpu){
    std::vector<double> diag(A.localNumberOfRows);
    for(int i=0;i<A.localNumberOfRows;++i)diag[i]=*A.matrixDiagonal[i];
    Opt16GpuDiagonal(get(A).gpu,diag.data());
  }
  #endif
}
int Opt16OuterSpmv(const SparseMatrix &A,Vector &x,Vector &y){
  #ifdef HPCG_OPT16_GPU_SPMV
  if(A.optimizationData&&get(A).gpu){ExchangeHalo(A,x);Opt16GpuMultiply(get(A).gpu,x.values,y.values);return 0;}
  #endif
  return Opt16Spmv(A,x,y);
}

int Opt16Symgs(const SparseMatrix &A,const Vector &r,Vector &x){
  ExchangeHalo(A,x);
  #ifdef HPCG_OPT16_ROW_SIMD
  const int n=A.localNumberOfRows;double *v=x.values;
  for(int i=0;i<n;++i){double diag=*A.matrixDiagonal[i];double sum=r.values[i]-vector_row_dot(A,i,v);sum+=v[i]*diag;v[i]=sum/diag;}
  for(int i=n-1;i>=0;--i){double diag=*A.matrixDiagonal[i];double sum=r.values[i]-vector_row_dot(A,i,v);sum+=v[i]*diag;v[i]=sum/diag;}
  return 0;
  #endif
  Data &d=get(A);
  // Every coupled local pair has an increasing level in the original row order.
  // Rows in one level are independent; both triangular sweep dependencies remain.
  for(size_t l=0;l+1<d.level_begin.size();++l)
    for(size_t g=d.level_begin[l];g<d.level_begin[l+1];++g)smooth_group(A,d,d.groups[g],r.values,x.values);
  for(size_t l=d.level_begin.size()-1;l>0;--l)
    for(size_t g=d.level_begin[l];g>d.level_begin[l-1];--g)smooth_group(A,d,d.groups[g-1],r.values,x.values);
  return 0;
}
#ifdef HPCG_OPT16_ZERO_START
__attribute__((optimize("no-tree-vectorize")))
int Opt16SymgsZero(const SparseMatrix &A,const Vector &r,Vector &x){
  // Called ONLY immediately after MG explicitly zeros x on every rank.
  // This is the same forward/backward sweep: the initially zero upper,
  // diagonal and halo terms contribute nothing during the forward solve.
  ExchangeHalo(A,x);Data &d=get(A);double *v=x.values;int n=A.localNumberOfRows;
  for(int i=0;i<n;++i){
    const double *a=A.matrixValues[i];const local_int_t *col=A.mtxIndL[i];
    int end=d.lower_end[i];double sum=0;
    if(end>=0){
      double s0=0,s1=0,s2=0,s3=0;int j=0;
      for(;j+3<end;j+=4){s0+=a[j]*v[col[j]];s1+=a[j+1]*v[col[j+1]];s2+=a[j+2]*v[col[j+2]];s3+=a[j+3]*v[col[j+3]];}
      sum=(s0+s1)+(s2+s3);for(;j<end;++j)sum+=a[j]*v[col[j]];
    }else{
      for(int j=0;j<A.nonzerosInRow[i];++j)if(col[j]<i)sum+=a[j]*v[col[j]];
    }
    v[i]=(r.values[i]-sum)/(*A.matrixDiagonal[i]);
  }
  for(int i=n-1;i>=0;--i){double diag=*A.matrixDiagonal[i];double sum=r.values[i]-vector_row_dot(A,i,v);sum+=v[i]*diag;v[i]=sum/diag;}
  return 0;
}
#endif
int Opt16Spmv(const SparseMatrix &A,Vector &x,Vector &y){
  ExchangeHalo(A,x);
  #ifdef HPCG_OPT16_ROW_SIMD
  #pragma omp parallel for
  for(local_int_t i=0;i<A.localNumberOfRows;++i)y.values[i]=vector_row_dot(A,i,x.values);
  return 0;
  #endif
  Data &d=get(A);
  for(size_t i=0;i<d.groups.size();++i){
    const Group &g=d.groups[i];refresh_diagonal(A,d,g);__m256d sum=_mm256_setzero_pd();
    for(int j=0;j<g.width;++j){
      size_t z=g.offset+4*j;
      __m128i index=_mm_loadu_si128(reinterpret_cast<const __m128i*>(&d.indices[z]));
      __m256d v=_mm256_loadu_pd(&d.values[z]),xv=_mm256_i32gather_pd(x.values,index,8);
      sum=_mm256_fmadd_pd(v,xv,sum);
    }
    scatter(y.values,g,sum);
  }
  return 0;
}
int Opt16MG(const SparseMatrix &A,const Vector &r,Vector &x){
  ZeroVector(x);int error=0;
  if(A.mgData){
    for(int i=0;i<A.mgData->numberOfPresmootherSteps;++i){
      #ifdef HPCG_OPT16_ZERO_START
      error+=(i==0?Opt16SymgsZero(A,r,x):Opt16Symgs(A,r,x));
      #else
      error+=Opt16Symgs(A,r,x);
      #endif
    }
    if(error)return error;
    error=Opt16Spmv(A,x,*A.mgData->Axf);if(error)return error;
    error=ComputeRestriction_ref(A,r);if(error)return error;
    error=Opt16MG(*A.Ac,*A.mgData->rc,*A.mgData->xc);if(error)return error;
    error=ComputeProlongation_ref(A,x);if(error)return error;
    for(int i=0;i<A.mgData->numberOfPostsmootherSteps;++i)error+=Opt16Symgs(A,r,x);
  }else{
    #ifdef HPCG_OPT16_ZERO_START
    error=Opt16SymgsZero(A,r,x);
    #else
    error=Opt16Symgs(A,r,x);
    #endif
  }
  return error;
}
int Opt16Dot(local_int_t n,const Vector &x,const Vector &y,double &result,double &allreduce){
  double sum=0;const double *a=x.values,*b=y.values;
  #pragma omp parallel for simd reduction(+:sum)
  for(local_int_t i=0;i<n;++i)sum+=a[i]*b[i];
  double begin=mytimer();MPI_Allreduce(&sum,&result,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);allreduce+=mytimer()-begin;
  return 0;
}
int Opt16Wax(local_int_t n,double alpha,const Vector &x,double beta,const Vector &y,Vector &w){
  const double *a=x.values,*b=y.values;double *out=w.values;
  if(alpha==1.0){
    #pragma omp parallel for simd
    for(local_int_t i=0;i<n;++i)out[i]=a[i]+beta*b[i];
  }else if(beta==1.0){
    #pragma omp parallel for simd
    for(local_int_t i=0;i<n;++i)out[i]=alpha*a[i]+b[i];
  }else{
    #pragma omp parallel for simd
    for(local_int_t i=0;i<n;++i)out[i]=alpha*a[i]+beta*b[i];
  }
  return 0;
}
