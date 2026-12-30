// VPIC-Kokkos 1D3V chorus. Reduced transverse Maxwell + linear cold electrons
// + nonrelativistic nonlinear delta-f hot electrons, fixed neutralizing ions.
#include "deltaf.hpp"
#include "loading.hpp"
#include "pool.hpp"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <random>
#include <vector>
#include <climits>

static double param_df(const char* key, double val) {
  const char* s=std::getenv(key);
  if(!s) return val;
  char *end=nullptr;
  double x=std::strtod(s,&end);
  if(end==s || *end || !std::isfinite(x)) {
    fprintf(stderr,"Invalid %s\n",key); std::abort();
  }
  return x;
}
static int int_df(const char* key, int val) {
  double x=param_df(key,val);
  if(x<0 || x>INT_MAX || floor(x)!=x) {
    fprintf(stderr,"Invalid integer %s\n",key);std::abort();
  }
  return int(x);
}
static FILE *df_open(const char *path,const char *mode) {
  auto f=std::fopen(path,mode); if(!f){perror(path);std::abort();} return f;
}
static void df_write(const char* name,const float *p,size_t n,bool first) {
  FILE *f=df_open(name,first?"wb":"ab");
  if(fwrite(p,sizeof(float),n,f)!=n || fclose(f)!=0){perror(name);std::abort();}
}
using GlobalDrive=Kokkos::View<float*[4],Kokkos::LayoutRight>;
static GlobalDrive *drive_profile=nullptr;
using ReferenceWave=Kokkos::View<float*[6],Kokkos::LayoutRight>;
static ReferenceWave *incident_wave=nullptr;
begin_globals {
  float curv, layer, sigma, wp2;
  double seed_omega,drive_time;
  int onsteps, incoming, curmask;
  int cut, every, probes[6];
  int fs, ps, ts, gap, nhot, ring, report;
};
begin_initialization {
  printf("delta-f Kokkos backend=%s concurrency=%d\n",
         Kokkos::DefaultExecutionSpace::name(), Kokkos::DefaultExecutionSpace().concurrency());
  if(nproc()!=1) ERROR(("Single rank only"));
  const int nz=int_df("NZ",256), h=int_df("HOT",2048), seed=int_df("SEED",42);

  const double dz=param_df("DZ",.05), dt=param_df("DT",.02), L=nz*dz;
  const double a=param_df("CURV",0.), wpe=param_df("WPE",5.);
  const double nh=param_df("NH",.02), vp=param_df("VPE",.30), va=param_df("VPA",.15);
  double ref;
  FILE* par=df_open("drive.par","r");
  if(fscanf(par,"%lf %lf %lf",&global->seed_omega,&global->drive_time,&ref)!=3)
      ERROR(("Bad drive parameters"));
  fclose(par);
  global->onsteps=lround(global->drive_time/dt);
  const double Bs=global->onsteps?0.:ref;
  global->incoming=int_df("INCOMING",1);
  global->curmask=int_df("MASK_HOT",1);
  if(global->onsteps)ERROR(("Only source-free or weak boundary runs"));
  if (global->onsteps<0 || global->onsteps>=int_df("STEPS",140000))ERROR(("Bad pulse duration"));
  global->ring=int_df("PERIODIC",a>0?0:1);
  global->curv=a; global->wp2=wpe*wpe;
  global->fs=int_df("FS",10); global->ps=int_df("PS",0);
  global->ts=int_df("TS",0); global->gap=int_df("GAP",127);
  global->report=int_df("REPORT",1000);
  global->layer=param_df("LAYER",global->ring?0.:.10*L);
  global->sigma=param_df("SIGMA",.5);
  num_step=int_df("STEPS",15000);
  if(nz<8 || h<1 || (long long)nz*h>(INT_MAX-64)/6 || dz<=0 || dt<=0 ||
     dt*sqrt(2.+1./(dz*dz)+.25*wpe*wpe)>=1 || wpe<=0 || nh<0 || va<=0 || vp<=0 ||
     Bs<0 || a<0 || global->ring ||
     global->ring>1 || global->layer<0 || global->layer>=.49*L || global->sigma<0 ||
     (global->ring && (a!=0 || global->layer!=0)) || param_df("BETA",0.)!=0 ||
     !global->fs || !global->gap || !global->report || num_step<1)
    ERROR(("Invalid delta-f settings. Check CFL, mode, beta=0 and boundaries."));
  int ends=int_df("ENDS",1);
  double reserve=param_df("RESERVE",.10);
  if(ends<1 || ends>2 || nh<=0. || global->onsteps!=0 || global->ps || global->ts ||
      param_df("DIR_K",1.)!=1 || reserve<=0 || reserve>1)
      ERROR(("Require positive-k initial-value open run, no slot-based trajectories"));
  const int n0=nz*h,capacity=n0+int(ceil(reserve*n0));
  global->nhot=capacity;
  global->cut=int_df("CUT",1250);
  global->every=int_df("PROBE",5);
  const double probes[]={-60.,-20.,0.,20.,60.,100.};
  for(int j=0;j<6;j++)global->probes[j]=lround((probes[j]+.5*L)/dz);
  if(!global->every || global->probes[0]<1 || global->probes[5]>=nz)
     ERROR(("Invalid domain for virtual probes"));
  status_interval=0; clean_div_e_interval=0; clean_div_b_interval=0; sync_shared_interval=0;
  num_comm_round=1; particle_injection_interval=0; current_injection_interval=1;
  field_injection_interval=1; kokkos_current_injection=true; kokkos_field_injection=true;
  define_units(1.,1.); define_timestep(dt);
  if(global->ring) define_periodic_grid(-.5,-.5,-L/2,.5,.5,L/2,1,1,nz,1,1,1);
  else define_absorbing_grid(-.5,-.5,-L/2,.5,.5,L/2,1,1,nz,1,1,1,absorb_particles);
  define_material("vacuum",1); define_field_array(NULL,0.);
  species_t *hot=define_species("hot",-1.,1.,capacity+64,-1,0,0);
  auto df=new chorus_df::State(capacity,nz,va,vp);
  chorus_df::state=df;
  auto currents=Kokkos::create_mirror_view(df->jf);
  Kokkos::deep_copy(currents,0.f);
  std::mt19937_64 gen(seed);
  auto U = chorus_df::uniform;
  chorus_df::Gaussian N;
  const double A=vp*vp/(va*va);
  // Every marker samples f0. W is its time-independent mass per unit flux.
  for(int iz=0;iz<nz;iz++) for(int j=0;j<h;j++){
    double frac=(j+U(gen))/h, z=dz*(iz+frac-.5*nz);
    double b=1.+a*z*z, D=1.+A*(b-1.), sig=vp*sqrt(b/D);
    double ux=sig*N(gen), uy=sig*N(gen), uz=va*N(gen);
    double W=wpe*wpe*dz*nh/(D*h);
    inject_particle_raw(hot,0,0,1-2*frac,VOXEL(1,1,nz-iz,1,1,nz),ux,uy,-uz,W);
  }
  // Empty reserve slots are valid dummy zeros for VPIC initialization.
  for(int i=n0;i<capacity;i++)inject_particle_raw(hot,0,0,0,13,0,0,0,0);
  double edge=1.+a*.25*L*L,Dwall=1.+A*(edge-1.);
  double flux_rate=h*va*dt/(sqrt(2.*3.141592653589793)*dz);
  // Exactly 80 markers per dt. Each new mass is adjusted to keep the
  // continuous number flux unchanged relative to the original open deck.
  const double physical_per_step=flux_rate;
  flux_rate=80.;
double swall=vp*sqrt(edge/Dwall),mass=nh*wpe*wpe*dz/(Dwall*h)*physical_per_step/flux_rate;
  const int rs=int_df("IN_SEED",943729);
  openbc::pool=new openbc::Pool(n0,capacity,ends,flux_rate,va,swall,mass,rs);
  FILE* meta=df_open("reservoir.json","wx");
  fprintf(meta,"{\"n0\":%d,\"capacity\":%d,\"ends\":%d,\"lambda\":%.16g,\"vpa\":%.15g,\"vpe_wall\":%.15g,\"bwall\":%.15g,\"W\":%.15g,\"seed\":%d}\n",n0,capacity,ends,flux_rate,va,swall,edge,mass,rs);
  fclose(meta);
  // All nodes are loaded. No localized antenna and no time-dependent frequency.
  FILE *src=df_open("profile.f32","rb");
  drive_profile=new GlobalDrive("distributed forcing + backup",nz+1);
  auto host=Kokkos::create_mirror_view(*drive_profile);
  incident_wave=new ReferenceWave("weak incident wave in left sponge",nz+1);
  auto inc0=Kokkos::create_mirror_view(*incident_wave);
  for(int j=0;j<=nz;j++){
    float row[8];
    if(fread(row,sizeof(float),8,src)!=8)ERROR(("Truncated input profile"));
    for(int y=0;y<3;y++)for(int x=0;x<3;x++){
      auto& f=field(x,y,j+1);
      f.cbx=row[0];f.cby=row[1];f.ex=row[2];f.ey=row[3];
    }
    currents(j,2)=row[4];currents(j,3)=row[5];
    // Recover the untapered WKB solution inside the left absorber,
    // leaving a 4 c/Omega buffer next to the outside world.
    for(int t=0;t<6;t++){
      double dist=dz*(j+(t<2?.5:0.));
      double ratio=1.;
      if(dist<20. && dist>0.)ratio=std::pow(std::sin(1.5707963267948966*std::min(1.,dist/4.))/std::sin(1.5707963267948966*dist/20.),2);
      inc0(j,t)=row[t]*ratio;
    }
    host(j,0)=row[6];host(j,1)=row[7];host(j,2)=host(j,3)=0;
  }
  if(fgetc(src)!=EOF)ERROR(("Extra input records"));
  fclose(src);
  Kokkos::deep_copy(*drive_profile,host);
  Kokkos::deep_copy(*incident_wave,inc0);
  Kokkos::deep_copy(df->jf,currents);
  FILE *cfg=df_open("config.json","wx");
  fprintf(cfg,"{\"model\":\"chorus-vpic-df-nr-v1\",\"relativistic\":false,\"velocity_unit\":\"c\",\"nz\":%d,\"dz\":%.12g,\"dt\":%.12g,\"curv\":%.12g,\"vpa\":%.12g,\"vpe\":%.12g,\"nh\":%.12g,\"beta\":0,\"wpe\":%.12g,\"hot\":%d,\"steps\":%d,\"fstride\":%d,\"pstride\":%d,\"tstride\":%d,\"tracegap\":%d,\"seed\":%d,\"periodic\":%d,\"layer\":%g,\"sigma\":%g,\"mode\":%d,\"band\":%d,\"seed_b\":%.12g,\"width\":%.12g}\n",
    nz,dz,dt,a,va,vp,nh,wpe,h,num_step,global->fs,global->ps,global->ts,global->gap,seed,
    global->ring,global->layer,global->sigma,0,0,Bs,0.);
  fclose(cfg);
  cfg=df_open("noise.json","wx");
  fprintf(cfg,"{\"antenna\":false,\"distributed_current\":%s,\"injection_after_init\":%s,\"B_rms\":%.15g,\"probe_stride\":%d,\"boundary\":\"%s\",\"probes\":[-60,-20,0,20,60,100],\"cut\":%d}\n",
    global->onsteps?"true":"false",global->onsteps?"true":"false",Bs,global->every,ends==1?"right":"both",global->cut);
  fclose(cfg);
  cfg=df_open("projection.json","wx");
  fprintf(cfg,"{\"sign_k\":%g,\"input_sign\":1,\"global_wave\":true}\n",param_df("DIR_K",1));
  fclose(cfg);
}
begin_current_injection {
  // Drift has finished, including absorption. Birth flux comes from f0 at
  // the physical wall, independently of the number of outgoing particles.
  {
    auto pool=openbc::pool;
    int n=step();
    int start=int(floor(pool->lambda*n)), stop=int(floor(pool->lambda*(n+1)));
    int per=stop-start;
    const int nz0=grid->nz;
    const double speed=pool->va, perpsig=pool->sig, dtcell=double(grid->dt)/grid->dz;
    const float W=pool->W;
    const uint64_t rs=pool->seed;
    auto sp=find_species("hot");
    auto P=sp->k_p_d;auto I=sp->k_p_i_d;
    auto ell=chorus_df::state->ell;
    auto ct=pool->count;auto stack=pool->free_id;
    auto birth=pool->born;auto mom=pool->totals;
    Kokkos::parallel_for("inward equilibrium flux",per*pool->ends,KOKKOS_LAMBDA(int u){
        const int left=u>=per;
        const int i=Kokkos::atomic_fetch_add(&ct(0),-1)-1;
        if(i<0)Kokkos::abort("open-boundary pool exhausted: increase RESERVE");
        int j=stack(i);
        if(P(j,particle_var::w)!=0.f||ell(j)!=0.)Kokkos::abort("stale inflow slot");
        int ordinal=u-left*per;
        int m=ordinal/4;
        uint64_t key=(uint64_t(start+4*m)*2+left)*4;
        // Normal-velocity pdf is |v_z| exp(-v_z^2/(2 sigma^2))/sigma^2.
        double v=speed*sqrt(-2.*log((m/2+openbc::draw(key,rs))/10.));
        double a=perpsig*sqrt(-2.*log((m%2+openbc::draw(key+1,rs))/2.));
        double ang=6.283185307179586*(openbc::draw(key+2,rs)+.25*(ordinal%4));
        // Uniform crossing times during this step, uniform gyrophase at birth.
        double cells=dtcell*v*openbc::draw(key+3,rs);
        int depth=int(floor(cells));
        if(depth>=nz0)Kokkos::abort("injected marker crossed entire domain");
        const int dir=left?1:-1;
        I(j)=13+9*(left?depth:nz0-1-depth);
        P(j,particle_var::dx)=0;P(j,particle_var::dy)=0;
        P(j,particle_var::dz)=float(dir*(2.*(cells-depth)-1.));
        P(j,particle_var::ux)=float(a*cos(ang));
        P(j,particle_var::uy)=float(a*sin(ang));
        P(j,particle_var::uz)=float(dir*v);
        ell(j)=0.; birth(j)=left?-(n+1):n+1;
        P(j,particle_var::w)=W;
        Kokkos::atomic_increment(&ct(3+left));
        Kokkos::atomic_add(&mom(6+left),double(W));
        Kokkos::atomic_add(&mom(8+left),v);
        Kokkos::atomic_add(&mom(10+left),v*v);
        Kokkos::atomic_add(&mom(12+left),a*a);
    });
  }

  auto f=field_array->k_f_d;
  auto J=chorus_df::state->jf;
  int nz=grid->nz;
  float a=global->curv,dz=grid->dz,z0=grid->z0,dt=grid->dt,wp2=global->wp2;
  float lay=global->layer, amp=global->sigma*dt;
  // The central x,y node holds both synchronized transverse components.
  // Advance Jc(t-dt/2) -> Jc(t+dt/2) with a gyrotropic implicit midpoint step.
  auto incoming=*incident_wave;
  const int left_bc=global->incoming, taper=global->curmask;
  const double phase_inc=global->seed_omega*(step()+1.)*grid->dt;
  const float rx=cos(phase_inc),ry=sin(phase_inc);
  Kokkos::parallel_for("transverse currents",nz+1,KOKKOS_LAMBDA(int j) {
    int i=9*(j+1)+4;
    float z=z0+j*dz, b=1.f+a*z*z, t=.5f*b*dt;
    // The original source uses a distance 950 c/omega_pe on the right.
    float M=taper?sinf(1.5707963268f*fminf(1.f,fmaxf(0.f,(-z0-z)/190.f))):1.f;
    float hx=M*b*f(i,field_var::jfx), hy=M*b*f(i,field_var::jfy);
    float x=J(j,2)-t*J(j,3)+wp2*dt*f(i,field_var::ex);
    float y=J(j,3)+t*J(j,2)+wp2*dt*f(i,field_var::ey);
    float s=lay>0?fmaxf(0.f,1.f+(fabsf(z)+z0)/lay):0.f;
    float d=expf(-amp*s*s*s)/(1.f+t*t);
    float cx=(x-t*y)*d, cy=(y+t*x)*d;
    if(left_bc && z<0 && s>0) {
      float q=1.f-expf(-amp*s*s*s);
      cx+=q*(rx*incoming(j,4)-ry*incoming(j,5));
      cy+=q*(rx*incoming(j,5)+ry*incoming(j,4));
    }
    J(j,0)=hx; J(j,1)=hy; J(j,2)=cx; J(j,3)=cy;
    for(int l=i-4;l<=i+4;l++){
      f(l,field_var::jfx)=hx+cx; f(l,field_var::jfy)=hy+cy; f(l,field_var::jfz)=0;
    }
  });
  // Uniformly distributed volume current with a traveling phase. Add to
  // BOTH paths: projected VPIC reads J, unfiltered VPIC reads F.jf.
  if(step()<global->onsteps){
    auto d=*drive_profile;
    const double time=(step()+.5)*double(grid->dt);
    const double arg=3.141592653589793*time/global->drive_time;
    const double env=sin(arg)*sin(arg);
    const float h=env*cos(time*global->seed_omega),s=env*sin(time*global->seed_omega);
    Kokkos::parallel_for("distributed finite pulse",nz+1,KOKKOS_LAMBDA(int k){
        float x=d(k,0)*h-d(k,1)*s,y=d(k,0)*s+d(k,1)*h;
        d(k,2)=J(k,0);d(k,3)=J(k,1);
        J(k,0)+=x;J(k,1)+=y;
        for(int i=9*(k+1);i<9*(k+2);i++){
            f(i,field_var::jfx)+=x; f(i,field_var::jfy)+=y;
        }
    });
  }
}
begin_field_injection {
  // Ampere has consumed the external term. Restore the raw measured hot PIC moment.
  if(step()<global->onsteps){
      auto J=chorus_df::state->jf;auto d=*drive_profile;
      Kokkos::parallel_for("restore measured current",grid->nz+1,KOKKOS_LAMBDA(int k){
        J(k,0)=d(k,2);J(k,1)=d(k,3);
      });
  }
  auto f=field_array->k_f_d; int nv=grid->nv;
  float dz=grid->dz,z0=grid->z0,lay=global->layer,amp=global->sigma*grid->dt;
  auto incident=*incident_wave;
  const int left_bc=global->incoming,nz0=grid->nz;
  const double theta0=global->seed_omega*grid->dt;
  const float ex=cos(theta0*(step()+1.)),ey=sin(theta0*(step()+1.));
  // E is at n+1; B after the first Faraday half-step is exp(i h)/cos(h) times B at n.
  const float bx=cos(theta0*(step()+.5))/cos(theta0*.5),by=sin(theta0*(step()+.5))/cos(theta0*.5);
  Kokkos::parallel_for("transverse sponge",nv,KOKKOS_LAMBDA(int i) {
    f(i,field_var::ez)=0.f;
    if(lay>0) {
      float z=z0+(i/9-1)*dz;
      float s=fmaxf(0.f,1.f+(fabsf(z)+z0)/lay);
      float d=expf(-amp*s*s*s);
      int j=i/9-1;
      f(i,field_var::ex)*=d;f(i,field_var::ey)*=d;
      if(left_bc && z<0.f && j>=0 && j<=nz0 && s>0.f){
        f(i,field_var::ex)+=(1-d)*(ex*incident(j,2)-ey*incident(j,3));
        f(i,field_var::ey)+=(1-d)*(ex*incident(j,3)+ey*incident(j,2));
      }
      s=fmaxf(0.f,1.f+(fabsf(z+0.5f*dz)+z0)/lay); d=expf(-amp*s*s*s);
      f(i,field_var::cbx)*=d;f(i,field_var::cby)*=d;
      if(left_bc && z<0.f && j>=0 && j<nz0 && s>0.f){
        f(i,field_var::cbx)+=(1-d)*(bx*incident(j,0)-by*incident(j,1));
        f(i,field_var::cby)+=(1-d)*(bx*incident(j,1)+by*incident(j,0));
      }
    }
  });
}
begin_particle_injection {}
begin_particle_collisions {}
begin_diagnostics {
  static auto tic=std::chrono::steady_clock::now();
  int it=step(),nz=grid->nz;
  auto sp=find_species("hot");
  auto df=chorus_df::state;
  if(sp->np!=global->nhot || sp->sort_interval || !df || it!=df->calls)
    ERROR(("Delta-f particle slots or step counter changed"));
  // Six fixed sites, B interpolated to the E nodes. B and E at integer times.
  // Buffer 512 samples per device-to-host transfer.
  using Buffer=Kokkos::View<float*>;
  static Buffer *buf=nullptr;
  static int ns=0;
  if(!buf)buf=new Buffer("passive traces",512*24);
  if(it%global->every==0){
    int k=ns++;
    auto a=*buf;
    auto f=field_array->k_f_d;
    const int p0=global->probes[0],p1=global->probes[1],p2=global->probes[2];
    const int p3=global->probes[3],p4=global->probes[4],p5=global->probes[5];
    Kokkos::parallel_for("B probes",6,KOKKOS_LAMBDA(int q){
      int j=q==0?p0:q==1?p1:q==2?p2:q==3?p3:q==4?p4:p5;
      int i=9*(j+1)+4, m=24*k+4*q;
      a(m)=.5f*(f(i,field_var::cbx)+f(i-9,field_var::cbx));
      a(m+1)=.5f*(f(i,field_var::cby)+f(i-9,field_var::cby));
      a(m+2)=f(i,field_var::ex); a(m+3)=f(i,field_var::ey);
    });
  }
  if(ns==512 || it==num_step) {
    auto h=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),*buf);
    if(ns)df_write("probes.f32",h.data(),24*ns,it/global->every+1==ns);
    ns=0;
    if(it==num_step){delete buf;buf=nullptr;}
  }
  // Read-only diagnostics for the right-reservoir repeat. Time in 1/Omega0.
  // Select upstream particles by position and velocity only. Track IDs AND
  // birth steps: an absorbed particle's trajectory can never be spliced to a new one.
  {
    using TagArray=Kokkos::View<int*>;
    static TagArray *tags=nullptr;
    static int ntag=0;
    const int beginTrack=30000; // t=1200
    const int endTrack=65000;   // t=2600
    if(it>=beginTrack && it<=endTrack && (it-beginTrack)%50==0) {
      auto pp=sp->k_p_d; auto vox=sp->k_p_i_d; auto ell=df->ell;
      auto birth=openbc::pool->born;
      float dz=grid->dz,z0=grid->z0,halfdt=grid->dt*.5f;
      if(it==beginTrack) {
        int capacity=sp->np/5;
        tags=new TagArray("particle id and birth",2*capacity);
        auto index=*tags;
        TagArray counter("trajectory count",1);
        Kokkos::parallel_for("upstream ensemble",sp->np,KOKKOS_LAMBDA(int i){
          if(i%3!=0 || pp(i,particle_var::w)==0.f)return;
          float z=z0+dz*(vox(i)/9-.5f+.5f*pp(i,particle_var::dz));
          float vz=pp(i,particle_var::uz),vx=pp(i,particle_var::ux),vy=pp(i,particle_var::uy);
          float vv=vx*vx+vy*vy;
          if(z<20.f || z>200.f || vz<-.34f || vz>-.05f || vv<.28f*.28f || vv>.58f*.58f)return;
          float b=1+3.30034254e-6f*z*z,k=sqrtf(.30328825f*.30328825f+25*.30328825f/(b-.30328825f));
          if(fabsf(vv/(2*b)-vz/k-.15348f)>.044f)return;
          int j=Kokkos::atomic_fetch_add(&counter(0),1);
          if(j>=capacity)Kokkos::abort("trajectory storage");
          index(2*j)=i;index(2*j+1)=birth(i);
        });
        ntag=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),counter)(0);
        auto cp=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),index);
        FILE* fout=df_open("ids.i32","wb");
        if(fwrite(cp.data(),2*sizeof(int),ntag,fout)!=size_t(ntag))std::abort();
        fclose(fout);
      }
      auto index=*tags;
      Buffer archive("within-orbit data",6*ntag);
      Kokkos::parallel_for("traces",ntag,KOKKOS_LAMBDA(int j){
        int i=index(2*j);
        if(pp(i,particle_var::w)==0.f || birth(i)!=index(2*j+1)){
          for(int k=0;k<6;k++)archive(j*6+k)=0;
          return;
        }
        float vz=pp(i,particle_var::uz);
        archive(6*j)=z0+dz*(vox(i)/9-.5f+.5f*pp(i,particle_var::dz))-halfdt*vz;
        archive(6*j+1)=pp(i,particle_var::ux);
        archive(6*j+2)=pp(i,particle_var::uy);
        archive(6*j+3)=vz;archive(6*j+4)=pp(i,particle_var::w);
        archive(6*j+5)=chorus_df::signed_weight(ell(i));
      });
      auto out=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),archive);
      df_write("orbits.f32",out.data(),ntag*6,it==beginTrack);
    }
    // A shortened run can stop between two orbit samples.
    if(tags && (it==endTrack || it==num_step)){Kokkos::fence();delete tags;tags=nullptr;}
  }
  if(global->cut){
    bool save=it>=20000 && it%global->cut==0;
    if(save){
      auto p=sp->k_p_d; auto vox=sp->k_p_i_d; auto ell=df->ell;
      float dz=grid->dz,z0=grid->z0;
      const int cap=sp->np/6;
      Buffer pack("phase cut",cap*6);
      Kokkos::View<int*> count("count",1);
      Kokkos::parallel_for("equator phase cut",sp->np,KOKKOS_LAMBDA(int i) {
        float z=z0+dz*(vox(i)/9-.5f+.5f*p(i,particle_var::dz));
        if(fabsf(z)>6.f && fabsf(z-20.f)>6.f && fabsf(z-56.f)>6.f)return;
        float vx=p(i,particle_var::ux),vy=p(i,particle_var::uy),vz=p(i,particle_var::uz);
        float vt2=vx*vx+vy*vy;
        if(vt2<.12f*.12f || vt2>.65f*.65f || vz<-.40f || vz>.01f)return;
        float b=1.f+3.30034254e-6f*z*z;
        const float w=.30328825f;
        const float k=sqrtf(w*w+25.f*w/(b-w));
        const float J0=(-.08481863f-.5f*(w-b)*(w-b)/(k*k))/(w-b);
        if(fabsf(vt2/(2*b)-vz/k-J0)>.025f)return;
        if(!(p(i,particle_var::w)>0.f))return;
      int n=Kokkos::atomic_fetch_add(&count(0),1);
        if(n>=cap)Kokkos::abort("particle cut overflow");
        int j=6*n;
        pack(j)=z;pack(j+1)=vx;pack(j+2)=vy;pack(j+3)=vz;
        pack(j+4)=p(i,particle_var::w);pack(j+5)=chorus_df::signed_weight(ell(i));
      });
      auto ch=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),count);
      auto sub=Kokkos::subview(pack,std::make_pair(0,ch(0)*6));
      auto h=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),sub);
      char name[128];snprintf(name,sizeof(name),"cut_%08d.f32",it);
      df_write(name,h.data(),ch(0)*6,true);
    }
  }

  bool output=it%global->fs==0;
  if(output || it==num_step || it%global->report==0){
    user_diagnostics_copy_field_mem_to_host();
    std::vector<float> x(4*nz);
    double power=0,peak=0;
    for(int i=0;i<nz;i++){
      auto& v=field_array->f[VOXEL(1,1,i+1,1,1,nz)];
      x[4*i]=v.cbx;x[4*i+1]=v.cby;x[4*i+2]=v.ex;x[4*i+3]=v.ey;
      double b2=v.cbx*v.cbx+v.cby*v.cby;
      if(!std::isfinite(b2+v.ex+v.ey)||b2>4.) ERROR(("Divergent wave"));
      power+=b2;peak=fmax(peak,b2);
    }
    if(output) {
      df_write("fields.f32",x.data(),x.size(),it==0);
      auto jh=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),df->jf);
      df_write("currents.f32",jh.data(),x.size(),it==0);
      df_write("endnode.f32",jh.data()+4*nz,4,it==0);
    }
    if(it%global->report==0||it==num_step||it==global->fs){
      auto ell=df->ell;
      auto pool=openbc::pool; auto pp=sp->k_p_d; auto vox=sp->k_p_i_d;
      auto birth=pool->born;
      auto ct=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),pool->count);
      auto mom=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),pool->totals);
      int live=pool->cap-ct(0),expected=pool->n0+ct(3)+ct(4)-ct(1)-ct(2);
      int arrivals=int(floor(pool->lambda*it));
      if(live!=expected||ct(3)!=arrivals||ct(4)!=arrivals*(pool->ends-1))
          ERROR(("Open boundary number imbalance"));
      int nlive=0;
      double live_mass=0.;
      Kokkos::parallel_reduce("active count",sp->np,KOKKOS_LAMBDA(int i,int& s){
          if(pp(i,particle_var::w)>0.f)s++;
      },nlive);
      if(nlive!=live)ERROR(("Open boundary live count disagrees with stack"));
      Kokkos::parallel_reduce("active mass",sp->np,KOKKOS_LAMBDA(int i,double& s){
          s+=pp(i,particle_var::w);
      },live_mass);
      static double initial_mass=0.;
      if(!it)initial_mass=live_mass;
      double err=live_mass-initial_mass-mom(6)-mom(7)+mom(0)+mom(1);
      if(fabs(err)>1.e-8*initial_mass) ERROR(("open hot-mass ledger mismatch"));
      // Equatorial density of passing and mirror-confined populations by sign.
      // This is a moment of the original physical marker masses, not W*w.
      Kokkos::View<double*> bins("phase coverage",12);
      float hcell=grid->dz,zlow=grid->z0,curve=global->curv;
      double bedge=1.+curve*zlow*zlow;
      Kokkos::parallel_for("phase coverage",sp->np,KOKKOS_LAMBDA(int i){
          double W=pp(i,particle_var::w);
          if(W==0.)return;
          int id=vox(i);
          if(id<13 || id>=13+9*nz || id%9!=4)Kokkos::abort("out of mesh live marker");
          double pos=zlow+hcell*(id/9-.5+.5*pp(i,particle_var::dz));
          double vx=pp(i,particle_var::ux),vy=pp(i,particle_var::uy),vz=pp(i,particle_var::uz);
          int origin=birth(i);
          if(it>0 && (origin==it||origin==-it)){
              if(ell(i)!=0. || (origin>0 ? vz>=0. : vz<=0.)) Kokkos::abort("bad inflow state");
          }
          if(fabs(pos)>10.)return;
          double b=1.+curve*pos*pos;
          bool pass=vz*vz>=(bedge/b-1.)*(vx*vx+vy*vy);
          int bin=(pass?0:2)+(vz>0.?1:0);
          Kokkos::atomic_add(&bins(bin),W*b/20.);
          Kokkos::atomic_add(&bins(4),W*b*vz/20.);
          Kokkos::atomic_add(&bins(5),W*b/20.);
          if(origin>0)Kokkos::atomic_add(&bins(6),W*b/20.);
          if(origin<0)Kokkos::atomic_add(&bins(7),W*b/20.);
      });
      auto eq=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),bins);
      FILE *ledger=df_open("boundary.csv",it?"a":"w");
      if(!it)fprintf(ledger,"step,t,live,free,lost_L,lost_R,in_R,in_L,RtoL,RtoR,LtoL,LtoR,Wlost_L,Wlost_R,Wabsw_L,Wabsw_R,Ww_L,Ww_R,Win_R,Win_L,sum_vR,sum_vL,sum_v2R,sum_v2L,sum_perp2R,sum_perp2L,mass,err,pass_neg,pass_pos,trapped_neg,trapped_pos,nvz,neq,eq_from_R,eq_from_L\n");
      fprintf(ledger,"%d,%.8g,%d",it,it*double(grid->dt),live);
      for(int j=0;j<9;j++)fprintf(ledger,",%d",ct(j));
      for(int j=0;j<14;j++)fprintf(ledger,",%.14g",mom(j));
      fprintf(ledger,",%.14g,%.14g",live_mass,err);
      for(int j=0;j<8;j++)fprintf(ledger,",%.12g",eq(j));
      fprintf(ledger,"\n");fclose(ledger);

      double sq=0,lo=0,hi=0;
      Kokkos::parallel_reduce("sum w^2",sp->np,KOKKOS_LAMBDA(int i,double& r){
        double w=chorus_df::signed_weight(ell(i)); r+=w*w;
      },sq);
      Kokkos::parallel_reduce("min w",sp->np,KOKKOS_LAMBDA(int i,double& r){
        double w=chorus_df::signed_weight(ell(i)); if(w<r)r=w;
      },Kokkos::Min<double>(lo));
      Kokkos::parallel_reduce("max w",sp->np,KOKKOS_LAMBDA(int i,double& r){
        double w=chorus_df::signed_weight(ell(i)); if(w>r)r=w;
      },Kokkos::Max<double>(hi));
      double wall=std::chrono::duration<double>(std::chrono::steady_clock::now()-tic).count();
      FILE* report=df_open("weights.csv",it==0?"w":"a");
      if(it==0)fprintf(report,"step,time,b_rms,b_peak,w_rms,w_min,w_max,wall_s\n");
      fprintf(report,"%d,%.9g,%.10g,%.10g,%.10g,%.10g,%.10g,%.6f\n",it,it*grid->dt,
              sqrt(power/nz),sqrt(peak),sqrt(sq/live),lo,hi,wall);
      fclose(report);
      printf("DF %d %g  rms(B) %.6g peak(B) %.6g rms(w) %.6g [%.5g, %.5g] %.3f s %.2f step/s\n",
             it,it*grid->dt,sqrt(power/nz),sqrt(peak),sqrt(sq/live),lo,hi,wall,it/(wall+1.e-9));fflush(stdout);
    }
  }
  for(int subset=0;subset<2;subset++) {
    int stride=subset?global->ts:global->ps;
    if(!stride || it%stride)continue;
    int skip=subset?global->gap:1;
    const int count=1+(sp->np-1)/skip;
    auto p=sp->k_p_d; auto vox=sp->k_p_i_d; auto ell=df->ell;
    float dz=grid->dz,z0=grid->z0;
    Kokkos::View<float*> packed("signed particle sample",count*6);
    Kokkos::parallel_for("pack delta-f",count,KOKKOS_LAMBDA(int j) {
      int i=j*skip;
      packed(6*j)=z0+dz*(vox(i)/9-.5f+.5f*p(i,particle_var::dz));
      packed(6*j+1)=p(i,particle_var::ux);packed(6*j+2)=p(i,particle_var::uy);
      packed(6*j+3)=p(i,particle_var::uz);packed(6*j+4)=p(i,particle_var::w);
      packed(6*j+5)=chorus_df::signed_weight(ell(i));
    });
    auto out=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),packed);
    char file[96];snprintf(file,sizeof(file),"hot_%08d.f32",it);
    df_write(subset?"tracks.f32":file,out.data(),6*count,!subset||it==0);
  }
  if(it==num_step) {
    Kokkos::fence(); delete openbc::pool; openbc::pool=nullptr; delete df; chorus_df::state=nullptr; delete drive_profile;drive_profile=nullptr;delete incident_wave;incident_wave=nullptr;
  }
}
