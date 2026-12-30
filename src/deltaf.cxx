// VPIC-Kokkos 1D3V chorus. Reduced transverse Maxwell + linear cold electrons
// + nonrelativistic nonlinear delta-f hot electrons, fixed neutralizing ions.
#include "deltaf.hpp"
#include "loading.hpp"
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
// Yee B half-step, CN cold response. Seed the forward discrete whistler
// eigenmode in the uniform cold limit; hot perturbation is initially zero.
static double cold_root_df(double K,double dt,double wp2) {
  double lo=0., hi=2*atan(.5*dt)/dt;
  for(int j=0;j<70;j++){
    double om=.5*(lo+hi), W=2*sin(.5*om*dt)/dt, C=cos(.5*om*dt);
    if((K*K-W*W)*(C-W)>wp2*W) lo=om; else hi=om;
  }
  return .5*(lo+hi);
}
begin_globals {
  float curv, layer, sigma, wp2;
  int fs, ps, ts, gap, nhot, ring, report;
};
begin_initialization {
  printf("delta-f Kokkos backend=%s concurrency=%d\n",
         Kokkos::DefaultExecutionSpace::name(), Kokkos::DefaultExecutionSpace().concurrency());
  if(nproc()!=1) ERROR(("Single rank only"));
  const int nz=int_df("NZ",256), h=int_df("HOT",2048), seed=int_df("SEED",42);
  const int mode=int_df("MODE",7), band=int_df("BAND",0);
  const double dz=param_df("DZ",.05), dt=param_df("DT",.02), L=nz*dz;
  const double a=param_df("CURV",0.), wpe=param_df("WPE",5.);
  const double nh=param_df("NH",.02), vp=param_df("VPE",.30), va=param_df("VPA",.15);
  const double Bs=param_df("SEED_B",1.e-7), width=param_df("WIDTH",0.);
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
     mode<=band || (long long)mode+band>=nz/2 || Bs<0 || width<0 || a<0 ||
     global->ring>1 || global->layer<0 || global->layer>=.49*L || global->sigma<0 ||
     (global->ring && (a!=0 || global->layer!=0)) || param_df("BETA",0.)!=0 ||
     !global->fs || !global->gap || !global->report || num_step<1)
    ERROR(("Invalid delta-f settings. Check CFL, mode, beta=0 and boundaries."));
  global->nhot=nz*h;
  status_interval=0; clean_div_e_interval=0; clean_div_b_interval=0; sync_shared_interval=0;
  num_comm_round=1; particle_injection_interval=0; current_injection_interval=1;
  field_injection_interval=1; kokkos_current_injection=true; kokkos_field_injection=true;
  define_units(1.,1.); define_timestep(dt);
  if(global->ring) define_periodic_grid(-.5,-.5,-L/2,.5,.5,L/2,1,1,nz,1,1,1);
  else define_absorbing_grid(-.5,-.5,-L/2,.5,.5,L/2,1,1,nz,1,1,1,reflect_particles);
  define_material("vacuum",1); define_field_array(NULL,0.);
  species_t *hot=define_species("hot",-1.,1.,nz*h+64,-1,0,0);
  auto df=new chorus_df::State(nz*h,nz,va,vp);
  chorus_df::state=df;
  auto currents=Kokkos::create_mirror_view(df->jf);
  Kokkos::deep_copy(currents,0.f);
  std::mt19937_64 gen(seed), phases(seed+7919u);
  auto U = chorus_df::uniform;
  chorus_df::Gaussian N;
  const double A=vp*vp/(va*va), tau=6.283185307179586;
  // Every marker samples f0. W is its time-independent mass per unit flux.
  for(int iz=0;iz<nz;iz++) for(int j=0;j<h;j++){
    double frac=(j+U(gen))/h, z=dz*(iz+frac-.5*nz);
    double b=1.+a*z*z, D=1.+A*(b-1.), sig=vp*sqrt(b/D);
    double ux=sig*N(gen), uy=sig*N(gen), uz=va*N(gen);
    double W=wpe*wpe*dz*nh/(D*h);
    inject_particle_raw(hot,0,0,2*frac-1,VOXEL(1,1,iz+1,1,1,nz),ux,uy,uz,W);
  }
  const double scale=Bs/sqrt(2.*band+1.);
  for(int m=mode-band;m<=mode+band;m++){
    const double k=tau*m/L, K=2*sin(k*dz/2)/dz, om=cold_root_df(K,dt,wpe*wpe);
    const double theta=.5*om*dt, C=cos(theta), W=2*sin(theta)/dt;
    const double phase=band?tau*U(phases):0.;
    for(int iz=0;iz<=nz+1;iz++){
      double z=dz*(iz-1-.5*nz), zB=z+.5*dz;
      double b=scale*(width>0?exp(-.5*zB*zB/(width*width)):1.);
      double e=scale*W/(K*C)*(width>0?exp(-.5*z*z/(width*width)):1.);
      double jc=e*wpe*wpe/(C-W);
      if(iz>0){
        currents(iz-1,2)+=jc*cos(phase-k*z-theta);
        currents(iz-1,3)+=jc*sin(phase-k*z-theta);
      }
      for(int iy=0;iy<=2;iy++)for(int ix=0;ix<=2;ix++){
        auto &v=field(ix,iy,iz);
        v.cbx+=b*cos(phase-k*zB); v.cby+=b*sin(phase-k*zB);
        v.ex+=e*sin(phase-k*z); v.ey-=e*cos(phase-k*z);
      }
    }
  }
  Kokkos::deep_copy(df->jf,currents);
  FILE *cfg=df_open("config.json","wx");
  fprintf(cfg,"{\"model\":\"chorus-vpic-df-nr-v1\",\"relativistic\":false,\"velocity_unit\":\"c\",\"nz\":%d,\"dz\":%.12g,\"dt\":%.12g,\"curv\":%.12g,\"vpa\":%.12g,\"vpe\":%.12g,\"nh\":%.12g,\"beta\":0,\"wpe\":%.12g,\"hot\":%d,\"steps\":%d,\"fstride\":%d,\"pstride\":%d,\"tstride\":%d,\"tracegap\":%d,\"seed\":%d,\"periodic\":%d,\"layer\":%g,\"sigma\":%g,\"mode\":%d,\"band\":%d,\"seed_b\":%.12g,\"width\":%.12g}\n",
    nz,dz,dt,a,va,vp,nh,wpe,h,num_step,global->fs,global->ps,global->ts,global->gap,seed,
    global->ring,global->layer,global->sigma,mode,band,Bs,width);
  fclose(cfg);
}
begin_current_injection {
  auto f=field_array->k_f_d;
  auto J=chorus_df::state->jf;
  int nz=grid->nz;
  float a=global->curv,dz=grid->dz,z0=grid->z0,dt=grid->dt,wp2=global->wp2;
  float lay=global->layer, amp=global->sigma*dt;
  // The central x,y node holds both synchronized transverse components.
  // Advance Jc(t-dt/2) -> Jc(t+dt/2) with a gyrotropic implicit midpoint step.
  Kokkos::parallel_for("transverse currents",nz+1,KOKKOS_LAMBDA(int j) {
    int i=9*(j+1)+4;
    float z=z0+j*dz, b=1.f+a*z*z, t=.5f*b*dt;
    float hx=b*f(i,field_var::jfx), hy=b*f(i,field_var::jfy);
    float x=J(j,2)-t*J(j,3)+wp2*dt*f(i,field_var::ex);
    float y=J(j,3)+t*J(j,2)+wp2*dt*f(i,field_var::ey);
    float s=lay>0?fmaxf(0.f,1.f+(fabsf(z)+z0)/lay):0.f;
    float d=expf(-amp*s*s*s)/(1.f+t*t);
    float cx=(x-t*y)*d, cy=(y+t*x)*d;
    J(j,0)=hx; J(j,1)=hy; J(j,2)=cx; J(j,3)=cy;
    for(int l=i-4;l<=i+4;l++){
      f(l,field_var::jfx)=hx+cx; f(l,field_var::jfy)=hy+cy; f(l,field_var::jfz)=0;
    }
  });
}
begin_field_injection {
  auto f=field_array->k_f_d; int nv=grid->nv;
  float dz=grid->dz,z0=grid->z0,lay=global->layer,amp=global->sigma*grid->dt;
  Kokkos::parallel_for("transverse sponge",nv,KOKKOS_LAMBDA(int i) {
    f(i,field_var::ez)=0.f;
    if(lay>0) {
      float z=z0+(i/9-1)*dz;
      float s=fmaxf(0.f,1.f+(fabsf(z)+z0)/lay);
      float d=expf(-amp*s*s*s);
      f(i,field_var::ex)*=d;f(i,field_var::ey)*=d;
      s=fmaxf(0.f,1.f+(fabsf(z+0.5f*dz)+z0)/lay); d=expf(-amp*s*s*s);
      f(i,field_var::cbx)*=d;f(i,field_var::cby)*=d;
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
    }
    if(it%global->report==0||it==num_step||it==global->fs){
      auto ell=df->ell;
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
              sqrt(power/nz),sqrt(peak),sqrt(sq/sp->np),lo,hi,wall);
      fclose(report);
      printf("DF %d %g  rms(B) %.6g peak(B) %.6g rms(w) %.6g [%.5g, %.5g] %.3f s %.2f step/s\n",
             it,it*grid->dt,sqrt(power/nz),sqrt(peak),sqrt(sq/sp->np),lo,hi,wall,it/(wall+1.e-9));fflush(stdout);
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
    Kokkos::fence(); delete df; chorus_df::state=nullptr;
  }
}
