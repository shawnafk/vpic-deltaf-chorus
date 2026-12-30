    // Exact projection of VPIC streak deposition onto transverse-current
    // nodes of a 1x1xNz mesh. E_z=0, ignorable x,y are periodic. Integrate
    // the linear shape along the drift, including any specular wall hits.
    // delta_w has already been sampled at the half step.
    const float jmul = (qsp*delta_w)*q*inv_dz*v0;
    float distance = 2.f*cdt_dz*v0*uz;
    float remaining = 1.f;
    float pos = dz;
    int cell=ii;
    int streak=0;
    while(true) {
      if(++streak>16)Kokkos::abort("too many delta-f streaks");
      float end=pos+distance;
      const int side=end>1.f ? 1 : (end < -1.f ? -1 : 0);
      float fraction=side==0 ? 1.f : (float(side)-pos)/distance;
      if(side!=0)end=float(side);
      const float mid=.25f*(pos+end);
      const float value=jmul*(remaining*fraction);
      const float left=value*(.5f-mid), right=value*(.5f+mid);
      Kokkos::atomic_add(&k_field(cell,field_var::jfx),left*ux);
      Kokkos::atomic_add(&k_field(cell,field_var::jfy),left*uy);
      Kokkos::atomic_add(&k_field(cell+9,field_var::jfx),right*ux);
      Kokkos::atomic_add(&k_field(cell+9,field_var::jfy),right*uy);
      if(!side){p_dz=end; pii=cell; break;}
      remaining*=1.f-fraction;
      distance*=1.f-fraction;
      const int next=cell+side*9;
      if(next<13 || next>=13+9*nz) {
          pos=end;
          p_uz=-p_uz;
          distance=-distance;
      } else {
          cell=next;
          pos=-end;
      }
    }
