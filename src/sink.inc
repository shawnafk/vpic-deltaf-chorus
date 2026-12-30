          // The last physical streak, up to the wall, has been deposited.
          // End the particle identity HERE. Never transport its residual
          // current, phase, velocity or log weight through an end face.
          const int wall=side<0?0:1;
          Kokkos::atomic_increment(&ob_count(1+wall));
          if(ob_born(p_index)>0)Kokkos::atomic_increment(&ob_count(5+wall));
          if(ob_born(p_index)<0)Kokkos::atomic_increment(&ob_count(7+wall));
          Kokkos::atomic_add(&ob_sums(wall),double(q));
          Kokkos::atomic_add(&ob_sums(2+wall),double(q)*fabs(double(delta_w)));
          Kokkos::atomic_add(&ob_sums(4+wall),double(q)*double(delta_w));
          p_dx=0.f;p_dy=0.f;p_dz=0.f;pii=13;
          p_ux=0.f;p_uy=0.f;p_uz=0.f;
          p_w=0.f;ell_df(p_index)=0.;ob_born(p_index)=0;
          const int slot=Kokkos::atomic_fetch_add(&ob_count(0),1);
          if(slot<0||slot>=np)Kokkos::abort("broken free list during absorption");
          ob_free(slot)=p_index;
          break;
