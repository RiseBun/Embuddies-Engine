#include <mujoco/mujoco.h>
#if mjVERSION_HEADER != 331
#error Requires MuJoCo 3.3.1
#endif
_Static_assert(sizeof(mjtNum)==8,"double precision required");
unsigned emb_spec(int i) {
    static const unsigned specs[]={mjSTATE_TIME,mjSTATE_QPOS,mjSTATE_QVEL,mjSTATE_CTRL,mjSTATE_INTEGRATION};
    return specs[i];
}
double emb_dt(const mjModel *m){ return m->opt.timestep; }
void emb_bounds(const mjModel *m,int i,double *out){out[0]=m->actuator_ctrllimited[i]?m->actuator_ctrlrange[2*i]:-1e300;out[1]=m->actuator_ctrllimited[i]?m->actuator_ctrlrange[2*i+1]:1e300;}
void emb_move(mjsBody *body,const double *pos){for(int i=0;i<3;i++)body->pos[i]=pos[i];}

int emb_key_count(const mjModel *m) { return m->nkey; }
int emb_ncon(const mjData *d) { return d->ncon; }
int emb_contact_pair(const mjModel *m, const mjData *d, int i, int *pair) {
    if (i<0 || i>=d->ncon || d->contact[i].efc_address<0) return 0;
    for(int k=0;k<2;k++) {
        int g=d->contact[i].geom[k];
        if (g<0 || g>=m->ngeom) return 0;
        pair[k]=m->geom_bodyid[g];
    }
    return 1;
}
