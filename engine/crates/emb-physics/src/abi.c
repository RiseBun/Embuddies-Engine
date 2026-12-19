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
