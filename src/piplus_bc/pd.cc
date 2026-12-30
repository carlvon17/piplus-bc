// MuJoCo (CPU) stays authoritative. All torques are recomputed every
// substep, including while the policy is holding the same position setpoint.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <cmath>
#include <thread>
#include <vector>

using std::min;
using std::max;
using std::abs;

namespace {
#ifdef PI_SVM_V4
constexpr bool overlap_rule=true;
#else
constexpr bool overlap_rule=false;
#endif

double border(double x, double y, double r) {
    if (x < 0) return r - std::hypot(x, y);
    const double span=std::sqrt(2*r+1);
    const double right=std::hypot(x-5,y);
    double dist=std::hypot(max(x-5+span,0.),y-r);
    if (r*(x-5)+span*y>=0) dist=min(dist,abs(right-(r+1)));
    return ((x<=5 && y<=r) || right<=r+1) ? dist : -dist;
}

// V1-V3 require a whole sole inside, matching amp_long.pilong.course.sole_margin.
// V4 tests overlap with the straight between the two line centres.
double foot_margin(const double* p, const double* R, double& heel, int side) {
    const double xc[4]={-.017,-.0272,-.0272,-.017};
    const double radius[4]={.065,.0765,.077,.065};
    const double lateral[4]={-.025,-.009,.009,.025};
    const bool interior = overlap_rule || (p[0]>.325 && p[0]<2.625 && p[1]>.50);
    double margin=1e9,lo=1e9,hi=-1e9;
    for(int j=0;j<4;++j) {
        for(int a=0;a<=16;a+=(interior?16:1)) {
            double u=xc[j]+radius[side ? 3-j : j]*(a/8.-1.);
            double x=p[0]+R[0]*u+R[1]*lateral[j]-.04*R[2];
            double y=p[1]+R[3]*u+R[4]*lateral[j]-.04*R[5];
            if(a==0 || a==16) heel=max(heel,x+.01);
            if(overlap_rule) {lo=min(lo,y); hi=max(hi,y); continue;}
            y=abs(y);
            if(interior) margin=min(margin,min(1.5-y,y-1.)-.02002);
            else {
                bool fine=x<-.16 || (x>.20 && x<2.75) || x>5.2 || (x>3.7 && y>1.7);
                margin=min(margin,min(border(x,y,1.50),-border(x,y,1.00))-.020-(fine?.00002:.00482));
            }
        }
    }
    if(overlap_rule) {
        margin=min(hi-(1.00-.010),(1.50+.010)-lo);
        if(abs(margin)<=1e-7) return 0.;
    }
    return margin;
}

struct Context {
    const double* kp;
    const double* kd;
    const int* ids; // right / left foot, floor geom, 3 obstacle geoms, field body
    int steps;
    bool audit;
};

void observe(const mjModel* m,mjData* d,const Context& ctx,int nbox,
             double* out,int substep) {
    const auto id=ctx.ids;
    double heel=-1e9;
    for(int i=0;i<2;++i)
        out[10+i]=foot_margin(d->xpos+id[i]*3,d->xmat+id[i]*9,heel,i);
    out[12]=heel;
    const double support=max(out[10],out[11]);
    out[0]=min(out[0],support);
    if((overlap_rule ? support<0 : support<=0) && out[13]<0) out[13]=substep;
    if (substep==ctx.steps) out[14]=out[15]=0;
    for(int i=0;i<d->ncon;++i) {
        const auto& c=d->contact[i];
        const int g=c.geom[0], h=c.geom[1];
        const int a=m->geom_bodyid[g], b=m->geom_bodyid[h];
        if(g==id[2] || h==id[2]) {
            if(ctx.audit && substep==ctx.steps) {
                int body = g==id[2] ? b : a;
                for(int j=0;j<2;++j) if(body==id[j]) {
                    double f[6];
                    mj_contactForce(m,d,i,f);
                    out[14+j]+=abs(f[0]);
                }
            }
        } else if(a>0 && a<id[6] && b>0 && b<id[6]) {
            if(out[4]<0) {out[4]=a; out[5]=b; out[16]=substep;}
        } else if(out[1]<0) {
            for(int t=3-nbox;t<3;++t) if(g==id[3+t] || h==id[3+t]) {
                out[1]=substep; out[2]=g==id[3+t]?b:a; out[3]=3-t; break;
            }
        }
    }
    if(!ctx.audit) return;
    // Exact shape distance at each 1 ms sample. Cull only via enclosing spheres.
    for(int t=3-nbox;t<3;++t) {
        int g=id[3+t];
        const auto x=d->geom_xpos+g*3;
        for(int h=0;h<m->ngeom;++h) {
            int b=m->geom_bodyid[h];
            if(b<=0 || b>=id[6] || !(m->geom_contype[h] || m->geom_conaffinity[h])) continue;
            double r=m->geom_rbound[g]+m->geom_rbound[h]+max(0.,out[6]);
            const auto y=d->geom_xpos+3*h;
            const double a0=x[0]-y[0],a1=x[1]-y[1],a2=x[2]-y[2];
            if(a0*a0+a1*a1+a2*a2>r*r) continue;
            double dist=mj_geomDistance(m,d,g,h,max(1e-6,out[6]),nullptr);
            if(dist<out[6]) {out[6]=dist; out[7]=b; out[8]=substep; out[9]=3-t;}
        }
    }
}

void one(mjModel* m,mjData* d,const double* ref, int nbox,
         const Context& ctx,double* state,double* out) {
    std::fill_n(out,24,0.);
    out[0]=1.; out[1]=out[4]=out[13]=-1.; out[6]=.25;
    double before[22];
    for(int k=0;k<ctx.steps;++k) {
        for(int j=0;j<22;++j) {
            before[j]=d->qpos[7+j];
            const double cmd=ctx.kp[j]*(ref[j]-before[j])-ctx.kd[j]*d->qvel[6+j];
            const double lim=m->actuator_ctrlrange[2*j+1];
            d->ctrl[j]=std::clamp(cmd,-lim,lim);
            if (ctx.audit) {
                out[17]=max(out[17],abs(d->ctrl[j])/lim);
                out[18]+=abs(cmd)>lim;
            }
        }
        mj_step(m,d);
        if(k>0) observe(m,d,ctx,nbox,out,k); // kinematics are from just before mj_step
        if(ctx.audit) for(int j=0;j<22;++j) {
            const double q=d->qpos[7+j];
            out[19]+=abs(d->qfrc_actuator[j+6]*(q-before[j]));
            out[20]=max(out[20],max(m->jnt_range[2*j+2]-q,q-m->jnt_range[2*j+3]));
            out[21]=max(out[21],abs(d->qvel[6+j]));
        }
    }
    mj_forward(m,d);
    observe(m,d,ctx,nbox,out,ctx.steps);
    std::copy_n(d->qpos,29,state);
    std::copy_n(d->qvel,28,state+29);
    out[22]=d->xmat[17]; // root Rzz
    out[23]=d->time;
}
} // namespace

extern "C" int pi_version() {return mj_version();}
extern "C" void pi_step(int batch, int workers, mjModel** models, mjData** data,
                        const int* counts,const double* target, const double* kp,
                        const double* kd,const int* ids, int steps, int audit,
                        double* states,double* metrics) {
    Context ctx{kp,kd,ids,steps,audit!=0};
    auto run = [&](int j) {
        for(int i=j;i<batch;i+=workers)
            one(models[i],data[i],target+22*i,counts[i],ctx,states+57*i,metrics+24*i);
    };
    std::vector<std::thread> pool;
    for(int j=1;j<workers;++j) pool.emplace_back(run,j);
    run(0);
    for(auto& worker:pool) worker.join();
}
