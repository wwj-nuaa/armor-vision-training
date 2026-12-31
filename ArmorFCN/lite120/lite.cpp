#include <openvino/openvino.hpp>
#include <chrono>
#include <filesystem>
#include "lite.h"
#include "tracker.h"
using Timer=chrono::steady_clock;
static thread_local string error_text;
static int gray(const byte8* a,int w,int h,int stride,double x,double y){
    if(!(x>=-1&&x<w&&y>=-1&&y<h))return 0;
    int ix=int(nearbyint(x*32)),iy=int(nearbyint(y*32)),fx=ix&31,fy=iy&31;
    ix>>=5;iy>>=5;
    int g=0;
    for(int c=0;c<3;c++){
        auto at=[&](int u,int v)->int{return u>=0&&u<w&&v>=0&&v<h?a[v*stride+u*3+c]:0;};
        int v=((32-fx)*at(ix,iy)+fx*at(ix+1,iy))*(32-fy)+((32-fx)*at(ix,iy+1)+fx*at(ix+1,iy+1))*fy;
        g+=((v+512)>>10)*(c==0?3735:c==1?19235:9798);
    }
    return (g+16384)>>15;
}
static void crop(const byte8* a,int w,int h,int stride,const Quad& q,float* dst){
    Vec u=q[1]-q[2],v=q[3]-q[2],d=q[0]-q[1]+q[2]-q[3];
    double g=cross(d,v)/cross(u,v),k=cross(u,d)/cross(u,v);
    Vec A=q[1]*(1+g)-q[0],B=q[3]*(1+k)-q[0];
    for(int y=0;y<48;y++)for(int x=0;x<48;x++){
        int sum=0;
        for(int j=0;j<2;j++)for(int i=0;i<2;i++){
            double s=(2*x+i)/95.,t=(2*y+j)/95.;
            Vec p=(q[0]+A*s+B*t)*(1/(1+g*s+k*t));
            sum+=gray(a,w,h,stride,p[0],p[1]);
        }
        dst[y*48+x]=float((sum+2)/4);
    }
}
struct Engine{
    ov::Core core;
    ov::InferRequest det,cls;
    Tracker tr; int nt=6;
    unique_ptr<Resize> r;
    Engine(const wchar_t* path,const wchar_t* tiny,int threads){
        auto init=[&](const wchar_t* f,int n,bool digit){
            auto m=core.read_model(filesystem::path(f));
            if(digit)m->reshape(ov::PartialShape{1,1,48,48});
            if(m->input().get_shape()!=(digit?ov::Shape{1,1,48,48}:ov::Shape{1,3,H,W})||
               m->output().get_shape()!=(digit?ov::Shape{1,4}:ov::Shape{1,13,H/4,W/4}))
               throw runtime_error("incompatible model");
            return core.compile_model(m,"CPU",ov::hint::inference_precision(ov::element::f32),
               ov::inference_num_threads(n),ov::num_streams(1),ov::hint::enable_cpu_pinning(false)).create_infer_request();
        };
        det=init(path,threads,false);cls=init(tiny,1,true);
    }
    int run(const byte8* a,int w,int h,int stride,double* out,int cap,double* ms){
        auto start=Timer::now(),prev=start;
        auto stamp=[&](int j){auto t=Timer::now();ms[j]=chrono::duration<double,milli>(t-prev).count();prev=t;};
        if(!r||r->w!=w||r->h!=h)r=make_unique<Resize>(w,h);
        r->apply(a,stride,det.get_input_tensor().data<float>(),nt);stamp(0);
        det.infer();auto output=det.get_output_tensor();auto p=output.data<float>();stamp(1);
        constexpr int X=W/4,Y=H/4,S=X*Y;
        vector<int> peaks;
        for(int i=0;i<S;i++)if(p[i]>=-.84729786f){
            int x=i%X,y=i/X;bool ok=true;
            for(int j=max(0,y-1);j<=min(Y-1,y+1);j++)for(int k=max(0,x-1);k<=min(X-1,x+1);k++)
                if(p[j*X+k]>p[i])ok=false;
            if(ok)peaks.push_back(i);
        }
        stable_sort(peaks.begin(),peaks.end(),[&](int i,int j){return p[i]>p[j];});
        vector<Track> b;
        for(int i:peaks){
            Track t;t.color=p[12*S+i]>p[11*S+i];
            for(int j=0;j<4;j++){
                float x=(float(i%X)+p[S+i]+4*p[(3+2*j)*S+i])*(float(w)/X);
                float y=(float(i/X)+p[2*S+i]+4*p[(4+2*j)*S+i])*(float(h)/Y);
                t.q[j]={x,(y-float(r->top*h)/H)*H/r->rh};
            }
            if(area(t.q)>=64)b.push_back(t);
        }
        if(int(b.size())>cap)throw runtime_error("output capacity exceeded");
        stamp(2);
        vector<float> patches(2304*b.size());
        for(int j=0;j<int(b.size());j++)crop(a,w,h,stride,b[j].q,patches.data()+2304*j);
        stamp(3);
        for(int j=0;j<int(b.size());j++){
            copy_n(patches.data()+2304*j,2304,cls.get_input_tensor().data<float>());
            cls.infer();copy_n(cls.get_output_tensor().data<float>(),4,b[j].s.begin());
        }
        stamp(4);tr.update(b);
        for(auto& t:b){
            *out++=t.color;for(auto v:t.q){*out++=v[0];*out++=v[1];}
            *out++="1347"[t.digit]-'0';*out++=t.id;
            *out++=t.s[t.digit]/accumulate(t.s.begin(),t.s.end(),0.);
        }
        stamp(5);ms[6]=chrono::duration<double,milli>(prev-start).count();
        return int(b.size());
    }
};
API void* lite_create(const wchar_t* det,const wchar_t* digit,int threads){
    try{return new Engine(det,digit,threads);}catch(const exception& e){error_text=e.what();return nullptr;}
}
API void lite_reset(void* ctx,double fps){
    auto& t=static_cast<Engine*>(ctx)->tr;t=Tracker();t.fps=fps>0?fps:60;
}
API int lite_run(void* ctx,const byte8* a,int w,int h,int stride,double* o,int cap,double* ms){
    try{
        if(!ctx||!a||!o||!ms||w<=0||h<=0||stride<w*3||4*h>3*w)throw runtime_error("expected BGR8 with aspect >=4:3");
        return static_cast<Engine*>(ctx)->run(a,w,h,stride,o,cap,ms);
    }catch(const exception& e){error_text=e.what();return -1;}
}
API void lite_destroy(void* ctx){delete static_cast<Engine*>(ctx);}
API const char* lite_error(){return error_text.c_str();}

API void lite_threads(void* ctx,int n){static_cast<Engine*>(ctx)->nt=clamp(n,1,16);}
