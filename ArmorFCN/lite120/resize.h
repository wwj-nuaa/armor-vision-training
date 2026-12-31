#pragma once
#include <algorithm>
#include <cmath>
#include <vector>
#include <array>
#include <cstdint>
using namespace std;
using byte8=unsigned char;
constexpr int W=576,H=432,N=W*H;
struct Span {int start; vector<float> weights;};
inline vector<Span> axis(int n,int dst){
    vector<Span> a(dst);
    double s=double(n)/dst;
    for(int i=0;i<dst;i++){
        double l=i*s,r=(i+1)*s;
        auto &b=a[i]; b.start=int(l);
        for(int j=b.start;j<min(n,int(ceil(r)));j++)
            b.weights.push_back(float((min(r,j+1.)-max(l,double(j)))/s));
    }
    return a;
}
struct Resize {
    int w,h,rh,top;
    vector<Span> X,Y;
    float lut[3][256];
    Resize(int w,int h):w(w),h(h),rh(min(H,max(1,int(round(double(W)*h/w))))),top((H-rh)/2),X(axis(w,W)),Y(axis(h,rh)){
        float m[]={.485f,.456f,.406f},s[]={.229f,.224f,.225f};
        for(int c=0;c<3;c++)for(int i=0;i<256;i++)lut[c][i]=(i/255.f-m[c])/s[c];
    }
    void apply(const byte8* src,int stride,float* dst,int nt=6) const{
        #pragma omp parallel for num_threads(nt) schedule(static)
        for(int y=0;y<H;y++){
            int row=y*W;
            if(y<top||y>=top+rh){
                for(int c=0;c<3;c++)fill_n(dst+c*N+row,W,lut[c][114]);
                continue;
            }
            const auto& sy=Y[y-top];
            float line[3*W]={};
            for(int j=0;j<(int)sy.weights.size();j++){
                const byte8* p=src+(j+sy.start)*stride;
                float v=sy.weights[j];
                for(int x=0;x<W;x++){
                    const auto& sx=X[x];
                    const byte8* q=p+sx.start*3;
                    float b=0,g=0,r=0;
                    int count=int(sx.weights.size());
                    if(count==3){
                        for(int k=0;k<3;k++){
                            b+=sx.weights[k]*q[3*k];g+=sx.weights[k]*q[3*k+1];r+=sx.weights[k]*q[3*k+2];
                        }
                    }else if(count==6||count==7){
                        #define ACC(K) b+=sx.weights[K]*q[3*K];g+=sx.weights[K]*q[3*K+1];r+=sx.weights[K]*q[3*K+2];
                        ACC(0) ACC(1) ACC(2) ACC(3) ACC(4) ACC(5)
                        if(count==7){ACC(6)}
                        #undef ACC
                    }else for(int k=0;k<count;k++,q+=3){
                        float t=sx.weights[k];
                        b+=t*q[0];g+=t*q[1];r+=t*q[2];
                    }
                    line[x]+=v*r;line[x+W]+=v*g;line[x+2*W]+=v*b;
                }
            }
            for(int c=0;c<3;c++)for(int x=0;x<W;x++)
                dst[c*N+row+x]=lut[c][int(nearbyintf(line[c*W+x]))];
        }
    }
};
extern "C" __declspec(dllexport) void prep(const byte8* src,int w,int h,int stride,float* dst){
    static thread_local Resize r(w,h);
    if(w!=r.w||h!=r.h)r=Resize(w,h);
    r.apply(src,stride,dst);
}
