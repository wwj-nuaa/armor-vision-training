#include "../liteov/resize.h"
#include <immintrin.h>
template<int W,int H,int RH,bool RGB>
void convert(const byte8* a,int stride,void* out,int threads){
    static const auto X=axis(3240,W),Y=axis(1380,RH);
    static const Resize table(3240,1380);
    constexpr int top=(H-RH)/2;
    #pragma omp parallel for schedule(static) num_threads(threads)
    for(int y=0;y<H;y++){
        float buf[3*W]={};
        if(y<top||y>=top+RH){
            for(int c=0;c<3;c++)fill_n((float*)out+c*W*H+y*W,W,table.lut[c][114]);
            continue;
        }
        auto &sy=Y[y-top];
        for(int j=0;j<int(sy.weights.size());j++){
            auto p=a+(sy.start+j)*stride;
            for(int x=0;x<W;x++){
                const auto& sx=X[x];
                auto q=p+sx.start*3;
                float b=0,g=0,r=0;
                int count=int(sx.weights.size());
                #define SUM(k) b+=q[3*k]*sx.weights[k];g+=q[3*k+1]*sx.weights[k];r+=q[3*k+2]*sx.weights[k];
                SUM(0) SUM(1) SUM(2) SUM(3)
                if(count>4){SUM(4)}
                if(count>5){SUM(5)}
                if(count>6){SUM(6)}
                #undef SUM
                buf[x]+=r*sy.weights[j];buf[W+x]+=g*sy.weights[j];buf[2*W+x]+=b*sy.weights[j];
            }
        }
        for(int c=0;c<3;c++)for(int x=0;x<W;x++){
            int v=int(nearbyintf(buf[c*W+x]));
            if constexpr(RGB)((byte8*)out)[3*(y*W+x)+c]=byte8(v);
            else ((float*)out)[c*W*H+y*W+x]=table.lut[c][v];
        }
    }
}
extern "C"
#ifdef _WIN32
__declspec(dllexport)
#endif
void area(const byte8* a,int stride,void* out,int mode,int threads){
    switch(mode){
        case 0:convert<960,416,416,false>(a,stride,out,threads);break;
        case 1:convert<960,416,416,true>(a,stride,out,threads);break;
        case 2:convert<640,480,273,false>(a,stride,out,threads);break;
        case 3:convert<576,432,245,false>(a,stride,out,threads);break;
    }
}
