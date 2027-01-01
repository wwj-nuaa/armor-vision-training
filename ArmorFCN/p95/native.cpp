#include <cstdint>
#include <cmath>
#include <immintrin.h>
using u8=uint8_t;
extern "C"
#ifdef _WIN32
__declspec(dllexport)
#endif
void half_bgr(const u8* src,int stride,u8* dst){
    const auto sh=_mm_setr_epi8(0,3,1,4,2,5,6,9,7,10,8,11,-1,-1,-1,-1);
    const auto ones=_mm_set1_epi8(1);
    const auto two=_mm_set1_epi16(2);
    #pragma omp parallel for num_threads(6) schedule(static)
    for(int y=0;y<690;y++){
        auto p=src+2*y*stride;
        auto d=dst+y*4860;
        for(int x=0;x<4854;x+=6){
            auto a=_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(p+x*2)),sh);
            auto b=_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(p+x*2+stride)),sh);
            auto sum=_mm_add_epi16(_mm_maddubs_epi16(a,ones),_mm_maddubs_epi16(b,ones));
            auto z=_mm_srli_epi16(_mm_add_epi16(sum,two),2);
            _mm_storel_epi64((__m128i*)(d+x),_mm_packus_epi16(z,z));
        }
        for(int x=4854;x<4860;x++){
            int j=(x/3)*6+x%3;
            d[x]=(p[j]+p[j+3]+p[j+stride]+p[j+stride+3]+2)/4;
        }
    }
}
inline float pixel(const u8* p,int color){
    int y=(p[0]*3735+p[1]*19235+p[2]*9798+16384)>>15;
    return color?(19*abs(int(p[0])-p[2])+6*y+12)/25:y;
}
extern "C"
#ifdef _WIN32
__declspec(dllexport)
#endif
void tiles(const u8* src,int stride,const float* grid,const float* qs,int n,int color,float* dst){
    for(int i=0;i<n*1600;i++){
        auto q=qs+8*(i/1600);
        auto w=grid+4*(i%1600);
        float x=0,y=0;
        for(int k=0;k<4;k++){x+=w[k]*q[2*k];y+=w[k]*q[2*k+1];}
        x=fminf(3238.999f,fmaxf(0,x));y=fminf(1378.999f,fmaxf(0,y));
        int u=int(x),v=int(y);
        x-=u;y-=v;
        auto p=src+v*stride+3*u;
        dst[i]=(pixel(p,color)*(1-x)+pixel(p+3,color)*x)*(1-y)+(pixel(p+stride,color)*(1-x)+pixel(p+stride+3,color)*x)*y;
    }
}
