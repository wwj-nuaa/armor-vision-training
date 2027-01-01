#include <cmath>
#include <cstdlib>
#include <cstdint>
extern "C"
#ifdef _WIN32
__declspec(dllexport)
#endif
void contrast(const uint8_t* src,int stride,uint8_t* dst,int threads){
    #pragma omp parallel for num_threads(threads) schedule(static)
    for(int row=0;row<1380;row++){
        const uint8_t *p=src+row*stride;
        uint8_t *q=dst+row*3240;
        for(int j=0;j<3240;j++){
            int b=p[3*j],g=p[3*j+1],r=p[3*j+2];
            int y=(b*3735+g*19235+r*9798+16384)>>15;
            q[j]=uint8_t((19*abs(b-r)+6*y+12)/25);
        }
    }
}
