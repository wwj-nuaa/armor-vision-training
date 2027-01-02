#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
#include <cmath>
struct Blend{int base,lo,hi;};
static Blend weight(int i,int n,int m){
 float f=float((i+0.5)*(double(n)/m)-0.5);
 int b=int(f); f-=b;
 return {b,int(nearbyintf((1-f)*2048)),int(nearbyintf(f*2048))};
}
struct Table {
 Blend u[640],v[273]; float lut[256];
 Table(){
  for(int x=0;x<640;x++)u[x]=weight(x,3240,640);
  for(int y=0;y<273;y++)v[y]=weight(y,1380,273);
  for(int i=0;i<256;i++)lut[i]=i*(1.f/255);
 }
};
extern "C" EXPORT void prepare(const unsigned char* src,int stride,float* dst){
 static Table tbl;
 #pragma omp parallel for num_threads(6) schedule(static)
 for(int y=0;y<273;y++){
  auto v=tbl.v[y];
  for(int x=0;x<640;x++){
   auto u=tbl.u[x];
   auto p=src+v.base*stride+3*u.base;
   for(int c=0;c<3;c++){
    int a=(p[c]*u.lo+p[c+3]*u.hi)>>4;
    int b=(p[stride+c]*u.lo+p[stride+c+3]*u.hi)>>4;
    int z=(((a*v.lo)>>16)+((b*v.hi)>>16)+2)>>2;
    dst[(2-c)*640*288+(y+7)*640+x]=tbl.lut[z];
   }
  }
 }
}
