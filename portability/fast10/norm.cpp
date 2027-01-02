#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
extern "C" EXPORT void normalize(const unsigned char* p,float* x,const float* lut){
 for(int i=0;i<9216;i++,p+=3){
  int v=(p[2]*19595+p[1]*38470+p[0]*7471+32768)>>16;
  x[i]=lut[v*3];x[i+9216]=lut[v*3+1];x[i+18432]=lut[v*3+2];
 }
}
