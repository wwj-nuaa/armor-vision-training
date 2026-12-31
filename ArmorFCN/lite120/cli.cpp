#define LITE_CLIENT
#include "lite.h"
#include <io.h>
#include <fcntl.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <numeric>
#include <filesystem>
#include <memory>
int wmain(int argc,wchar_t** argv){
    if(argc<4){fprintf(stderr,"Usage: lite_cli width height fps [fp32|hybrid|int8] [detector_threads=4] [pre_threads=3] < frames.bgr > predictions.jsonl\n");return 2;}
    int w=_wtoi(argv[1]),h=_wtoi(argv[2]),threads=argc>=6?_wtoi(argv[5]):4;
    double fps=_wtof(argv[3]);
    if(w<4||h<3||w>16384||h>16384||h*4>w*3||fps<=0||threads<=0)return 2;
    std::wstring mode=argc>=5?argv[4]:L"hybrid";
    if(mode!=L"fp32"&&mode!=L"hybrid"&&mode!=L"int8")return 2;
    int pre=argc>=7?_wtoi(argv[6]):3;
    if(pre<1||pre>16)return 2;
    auto dir=std::filesystem::absolute(argv[0]).parent_path();
    std::unique_ptr<void,decltype(&lite_destroy)> engine(lite_create((dir/(mode==L"fp32"?L"Lite.onnx":L"Lite.xml")).c_str(),(dir/(mode==L"int8"?L"tiny.xml":L"tiny.onnx")).c_str(),threads),lite_destroy);
    if(!engine){fprintf(stderr,"%s\n",lite_error());return 3;}
    lite_threads(engine.get(),pre);
    lite_reset(engine.get(),fps);
    _setmode(_fileno(stdin),_O_BINARY);
    std::vector<unsigned char> frame(size_t(w)*h*3);
    double a[256][12],ms[7];std::vector<double> latency;
    int id=0;
    while(auto n=fread(frame.data(),1,frame.size(),stdin)){
        if(n!=frame.size()){fprintf(stderr,"Incomplete frame\n");return 4;}
        int count=lite_run(engine.get(),frame.data(),w,h,3*w,a[0],256,ms);
        if(count<0){fprintf(stderr,"%s\n",lite_error());return 5;}
        if(id>=8)latency.push_back(ms[6]);
        printf("{\"frame\":%d,\"ms\":%.5f,\"targets\":[",id++,ms[6]);
        for(int i=0;i<count;i++){
            printf("%s[",i?",":"");
            for(int j=0;j<12;j++)printf("%s%.9g",j?",":"",a[i][j]);
            printf("]");
        }
        puts("]}");fflush(stdout);
    }
    if(ferror(stdin))return 6;
    if(!latency.empty()){
        sort(latency.begin(),latency.end());
        double avg=std::accumulate(latency.begin(),latency.end(),0.)/latency.size();
        fprintf(stderr,"frames=%d warmup=8 mean_ms=%.3f p95_ms=%.3f fps=%.2f\n",id,avg,latency[size_t(.95*(latency.size()-1))],1000/avg);
    }
    return 0;
}
