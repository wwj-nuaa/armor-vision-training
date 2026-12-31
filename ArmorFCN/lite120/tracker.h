#pragma once
#include "resize.h"
#include <numeric>
using Vec=array<double,2>;
using Quad=array<Vec,4>;
using Scores=array<double,4>;
struct Track {Quad q{}; Vec vel{}; Scores s{}; int color=0,digit=0,miss=0,id=0;};
inline Vec operator+(Vec a,Vec b){return {a[0]+b[0],a[1]+b[1]};}
inline Vec operator-(Vec a,Vec b){return {a[0]-b[0],a[1]-b[1]};}
inline Vec operator*(Vec a,double b){return {a[0]*b,a[1]*b};}
inline double len(Vec a){return sqrt(a[0]*a[0]+a[1]*a[1]);}
inline double cross(Vec a,Vec b){return a[0]*b[1]-a[1]*b[0];}
inline double area(const Quad& q){
    double s=0,t=0;
    for(int i=0;i<4;i++){
        Vec p=q[i],r=q[(i+1)%4];double u=cross(r-p,q[(i+2)%4]-r);
        if(u==0||u*t<0)return 0;
        t=u;s+=cross(p,r);
    }
    return abs(s)*.5;
}
inline double box_extent(const Quad& q){
    Vec a=q[0],b=a;
    for(auto p:q)for(int j=0;j<2;j++){a[j]=min(a[j],p[j]);b[j]=max(b[j],p[j]);}
    return max(8.,len(b-a));
}
struct Diff {
    Quad p,delta;
    Vec shift{};
    double motion,shape,size;
    Diff(const Track& a,const Track& b){
        for(int j=0;j<4;j++){
            p[j]=a.q[j]+a.vel*(a.miss+1);delta[j]=b.q[j]-p[j];
            shift=shift+delta[j]*.25;
        }
        size=box_extent(p);motion=len(shift)/size;shape=0;
        for(auto d:delta)shape+=len(d-shift)*.25/size;
    }
};
// Minimum-cost assignment, with dummy rows/columns for unequal counts.
inline vector<int> assign(const vector<Track>& a,const vector<Track>& b){
    int m=int(a.size()),n=int(b.size()),L=max(m,n);
    vector<int> res(n,-1);
    if(!m||!n)return res;
    vector<vector<double>> cost(L+1,vector<double>(L+1,1e5));
    for(int i=0;i<m;i++)for(int j=0;j<n;j++){
        if(a[i].color!=b[j].color)continue;
        Diff d(a[i],b[j]); double r=box_extent(b[j].q)/d.size;
        if(r>.52&&r<1.9&&d.motion<.57+.05*a[i].miss&&d.shape<.38)
            cost[i+1][j+1]=d.motion+.65*d.shape+.12*abs(log(r))+.04*a[i].miss;
    }
    vector<double> u(L+1),v(L+1);
    vector<int> p(L+1),way(L+1);
    for(int i=1;i<=L;i++){
        p[0]=i;int j=0;
        vector<double> slack(L+1,1e12);vector<int> used(L+1);
        do{
            used[j]=1;int row=p[j],next=0;double step=1e12;
            for(int k=1;k<=L;k++)if(!used[k]){
                double cur=cost[row][k]-u[row]-v[k];
                if(cur<slack[k]){slack[k]=cur;way[k]=j;}
                if(slack[k]<step){step=slack[k];next=k;}
            }
            for(int k=0;k<=L;k++)if(used[k]){u[p[k]]+=step;v[k]-=step;}else slack[k]-=step;
            j=next;
        }while(p[j]);
        do{int t=way[j];p[j]=p[t];j=t;}while(j);
    }
    for(int j=1;j<=n;j++)if(cost[p[j]][j]<1e4)res[j-1]=p[j]-1;
    return res;
}
struct Tracker {
    vector<Track> old;
    int next=1;
    double fps=60;
    void update(vector<Track>& b){
        auto map=assign(old,b);vector<bool> used(old.size());
        int j=0;
        for(auto& t:b){
            int i=map[j++];double peak=*max_element(t.s.begin(),t.s.end()),sum=0;
            for(auto& e:t.s){e=exp(e-peak);sum+=e;}
            for(auto& e:t.s)e=e/sum*(.25+1/sum);
            if(i<0){t.id=next++;t.digit=int(max_element(t.s.begin(),t.s.end())-t.s.begin());continue;}
            used[i]=true;auto& a=old[i];Diff d(a,t);int gap=a.miss+1;
            double alpha=min(.94,.40+2.6*d.motion+.15*a.miss),beta=min(.40,.105+d.motion);
            double gain=min(.95,.27+3.1*d.shape+.15*a.miss);
            Quad q;
            for(int k=0;k<4;k++)q[k]=d.p[k]+d.shift*alpha+(d.delta[k]-d.shift)*gain;
            if(area(q)>0&&d.motion<=.4){t.q=q;t.vel=a.vel*.94+d.shift*(beta/gap);}
            for(int k=0;k<4;k++)t.s[k]+=a.s[k]*pow(.81,gap*60./fps);
            int win=int(max_element(t.s.begin(),t.s.end())-t.s.begin());
            t.digit=t.s[win]-t.s[a.digit]>.085*accumulate(t.s.begin(),t.s.end(),0.)?win:a.digit;t.id=a.id;
        }
        auto active=b;
        for(int i=0;i<int(old.size());i++)if(!used[i]&&old[i].miss<max(1,int(nearbyint(.035*fps)))){
            old[i].miss++;active.push_back(old[i]);
        }
        old.swap(active);
    }
};

