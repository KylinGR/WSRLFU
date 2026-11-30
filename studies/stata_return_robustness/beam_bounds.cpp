// Registration-error support bounds for every beam possibly relevant to a disk.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

struct Site {double x,y,placement; long long anchor;};
struct Config {double t,yaw,range,anchor,disk,margin; int count;};
constexpr double pi=3.14159265358979323846;

std::vector<double> row(const std::string &line) {
    std::vector<double> v;
    auto p=line.c_str();
    while(*p) {
        char *end=nullptr;
        double x=std::strtod(p,&end);
        if(end==p) throw std::runtime_error("invalid float");
        v.push_back(x);
        if(*end==0 || *end=='\r') break;
        if(*end!=',') throw std::runtime_error("bad separator");
        p=end+1;
    }
    return v;
}
unsigned char bound(const Site &s, const Config &c, const std::vector<double> &pose,
                    const std::vector<double> &scan,const std::vector<double>& ux,const std::vector<double>& uy) {
    const double dx=s.x-pose[1],dy=s.y-pose[2],d=std::hypot(dx,dy);
    const int n=ux.size();
    if(!n) return 0;
    // In instantaneous beam coordinates a target translates by at most E.
    const double E=c.t+d*c.yaw+(c.anchor ? c.t+s.placement*c.yaw : 0)
        +(c.t>0 || c.yaw>0 || c.range>0 ? 1e-9 : 0.);
    const double expanded=c.disk+E+c.range;
    if(d>30.+expanded) return 0;
    const double bearing=std::remainder(std::atan2(dy,dx)-pose[3],2*pi);
    const double half=d<=expanded ? pi : std::asin(expanded/d);
    int h_lower=0,h_upper=0,c_lower=0,c_upper=0;
    for(int turn=-1;turn<=1;++turn) {
        if(d<=expanded && turn!=0) continue;
        const double mid=bearing+turn*2*pi;
        const int a=d<=expanded ? 0 : std::max(0,int(std::ceil((mid-half-scan[1])/scan[2]-1e-8)));
        const int b=d<=expanded ? n-1 : std::min(n-1,int(std::floor((mid+half-scan[1])/scan[2]+1e-8)));
        for(int j=a;j<=b;++j) {
            const double range=scan[4+j];
            if(!std::isfinite(range)||range<.05||range>30.) continue;
            const double proj=dx*ux[j]+dy*uy[j];
            const double cross=std::abs(dx*uy[j]-dy*ux[j]);
            const double endpoint2=(range-proj)*(range-proj)+cross*cross;
            const double lowerR=c.disk-E-c.range;
            if(lowerR>=0 && endpoint2<=lowerR*lowerR) ++h_lower;
            if(endpoint2<=expanded*expanded) ++h_upper;
            const double nearCross=std::max(0.,cross-E);
            if(nearCross>c.disk) continue;
            const double farCross=cross+E;
            const double chordHi=std::sqrt(std::max(0.,c.disk*c.disk-nearCross*nearCross));
            const double chordLo=std::sqrt(std::max(0.,c.disk*c.disk-farCross*farCross));
            const double rearHi=proj+E+chordHi,rearLo=proj-E+chordLo;
            if(rearHi>=0 && range+c.range>=rearLo+c.margin) ++c_upper;
            if(farCross<=c.disk && rearLo>=0 && range-c.range>=rearHi+c.margin) ++c_lower;
        }
    }
    return (h_lower>=c.count ? 1:0) | (h_upper>=c.count ? 2:0) |
           (h_upper==0 && c_lower>=c.count ? 4:0) | (h_lower==0 && c_upper>=c.count ? 8:0);
}
int main(int argc,char**v) {
    if(argc!=7) return 2;
    std::ifstream poses(v[1]),scans(v[2]),sites(v[3]),config(v[4]);
    std::ofstream out(v[5],std::ios::binary);
    if(!poses||!scans||!sites||!config||!out) return 3;
    const bool initial=std::stoi(v[6])==0;
    Site site; std::vector<Site> points;
    while(sites>>site.x>>site.y>>site.placement>>site.anchor) points.push_back(site);
    Config c; std::vector<Config> cfg;
    while(config>>c.t>>c.yaw>>c.range>>c.anchor>>c.disk>>c.count>>c.margin){
        c.yaw=2*std::sin(c.yaw*pi/360.);cfg.push_back(c);
    }
    std::string l,s;
    while(std::getline(poses,l)){
        if(!std::getline(scans,s)) throw std::runtime_error("missing scan");
        auto p=row(l),r=row(s);
        if(p.size()!=4||r.size()<4||p[0]!=r[0]||r[2]<=0||r.size()!=size_t(r[3])+4) throw std::runtime_error("unaligned");
        std::vector<double> ux(static_cast<size_t>(r[3])),uy(static_cast<size_t>(r[3]));
        for(size_t j=0;j<ux.size();++j){double a=p[3]+r[1]+j*r[2];ux[j]=std::cos(a);uy[j]=std::sin(a);}
        for(const auto& cfgrow : cfg) for(const auto& point : points){
            unsigned char result=0;
            if(!initial || std::abs(p[0]-point.anchor)<=2000000.)
                result=bound(point,cfgrow,p,r,ux,uy);
            out.put(static_cast<char>(result));
        }
    }
    if(std::getline(scans,s)) throw std::runtime_error("extra scan");
}
