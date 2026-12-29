// Calibrated overhead pinhole. Reuse the movie renderer's actual ray/shape tests.
#include "../camera_cpu.cpp"

// Project the eight corners of a bounding box for conservative raster bounds.
// The depth buffer is internal to visibility testing, never exported.
extern "C" void snap(const float *data,int count,float height,float cy,float focal,
                     int w,int h,uint32_t seed,unsigned char *rgb){
    auto v=[](const float* a){return V{a[0],a[1],a[2]};};
    const V eye={0,cy,height};
    std::vector<float> depth(w*h,1e8f);
    auto rand8=[&](){seed=1664525u*seed+1013904223u;return int(seed>>24);};
    const float gain=.96f+rand8()*.08f/255;
    for(int g=0;g<count;g++,data+=21){
        Shape s{v(data),v(data+3),v(data+6),v(data+9),v(data+12),v(data+15),data[18],.00001f,data[20]};
        int x0=w,x1=0,y0=h,y1=0;
        for(int k=0;k<8;k++){
            V p=s.center+s.world(s.size*V{k&1?1.f:-1.f,k&2?1.f:-1.f,k&4?1.f:-1.f});
            if(p.z>=height){x0=y0=0;x1=w;y1=h;break;}
            float scale=focal/(height-p.z);
            int x=int(w*.5f+scale*p.x), y=int(h*.5f-scale*(p.y-cy));
            x0=min(x0,x-1);x1=max(x1,x+2);y0=min(y0,y-1);y1=max(y1,y+2);
        }
        for(int y=max(0,y0);y<min(h,y1);y++)for(int x=max(0,x0);x<min(w,x1);x++){
            V dir={(x+.5f-w*.5f)/focal,(h*.5f-y-.5f)/focal,-1};
            int i=y*w+x;
            // First primitive is the flat table, which covers the full sensor frustum at z=0.
            float t=g?s.hit(eye,dir):height;
            if(t>=depth[i])continue;
            depth[i]=t;
            V n=g?s.normal(eye+dir*t):V{0,0,1};
            float light=gain*(.46f+.54f*max(0.f,n.z));
            for(int c=0;c<3;c++)rgb[3*i+c]=std::clamp(int(s.rgb[c]*light)+(rand8()%5)-2,0,255);
        }
    }
}
