// Small CPU-only camera renderer for the read-only MuJoCo replay.
// Local boxes, cylinders and ellipsoids; median BVH, perspective rays and area light.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
using std::min; using std::max;
struct V {
    float x,y,z;
    float operator[](int i)const{return i==0?x:i==1?y:z;}
    V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
    V operator*(float k)const{return {x*k,y*k,z*k};}
    V operator*(V b)const{return {x*b.x,y*b.y,z*b.z};}
    float dot(V b)const{return x*b.x+y*b.y+z*b.z;}
    V unit()const{return *this*(1.f/std::sqrt(max(dot(*this),1e-20f)));}
    V abs()const{return {std::abs(x),std::abs(y),std::abs(z)};}
    V inv()const{return {1/(x+1e-25f),1/(y+1e-25f),1/(z+1e-25f)};}
};
V low(V a,V b){return {min(a.x,b.x),min(a.y,b.y),min(a.z,b.z)};}
V high(V a,V b){return {max(a.x,b.x),max(a.y,b.y),max(a.z,b.z)};}
float largest(V a){return max(a.x,max(a.y,a.z));}
float smallest(V a){return min(a.x,min(a.y,a.z));}
struct Shape {
    V center,X,Y,Z,size,rgb;
    float kind,bevel,gloss;
    V local(V p)const{return {X.dot(p),Y.dot(p),Z.dot(p)};}
    V world(V p)const{return X*p.x+Y*p.y+Z*p.z;}
    float hit(V origin,V dir)const {
        V o=local(origin-center),d=local(dir);
        if(kind==0){
            V r=d.inv(), u=(size-o)*r,v=(size*(-1)-o)*r;
            float t=largest(low(u,v));
            return t>0 && t<=smallest(high(u,v)) ? t : 1e6f;
        }
        V inv=size.inv(); o=o*inv; d=d*inv;
        float a=d.dot(d), b=o.dot(d), c=o.dot(o)-1;
        if(kind==1){ // Cylinder along local Z
            a=d.x*d.x+d.y*d.y; b=o.x*d.x+o.y*d.y; c=o.x*o.x+o.y*o.y-1;
        }
        float h=b*b-a*c;
        if(h<0) return 1e6f;
        h=std::sqrt(h);
        float t=(-b-h)/(a+1e-20f);
        if(kind==1){
            float e=(1-o.z)/(d.z+1e-25f), f=(-1-o.z)/(d.z+1e-25f);
            t=max(t,min(e,f));
            if(t>min(max(e,f),(-b+h)/(a+1e-20f)))return 1e6f;
        }
        return t>0?t:1e6f;
    }
    V normal(V p)const {
        V q=local(p-center), n;
        if(kind==0){
            V b=size-V{bevel,bevel,bevel};
            n=q-high(b*(-1),low(q,b));
        } else if(kind==1){
            float h=std::sqrt(q.x*q.x+q.y*q.y);
            float f=max(0.f,1-(size.x-bevel)/max(h,1e-8f));
            n={q.x*f,q.y*f,q.z-std::clamp(q.z,bevel-size.z,size.z-bevel)};
        } else n=q*size.inv()*size.inv();
        return world(n.unit());
    }
};
struct Node {V lo,hi; int begin,end,left,right;};
struct Scene {
    std::vector<Shape> shapes;
    std::vector<Node> nodes;
    int build(int a,int b){
        int id=nodes.size(); nodes.emplace_back();
        V lo={1e5f,1e5f,1e5f}, hi=lo*(-1);
        for(int i=a;i<b;i++){
            auto &s=shapes[i];
            V r=s.X.abs()*s.size.x+s.Y.abs()*s.size.y+s.Z.abs()*s.size.z;
            lo=low(lo,s.center-r); hi=high(hi,s.center+r);
        }
        int left=-1,right=-1;
        if(b-a>2){
            V w=hi-lo;
            int k=w.x>w.y?0:1; if(w.z>w[k])k=2;
            int mid=(a+b)/2;
            std::nth_element(shapes.begin()+a,shapes.begin()+mid,shapes.begin()+b,[k](const Shape& x,const Shape& y){return x.center[k]<y.center[k];});
            left=build(a,mid);right=build(mid,b);
        }
        nodes[id]={lo,hi,a,b,left,right}; return id;
    }
    int trace(V o,V d,float &t,bool shadow=false)const {
        int stack[64]={0},depth=1,id=-1; V inv=d.inv();
        while(depth){
            auto &n=nodes[stack[--depth]];
            V u=(n.lo-o)*inv,v=(n.hi-o)*inv;
            if(max(0.f,largest(low(u,v)))>min(t,smallest(high(u,v))))continue;
            if(n.left>=0){stack[depth++]=n.left;stack[depth++]=n.right;continue;}
            for(int j=n.begin;j<n.end;j++){
                float h=shapes[j].hit(o,d);
                if(h>1e-5f && h<t){id=j;t=h;if(shadow)return id;}
            }
        }
        return id;
    }
    V shade(V o,V d,float sx,float sy)const {
        float t=5;int i=trace(o,d,t);
        if(i<0)return {130,132,128};
        const auto &s=shapes[i]; V p=o+d*t,n=s.normal(p);
        V L=(V{-.28f+.98f*sx,-.28f+.89f*sy,1.48f}-p).unit();
        float ndl=max(n.dot(L),0.f),light=.67f+.102f*n.z-.035f*n.y;
        float h=1.6f;
        bool visible=ndl>0 && trace(p+n*.00006f,L,h,true)<0;
        // Broad strip lights on the sides of painted metal housings.
        V reflection=d-n*(2*d.dot(n));
        float highlight=std::abs(reflection.x*.72f-reflection.y*.53f+reflection.z*.446f);
        highlight*=highlight;highlight*=highlight;highlight*=highlight;
        float spec=s.gloss*.58f*highlight*highlight;
        if(visible){
            light+=.295f*ndl;
            float a=max(n.dot((L-d).unit()),0.f);a*=a;a*=a;a*=a;a*=a;
            spec+=s.gloss*(.48f*a+.82f*a*a*a*a);
        }else if(ndl>0) light-=.13f*std::exp(-h*24.f);
        light*=1.f-.105f*(p.x*p.x+p.y*p.y);
        float rim=1+min(0.f,n.dot(d)); spec+=s.gloss*.22f*rim*rim;
        return s.rgb*light+V{spec,spec,spec};
    }
};
// Input rows have 21 floats per shape, 13 per camera (origin, right, up, forward, vertical tangent).
extern "C" void draw(const float* data,int count,const float* cameras,int views,int w,int h,int samples,int threads,unsigned char* out){
    Scene scene;
    auto vec=[](const float* a){return V{a[0],a[1],a[2]};};
    for(int i=0;i<count;i++,data+=21)
        scene.shapes.push_back({vec(data),vec(data+3),vec(data+6),vec(data+9),vec(data+12),vec(data+15),data[18],data[19],data[20]});
    scene.build(0,count);
    #pragma omp parallel for num_threads(threads) schedule(dynamic,8)
    for(int row=0;row<views*h;row++){
        int cam=row/h,y=row%h;auto c=cameras+13*cam;
        V o=vec(c),X=vec(c+3),Y=vec(c+6),Z=vec(c+9);
        for(int x=0;x<w;x++){
            V sum={};
            uint32_t r=(x+row*w)*747796405u+2891336453u;r=((r>>((r>>28)+4))^r)*277803737u;
            float a=(r&65535)/65536.f,b=(r>>16)/65536.f;
            for(int k=0;k<samples;k++){
                auto frac=[](float f){return f-std::floor(f);};
                float u=frac(a+k*.75487767f),v=frac(b+k*.56984029f);
                V ray=Z+X*((2*(x+u)-w)*c[12]/h)+Y*((h-2*(y+v))*c[12]/h);
                sum=sum+scene.shade(o,ray.unit(),frac(b+k*.41421356f)-.5f,frac(a+k*.7320508f)-.5f);
            }
            int offset=((y*views+cam)*w+x)*3;
            for(int k=0;k<3;k++)out[offset+k]=std::clamp(sum[k]/samples+.5f,0.f,255.f);
        }
    }
    // Filter low-contrast area-light noise without mixing panels or foreground edges.
    const int stride=views*w*3;
    std::vector<unsigned char> src(out,out+stride*h);
    #pragma omp parallel for num_threads(threads) schedule(static)
    for(int y=1;y<h-1;y++)for(int x=1;x<w*views-1;x++){
        if(x%w==0 || x%w==w-1)continue;
        int i=y*stride+3*x;
        int sum[3]={},n=0;
        for(int j=-1;j<=1;j++)for(int k=-1;k<=1;k++){
            int o=i+j*stride+k*3;
            if(std::abs(src[i+1]-src[o+1])+std::abs(src[i]-src[o])+std::abs(src[i+2]-src[o+2])>74)continue;
            n++; for(int c=0;c<3;c++)sum[c]+=src[o+c];
        }
        for(int c=0;c<3;c++)out[i+c]=(sum[c]+n/2)/n;
    }
}
