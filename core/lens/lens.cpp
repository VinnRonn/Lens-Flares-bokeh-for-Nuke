#include "lens/lens.h"

#include "bokeh/psf.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace opticalfx {
namespace {
void CheckImage(const std::vector<Vec3>& rgb, int w, int h) {
    if (w <= 0 || h <= 0 || rgb.size() != static_cast<size_t>(w) * h)
        throw std::invalid_argument("Invalid RGB image dimensions");
}
Vec2 Center(int w, int h, const Vec2* center) {
    return center ? *center : Vec2{(w - 1) * 0.5f, (h - 1) * 0.5f};
}
void CheckLens(int w, int h, const LensDistortion& l) {
    if (w <= 0 || h <= 0 || !std::isfinite(l.k1) || !std::isfinite(l.k2) ||
        !std::isfinite(l.k3) || !std::isfinite(l.p1) || !std::isfinite(l.p2) ||
        !std::isfinite(l.anamorphic) || l.anamorphic <= 0 ||
        !std::isfinite(Center(w,h,l.center).x) || !std::isfinite(Center(w,h,l.center).y) ||
        !std::isfinite(1.0f / (std::max(1.0f,(w-1)*0.5f) * l.anamorphic)))
        throw std::invalid_argument("Invalid lens controls");
}
Vec2 Polynomial(Vec2 p, const LensDistortion& l) {
    const float xx=p.x*p.x, yy=p.y*p.y, xy=p.x*p.y, r2=xx+yy;
    const float radial=((l.k3*r2+l.k2)*r2+l.k1)*r2+1;
    return {p.x*radial+2*l.p1*xy+l.p2*(r2+2*xx),
            p.y*radial+l.p1*(r2+2*yy)+2*l.p2*xy};
}
Vec2 Inverse(Vec2 target, const LensDistortion& l) {
    Vec2 p=target;
    for (int i=0;i<12;++i) {
        const Vec2 f=Polynomial(p,l);
        const float ex=f.x-target.x, ey=f.y-target.y;
        if (std::max(std::abs(ex),std::abs(ey)) <= 2e-7f) return p;
        const float xx=p.x*p.x, yy=p.y*p.y, xy=p.x*p.y, r2=xx+yy;
        const float radial=((l.k3*r2+l.k2)*r2+l.k1)*r2+1;
        const float slope=(3*l.k3*r2+2*l.k2)*r2+l.k1;
        const float j00=radial+2*slope*xx+2*l.p1*p.y+6*l.p2*p.x;
        const float j01=2*slope*xy+2*l.p1*p.x+2*l.p2*p.y;
        const float j11=radial+2*slope*yy+6*l.p1*p.y+2*l.p2*p.x;
        const float det=j00*j11-j01*j01;
        if (!std::isfinite(det) || det <= 1e-8f) break;
        p.x -= (j11*ex-j01*ey)/det;
        p.y -= (j00*ey-j01*ex)/det;
    }
    const Vec2 f=Polynomial(p,l);
    if (std::max(std::abs(f.x-target.x),std::abs(f.y-target.y)) <= 2e-7f) return p;
    const float nan=std::numeric_limits<float>::quiet_NaN();
    return {nan,nan};
}
Vec2 Map(Vec2 point, int w, int h, const LensDistortion& l, bool inverse) {
    const Vec2 c=Center(w,h,l.center);
    const float scale=std::max(1.0f,(w-1)*0.5f), sx=scale*l.anamorphic;
    const Vec2 p{(point.x-c.x)/sx,(point.y-c.y)/scale};
    const Vec2 q=inverse ? Inverse(p,l) : Polynomial(p,l);
    return {q.x*sx+c.x,q.y*scale+c.y};
}
Vec3 Sample(const std::vector<Vec3>& rgb, int w, int h, Vec2 p) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y) ||
        p.x <= -1 || p.y <= -1 || p.x >= w || p.y >= h) return {};
    const int x=static_cast<int>(std::floor(p.x)), y=static_cast<int>(std::floor(p.y));
    const float tx=p.x-x, ty=p.y-y;
    Vec3 out{};
    for (int dy=0;dy<2;++dy) for (int dx=0;dx<2;++dx) {
        const int xx=x+dx, yy=y+dy;
        if (xx<0 || xx>=w || yy<0 || yy>=h) continue;
        const float weight=(dx?tx:1-tx)*(dy?ty:1-ty);
        const Vec3 v=rgb[yy*w+xx];
        out.x+=weight*v.x; out.y+=weight*v.y; out.z+=weight*v.z;
    }
    return out;
}
float Channel(const Vec3& value, int channel) {
    return channel==0 ? value.x : channel==1 ? value.y : value.z;
}
void SetChannel(Vec3& value, int channel, float sample) {
    if (channel==0) value.x=sample;
    else if (channel==1) value.y=sample;
    else value.z=sample;
}
} // namespace

Vec2 DistortPoint(Vec2 point, int w, int h, const LensDistortion& lens) {
    CheckLens(w,h,lens);
    if (!std::isfinite(point.x) || !std::isfinite(point.y))
        throw std::invalid_argument("Invalid point");
    return Map(point,w,h,lens,false);
}
std::vector<Vec3> WarpDistortion(const std::vector<Vec3>& rgb, int w, int h,
                                 const LensDistortion& lens, WarpDirection direction) {
    CheckImage(rgb,w,h); CheckLens(w,h,lens);
    if (lens.k1==0 && lens.k2==0 && lens.k3==0 && lens.p1==0 && lens.p2==0) return rgb;
    std::vector<Vec3> out(rgb.size());
    for (int y=0;y<h;++y) for (int x=0;x<w;++x)
        out[y*w+x]=Sample(rgb,w,h,Map({float(x),float(y)},w,h,lens,
                                      direction==WarpDirection::Distort));
    return out;
}
std::vector<Vec3> WarpStmap(const std::vector<Vec3>& rgb, int w, int h,
                            const std::vector<Vec2>& uv, int ow, int oh) {
    CheckImage(rgb,w,h);
    if (ow<=0 || oh<=0 || uv.size()!=static_cast<size_t>(ow)*oh)
        throw std::invalid_argument("Invalid STMap dimensions");
    std::vector<Vec3> out(uv.size());
    for (size_t i=0;i<uv.size();++i)
        out[i]=Sample(rgb,w,h,{uv[i].x*(w-1),(1-uv[i].y)*(h-1)});
    return out;
}
std::vector<Vec3> RenderLensGhosts(int w, int h, Vec2 source, Vec3 rgb,
                                   const std::vector<Ghost>& ghosts, const LensDistortion& lens,
                                   FlareOrder order, const Vec2* center) {
    CheckLens(w,h,lens);
    if (order==FlareOrder::BeforeFlare) {
        const Vec2 c=Center(w,h,center);
        const Vec2 dc=DistortPoint(c,w,h,lens);
        return RenderGhosts(w,h,DistortPoint(source,w,h,lens),rgb,ghosts,&dc);
    }
    return WarpDistortion(RenderGhosts(w,h,source,rgb,ghosts,center),w,h,lens,
                          WarpDirection::Distort);
}
std::vector<Vec3> ApplyChromatic(const std::vector<Vec3>& rgb, int w, int h,
                                 const ChromaticAberration& model) {
    CheckImage(rgb,w,h);
    const Vec2 c=Center(w,h,model.center);
    if (!std::isfinite(c.x) || !std::isfinite(c.y)) throw std::invalid_argument("Invalid center");
    std::array<Psf,3> psfs;
    for (int channel=0;channel<3;++channel) {
        const float scale=model.scales_rgb[channel];
        if (!std::isfinite(scale) || scale<=0 || !std::isfinite(1.0f/scale))
            throw std::invalid_argument("Invalid RGB scale");
        psfs[channel]=RasterizePsf({model.radii_rgb[channel],0,0,0});
    }
    std::vector<Vec3> blurred(rgb.size());
    for (int y=0;y<h;++y) for (int x=0;x<w;++x) {
        for (int channel=0;channel<3;++channel) {
            const Psf& psf=psfs[channel];
            const int side=2*psf.half_size+1;
            float sum=0;
            for (int row=0;row<side;++row) for (int col=0;col<side;++col) {
                const int xx=x+col-psf.half_size, yy=y+row-psf.half_size;
                if (xx>=0 && xx<w && yy>=0 && yy<h)
                    sum+=Channel(rgb[yy*w+xx],channel)*psf.weights[row*side+col];
            }
            SetChannel(blurred[y*w+x],channel,sum);
        }
    }
    if (model.scales_rgb==std::array<float,3>{{1,1,1}}) return blurred;
    std::vector<Vec3> out(rgb.size());
    for (int y=0;y<h;++y) for (int x=0;x<w;++x) {
        for (int channel=0;channel<3;++channel) {
            const float inv=1/model.scales_rgb[channel];
            const Vec3 sampled=Sample(blurred,w,h,{(x-c.x)*inv+c.x,(y-c.y)*inv+c.y});
            SetChannel(out[y*w+x],channel,Channel(sampled,channel));
        }
    }
    return out;
}
} // namespace opticalfx
