// Degree-zero Gaussian splatting with sorted alpha compositing and optical z depth.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace {
constexpr int tile_size = 32;
constexpr int stride = 13;

struct Vec3 {
    float x, y, z;
};
Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 operator*(float k, Vec3 v) { return {k*v.x, k*v.y, k*v.z}; }
float dot(Vec3 a, Vec3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }

Vec3 covariance_times(const float *c, Vec3 v) {
    return {c[0]*v.x+c[1]*v.y+c[2]*v.z, c[1]*v.x+c[3]*v.y+c[4]*v.z,
            c[2]*v.x+c[4]*v.y+c[5]*v.z};
}

struct Splat {
    float u, v, z, a, b, c, opacity;
    const float *color;
    int x0, x1, y0, y1;
};

struct Pixel {
    std::array<float, 3> color{};
    float transmittance = 1.f;
    float depth = std::numeric_limits<float>::quiet_NaN();
};
} // namespace

extern "C" int render_gaussians(const float *points, std::size_t count, const float *transform,
                                int width, int height, const float *k, unsigned char *rgb,
                                float *depth) {
    try {
        const Vec3 right{transform[0], transform[4], transform[8]};
        const Vec3 down{transform[1], transform[5], transform[9]};
        const Vec3 forward{transform[2], transform[6], transform[10]};
        const Vec3 origin{transform[3], transform[7], transform[11]};
        std::vector<Splat> splats;
        splats.reserve(count / 4);
        for (std::size_t i = 0; i < count; ++i) {
            const float *p = points + stride*i;
            if (p[6] < 1.f/255) continue;
            const Vec3 delta = Vec3{p[0], p[1], p[2]} - origin;
            const float z = dot(forward, delta);
            if (z < k[4] || z > k[5]) continue;
            const float x = dot(right, delta)/z, y = dot(down, delta)/z;
            // First-order covariance projection is local to the camera frustum.
            // Without a guard band, splats metres off-axis can smear across it
            // when their centre happens to lie near the camera plane.
            if (std::abs(x)*k[0] > .75f*width || std::abs(y)*k[1] > .75f*height) continue;
            const float u = k[0]*x+k[2], v = k[1]*y+k[3];
            const Vec3 jx = (k[0]/z)*(right - x*forward);
            const Vec3 jy = (k[1]/z)*(down - y*forward);
            const Vec3 cx = covariance_times(p+7, jx), cy = covariance_times(p+7, jy);
            const float xx = dot(jx, cx)+.3f, yy = dot(jy, cy)+.3f, xy = dot(jx, cy);
            const float determinant = xx*yy-xy*xy;
            if (!(determinant > 0)) continue;
            const float cutoff = std::min(9.f, 2.f*std::log(255.f*p[6]));
            const float ru = std::sqrt(cutoff*xx), rv = std::sqrt(cutoff*yy);
            if (u+ru < 0 || u-ru >= width || v+rv < 0 || v-rv >= height) continue;
            splats.push_back({
                u, v, z, yy/determinant, -xy/determinant, xx/determinant, p[6], p+3,
                static_cast<int>(std::max(0.f, std::ceil(u-ru))),
                static_cast<int>(std::min(float(width-1), std::floor(u+ru))),
                static_cast<int>(std::max(0.f, std::ceil(v-rv))),
                static_cast<int>(std::min(float(height-1), std::floor(v+rv))),
            });
        }
        std::stable_sort(splats.begin(), splats.end(), [](const Splat &a, const Splat &b) {
            return a.z < b.z;
        });
        const int columns = (width + tile_size - 1)/tile_size;
        const int rows = (height + tile_size - 1)/tile_size;
        std::vector<std::vector<const Splat *>> tiles(columns*rows);
        for (const auto &s : splats) {
            for (int y = s.y0/tile_size; y <= s.y1/tile_size; ++y)
                for (int x = s.x0/tile_size; x <= s.x1/tile_size; ++x)
                    tiles[y*columns+x].push_back(&s);
        }
        #pragma omp parallel for schedule(dynamic) num_threads(3)
        for (int tile = 0; tile < columns*rows; ++tile) {
            const int tx = (tile%columns)*tile_size, ty = (tile/columns)*tile_size;
            const int end_x = std::min(width, tx+tile_size), end_y = std::min(height, ty+tile_size);
            std::array<Pixel, tile_size*tile_size> pixels{};
            for (const Splat *s : tiles[tile]) {
                for (int y = std::max(ty,s->y0); y <= std::min(end_y-1,s->y1); ++y) {
                    const float v = y-s->v;
                    for (int x = std::max(tx,s->x0); x <= std::min(end_x-1,s->x1); ++x) {
                        Pixel &pixel = pixels[(y-ty)*tile_size+x-tx];
                        if (pixel.transmittance < .001f) continue;
                        const float u = x-s->u;
                        const float radius = s->a*u*u + 2*s->b*u*v + s->c*v*v;
                        if (radius > 9.f) continue;
                        const float alpha = std::min(.995f, s->opacity*std::exp(-.5f*radius));
                        if (alpha < 1.f/255) continue;
                        const float weight = pixel.transmittance*alpha;
                        for (int c = 0; c < 3; ++c) pixel.color[c] += weight*s->color[c];
                        const float remaining = pixel.transmittance-weight;
                        if (pixel.transmittance > .5f && remaining <= .5f) pixel.depth = s->z;
                        pixel.transmittance = remaining;
                    }
                }
            }
            for (int y = ty; y < end_y; ++y) {
                for (int x = tx; x < end_x; ++x) {
                    const Pixel &pixel = pixels[(y-ty)*tile_size+x-tx];
                    const int i = y*width+x;
                    depth[i] = pixel.depth;
                    for (int c = 0; c < 3; ++c)
                        rgb[3*i+c] = std::lround(255.f*std::clamp(
                            pixel.color[c]+.08f*pixel.transmittance, 0.f, 1.f));
                }
            }
        }
        return static_cast<int>(splats.size());
    } catch (...) {
        return -1;
    }
}
