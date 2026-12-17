// Core-call timing for exactextract 0.3.0 (C++) and GDAL (C API) on the same polygons as the Rust harness.
// Geometry is parsed once (outside timing). Timed: the call(s) that turn geometry into a W x H coverage grid.
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include <string>
#include <chrono>
#include <functional>
#include <algorithm>
#include <geos_c.h>
#include <gdal.h>
#include <gdal_alg.h>
#include <ogr_api.h>
#include <cpl_conv.h>
#include "grid.h"
#include "raster_cell_intersection.h"
using namespace exactextract;

struct Case { int W, H; std::string wkt; };
static void geos_msg(const char*, ...) {}

static double best_us(const std::function<void()>& f, int reps, int rounds) {
    f();
    double best = 1e30;
    for (int r = 0; r < rounds; r++) {
        auto t = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; i++) f();
        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / reps;
        best = std::min(best, us);
    }
    return best;
}
template <class T> static T rd(const uint8_t*& p) { T v; memcpy(&v, p, sizeof(T)); p += sizeof(T); return v; }

int main(int argc, char** argv) {
    FILE* f = fopen(argv[1], "rb"); fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> buf(n); fread(buf.data(), 1, n, f); fclose(f);
    const char* outdir = argv[2];
    const uint8_t* p = buf.data();
    uint32_t ncases = rd<uint32_t>(p);
    std::vector<Case> cases;
    for (uint32_t c = 0; c < ncases; c++) {
        int W = rd<uint32_t>(p), H = rd<uint32_t>(p); uint32_t np = rd<uint32_t>(p);
        std::string w = "MULTIPOLYGON(";
        for (uint32_t i = 0; i < np; i++) {
            uint32_t nr = rd<uint32_t>(p); w += i ? ",(" : "(";
            for (uint32_t r = 0; r < nr; r++) {
                uint32_t npts = rd<uint32_t>(p); w += r ? ",(" : "(";
                char tmp[80]; double fx = 0, fy = 0;
                for (uint32_t k = 0; k < npts; k++) {
                    double x = rd<double>(p), y = rd<double>(p), yu = H - y;     // back to y-up
                    if (k == 0) { fx = x; fy = yu; }
                    snprintf(tmp, sizeof tmp, "%s%.17g %.17g", k ? "," : "", x, yu); w += tmp;
                }
                snprintf(tmp, sizeof tmp, ",%.17g %.17g)", fx, fy); w += tmp;
            }
            w += ")";
        }
        w += ")";
        cases.push_back({W, H, w});
    }
    GDALAllRegister();
    GEOSContextHandle_t ctx = GEOS_init_r();
    GEOSContext_setNoticeHandler_r(ctx, geos_msg); GEOSContext_setErrorHandler_r(ctx, geos_msg);
    GEOSWKTReader* rdr = GEOSWKTReader_create_r(ctx);
    printf("[\n"); bool first = true;
    auto emit = [&](int ci, const char* name, double us) {
        printf("%s  {\"case\": %d, \"method\": \"%s\", \"us\": %.0f}", first ? "" : ",\n", ci, name, us); first = false; fflush(stdout);
    };
    for (int ci = 0; ci < (int)cases.size(); ci++) {
        const Case& c = cases[ci]; int W = c.W, H = c.H;
        auto save = [&](const char* name, const std::vector<double>& g) {
            char path[256]; snprintf(path, sizeof path, "%s/%s_case%d.f64", outdir, name, ci);
            FILE* o = fopen(path, "wb"); fwrite(g.data(), 8, g.size(), o); fclose(o);
        };
        // ---- exactextract: raster_cell_intersection (the core coverage-fraction routine)
        GEOSGeometry* gg = GEOSWKTReader_read_r(ctx, rdr, c.wkt.c_str());
        Grid<bounded_extent> grid(Box{0, 0, (double)W, (double)H}, 1.0, 1.0);
        auto ee = [&]() { return raster_cell_intersection(grid, ctx, gg); };
        {
            Raster<float> r = ee();
            std::vector<double> g((size_t)W * H, 0.0);
            long c0 = std::lround(r.xmin()), r0 = std::lround(H - r.ymax());
            for (size_t i = 0; i < r.rows(); i++) for (size_t j = 0; j < r.cols(); j++) g[(r0 + i) * W + c0 + j] = r(i, j);
            save("ee", g);
            emit(ci, "exactextract", best_us([&] { volatile auto x = ee().rows(); (void)x; }, 1, 5));
        }
        GEOSGeom_destroy_r(ctx, gg);
        // ---- GDAL: GDALRasterizeGeometries at supersample k, then block-average to coverage
        OGRGeometryH og = nullptr; OGR_G_CreateFromWkt((char*[]){(char*)c.wkt.c_str(), nullptr}, nullptr, &og);
        auto gdal_run = [&](int k, bool at, std::vector<double>* out) {
            int w = W * k, h = H * k;
            GDALDriverH drv = GDALGetDriverByName("MEM");
            GDALDatasetH ds = GDALCreate(drv, "", w, h, 1, GDT_Byte, nullptr);
            double gt[6] = {0, 1.0 / k, 0, (double)H, 0, -1.0 / k}; GDALSetGeoTransform(ds, gt);
            int bands[1] = {1}; double burn[1] = {1};
            const char* opts_at[] = {"ALL_TOUCHED=TRUE", nullptr};
            OGRGeometryH geoms[1] = {og};
            GDALRasterizeGeometries(ds, 1, bands, 1, geoms, nullptr, nullptr, burn, at ? (char**)opts_at : nullptr, nullptr, nullptr);
            std::vector<double> g((size_t)W * H);
            const uint8_t* m = nullptr; std::vector<uint8_t> mb((size_t)w * h);
            GDALRasterIO(GDALGetRasterBand(ds, 1), GF_Read, 0, 0, w, h, mb.data(), w, h, GDT_Byte, 0, 0); m = mb.data();
            for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
                int s = 0; for (int dy = 0; dy < k; dy++) for (int dx = 0; dx < k; dx++) s += m[(size_t)(y * k + dy) * w + x * k + dx];
                g[(size_t)y * W + x] = (double)s / (k * k);
            }
            GDALClose(ds); if (out) *out = std::move(g);
        };
        for (int k : {1, 2, 4, 8, 16}) {
            if ((long)k * std::max(W, H) > 9000) continue;
            std::vector<double> g; gdal_run(k, false, &g); char nm[32]; snprintf(nm, sizeof nm, "gdal_k%d", k); save(nm, g);
            emit(ci, nm, best_us([&] { gdal_run(k, false, nullptr); }, 1, 5));
        }
        { std::vector<double> g; gdal_run(1, true, &g); save("gdal_at", g); emit(ci, "gdal_at", best_us([&] { gdal_run(1, true, nullptr); }, 1, 5)); }
        OGR_G_DestroyGeometry(og);
    }
    printf("\n]\n");
}
