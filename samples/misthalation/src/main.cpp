#define TNZU_DEFINE_INTERFACE
#include <toonz_utility.hpp>
#include <opencv2/imgproc/imgproc.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

// MistHalation fx
// Diffusion (Pro-Mist style) + film halation in one node, for
// anime compositing (shooting) work.
//  - Diffusion pass: light scattered by a virtual diffusion
//    filter. The whole frame contributes to the veil, weighted
//    by brightness (Highlight Bias). Black Protect keeps the
//    shadows dense, like a Black Pro-Mist filter.
//  - Halation pass: only the brightest highlights bleed, in
//    red-orange, like light re-exposing film from behind its
//    base. Two-stage blur (orange core + deep red tail) and
//    channel-dependent radius (R widest, then G, then B).
// All processing is done in linear space (float), frame by
// frame, with no random elements, so video never flickers.
// Design document: misthalation-design.md (v1)

namespace {

// Directory that contains this plugin file (with trailing separator).
std::wstring plugin_dir() {
  HMODULE hmod = nullptr;
  if (!GetModuleHandleExW(
          GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
              GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
          reinterpret_cast<LPCWSTR>(&plugin_dir), &hmod)) {
    return L"";
  }
  wchar_t path[MAX_PATH];
  DWORD const n = GetModuleFileNameW(hmod, path, MAX_PATH);
  if (n == 0 || n >= MAX_PATH) return L"";
  std::wstring p(path, n);
  std::size_t const pos = p.find_last_of(L"\\/");
  return (pos == std::wstring::npos) ? L"" : p.substr(0, pos + 1);
}

// Diagnostic log: appends to misthalation_log.txt in the plugin
// folder so a freeze can be diagnosed after the fact.
void log_line(char const* fmt, ...) {
  std::wstring const dir = plugin_dir();
  if (dir.empty()) return;
  FILE* f = _wfopen((dir + L"misthalation_log.txt").c_str(), L"a");
  if (!f) return;
  SYSTEMTIME st;
  GetLocalTime(&st);
  char msg[1024];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(msg, sizeof(msg), fmt, ap);
  va_end(ap);
  std::fprintf(f, "[%02d:%02d:%02d.%03d tid=%lu] %s\n", st.wHour,
               st.wMinute, st.wSecond, st.wMilliseconds,
               static_cast<unsigned long>(GetCurrentThreadId()), msg);
  std::fclose(f);
}

// URL of the HTML manual bundled next to this plugin file
// (misthalation_help.html in the same folder). Built from this
// plugin's own path so it works wherever the stuff folder is.
std::string help_url() {
  std::wstring const dir = plugin_dir();
  if (dir.empty()) return "about:blank";
  std::wstring const full = dir + L"misthalation_help.html";
  int const n = WideCharToMultiByte(CP_UTF8, 0, full.c_str(), -1,
                                    nullptr, 0, nullptr, nullptr);
  if (n <= 1) return "about:blank";
  std::string u8(static_cast<std::size_t>(n), '\0');
  WideCharToMultiByte(CP_UTF8, 0, full.c_str(), -1, &u8[0], n,
                      nullptr, nullptr);
  u8.resize(static_cast<std::size_t>(n - 1));
  std::string url = "file:///";
  char const* const hex = "0123456789ABCDEF";
  for (char const ch : u8) {
    unsigned char const c = static_cast<unsigned char>(ch);
    bool const keep = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                      (c >= '0' && c <= '9') || c == '/' || c == ':' ||
                      c == '-' || c == '_' || c == '.' || c == '~';
    if (keep) {
      url += static_cast<char>(c);
    } else if (c == '\\') {
      url += '/';
    } else {
      url += '%';
      url += hex[c >> 4];
      url += hex[c & 15];
    }
  }
  return url;
}

double clampd(double v, double lo, double hi) {
  return std::min(hi, std::max(lo, v));
}

// Smooth highlight weight: 0 below threshold, 1 above
// threshold + softness, smoothstep in between (quadratic knee,
// so no hard ring appears around highlights).
cv::Mat highlight_weight(cv::Mat const& lum, double threshold,
                         double softness) {
  cv::Mat w(lum.size(), CV_32FC1);
  double const s = std::max(softness, 1e-4);
  for (int y = 0; y < lum.rows; ++y) {
    float const* src = lum.ptr<float>(y);
    float* dst = w.ptr<float>(y);
    for (int x = 0; x < lum.cols; ++x) {
      double const t = clampd((src[x] - threshold) / s, 0.0, 1.0);
      dst[x] = static_cast<float>(t * t * (3.0 - 2.0 * t));
    }
  }
  return w;
}

// Multi-scale (pyramid) blur: downsample in 4 steps, blur each
// level with a small kernel, upsample and accumulate. Gives a
// wide, soft falloff that is much smoother and faster than one
// huge Gaussian kernel. Works for 1, 3 or 4 channel float mats.
cv::Mat pyramid_blur(cv::Mat const& src, double radius_px) {
  if (radius_px <= 0.5) return src.clone();
  cv::Mat acc = cv::Mat::zeros(src.size(), src.type());
  double wsum = 0.0;
  for (int level = 0; level < 4; ++level) {
    double const scale = 1.0 / (1 << level);
    cv::Size const small_size(
        std::max(1, static_cast<int>(std::lround(src.cols * scale))),
        std::max(1, static_cast<int>(std::lround(src.rows * scale))));
    cv::Mat scaled;
    cv::resize(src, scaled, small_size, 0, 0,
               level == 0 ? cv::INTER_LINEAR : cv::INTER_AREA);
    double const sigma = std::max(0.6, radius_px * scale * 0.5);
    cv::GaussianBlur(scaled, scaled, cv::Size(0, 0), sigma);
    cv::Mat up;
    cv::resize(scaled, up, src.size(), 0, 0, cv::INTER_LINEAR);
    double const w = 1.0 / (level + 1);
    acc += up * w;
    wsum += w;
  }
  return acc / wsum;
}

}  // namespace

class MyFx : public tnzu::Fx {
 public:
  //
  // PORT
  //
  enum {
    PORT_SOURCE,
    PORT_MASK,
    PORT_COUNT,
  };

  int port_count() const override { return PORT_COUNT; }

  char const* port_name(int i) const override {
    static std::array<char const*, PORT_COUNT> names = {
        "Source", "Mask",
    };
    return names[i];
  }

  //
  // PARAM GROUP
  //
  enum {
    PARAM_GROUP_COMMON,
    PARAM_GROUP_DIFFUSION,
    PARAM_GROUP_HALATION,
    PARAM_GROUP_COUNT,
  };

  int param_group_count() const override { return PARAM_GROUP_COUNT; }

  char const* param_group_name(int i) const override {
    static std::array<char const*, PARAM_GROUP_COUNT> names = {
        "Common",
        "Diffusion",
        "Halation",
    };
    return names[i];
  }

  //
  // PARAM
  //
  enum {
    // Common
    PARAM_GAMMA,
    PARAM_EXPOSURE,
    PARAM_THRESHOLD,
    PARAM_SOFTNESS,
    PARAM_MIX,
    PARAM_OUTPUT_MODE,
    // Diffusion
    PARAM_DIFF_ENABLE,
    PARAM_DIFF_STRENGTH,
    PARAM_DIFF_RADIUS,
    PARAM_HIGHLIGHT_BIAS,
    PARAM_BLACK_LIFT,
    PARAM_BLACK_PROTECT,
    PARAM_DETAIL_PRESERVE,
    PARAM_DIFF_TINT_R,
    PARAM_DIFF_TINT_G,
    PARAM_DIFF_TINT_B,
    // Halation
    PARAM_HALO_ENABLE,
    PARAM_HALO_STRENGTH,
    PARAM_HALO_RADIUS,
    PARAM_HALO_THRESHOLD,
    PARAM_HALO_FALLOFF,
    PARAM_HALO_TINT_R,
    PARAM_HALO_TINT_G,
    PARAM_HALO_TINT_B,
    PARAM_COUNT,
  };

  int param_count() const override { return PARAM_COUNT; }

  ParamPrototype const* param_prototype(int i) const override {
    static char const* const kOutputItems[] = {
        "Result", "Diffusion Only", "Halation Only",
        "Highlight Debug", nullptr};
    static std::array<ParamPrototype, PARAM_COUNT> const params = {
        // Common
        ParamPrototype{"gamma", PARAM_GROUP_COMMON, 2.2, 0.1, 5.0},
        ParamPrototype{"exposure", PARAM_GROUP_COMMON, 1.0, 0.125, 8.0},
        ParamPrototype{"threshold", PARAM_GROUP_COMMON, 0.6, 0.0, 1.0},
        ParamPrototype{"softness", PARAM_GROUP_COMMON, 0.15, 0.0, 0.5},
        ParamPrototype{"mix", PARAM_GROUP_COMMON, 1.0, 0.0, 1.0},
        ParamPrototype{"output_mode", PARAM_GROUP_COMMON, 0, 0, 3,
                       TOONZ_PARAM_TYPE_ENUM, kOutputItems},
        // Diffusion
        ParamPrototype{"diffusion_enable", PARAM_GROUP_DIFFUSION, 1, 0, 1},
        ParamPrototype{"diffusion_strength", PARAM_GROUP_DIFFUSION, 0.5, 0.0, 2.0},
        ParamPrototype{"diffusion_radius", PARAM_GROUP_DIFFUSION, 1.5, 0.1, 10.0},
        ParamPrototype{"highlight_bias", PARAM_GROUP_DIFFUSION, 0.55, 0.0, 1.0},
        ParamPrototype{"black_lift", PARAM_GROUP_DIFFUSION, 0.25, 0.0, 1.0},
        ParamPrototype{"black_protect", PARAM_GROUP_DIFFUSION, 0.5, 0.0, 1.0},
        ParamPrototype{"detail_preserve", PARAM_GROUP_DIFFUSION, 0.5, 0.0, 1.0},
        ParamPrototype{"diffusion_tint_r", PARAM_GROUP_DIFFUSION, 1.0, 0.0, 1.0},
        ParamPrototype{"diffusion_tint_g", PARAM_GROUP_DIFFUSION, 0.98, 0.0, 1.0},
        ParamPrototype{"diffusion_tint_b", PARAM_GROUP_DIFFUSION, 0.92, 0.0, 1.0},
        // Halation
        ParamPrototype{"halation_enable", PARAM_GROUP_HALATION, 1, 0, 1},
        ParamPrototype{"halation_strength", PARAM_GROUP_HALATION, 0.6, 0.0, 2.0},
        ParamPrototype{"halation_radius", PARAM_GROUP_HALATION, 4.0, 0.1, 15.0},
        ParamPrototype{"halation_threshold", PARAM_GROUP_HALATION, 0.8, 0.0, 1.0},
        ParamPrototype{"halation_falloff", PARAM_GROUP_HALATION, 1.5, 0.1, 4.0},
        ParamPrototype{"halation_tint_r", PARAM_GROUP_HALATION, 1.0, 0.0, 1.0},
        ParamPrototype{"halation_tint_g", PARAM_GROUP_HALATION, 0.35, 0.0, 1.0},
        ParamPrototype{"halation_tint_b", PARAM_GROUP_HALATION, 0.12, 0.0, 1.0},
    };
    return &params[i];
  }

 public:
  int enlarge(Config const& config, Params const& params,
              cv::Rect2d& retrc) override {
    DEBUG_PRINT(__FUNCTION__);
    // Margin for the widest blur, so light is not cut off at the
    // edge of the tile. Radius params are in % of the short side.
    double const short_side = std::min(retrc.width, retrc.height);
    double const rmax = std::max(params.get<double>(PARAM_DIFF_RADIUS),
                                 params.get<double>(PARAM_HALO_RADIUS));
    int const margin =
        static_cast<int>(std::ceil(rmax / 100.0 * short_side)) + 16;
    retrc.x -= margin;
    retrc.y -= margin;
    retrc.width += 2 * margin;
    retrc.height += 2 * margin;
    return 0;
  }

  int compute(Config const& config, Params const& params, Args const& args,
              cv::Mat& retimg) override try {
    DEBUG_PRINT(__FUNCTION__);
    if (!args.valid(PORT_SOURCE)) return 0;
    log_line("compute: enter out=%dx%d", retimg.cols, retimg.rows);

    // ---- parameters ----
    double const gamma = params.get<double>(PARAM_GAMMA);
    double const exposure = params.get<double>(PARAM_EXPOSURE);
    double const threshold = params.get<double>(PARAM_THRESHOLD);
    double const softness = params.get<double>(PARAM_SOFTNESS);
    double const mix = params.get<double>(PARAM_MIX);
    int const output_mode = params.get<int>(PARAM_OUTPUT_MODE);
    bool const diff_enable = params.get<bool>(PARAM_DIFF_ENABLE);
    double const diff_strength = params.get<double>(PARAM_DIFF_STRENGTH);
    double const diff_radius_pct = params.get<double>(PARAM_DIFF_RADIUS);
    double const highlight_bias = params.get<double>(PARAM_HIGHLIGHT_BIAS);
    double const black_lift = params.get<double>(PARAM_BLACK_LIFT);
    double const black_protect = params.get<double>(PARAM_BLACK_PROTECT);
    double const detail_preserve = params.get<double>(PARAM_DETAIL_PRESERVE);
    // tints are stored in RGB order
    double const diff_tint[3] = {params.get<double>(PARAM_DIFF_TINT_R),
                                 params.get<double>(PARAM_DIFF_TINT_G),
                                 params.get<double>(PARAM_DIFF_TINT_B)};
    bool const halo_enable = params.get<bool>(PARAM_HALO_ENABLE);
    double const halo_strength = params.get<double>(PARAM_HALO_STRENGTH);
    double const halo_radius_pct = params.get<double>(PARAM_HALO_RADIUS);
    double const halo_threshold = params.get<double>(PARAM_HALO_THRESHOLD);
    double const halo_falloff = params.get<double>(PARAM_HALO_FALLOFF);
    double const halo_tint[3] = {params.get<double>(PARAM_HALO_TINT_R),
                                 params.get<double>(PARAM_HALO_TINT_G),
                                 params.get<double>(PARAM_HALO_TINT_B)};

    double const short_side = std::min(retimg.cols, retimg.rows);
    double const diff_radius_px = diff_radius_pct / 100.0 * short_side;
    double const halo_radius_px = halo_radius_pct / 100.0 * short_side;

    // ---- source / mask on the output canvas ----
    // Canvas mats are CV_32FC4, BGRA order, premultiplied, 0..1.
    cv::Mat src_canvas = place_on_canvas(args.get(PORT_SOURCE),
                                         args.offset(PORT_SOURCE),
                                         retimg.size());
    cv::Mat mask = build_mask(args, retimg.size());

    // ---- to linear, unpremultiplied (RGB order) ----
    cv::Mat work_rgb;   // CV_32FC3, RGB, linear, unpremultiplied
    cv::Mat work_alpha; // CV_32FC1
    to_linear_unpre(src_canvas, gamma, exposure, work_rgb, work_alpha);
    cv::Mat work_pre = premultiply(work_rgb, work_alpha);  // CV_32FC4 RGBA

    cv::Mat lum = luminance(work_rgb);
    cv::Mat w = highlight_weight(lum, threshold, softness);

    // ---- diffusion pass ----
    cv::Mat veil_unpre;   // CV_32FC3 RGB
    cv::Mat veil_alpha;   // CV_32FC1 (blurred contribution alpha)
    if (diff_enable && diff_strength > 0.0) {
      cv::Mat contrib(work_pre.size(), CV_32FC4);
      for (int y = 0; y < contrib.rows; ++y) {
        cv::Vec4f* dst = contrib.ptr<cv::Vec4f>(y);
        cv::Vec4f const* src = work_pre.ptr<cv::Vec4f>(y);
        float const* wrow = w.ptr<float>(y);
        for (int x = 0; x < contrib.cols; ++x) {
          // bias = 0: whole frame scatters (White Pro-Mist like)
          // bias = 1: only highlights scatter (Black Pro-Mist like)
          double const f =
              (1.0 - highlight_bias) + highlight_bias * wrow[x];
          dst[x] = src[x] * static_cast<float>(f);
        }
      }
      cv::Mat blurred = pyramid_blur(contrib, diff_radius_px);
      unpremultiply(blurred, veil_unpre, veil_alpha);
    }

    // ---- halation pass ----
    cv::Mat halo_unpre;   // CV_32FC3 RGB
    cv::Mat halo_alpha;   // CV_32FC1
    if (halo_enable && halo_strength > 0.0) {
      cv::Mat wh = highlight_weight(lum, halo_threshold, softness);
      // falloff shapes how fast the halo weight drops
      cv::pow(wh, halo_falloff, wh);
      cv::Mat contrib(work_pre.size(), CV_32FC4);
      for (int y = 0; y < contrib.rows; ++y) {
        cv::Vec4f* dst = contrib.ptr<cv::Vec4f>(y);
        cv::Vec4f const* src = work_pre.ptr<cv::Vec4f>(y);
        float const* wrow = wh.ptr<float>(y);
        for (int x = 0; x < contrib.cols; ++x) {
          dst[x] = src[x] * wrow[x];
        }
      }
      // Per-channel blur: in RGBA order the factors are
      // R = 1.0, G = 0.6, B = 0.3 (red travels farthest), and
      // two stages per channel: a tight orange core and a wide
      // deep-red tail.
      static double const kChanFactor[4] = {1.0, 0.6, 0.3, 0.6};
      static double const kCoreTint[3] = {1.0, 1.25, 1.20};  // RGB, warmer
      static double const kTailTint[3] = {1.0, 0.65, 0.55};  // RGB, deeper
      std::vector<cv::Mat> chans;
      cv::split(contrib, chans);  // R, G, B, A
      for (int c = 0; c < 3; ++c) {
        double const r = halo_radius_px * kChanFactor[c];
        cv::Mat core = pyramid_blur(chans[c], r * 0.35);
        cv::Mat tail = pyramid_blur(chans[c], r);
        chans[c] = core * (0.55 * kCoreTint[c]) +
                   tail * (0.45 * kTailTint[c]);
      }
      chans[3] = pyramid_blur(chans[3], halo_radius_px * kChanFactor[3]);
      cv::Mat blurred;
      cv::merge(chans, blurred);
      unpremultiply(blurred, halo_unpre, halo_alpha);
    }

    // ---- composite (in linear, unpremultiplied space) ----
    cv::Mat out_rgb = work_rgb.clone();
    cv::Mat out_alpha = work_alpha.clone();

    if (output_mode == 3) {
      // Highlight Debug: show the common highlight weight
      out_rgb = cv::Mat(w.size(), CV_32FC3);
      std::vector<cv::Mat> wc = {w, w, w};
      cv::merge(wc, out_rgb);
      out_alpha = cv::Mat::ones(w.size(), CV_32FC1);
    } else if (output_mode == 1 && !veil_unpre.empty()) {
      out_rgb = veil_unpre * static_cast<float>(diff_strength);
      apply_tint(out_rgb, diff_tint);
      out_alpha = cv::max(work_alpha, veil_alpha);
    } else if (output_mode == 2 && !halo_unpre.empty()) {
      out_rgb = halo_unpre * static_cast<float>(halo_strength);
      apply_tint(out_rgb, halo_tint);
      out_alpha = cv::max(work_alpha, halo_alpha);
    } else {
      if (!veil_unpre.empty()) {
        // Screen blend of the tinted veil, scaled by the mask
        double const lift = black_lift * (1.0 - black_protect);
        for (int y = 0; y < out_rgb.rows; ++y) {
          cv::Vec3f* dst = out_rgb.ptr<cv::Vec3f>(y);
          cv::Vec3f const* veil = veil_unpre.ptr<cv::Vec3f>(y);
          float const* va = veil_alpha.ptr<float>(y);
          float const* mk = mask.ptr<float>(y);
          float const* wa = work_alpha.ptr<float>(y);
          for (int x = 0; x < out_rgb.cols; ++x) {
            if (wa[x] <= 0.0f && va[x] <= 0.0f) continue;
            double const m = mk[x];
            for (int c = 0; c < 3; ++c) {
              double glow = veil[x][c] * diff_strength * diff_tint[c] * m;
              glow = clampd(glow, 0.0, 1.0);
              double const base = clampd(dst[x][c], 0.0, 1.0);
              dst[x][c] = static_cast<float>(
                  1.0 - (1.0 - base) * (1.0 - glow));
            }
            // black lift: scattered light reaching a dark pixel
            // lifts it a little; Black Protect suppresses this
            double const lum_out =
                0.2126 * dst[x][0] + 0.7152 * dst[x][1] + 0.0722 * dst[x][2];
            double const add = lift * 0.2 * va[x] * (1.0 - clampd(lum_out, 0.0, 1.0)) * m;
            dst[x][0] += static_cast<float>(add);
            dst[x][1] += static_cast<float>(add);
            dst[x][2] += static_cast<float>(add);
          }
        }
        // detail preserve: give back the high frequencies of
        // the source so line art does not wash out
        if (detail_preserve > 0.0) {
          cv::Mat blurred_small;
          cv::GaussianBlur(work_rgb, blurred_small, cv::Size(0, 0), 1.5);
          cv::Mat high = (work_rgb - blurred_small) *
                         static_cast<float>(detail_preserve *
                                            std::min(diff_strength, 1.0));
          out_rgb += high;
        }
        cv::Mat glow_alpha = veil_alpha * static_cast<float>(diff_strength);
        out_alpha = cv::max(out_alpha, glow_alpha);
      }
      if (!halo_unpre.empty()) {
        // Add blend (re-exposure is additive), scaled by the mask
        for (int y = 0; y < out_rgb.rows; ++y) {
          cv::Vec3f* dst = out_rgb.ptr<cv::Vec3f>(y);
          cv::Vec3f const* halo = halo_unpre.ptr<cv::Vec3f>(y);
          float const* mk = mask.ptr<float>(y);
          for (int x = 0; x < out_rgb.cols; ++x) {
            double const m = mk[x] * halo_strength;
            if (m <= 0.0) continue;
            for (int c = 0; c < 3; ++c) {
              dst[x][c] += static_cast<float>(halo[x][c] * halo_tint[c] * m);
            }
          }
        }
        cv::Mat halo_a = halo_alpha * static_cast<float>(halo_strength);
        out_alpha = cv::max(out_alpha, halo_a);
      }
      if (mix < 1.0) {
        out_rgb = work_rgb * static_cast<float>(1.0 - mix) +
                  out_rgb * static_cast<float>(mix);
        out_alpha = cv::max(work_alpha, out_alpha * static_cast<float>(mix));
      }
    }

    // ---- back to display space and write out ----
    write_out(out_rgb, out_alpha, gamma, exposure, retimg);
    log_line("compute: exit");
    return 0;
  } catch (cv::Exception const& e) {
    DEBUG_PRINT(e.what());
    log_line("compute: cv exception: %s", e.what());
  }

 private:
  // Place an input image (BGRA, premultiplied, 8 or 16 bit) on a
  // float canvas of the output size, at the port offset.
  static cv::Mat place_on_canvas(cv::Mat const& img, cv::Point2d offset,
                                 cv::Size size) {
    cv::Mat canvas = cv::Mat::zeros(size, CV_32FC4);
    if (img.empty()) return canvas;
    if (img.type() == CV_8UC4) {
      place_t<cv::Vec4b>(img, offset, canvas);
    } else {
      place_t<cv::Vec4w>(img, offset, canvas);
    }
    return canvas;
  }

  template <typename Vec4T>
  static void place_t(cv::Mat const& img, cv::Point2d offset,
                      cv::Mat& canvas) {
    using T = typename Vec4T::value_type;
    double const maxv = std::numeric_limits<T>::max();
    int const ox = static_cast<int>(std::lround(offset.x));
    int const oy = static_cast<int>(std::lround(offset.y));
    for (int sy = 0; sy < img.rows; ++sy) {
      int const dy = oy + sy;
      if (dy < 0 || dy >= canvas.rows) continue;
      Vec4T const* src = img.ptr<Vec4T>(sy);
      cv::Vec4f* dst = canvas.ptr<cv::Vec4f>(dy);
      for (int sx = 0; sx < img.cols; ++sx) {
        int const dx = ox + sx;
        if (dx < 0 || dx >= canvas.cols) continue;
        dst[dx] = cv::Vec4f(static_cast<float>(src[sx][0] / maxv),
                            static_cast<float>(src[sx][1] / maxv),
                            static_cast<float>(src[sx][2] / maxv),
                            static_cast<float>(src[sx][3] / maxv));
      }
    }
  }

  // Mask canvas: 1.0 everywhere by default; where a mask image
  // is placed, its premultiplied luminance (white = 1, black or
  // transparent = 0).
  static cv::Mat build_mask(Args const& args, cv::Size size) {
    cv::Mat mask = cv::Mat::ones(size, CV_32FC1);
    if (!args.valid(PORT_MASK)) return mask;
    cv::Mat canvas = place_on_canvas(args.get(PORT_MASK),
                                     args.offset(PORT_MASK), size);
    cv::Point2d const off = args.offset(PORT_MASK);
    int const ox = static_cast<int>(std::lround(off.x));
    int const oy = static_cast<int>(std::lround(off.y));
    cv::Mat const& img = args.get(PORT_MASK);
    for (int sy = 0; sy < img.rows; ++sy) {
      int const dy = oy + sy;
      if (dy < 0 || dy >= size.height) continue;
      cv::Vec4f const* src = canvas.ptr<cv::Vec4f>(dy);
      float* dst = mask.ptr<float>(dy);
      for (int sx = 0; sx < img.cols; ++sx) {
        int const dx = ox + sx;
        if (dx < 0 || dx >= size.width) continue;
        // canvas is BGRA premultiplied
        dst[dx] = static_cast<float>(0.114 * src[dx][0] +
                                     0.587 * src[dx][1] +
                                     0.299 * src[dx][2]);
      }
    }
    return mask;
  }

  // BGRA premultiplied float canvas -> linear RGB (unpremultiplied)
  // + alpha. Linear value = pow(sRGB, gamma) * exposure.
  static void to_linear_unpre(cv::Mat const& canvas, double gamma,
                              double exposure, cv::Mat& rgb,
                              cv::Mat& alpha) {
    rgb.create(canvas.size(), CV_32FC3);
    alpha.create(canvas.size(), CV_32FC1);
    for (int y = 0; y < canvas.rows; ++y) {
      cv::Vec4f const* src = canvas.ptr<cv::Vec4f>(y);
      cv::Vec3f* dst = rgb.ptr<cv::Vec3f>(y);
      float* adst = alpha.ptr<float>(y);
      for (int x = 0; x < canvas.cols; ++x) {
        double const a = src[x][3];
        adst[x] = static_cast<float>(a);
        if (a <= 1e-6) {
          dst[x] = cv::Vec3f(0.0f, 0.0f, 0.0f);
          continue;
        }
        // canvas channels are B, G, R, A; output is R, G, B
        double const r = clampd(src[x][2] / a, 0.0, 1.0);
        double const g = clampd(src[x][1] / a, 0.0, 1.0);
        double const b = clampd(src[x][0] / a, 0.0, 1.0);
        dst[x] = cv::Vec3f(
            static_cast<float>(std::pow(r, gamma) * exposure),
            static_cast<float>(std::pow(g, gamma) * exposure),
            static_cast<float>(std::pow(b, gamma) * exposure));
      }
    }
  }

  static cv::Mat luminance(cv::Mat const& rgb) {
    cv::Mat lum(rgb.size(), CV_32FC1);
    for (int y = 0; y < rgb.rows; ++y) {
      cv::Vec3f const* src = rgb.ptr<cv::Vec3f>(y);
      float* dst = lum.ptr<float>(y);
      for (int x = 0; x < rgb.cols; ++x) {
        dst[x] = static_cast<float>(0.2126 * src[x][0] +
                                    0.7152 * src[x][1] +
                                    0.0722 * src[x][2]);
      }
    }
    return lum;
  }

  // RGB (unpremultiplied) + alpha -> CV_32FC4 RGBA premultiplied
  static cv::Mat premultiply(cv::Mat const& rgb, cv::Mat const& alpha) {
    cv::Mat out(rgb.size(), CV_32FC4);
    for (int y = 0; y < rgb.rows; ++y) {
      cv::Vec3f const* src = rgb.ptr<cv::Vec3f>(y);
      float const* arow = alpha.ptr<float>(y);
      cv::Vec4f* dst = out.ptr<cv::Vec4f>(y);
      for (int x = 0; x < rgb.cols; ++x) {
        double const a = arow[x];
        dst[x] = cv::Vec4f(static_cast<float>(src[x][0] * a),
                           static_cast<float>(src[x][1] * a),
                           static_cast<float>(src[x][2] * a),
                           static_cast<float>(a));
      }
    }
    return out;
  }

  // CV_32FC4 RGBA premultiplied -> RGB (unpremultiplied) + alpha
  static void unpremultiply(cv::Mat const& pre, cv::Mat& rgb,
                            cv::Mat& alpha) {
    rgb.create(pre.size(), CV_32FC3);
    alpha.create(pre.size(), CV_32FC1);
    for (int y = 0; y < pre.rows; ++y) {
      cv::Vec4f const* src = pre.ptr<cv::Vec4f>(y);
      cv::Vec3f* dst = rgb.ptr<cv::Vec3f>(y);
      float* adst = alpha.ptr<float>(y);
      for (int x = 0; x < pre.cols; ++x) {
        double const a = src[x][3];
        adst[x] = static_cast<float>(a);
        if (a <= 1e-6) {
          dst[x] = cv::Vec3f(0.0f, 0.0f, 0.0f);
        } else {
          dst[x] = cv::Vec3f(static_cast<float>(src[x][0] / a),
                             static_cast<float>(src[x][1] / a),
                             static_cast<float>(src[x][2] / a));
        }
      }
    }
  }

  static void apply_tint(cv::Mat& rgb, double const tint[3]) {
    std::vector<cv::Mat> chans;
    cv::split(rgb, chans);
    for (int c = 0; c < 3; ++c) chans[c] *= tint[c];
    cv::merge(chans, rgb);
  }

  // Linear RGB (unpremultiplied) + alpha -> output image
  // (BGRA, premultiplied, 8 or 16 bit). Reverses the exposure
  // and gamma applied in to_linear_unpre.
  static void write_out(cv::Mat const& rgb, cv::Mat const& alpha,
                        double gamma, double exposure, cv::Mat& retimg) {
    cv::Mat pre(retimg.size(), CV_32FC4);
    double const inv_gamma = 1.0 / gamma;
    for (int y = 0; y < rgb.rows; ++y) {
      cv::Vec3f const* src = rgb.ptr<cv::Vec3f>(y);
      float const* arow = alpha.ptr<float>(y);
      cv::Vec4f* dst = pre.ptr<cv::Vec4f>(y);
      for (int x = 0; x < rgb.cols; ++x) {
        double const a = clampd(arow[x], 0.0, 1.0);
        double c[3];
        for (int i = 0; i < 3; ++i) {
          double const v = clampd(src[x][i] / exposure, 0.0, 1e6);
          c[i] = std::pow(v, inv_gamma);
        }
        // store as B, G, R, A premultiplied
        dst[x] = cv::Vec4f(static_cast<float>(clampd(c[2], 0.0, 1.0) * a),
                           static_cast<float>(clampd(c[1], 0.0, 1.0) * a),
                           static_cast<float>(clampd(c[0], 0.0, 1.0) * a),
                           static_cast<float>(a));
      }
    }
    if (retimg.type() == CV_8UC4) {
      write_t<cv::Vec4b>(pre, retimg);
    } else {
      write_t<cv::Vec4w>(pre, retimg);
    }
  }

  template <typename Vec4T>
  static void write_t(cv::Mat const& pre, cv::Mat& retimg) {
    using T = typename Vec4T::value_type;
    double const maxv = std::numeric_limits<T>::max();
    for (int y = 0; y < retimg.rows; ++y) {
      cv::Vec4f const* src = pre.ptr<cv::Vec4f>(y);
      Vec4T* dst = retimg.ptr<Vec4T>(y);
      for (int x = 0; x < retimg.cols; ++x) {
        dst[x] = Vec4T(cv::saturate_cast<T>(src[x][0] * maxv),
                       cv::saturate_cast<T>(src[x][1] * maxv),
                       cv::saturate_cast<T>(src[x][2] * maxv),
                       cv::saturate_cast<T>(src[x][3] * maxv));
      }
    }
  }
};

namespace tnzu {
PluginInfo const* plugin_info() {
  static std::string const url = help_url();
  static PluginInfo const info(
      TNZU_PP_STR(PLUGIN_NAME),    // name
      TNZU_PP_STR(PLUGIN_VENDOR),  // vendor
      "Diffusion (Pro-Mist style) and film halation",  // note
      url);                                            // helpurl
  return &info;
}

Fx* make_fx() { return new MyFx(); }
}  // namespace tnzu
