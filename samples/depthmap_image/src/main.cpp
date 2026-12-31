#define TNZU_DEFINE_INTERFACE
#include <toonz_utility.hpp>
#include <opencv2/imgproc/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

// DepthMap fx
// Builds a depth map (bright = far) for Bokeh Advanced Iwa.
//  - Layer mode: connect BG / book layers to Source1..Source5,
//    front-most first. Each layer paints its own depth value
//    through its alpha.
//  - Single mode: one background image. Depth comes from a
//    vertical gradient, optionally shifted by luminance.
//  - AI mode: one background image. Depth is estimated by
//    Depth Anything V2 (Small) running on ONNX Runtime.
//    The engine (onnxruntime.dll) and the model file
//    (depth_anything_v2_small.onnx) are loaded from the same
//    folder as this .plugin file. If they are missing, the fx
//    falls back to Single mode.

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

// Diagnostic log (v3): appends to depthmap_log.txt in the plugin
// folder so a freeze can be diagnosed after the fact.
long long elapsed_ms(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now() - t0)
      .count();
}

void log_line(char const* fmt, ...) {
  std::wstring const dir = plugin_dir();
  if (dir.empty()) return;
  FILE* f = _wfopen((dir + L"depthmap_image_log.txt").c_str(), L"a");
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
// (depthmap_help.html in the same folder). Built from this
// plugin's own path so it works wherever the stuff folder is.
std::string help_url() {
  std::wstring const dir = plugin_dir();
  if (dir.empty()) return "about:blank";
  std::wstring const full = dir + L"depthmap_image_help.html";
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

// Depth Anything V2 inference, delegated to a helper process
// (depthmap_runner.exe in the same folder as this plugin) so a
// failure or hang in the runtime can never freeze OpenToonz itself.
// One shared result cache: OpenToonz calls compute() several
// times for one frame.
class AiEngine {
 public:
  static AiEngine& instance() {
    static AiEngine engine;
    return engine;
  }

  // Normalized far-field (0 = near, 1 = far) at model resolution,
  // in tile orientation (row 0 = bottom). Empty Mat on failure.
  cv::Mat infer(cv::Mat const& img, int ai_size) {
    log_line("infer: enter");
    log_line("ai: stage1 instance ok");
    AcquireSRWLockExclusive(&mutex_);
    log_line("ai: stage2 locked");

    std::size_t const h = tnzu::hash(img);
    log_line("ai: stage3 hash=%zu", h);
    if (!cache_.empty() && h == cache_hash_ && ai_size == cache_size_) {
      log_line("infer: cache hit (img %dx%d)", img.cols, img.rows);
      cv::Mat hit = cache_.clone();
      ReleaseSRWLockExclusive(&mutex_);
      return hit;
    }

    log_line("infer: run (img %dx%d, ai_size %d)", img.cols, img.rows,
             ai_size);
    auto const t_run = std::chrono::steady_clock::now();
    cv::Mat result = run(img, ai_size);
    log_line("infer: run %s in %lld ms",
             result.empty() ? "FAILED" : "done", elapsed_ms(t_run));
    if (!result.empty()) {
      cache_ = result;
      cache_hash_ = h;
      cache_size_ = ai_size;
    }
    ReleaseSRWLockExclusive(&mutex_);
    return result;
  }

 private:
  // Writes the input to a temp file, runs depthmap_runner.exe on
  // it (120 s timeout, then the helper is killed and we fall back),
  // and reads the float field back.
  cv::Mat run(cv::Mat const& img, int ai_size) {
    try {
      std::wstring const dir = plugin_dir();
      if (dir.empty()) return cv::Mat();

      cv::Mat img8;
      if (img.type() == CV_8UC4) {
        img8 = img;
      } else if (img.type() == CV_16UC4) {
        img.convertTo(img8, CV_8UC4, 1.0 / 257.0);
      } else {
        log_line("runner: unsupported input type %d", img.type());
        return cv::Mat();
      }
      if (!img8.isContinuous()) img8 = img8.clone();

      std::wstring const in_path = dir + L"depthmap_io_in.bgra";
      std::wstring const out_path = dir + L"depthmap_io_out.f32";
      {
        FILE* f = _wfopen(in_path.c_str(), L"wb");
        if (!f) return cv::Mat();
        std::fwrite(img8.data, 1,
                    static_cast<std::size_t>(img8.cols) * img8.rows * 4,
                    f);
        std::fclose(f);
      }

      log_line("runner: input written %dx%d type=%d", img8.cols,
               img8.rows, img.type());
      std::wstring const runner = dir + L"depthmap_runner.exe";
      wchar_t cmd[1024];
      std::swprintf(cmd, 1024, L"\"%s\" \"%s\" %d %d %d \"%s\"",
                    runner.c_str(), in_path.c_str(), img8.cols, img8.rows,
                    ai_size, out_path.c_str());
      STARTUPINFOW si = {};
      si.cb = sizeof(si);
      PROCESS_INFORMATION pi = {};
      if (!CreateProcessW(runner.c_str(), cmd, nullptr, nullptr, FALSE,
                          CREATE_NO_WINDOW, nullptr, dir.c_str(), &si,
                          &pi)) {
        log_line("runner: spawn failed (err %lu)",
                 static_cast<unsigned long>(GetLastError()));
        return cv::Mat();
      }
      DWORD const wait = WaitForSingleObject(pi.hProcess, 120000);
      if (wait == WAIT_TIMEOUT) {
        TerminateProcess(pi.hProcess, 1);
        log_line("runner: timeout (120 s)");
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        return cv::Mat();
      }
      log_line("runner: spawned, waiting");
      DWORD code = 1;
      GetExitCodeProcess(pi.hProcess, &code);
      log_line("runner: wait done, exit code %lu",
               static_cast<unsigned long>(code));
      CloseHandle(pi.hThread);
      CloseHandle(pi.hProcess);
      if (code != 0) {
        log_line("runner: exit code %lu",
                 static_cast<unsigned long>(code));
        return cv::Mat();
      }

      FILE* f = _wfopen(out_path.c_str(), L"rb");
      if (!f) return cv::Mat();
      int dims[2] = {0, 0};
      bool ok = std::fread(dims, sizeof(int), 2, f) == 2 && dims[0] > 0 &&
                dims[1] > 0;
      cv::Mat field;
      if (ok) {
        field.create(dims[1], dims[0], CV_32FC1);
        std::size_t const count =
            static_cast<std::size_t>(dims[0]) * dims[1];
        ok = std::fread(field.data, sizeof(float), count, f) == count;
      }
      std::fclose(f);
      if (!ok) {
        log_line("runner: bad output file");
        return cv::Mat();
      }
      log_line("runner: field read %dx%d", dims[0], dims[1]);
      return field;
    } catch (...) {
      return cv::Mat();
    }
  }

  SRWLOCK mutex_ = SRWLOCK_INIT;  // no std::mutex: the host ships a
  // 2021 msvcp140.dll whose mutex ABI predates this compiler's
  // constexpr-mutex layout, so std::mutex crashes inside OpenToonz.
  cv::Mat cache_;
  std::size_t cache_hash_ = 0;
  int cache_size_ = 0;
};

}  // namespace

class MyFx : public tnzu::Fx {
 public:
  //
  // PORT
  //
  enum {
    PORT_SOURCE1,
    PORT_SOURCE2,
    PORT_SOURCE3,
    PORT_SOURCE4,
    PORT_SOURCE5,
    PORT_COUNT,
  };

  int port_count() const override { return PORT_COUNT; }

  char const* port_name(int i) const override {
    static std::array<char const*, PORT_COUNT> names = {
        "Source1", "Source2", "Source3", "Source4", "Source5",
    };
    return names[i];
  }

  //
  // PARAM GROUP
  //
  enum {
    PARAM_GROUP_LAYERS,
    PARAM_GROUP_SINGLE,
    PARAM_GROUP_OUTPUT,
    PARAM_GROUP_AI,
    PARAM_GROUP_COUNT,
  };

  int param_group_count() const override { return PARAM_GROUP_COUNT; }

  char const* param_group_name(int i) const override {
    static std::array<char const*, PARAM_GROUP_COUNT> names = {
        "Layers",
        "Single Image",
        "Output",
        "AI",
    };
    return names[i];
  }

  //
  // PARAM
  //
  enum {
    PARAM_DEPTH1,
    PARAM_DEPTH2,
    PARAM_DEPTH3,
    PARAM_DEPTH4,
    PARAM_DEPTH5,
    PARAM_GRAD_TOP,
    PARAM_GRAD_BOTTOM,
    PARAM_GRAD_CURVE,
    PARAM_LUM_WEIGHT,
    PARAM_MODE,
    PARAM_SMOOTH,
    PARAM_INVERT,
    PARAM_AI_SIZE,
    PARAM_COUNT,
  };

  int param_count() const override { return PARAM_COUNT; }

  ParamPrototype const* param_prototype(int i) const override {
    static char const* const kModeItems[] = {"Auto", "Layers",
                                             "Single", "AI", nullptr};
    static std::array<ParamPrototype, PARAM_COUNT> const params = {
        ParamPrototype{"depth1", PARAM_GROUP_LAYERS, 0.0, 0, 1},
        ParamPrototype{"depth2", PARAM_GROUP_LAYERS, 0.25, 0, 1},
        ParamPrototype{"depth3", PARAM_GROUP_LAYERS, 0.5, 0, 1},
        ParamPrototype{"depth4", PARAM_GROUP_LAYERS, 0.75, 0, 1},
        ParamPrototype{"depth5", PARAM_GROUP_LAYERS, 1.0, 0, 1},
        ParamPrototype{"grad_top", PARAM_GROUP_SINGLE, 1.0, 0, 1},
        ParamPrototype{"grad_bottom", PARAM_GROUP_SINGLE, 0.0, 0, 1},
        ParamPrototype{"grad_curve", PARAM_GROUP_SINGLE, 1.0, 0.25, 4},
        ParamPrototype{"lum_weight", PARAM_GROUP_SINGLE, 0.0, 0, 1},
        ParamPrototype{"mode", PARAM_GROUP_OUTPUT, 0, 0, 3,
                       TOONZ_PARAM_TYPE_ENUM, kModeItems},
        ParamPrototype{"smooth", PARAM_GROUP_OUTPUT, 0, 0, 50},
        ParamPrototype{"invert", PARAM_GROUP_OUTPUT, 0, 0, 1},
        ParamPrototype{"ai_size", PARAM_GROUP_AI, 518, 238, 1036},
    };
    return &params[i];
  }

 public:
  int enlarge(Config const& config, Params const& params,
              cv::Rect2d& retrc) override {
    DEBUG_PRINT(__FUNCTION__);
    log_line("enlarge: called");
    int const r = params.get<int>(PARAM_SMOOTH);
    if (r > 0) {
      retrc.x -= r;
      retrc.y -= r;
      retrc.width += 2 * r;
      retrc.height += 2 * r;
    }
    return 0;
  }

  int compute(Config const& config, Params const& params, Args const& args,
              cv::Mat& retimg) override try {
    DEBUG_PRINT(__FUNCTION__);

    std::vector<int> connected;
    for (int i = 0; i < PORT_COUNT; ++i) {
      if (args.valid(i)) connected.push_back(i);
    }
    if (connected.empty()) {
      return 0;
    }

    // mode: 0 = auto (2+ inputs -> layers, 1 input -> single)
    //       1 = layers, 2 = single image, 3 = AI (Depth Anything V2)
    int mode = params.get<int>(PARAM_MODE);
    log_line("compute: enter rawmode=%d connected=%d",
             mode, static_cast<int>(connected.size()));
    if (mode == 0) mode = (connected.size() >= 2) ? 1 : 2;

    cv::Mat field(retimg.size(), CV_32FC1);

    // Base field: vertical gradient.
    // Note: row 0 of the tile is the bottom of the picture.
    double const gtop = params.get<double>(PARAM_GRAD_TOP);
    double const gbottom = params.get<double>(PARAM_GRAD_BOTTOM);
    double const gcurve = params.get<double>(PARAM_GRAD_CURVE);
    for (int y = 0; y < field.rows; ++y) {
      double const t = (field.rows > 1)
                           ? static_cast<double>(y) / (field.rows - 1)
                           : 0.5;
      double const g = gbottom + (gtop - gbottom) * std::pow(t, gcurve);
      float* row = field.ptr<float>(y);
      for (int x = 0; x < field.cols; ++x) row[x] = static_cast<float>(g);
    }

    if (mode == 1) {
      double const depths[PORT_COUNT] = {
          params.get<double>(PARAM_DEPTH1), params.get<double>(PARAM_DEPTH2),
          params.get<double>(PARAM_DEPTH3), params.get<double>(PARAM_DEPTH4),
          params.get<double>(PARAM_DEPTH5)};
      // composite back-to-front so the front-most opaque layer wins
      for (int k = static_cast<int>(connected.size()) - 1; k >= 0; --k) {
        int const i = connected[k];
        composite_depth(args.get(i), args.offset(i),
                        static_cast<float>(depths[i]), field);
      }
    } else if (mode == 3) {
      cv::Mat const& src = args.get(connected[0]);
      log_line("compute: AI out=%dx%d img=%dx%d off=(%.0f,%.0f)",
               retimg.cols, retimg.rows, src.cols, src.rows,
               args.offset(connected[0]).x, args.offset(connected[0]).y);
      cv::Mat ai = AiEngine::instance().infer(
          src, params.get<int>(PARAM_AI_SIZE));
      if (!ai.empty()) {
        composite_field(src, args.offset(connected[0]), ai, field);
      } else {
        // AI unavailable: fall back to the single-image gradient.
        double const w = params.get<double>(PARAM_LUM_WEIGHT);
        apply_single(src, args.offset(connected[0]),
                     static_cast<float>(w), field);
      }
    } else {
      double const w = params.get<double>(PARAM_LUM_WEIGHT);
      apply_single(args.get(connected[0]), args.offset(connected[0]),
                   static_cast<float>(w), field);
    }

    if (params.get<bool>(PARAM_INVERT)) {
      field = 1.0f - field;
    }

    int const r = params.get<int>(PARAM_SMOOTH);
    if (r > 0) {
      cv::GaussianBlur(field, field, cv::Size(2 * r + 1, 2 * r + 1), 0);
    }

    log_line("compute: exit");
    write_out(field, retimg);
    return 0;
  } catch (cv::Exception const& e) {
    DEBUG_PRINT(e.what());
  }

 private:
  static void composite_depth(cv::Mat const& img, cv::Point2d offset,
                              float depth, cv::Mat& field) {
    if (img.type() == CV_8UC4) {
      composite_depth_t<cv::Vec4b>(img, offset, depth, field);
    } else {
      composite_depth_t<cv::Vec4w>(img, offset, depth, field);
    }
  }

  template <typename Vec4T>
  static void composite_depth_t(cv::Mat const& img, cv::Point2d offset,
                                float depth, cv::Mat& field) {
    using T = typename Vec4T::value_type;
    double const maxv = std::numeric_limits<T>::max();
    int const ox = static_cast<int>(std::lround(offset.x));
    int const oy = static_cast<int>(std::lround(offset.y));
    for (int sy = 0; sy < img.rows; ++sy) {
      int const dy = oy + sy;
      if (dy < 0 || dy >= field.rows) continue;
      Vec4T const* src = img.ptr<Vec4T>(sy);
      float* dst = field.ptr<float>(dy);
      for (int sx = 0; sx < img.cols; ++sx) {
        int const dx = ox + sx;
        if (dx < 0 || dx >= field.cols) continue;
        double const a = src[sx][3] / maxv;
        if (a <= 0.0) continue;
        dst[dx] = static_cast<float>(depth * a + dst[dx] * (1.0 - a));
      }
    }
  }

  // Composite a per-pixel depth field (at model resolution) over the
  // base field, through the source image's alpha.
  static void composite_field(cv::Mat const& img, cv::Point2d offset,
                              cv::Mat const& src_field, cv::Mat& field) {
    cv::Mat scaled;
    cv::resize(src_field, scaled, img.size(), 0, 0, cv::INTER_LINEAR);
    if (img.type() == CV_8UC4) {
      composite_field_t<cv::Vec4b>(img, offset, scaled, field);
    } else {
      composite_field_t<cv::Vec4w>(img, offset, scaled, field);
    }
  }

  template <typename Vec4T>
  static void composite_field_t(cv::Mat const& img, cv::Point2d offset,
                                cv::Mat const& src_field, cv::Mat& field) {
    using T = typename Vec4T::value_type;
    double const maxv = std::numeric_limits<T>::max();
    int const ox = static_cast<int>(std::lround(offset.x));
    int const oy = static_cast<int>(std::lround(offset.y));
    for (int sy = 0; sy < img.rows; ++sy) {
      int const dy = oy + sy;
      if (dy < 0 || dy >= field.rows) continue;
      Vec4T const* src = img.ptr<Vec4T>(sy);
      float const* frow = src_field.ptr<float>(sy);
      float* dst = field.ptr<float>(dy);
      for (int sx = 0; sx < img.cols; ++sx) {
        int const dx = ox + sx;
        if (dx < 0 || dx >= field.cols) continue;
        double const a = src[sx][3] / maxv;
        if (a <= 0.0) continue;
        double const depth = frow[sx];
        dst[dx] = static_cast<float>(depth * a + dst[dx] * (1.0 - a));
      }
    }
  }

  static void apply_single(cv::Mat const& img, cv::Point2d offset, float w,
                           cv::Mat& field) {
    if (img.type() == CV_8UC4) {
      apply_single_t<cv::Vec4b>(img, offset, w, field);
    } else {
      apply_single_t<cv::Vec4w>(img, offset, w, field);
    }
  }

  template <typename Vec4T>
  static void apply_single_t(cv::Mat const& img, cv::Point2d offset, float w,
                             cv::Mat& field) {
    using T = typename Vec4T::value_type;
    double const maxv = std::numeric_limits<T>::max();
    int const ox = static_cast<int>(std::lround(offset.x));
    int const oy = static_cast<int>(std::lround(offset.y));
    for (int sy = 0; sy < img.rows; ++sy) {
      int const dy = oy + sy;
      if (dy < 0 || dy >= field.rows) continue;
      Vec4T const* src = img.ptr<Vec4T>(sy);
      float* dst = field.ptr<float>(dy);
      for (int sx = 0; sx < img.cols; ++sx) {
        int const dx = ox + sx;
        if (dx < 0 || dx >= field.cols) continue;
        double const a = src[sx][3] / maxv;
        if (a <= 0.0) continue;
        // colors are premultiplied; unpremultiply for luminance
        double const r = (src[sx][2] / maxv) / a;
        double const g = (src[sx][1] / maxv) / a;
        double const b = (src[sx][0] / maxv) / a;
        double const lum = 0.299 * r + 0.587 * g + 0.114 * b;
        double d = dst[dx] + w * (lum - 0.5);
        d = std::min(1.0, std::max(0.0, d));
        dst[dx] = static_cast<float>(d * a + dst[dx] * (1.0 - a));
      }
    }
  }

  static void write_out(cv::Mat const& field, cv::Mat& retimg) {
    if (retimg.type() == CV_8UC4) {
      write_out_t<cv::Vec4b>(field, retimg);
    } else {
      write_out_t<cv::Vec4w>(field, retimg);
    }
  }

  template <typename Vec4T>
  static void write_out_t(cv::Mat const& field, cv::Mat& retimg) {
    using T = typename Vec4T::value_type;
    double const maxv = std::numeric_limits<T>::max();
    for (int y = 0; y < retimg.rows; ++y) {
      float const* src = field.ptr<float>(y);
      Vec4T* dst = retimg.ptr<Vec4T>(y);
      for (int x = 0; x < retimg.cols; ++x) {
        T const v = cv::saturate_cast<T>(src[x] * maxv);
        dst[x] = Vec4T(v, v, v, static_cast<T>(maxv));
      }
    }
  }
};

namespace tnzu {
PluginInfo const* plugin_info() {
  static std::string const url = help_url();
  log_line("help url: %s", url.c_str());
  static PluginInfo const info(TNZU_PP_STR(PLUGIN_NAME),    // name
                               TNZU_PP_STR(PLUGIN_VENDOR),  // vendor
                               "Depth map for still images: layers / gradient / AI",  // note
                               url);                        // helpurl
  return &info;
}

Fx* make_fx() { return new MyFx(); }
}
