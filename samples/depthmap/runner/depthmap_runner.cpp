// depthmap_runner.exe
#define NOMINMAX
// Helper process for the OpenCV_DepthMap plugin's AI mode. Runs
// Depth Anything V2 (Small) through ONNX Runtime in its own
// process so a failure or hang here can never freeze OpenToonz.
//
// Usage:
//   depthmap_runner.exe <input.bgra> <width> <height> <ai_size>
//                       <output.f32>
// Input: raw premultiplied BGRA, 8-bit, row 0 = bottom of picture
// (OpenToonz tile orientation).
// Output: int32 width, int32 height, then float32 depth field
// (0 = near, 1 = far) in the same tile orientation.
// The runtime DLLs and the model are loaded from this exe's own
// folder.
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "onnxruntime_c_api.h"

namespace {

std::wstring exe_dir() {
  wchar_t path[MAX_PATH];
  DWORD const n = GetModuleFileNameW(nullptr, path, MAX_PATH);
  if (n == 0 || n >= MAX_PATH) return L"";
  std::wstring p(path, n);
  std::size_t const pos = p.find_last_of(L"\\/");
  return (pos == std::wstring::npos) ? L"" : p.substr(0, pos + 1);
}

long long ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now() - t0)
      .count();
}

}  // namespace

int wmain(int argc, wchar_t** argv) {
  using namespace std::chrono;
  auto const t_all = steady_clock::now();
  if (argc != 6) {
    std::fprintf(stderr, "usage: depthmap_runner in.bgra w h ai_size out.f32\n");
    return 2;
  }
  wchar_t const* in_path = argv[1];
  int const w = _wtoi(argv[2]);
  int const h = _wtoi(argv[3]);
  int const ai_size = _wtoi(argv[4]);
  wchar_t const* out_path = argv[5];
  if (w <= 0 || h <= 0 || ai_size <= 0) return 2;

  // ---- read input ----
  FILE* f = _wfopen(in_path, L"rb");
  if (!f) return 3;
  std::vector<unsigned char> img(static_cast<std::size_t>(w) * h * 4);
  bool const read_ok =
      std::fread(img.data(), 1, img.size(), f) == img.size();
  std::fclose(f);
  if (!read_ok) return 3;

  // ---- model input size: shorter side = ai_size, multiples of 14 ----
  double const scale =
      static_cast<double>(ai_size) / std::min(w, h);
  int const nw =
      std::max(14, static_cast<int>(std::lround(w * scale / 14.0)) * 14);
  int const nh =
      std::max(14, static_cast<int>(std::lround(h * scale / 14.0)) * 14);

  // ---- preprocess: bilinear resize (premultiplied BGRA), vertical
  // flip, unpremultiply, ImageNet normalize, NCHW ----
  std::vector<float> blob(static_cast<std::size_t>(3) * nh * nw);
  {
    double const mean[3] = {0.485, 0.456, 0.406};
    double const stdv[3] = {0.229, 0.224, 0.225};
    for (int y = 0; y < nh; ++y) {
      // Model row 0 is the picture top; tile row 0 is the bottom.
      int const ty = nh - 1 - y;
      double const fy = (ty + 0.5) * (static_cast<double>(h) / nh) - 0.5;
      int const y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, h - 1);
      int const y1 = std::min(y0 + 1, h - 1);
      double const wy = std::clamp(fy - y0, 0.0, 1.0);
      for (int x = 0; x < nw; ++x) {
        double const fx = (x + 0.5) * (static_cast<double>(w) / nw) - 0.5;
        int const x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, w - 1);
        int const x1 = std::min(x0 + 1, w - 1);
        double const wx = std::clamp(fx - x0, 0.0, 1.0);
        double px[4] = {0.0, 0.0, 0.0, 0.0};  // B, G, R, A premultiplied
        int const xs[2] = {x0, x1};
        int const ys[2] = {y0, y1};
        double const wgt[2][2] = {
            {(1.0 - wx) * (1.0 - wy), wx * (1.0 - wy)},
            {(1.0 - wx) * wy, wx * wy}};
        for (int j = 0; j < 2; ++j) {
          for (int i = 0; i < 2; ++i) {
            unsigned char const* s =
                &img[(static_cast<std::size_t>(ys[j]) * w + xs[i]) * 4];
            for (int c = 0; c < 4; ++c) px[c] += wgt[j][i] * s[c];
          }
        }
        double const a = px[3] / 255.0;
        double rgb[3] = {0.0, 0.0, 0.0};  // straight R, G, B
        if (a > 0.0) {
          rgb[0] = std::min(1.0, (px[2] / 255.0) / a);
          rgb[1] = std::min(1.0, (px[1] / 255.0) / a);
          rgb[2] = std::min(1.0, (px[0] / 255.0) / a);
        }
        for (int c = 0; c < 3; ++c) {
          blob[(static_cast<std::size_t>(c) * nh + y) * nw + x] =
              static_cast<float>((rgb[c] - mean[c]) / stdv[c]);
        }
      }
    }
  }

  // ---- ONNX Runtime (from this exe's folder) ----
  _putenv_s("ORT_DISABLE_TELEMETRY", "1");
  std::wstring const dir = exe_dir();
  if (dir.empty()) return 4;
  HMODULE dll = LoadLibraryExW((dir + L"onnxruntime.dll").c_str(), nullptr,
                               LOAD_WITH_ALTERED_SEARCH_PATH);
  if (!dll) return 4;
  auto get_base = reinterpret_cast<OrtApiBase const* (*)()>(
      GetProcAddress(dll, "OrtGetApiBase"));
  if (!get_base) return 4;
  OrtApi const* api = get_base()->GetApi(ORT_API_VERSION);
  if (!api) return 4;

  auto fail = [&](OrtStatus* st, int code) {
    if (st) {
      std::fprintf(stderr, "ort error: %s\n", api->GetErrorMessage(st));
      api->ReleaseStatus(st);
    }
    return code;
  };

  OrtEnv* env = nullptr;
  if (OrtStatus* st =
          api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "depthmap_runner", &env))
    return fail(st, 5);
  OrtSessionOptions* opt = nullptr;
  api->CreateSessionOptions(&opt);
  api->SetSessionGraphOptimizationLevel(opt, ORT_ENABLE_ALL);

  OrtSession* session = nullptr;
  {
    std::wstring const model = dir + L"depth_anything_v2_small.onnx";
    auto const t = steady_clock::now();
    if (OrtStatus* st = api->CreateSession(env, model.c_str(), opt, &session))
      return fail(st, 5);
    std::printf("session: %lld ms\n", ms_since(t));
  }

  OrtAllocator* allocator = nullptr;
  api->GetAllocatorWithDefaultOptions(&allocator);
  char* name_buf = nullptr;
  api->SessionGetInputName(session, 0, allocator, &name_buf);
  std::string const input_name = name_buf ? name_buf : "";
  allocator->Free(allocator, name_buf);
  name_buf = nullptr;
  api->SessionGetOutputName(session, 0, allocator, &name_buf);
  std::string const output_name = name_buf ? name_buf : "";
  allocator->Free(allocator, name_buf);
  if (input_name.empty() || output_name.empty()) return 5;

  OrtMemoryInfo* mem = nullptr;
  api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem);
  int64_t const shape[4] = {1, 3, nh, nw};
  OrtValue* in_tensor = nullptr;
  if (OrtStatus* st = api->CreateTensorWithDataAsOrtValue(
          mem, blob.data(), blob.size() * sizeof(float), shape, 4,
          ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in_tensor)) {
    api->ReleaseMemoryInfo(mem);
    return fail(st, 6);
  }
  api->ReleaseMemoryInfo(mem);

  char const* in_names[1] = {input_name.c_str()};
  char const* out_names[1] = {output_name.c_str()};
  OrtValue* out_tensor = nullptr;
  {
    auto const t = steady_clock::now();
    OrtStatus* st = api->Run(session, nullptr, in_names,
                             const_cast<OrtValue const**>(&in_tensor), 1,
                             out_names, 1, &out_tensor);
    api->ReleaseValue(in_tensor);
    if (st) return fail(st, 6);
    std::printf("run: %lld ms\n", ms_since(t));
  }

  float* data = nullptr;
  api->GetTensorMutableData(out_tensor,
                            reinterpret_cast<void**>(&data));
  OrtTensorTypeAndShapeInfo* info = nullptr;
  api->GetTensorTypeAndShape(out_tensor, &info);
  std::size_t count = 0;
  api->GetTensorShapeElementCount(info, &count);
  std::size_t ndim = 0;
  api->GetDimensionsCount(info, &ndim);
  std::vector<int64_t> dims(ndim, 0);
  if (ndim) api->GetDimensions(info, dims.data(), ndim);
  api->ReleaseTensorTypeAndShapeInfo(info);
  if (!data || count == 0) return 6;

  int const ow = static_cast<int>(ndim >= 2 ? dims[ndim - 1] : count);
  int const oh = static_cast<int>(count / ow);

  // Inverse depth -> far field (bright = far), normalized 0..1.
  double mn = data[0], mx = data[0];
  for (std::size_t i = 1; i < count; ++i) {
    mn = std::min(mn, static_cast<double>(data[i]));
    mx = std::max(mx, static_cast<double>(data[i]));
  }
  std::vector<float> field(static_cast<std::size_t>(ow) * oh);
  for (int ty = 0; ty < oh; ++ty) {
    int const my = oh - 1 - ty;  // back to tile orientation
    for (int x = 0; x < ow; ++x) {
      double const v = data[static_cast<std::size_t>(my) * ow + x];
      field[static_cast<std::size_t>(ty) * ow + x] =
          (mx > mn) ? static_cast<float>((mx - v) / (mx - mn)) : 0.5f;
    }
  }
  api->ReleaseValue(out_tensor);

  // ---- write output ----
  f = _wfopen(out_path, L"wb");
  if (!f) return 7;
  int const dims_out[2] = {ow, oh};
  std::fwrite(dims_out, sizeof(int), 2, f);
  std::fwrite(field.data(), sizeof(float), field.size(), f);
  std::fclose(f);
  std::printf("all: %lld ms\n", ms_since(t_all));
  return 0;
}
