// depthmap_movie_runner.exe
#define NOMINMAX
// Helper process for the DepthMap_movie plugin. Runs Video Depth
// Anything (Small, ONNX export split into an encoder and a
// temporal head) in its own process so a failure or hang here can
// never freeze OpenToonz.
//
//   depthmap_movie_runner.exe <input.bgra> <width> <height>
//                             <use_history> <output.f32>
//
// Input: raw premultiplied BGRA, 8-bit, row 0 = bottom of picture
// (OpenToonz tile orientation), one video frame per call.
// Output: int32 width, int32 height, then float32 depth field
// (0 = near, 1 = far) in the same tile orientation.
//
// How it works: the model only accepts a fixed 910x518 frame and
// a window of 32 frames. Each call encodes just the new frame
// (ViT encoder), appends its features to a rolling history kept
// in depthmap_movie_state.bin next to this exe, then runs the
// temporal head over the whole window and returns the depth of
// the newest frame. The window depth range (min/max over all 32
// outputs) is used for normalization, which keeps the scale
// stable across frames. A large change from the previous frame
// (scene cut) resets the history. With use_history = 0 the
// history is ignored and every frame starts fresh.
// The runtime DLLs and the models (vda_encoder.onnx,
// vda_head.onnx) are loaded from this exe's own folder.
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "onnxruntime_c_api.h"

namespace {

constexpr int kModelW = 910;
constexpr int kModelH = 518;
constexpr int kTokens = 2405;  // (910/14) * (518/14) = 65 * 37
constexpr int kChannels = 384;
constexpr int kFeats = 4;
constexpr int kWindow = 32;
constexpr std::size_t kFeatElems =
    static_cast<std::size_t>(kTokens) * kChannels;  // per feat
constexpr std::size_t kSlotBytes =
    kFeats * kFeatElems * sizeof(std::uint16_t);  // fp16 features
constexpr long long kHeaderBytes = 4096;
constexpr int kThumbW = 64;
constexpr int kThumbH = 36;
constexpr std::size_t kThumbBytes = kThumbW * kThumbH;
constexpr double kSceneCutThreshold = 0.15;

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

// IEEE 754 half <-> float (standard bit-level conversion).
float half_to_float(std::uint16_t h) {
  std::uint32_t const sign = (h & 0x8000u) << 16;
  std::uint32_t const exp = (h >> 10) & 0x1fu;
  std::uint32_t const frac = h & 0x3ffu;
  std::uint32_t bits;
  if (exp == 0) {
    if (frac == 0) {
      bits = sign;
    } else {
      // subnormal half -> normalized float
      std::uint32_t f = frac;
      int e = -14;
      while ((f & 0x400u) == 0) {
        f <<= 1;
        --e;
      }
      f &= 0x3ffu;
      bits = sign | (static_cast<std::uint32_t>(e + 127) << 23) |
             (f << 13);
    }
  } else if (exp == 31) {
    bits = sign | (255u << 23) | (frac << 13);
  } else {
    bits = sign | ((exp - 15 + 127) << 23) | (frac << 13);
  }
  float out;
  std::memcpy(&out, &bits, 4);
  return out;
}

std::uint16_t float_to_half(float v) {
  std::uint32_t bits;
  std::memcpy(&bits, &v, 4);
  std::uint32_t const sign = (bits >> 16) & 0x8000u;
  int const exp = static_cast<int>((bits >> 23) & 0xffu) - 127;
  std::uint32_t const frac = bits & 0x7fffffu;
  if (exp >= 16) return static_cast<std::uint16_t>(sign | 0x7c00u);
  if (exp >= -14) {
    std::uint32_t const hfrac = frac >> 13;
    // round to nearest even
    std::uint32_t const rem = frac & 0x1fffu;
    std::uint32_t hf = hfrac + (rem > 0x1000u || (rem == 0x1000u && (hfrac & 1u)) ? 1u : 0u);
    if (hf == 0x400u) {  // mantissa overflow -> next exponent
      return static_cast<std::uint16_t>(sign | ((exp + 16) << 10));
    }
    return static_cast<std::uint16_t>(sign | ((exp + 15) << 10) | hf);
  }
  if (exp >= -24) {
    int const shift = -exp - 14 + 13;
    std::uint32_t const m = frac | 0x800000u;
    std::uint32_t hf = m >> shift;
    std::uint32_t const rem = m & ((1u << shift) - 1u);
    std::uint32_t const half_way = 1u << (shift - 1);
    if (rem > half_way || (rem == half_way && (hf & 1u))) ++hf;
    return static_cast<std::uint16_t>(sign | hf);
  }
  return static_cast<std::uint16_t>(sign);
}

}  // namespace

int wmain(int argc, wchar_t** argv) {
  using namespace std::chrono;
  auto const t_all = steady_clock::now();
  if (argc != 6 && argc != 7) {
    std::fprintf(stderr,
                 "usage: depthmap_movie_runner in.bgra w h "
                 "use_history out.f32 [lock_scale]\n");
    return 2;
  }
  wchar_t const* in_path = argv[1];
  int const w = _wtoi(argv[2]);
  int const h = _wtoi(argv[3]);
  int const use_history = _wtoi(argv[4]);
  wchar_t const* out_path = argv[5];
  int const lock_scale = (argc == 7) ? _wtoi(argv[6]) : 0;
  if (w <= 0 || h <= 0) return 2;

  // ---- read input ----
  FILE* f = _wfopen(in_path, L"rb");
  if (!f) return 3;
  std::vector<unsigned char> img(static_cast<std::size_t>(w) * h * 4);
  bool const read_ok =
      std::fread(img.data(), 1, img.size(), f) == img.size();
  std::fclose(f);
  if (!read_ok) return 3;

  // ---- thumbnail of this frame (for scene-cut detection) ----
  std::vector<unsigned char> thumb(kThumbBytes);
  for (int ty = 0; ty < kThumbH; ++ty) {
    int const sy = std::min(h - 1, (ty * h) / kThumbH);
    for (int tx = 0; tx < kThumbW; ++tx) {
      int const sx = std::min(w - 1, (tx * w) / kThumbW);
      unsigned char const* s =
          &img[(static_cast<std::size_t>(sy) * w + sx) * 4];
      thumb[static_cast<std::size_t>(ty) * kThumbW + tx] =
          static_cast<unsigned char>((static_cast<int>(s[0]) + s[1] +
                                      s[2]) /
                                     3);
    }
  }

  // ---- preprocess: bilinear resize to 910x518 (premultiplied
  // BGRA), vertical flip, unpremultiply, ImageNet normalize ----
  std::vector<float> blob(static_cast<std::size_t>(3) * kModelH * kModelW);
  {
    double const mean[3] = {0.485, 0.456, 0.406};
    double const stdv[3] = {0.229, 0.224, 0.225};
    for (int y = 0; y < kModelH; ++y) {
      int const ty = kModelH - 1 - y;
      double const fy = (ty + 0.5) * (static_cast<double>(h) / kModelH) - 0.5;
      int const y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, h - 1);
      int const y1 = std::min(y0 + 1, h - 1);
      double const wy = std::clamp(fy - y0, 0.0, 1.0);
      for (int x = 0; x < kModelW; ++x) {
        double const fx = (x + 0.5) * (static_cast<double>(w) / kModelW) - 0.5;
        int const x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, w - 1);
        int const x1 = std::min(x0 + 1, w - 1);
        double const wx = std::clamp(fx - x0, 0.0, 1.0);
        double px[4] = {0.0, 0.0, 0.0, 0.0};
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
        double rgb[3] = {0.0, 0.0, 0.0};
        if (a > 0.0) {
          rgb[0] = std::min(1.0, (px[2] / 255.0) / a);
          rgb[1] = std::min(1.0, (px[1] / 255.0) / a);
          rgb[2] = std::min(1.0, (px[0] / 255.0) / a);
        }
        for (int c = 0; c < 3; ++c) {
          blob[(static_cast<std::size_t>(c) * kModelH + y) * kModelW + x] =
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
  if (OrtStatus* st = api->CreateEnv(ORT_LOGGING_LEVEL_WARNING,
                                     "depthmap_movie_runner", &env))
    return fail(st, 5);
  OrtSessionOptions* opt = nullptr;
  api->CreateSessionOptions(&opt);
  api->SetSessionGraphOptimizationLevel(opt, ORT_ENABLE_ALL);

  OrtSession* enc = nullptr;
  OrtSession* head = nullptr;
  {
    auto const t = steady_clock::now();
    if (OrtStatus* st = api->CreateSession(
            env, (dir + L"vda_encoder.onnx").c_str(), opt, &enc))
      return fail(st, 5);
    if (OrtStatus* st = api->CreateSession(
            env, (dir + L"vda_head.onnx").c_str(), opt, &head))
      return fail(st, 5);
    std::printf("sessions: %lld ms\n", ms_since(t));
  }

  OrtAllocator* allocator = nullptr;
  api->GetAllocatorWithDefaultOptions(&allocator);
  auto get_name = [&](OrtSession* s, bool input, std::size_t idx) {
    char* buf = nullptr;
    if (input) {
      api->SessionGetInputName(s, idx, allocator, &buf);
    } else {
      api->SessionGetOutputName(s, idx, allocator, &buf);
    }
    std::string name = buf ? buf : "";
    if (buf) allocator->Free(allocator, buf);
    return name;
  };
  std::size_t n_in = 0, n_out = 0;
  api->SessionGetInputCount(enc, &n_in);
  api->SessionGetOutputCount(enc, &n_out);
  if (n_in != 1 || n_out != static_cast<std::size_t>(kFeats)) return 5;
  std::string const enc_in = get_name(enc, true, 0);
  std::vector<std::string> enc_out_names;
  for (int k = 0; k < kFeats; ++k)
    enc_out_names.push_back(get_name(enc, false, k));
  api->SessionGetInputCount(head, &n_in);
  api->SessionGetOutputCount(head, &n_out);
  if (n_in != static_cast<std::size_t>(kFeats) || n_out != 1) return 5;
  std::vector<std::string> head_in_names;
  for (int k = 0; k < kFeats; ++k)
    head_in_names.push_back(get_name(head, true, k));
  std::string const head_out = get_name(head, false, 0);

  OrtMemoryInfo* mem = nullptr;
  api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem);

  // ---- encode the new frame ----
  std::vector<std::vector<float>> feats(kFeats);
  {
    int64_t const shape[4] = {1, 3, kModelH, kModelW};
    OrtValue* in_tensor = nullptr;
    if (OrtStatus* st = api->CreateTensorWithDataAsOrtValue(
            mem, blob.data(), blob.size() * sizeof(float), shape, 4,
            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in_tensor)) {
      api->ReleaseMemoryInfo(mem);
      return fail(st, 6);
    }
    char const* in_names[1] = {enc_in.c_str()};
    char const* out_names[kFeats];
    for (int k = 0; k < kFeats; ++k) out_names[k] = enc_out_names[k].c_str();
    OrtValue* outs[kFeats] = {};
    auto const t = steady_clock::now();
    OrtStatus* st = api->Run(enc, nullptr, in_names,
                             const_cast<OrtValue const**>(&in_tensor), 1,
                             out_names, kFeats, outs);
    api->ReleaseValue(in_tensor);
    if (st) {
      api->ReleaseMemoryInfo(mem);
      return fail(st, 6);
    }
    std::printf("encode: %lld ms\n", ms_since(t));
    for (int k = 0; k < kFeats; ++k) {
      OrtTensorTypeAndShapeInfo* info = nullptr;
      api->GetTensorTypeAndShape(outs[k], &info);
      ONNXTensorElementDataType etype;
      api->GetTensorElementType(info, &etype);
      std::size_t count = 0;
      api->GetTensorShapeElementCount(info, &count);
      api->ReleaseTensorTypeAndShapeInfo(info);
      if (count != kFeatElems) return 6;
      void* raw = nullptr;
      api->GetTensorMutableData(outs[k], &raw);
      feats[k].resize(kFeatElems);
      if (etype == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        std::memcpy(feats[k].data(), raw, kFeatElems * sizeof(float));
      } else if (etype == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
        auto const* src = static_cast<std::uint16_t const*>(raw);
        for (std::size_t i = 0; i < kFeatElems; ++i)
          feats[k][i] = half_to_float(src[i]);
      } else {
        return 6;
      }
      api->ReleaseValue(outs[k]);
    }
  }
  blob.clear();
  blob.shrink_to_fit();

  // ---- state: rolling feature history on disk ----
  std::wstring const state_path = dir + L"depthmap_movie_state.bin";
  FILE* sf = _wfopen(state_path.c_str(), L"rb+");
  if (!sf) sf = _wfopen(state_path.c_str(), L"wb+");
  if (!sf) return 8;

  int stored = 0;   // frames in history (before this one)
  int head_idx = 0; // oldest slot when the ring is full
  bool state_ok = false;
  // Scale anchors, persisted in the state header (v2, offsets
  // 2320..2343, right after the scene-cut thumbnail).
  double anchor_smin = 0.0, anchor_smax = 0.0;  // smoothed range
  int anchors_init = 0;
  double anchor_lmin = 0.0, anchor_lmax = 0.0;  // locked range
  int anchors_locked = 0;
  {
    _fseeki64(sf, 0, SEEK_END);
    long long const fsize = _ftelli64(sf);
    _fseeki64(sf, 0, SEEK_SET);
    std::vector<unsigned char> hdr(kHeaderBytes, 0);
    if (fsize >= kHeaderBytes &&
        std::fread(hdr.data(), 1, kHeaderBytes, sf) ==
            static_cast<std::size_t>(kHeaderBytes) &&
        std::memcmp(hdr.data(), "VDA1", 4) == 0) {
      int ver = 0, cnt = 0, hed = 0;
      std::memcpy(&ver, hdr.data() + 4, 4);
      std::memcpy(&cnt, hdr.data() + 8, 4);
      std::memcpy(&hed, hdr.data() + 12, 4);
      long long const need =
          kHeaderBytes + static_cast<long long>(cnt) *
                             static_cast<long long>(kSlotBytes);
      if (ver == 2 && cnt >= 0 && cnt <= kWindow && hed >= 0 &&
          hed < kWindow && fsize >= need) {
        state_ok = true;
        stored = cnt;
        head_idx = hed;
        float fsmin = 0, fsmax = 0, flmin = 0, flmax = 0;
        std::memcpy(&fsmin, hdr.data() + 2320, 4);
        std::memcpy(&fsmax, hdr.data() + 2324, 4);
        std::memcpy(&anchors_init, hdr.data() + 2328, 4);
        std::memcpy(&flmin, hdr.data() + 2332, 4);
        std::memcpy(&flmax, hdr.data() + 2336, 4);
        std::memcpy(&anchors_locked, hdr.data() + 2340, 4);
        anchor_smin = fsmin;
        anchor_smax = fsmax;
        anchor_lmin = flmin;
        anchor_lmax = flmax;
        if (anchors_init != 0 && anchors_init != 1) anchors_init = 0;
        if (anchors_locked != 0 && anchors_locked != 1)
          anchors_locked = 0;
        if (use_history && stored > 0) {
          // scene-cut check against the previous frame
          double diff = 0.0;
          for (std::size_t i = 0; i < kThumbBytes; ++i)
            diff += std::abs(static_cast<int>(thumb[i]) -
                             static_cast<int>(hdr[16 + i]));
          diff /= static_cast<double>(kThumbBytes) * 255.0;
          if (diff > kSceneCutThreshold) {
            std::printf("state: scene cut (diff %.3f), reset\n", diff);
            stored = 0;
            head_idx = 0;
            anchors_init = 0;
            anchors_locked = 0;
          }
        }
      }
    }
    if (!use_history) {
      stored = 0;
      head_idx = 0;
      anchors_init = 0;
      anchors_locked = 0;
    }
  }

  // ---- append this frame's features ----
  int const slot = (stored < kWindow) ? stored : head_idx;
  {
    std::vector<std::uint16_t> tmp(kFeatElems);
    for (int k = 0; k < kFeats; ++k) {
      for (std::size_t i = 0; i < kFeatElems; ++i)
        tmp[i] = float_to_half(feats[k][i]);
      long long const off = kHeaderBytes +
          static_cast<long long>(slot) * kSlotBytes +
          static_cast<long long>(k) * kFeatElems *
              static_cast<long long>(sizeof(std::uint16_t));
      _fseeki64(sf, off, SEEK_SET);
      if (std::fwrite(tmp.data(), sizeof(std::uint16_t), kFeatElems,
                      sf) != kFeatElems) {
        std::fclose(sf);
        return 8;
      }
    }
  }
  feats.clear();
  int const count = std::min(stored + 1, kWindow);
  int const new_head =
      (stored < kWindow) ? 0 : (head_idx + 1) % kWindow;
  {
    std::vector<unsigned char> hdr(kHeaderBytes, 0);
    std::memcpy(hdr.data(), "VDA1", 4);
    int const ver = 2;
    std::memcpy(hdr.data() + 4, &ver, 4);
    std::memcpy(hdr.data() + 8, &count, 4);
    std::memcpy(hdr.data() + 12, &new_head, 4);
    std::memcpy(hdr.data() + 16, thumb.data(), kThumbBytes);
    float const fsmin0 = static_cast<float>(anchor_smin);
    float const fsmax0 = static_cast<float>(anchor_smax);
    float const flmin0 = static_cast<float>(anchor_lmin);
    float const flmax0 = static_cast<float>(anchor_lmax);
    std::memcpy(hdr.data() + 2320, &fsmin0, 4);
    std::memcpy(hdr.data() + 2324, &fsmax0, 4);
    std::memcpy(hdr.data() + 2328, &anchors_init, 4);
    std::memcpy(hdr.data() + 2332, &flmin0, 4);
    std::memcpy(hdr.data() + 2336, &flmax0, 4);
    std::memcpy(hdr.data() + 2340, &anchors_locked, 4);
    _fseeki64(sf, 0, SEEK_SET);
    std::fwrite(hdr.data(), 1, kHeaderBytes, sf);
    std::fflush(sf);
  }
  std::printf("state: %d frames stored (slot %d)\n", count, slot);

  // chronological slot for logical index j (0 = oldest)
  auto chrono_slot = [&](int j) {
    if (count < kWindow) return j;
    return (new_head + j) % kWindow;
  };

  // ---- assemble the 32-frame window and run the temporal head ----
  std::vector<float> depth_all;
  {
    std::vector<std::vector<float>> win(kFeats);
    std::vector<std::uint16_t> tmp(kFeatElems);
    for (int k = 0; k < kFeats; ++k) {
      win[k].resize(static_cast<std::size_t>(kWindow) * kFeatElems);
      for (int i = 0; i < kWindow; ++i) {
        int j = i - (kWindow - count);
        if (j < 0) j = 0;  // pad the front with the oldest frame
        int const s = chrono_slot(j);
        long long const off = kHeaderBytes +
            static_cast<long long>(s) * kSlotBytes +
            static_cast<long long>(k) * kFeatElems *
                static_cast<long long>(sizeof(std::uint16_t));
        _fseeki64(sf, off, SEEK_SET);
        if (std::fread(tmp.data(), sizeof(std::uint16_t), kFeatElems,
                       sf) != kFeatElems) {
          std::fclose(sf);
          return 8;
        }
        float* dst = win[k].data() +
                     static_cast<std::size_t>(i) * kFeatElems;
        for (std::size_t e = 0; e < kFeatElems; ++e)
          dst[e] = half_to_float(tmp[e]);
      }
    }
    std::fclose(sf);
    sf = nullptr;

    OrtValue* in_tensors[kFeats] = {};
    int64_t const shape[3] = {kWindow, kTokens, kChannels};
    for (int k = 0; k < kFeats; ++k) {
      if (OrtStatus* st = api->CreateTensorWithDataAsOrtValue(
              mem, win[k].data(),
              win[k].size() * sizeof(float), shape, 3,
              ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in_tensors[k])) {
        api->ReleaseMemoryInfo(mem);
        return fail(st, 6);
      }
    }
    char const* in_names[kFeats];
    for (int k = 0; k < kFeats; ++k) in_names[k] = head_in_names[k].c_str();
    char const* out_names[1] = {head_out.c_str()};
    OrtValue* out_tensor = nullptr;
    auto const t = steady_clock::now();
    OrtStatus* st = api->Run(head, nullptr, in_names,
                             const_cast<OrtValue const**>(in_tensors),
                             kFeats, out_names, 1, &out_tensor);
    for (int k = 0; k < kFeats; ++k) api->ReleaseValue(in_tensors[k]);
    if (st) {
      api->ReleaseMemoryInfo(mem);
      return fail(st, 6);
    }
    std::printf("head: %lld ms\n", ms_since(t));

    OrtTensorTypeAndShapeInfo* info = nullptr;
    api->GetTensorTypeAndShape(out_tensor, &info);
    ONNXTensorElementDataType etype;
    api->GetTensorElementType(info, &etype);
    std::size_t total = 0;
    api->GetTensorShapeElementCount(info, &total);
    api->ReleaseTensorTypeAndShapeInfo(info);
    std::size_t const expect =
        static_cast<std::size_t>(kWindow) * kModelH * kModelW;
    if (total != expect) {
      std::fprintf(stderr, "head output size %zu, expected %zu\n",
                   total, expect);
      return 6;
    }
    void* raw = nullptr;
    api->GetTensorMutableData(out_tensor, &raw);
    depth_all.resize(total);
    if (etype == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
      std::memcpy(depth_all.data(), raw, total * sizeof(float));
    } else if (etype == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
      auto const* src = static_cast<std::uint16_t const*>(raw);
      for (std::size_t i = 0; i < total; ++i)
        depth_all[i] = half_to_float(src[i]);
    } else {
      return 6;
    }
    api->ReleaseValue(out_tensor);
  }
  api->ReleaseMemoryInfo(mem);

  // ---- newest frame's depth; the scale comes from anchors ----
  // The model only defines depth relative to the current window,
  // so normalizing by each window's own range makes the whole
  // scale jump in one frame when the window's balance tips (seen
  // in practice: every character's level stepping at once). The
  // anchors prevent that: by default the window range is smoothed
  // over time (EMA, ~20-frame time constant); with lock_scale the
  // range of the first frame after a history reset is kept for
  // the whole sequence.
  double wmn = depth_all[0], wmx = depth_all[0];
  for (float v : depth_all) {
    wmn = std::min(wmn, static_cast<double>(v));
    wmx = std::max(wmx, static_cast<double>(v));
  }
  double umn = wmn, umx = wmx;
  char const* anchor_src = "window";
  if (lock_scale && anchors_locked) {
    umn = anchor_lmin;
    umx = anchor_lmax;
    anchor_src = "locked";
  } else if (lock_scale) {
    anchor_lmin = wmn;
    anchor_lmax = wmx;
    anchors_locked = 1;
    anchor_src = "lock-new";
  } else if (!anchors_init) {
    anchor_smin = wmn;
    anchor_smax = wmx;
    anchors_init = 1;
    anchor_src = "init";
  } else {
    double const alpha = 0.05;
    anchor_smin += (wmn - anchor_smin) * alpha;
    anchor_smax += (wmx - anchor_smax) * alpha;
    umn = anchor_smin;
    umx = anchor_smax;
    anchor_src = "smooth";
  }
  std::printf("anchors: %s [%.4f, %.4f] (window [%.4f, %.4f])\n",
              anchor_src, umn, umx, wmn, wmx);
  {  // persist the anchors for the next frame
    FILE* hf = _wfopen(state_path.c_str(), L"rb+");
    if (hf) {
      std::vector<unsigned char> hdr(kHeaderBytes, 0);
      std::memcpy(hdr.data(), "VDA1", 4);
      int const ver = 2;
      std::memcpy(hdr.data() + 4, &ver, 4);
      std::memcpy(hdr.data() + 8, &count, 4);
      std::memcpy(hdr.data() + 12, &new_head, 4);
      std::memcpy(hdr.data() + 16, thumb.data(), kThumbBytes);
      float const fsmin = static_cast<float>(anchor_smin);
      float const fsmax = static_cast<float>(anchor_smax);
      float const flmin = static_cast<float>(anchor_lmin);
      float const flmax = static_cast<float>(anchor_lmax);
      std::memcpy(hdr.data() + 2320, &fsmin, 4);
      std::memcpy(hdr.data() + 2324, &fsmax, 4);
      std::memcpy(hdr.data() + 2328, &anchors_init, 4);
      std::memcpy(hdr.data() + 2332, &flmin, 4);
      std::memcpy(hdr.data() + 2336, &flmax, 4);
      std::memcpy(hdr.data() + 2340, &anchors_locked, 4);
      _fseeki64(hf, 0, SEEK_SET);
      std::fwrite(hdr.data(), 1, kHeaderBytes, hf);
      std::fclose(hf);
    }
  }
  std::size_t const slice =
      static_cast<std::size_t>(kWindow - 1) * kModelH * kModelW;
  std::vector<float> field(static_cast<std::size_t>(kModelW) * kModelH);
  for (int ty = 0; ty < kModelH; ++ty) {
    int const my = kModelH - 1 - ty;  // back to tile orientation
    for (int x = 0; x < kModelW; ++x) {
      double const v =
          depth_all[slice + static_cast<std::size_t>(my) * kModelW + x];
      double fv = (umx > umn) ? (umx - v) / (umx - umn) : 0.5;
      if (fv < 0.0) fv = 0.0;
      if (fv > 1.0) fv = 1.0;
      field[static_cast<std::size_t>(ty) * kModelW + x] =
          static_cast<float>(fv);
    }
  }

  // ---- write output ----
  f = _wfopen(out_path, L"wb");
  if (!f) return 7;
  int const dims_out[2] = {kModelW, kModelH};
  std::fwrite(dims_out, sizeof(int), 2, f);
  std::fwrite(field.data(), sizeof(float), field.size(), f);
  std::fclose(f);
  std::printf("all: %lld ms\n", ms_since(t_all));
  return 0;
}
