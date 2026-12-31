// Standalone ONNX Runtime sequence test: same DLL, same model, same
// call order as the DepthMap plugin's AiEngine::init()/run(), but in a
// plain console process (no OpenToonz). Prints per-step timings.
#include <windows.h>

#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include "onnxruntime_c_api.h"

static long long ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now() - t0)
      .count();
}

int main() {
  using namespace std::chrono;
  auto const t_all = steady_clock::now();
  std::wstring const dir = L"C:\\OpenToonz stuff\\plugins\\";
  std::wstring const dll_path = dir + L"onnxruntime.dll";
  std::wstring const model_path = dir + L"depth_anything_v2_small.onnx";

  _putenv_s("ORT_DISABLE_TELEMETRY", "1");

  auto t = steady_clock::now();
  HMODULE dll = LoadLibraryExW(dll_path.c_str(), nullptr,
                               LOAD_WITH_ALTERED_SEARCH_PATH);
  std::printf("[%lld ms] LoadLibrary (%lld ms) -> %p (err %lu)\n",
              ms_since(t_all), ms_since(t), (void*)dll,
              static_cast<unsigned long>(GetLastError()));
  std::fflush(stdout);
  if (!dll) return 1;

  auto get_base = reinterpret_cast<OrtApiBase const* (*)()>(
      GetProcAddress(dll, "OrtGetApiBase"));
  if (!get_base) {
    std::printf("GetProcAddress(OrtGetApiBase) failed\n");
    return 1;
  }
  OrtApi const* api = get_base()->GetApi(ORT_API_VERSION);
  std::printf("[%lld ms] GetApi -> %p\n", ms_since(t_all), (void const*)api);
  std::fflush(stdout);
  if (!api) return 1;

  OrtEnv* env = nullptr;
  OrtStatus* st = api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "ort_test", &env);
  std::printf("[%lld ms] CreateEnv -> %s\n", ms_since(t_all),
              st ? api->GetErrorMessage(st) : "ok");
  std::fflush(stdout);
  if (st) return 1;

  OrtSessionOptions* opt = nullptr;
  api->CreateSessionOptions(&opt);
  api->SetSessionGraphOptimizationLevel(opt, ORT_ENABLE_ALL);

  t = steady_clock::now();
  OrtSession* session = nullptr;
  st = api->CreateSession(env, model_path.c_str(), opt, &session);
  std::printf("[%lld ms] CreateSession (took %lld ms) -> %s\n",
              ms_since(t_all), ms_since(t),
              st ? api->GetErrorMessage(st) : "ok");
  std::fflush(stdout);
  if (st) return 1;

  std::vector<float> input(1 * 3 * 518 * 518, 0.5f);
  int64_t shape[4] = {1, 3, 518, 518};
  OrtMemoryInfo* mem = nullptr;
  api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem);
  OrtValue* in_tensor = nullptr;
  api->CreateTensorWithDataAsOrtValue(mem, input.data(),
                                      input.size() * sizeof(float), shape, 4,
                                      ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                                      &in_tensor);
  char const* in_names[] = {"pixel_values"};
  char const* out_names[] = {"predicted_depth"};
  OrtValue* out_tensor = nullptr;
  t = steady_clock::now();
  st = api->Run(session, nullptr, in_names,
                const_cast<OrtValue const**>(&in_tensor), 1, out_names, 1,
                &out_tensor);
  std::printf("[%lld ms] Run (took %lld ms) -> %s\n", ms_since(t_all),
              ms_since(t), st ? api->GetErrorMessage(st) : "ok");
  std::fflush(stdout);
  if (st) return 1;

  std::printf("ALL OK in %lld ms\n", ms_since(t_all));
  return 0;
}
