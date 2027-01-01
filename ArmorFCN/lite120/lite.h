#pragma once
#ifdef _WIN32
using LitePathChar = wchar_t;
#else
using LitePathChar = char;
#endif
#if defined(_WIN32) && defined(LITE_CLIENT)
#define API extern "C" __declspec(dllimport)
#elif defined(_WIN32)
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
// One handle per stream. CPU, FP32 or quantized models. BGR8 input. Return negative on error.
// result rows: color, x0,y0,...,x3,y3, digit, track_id, evidence_fraction.
// timing: resize, detector, decode, crop, digit, tracker, total (ms).
API void* lite_create(const LitePathChar* det,const LitePathChar* digit,int threads);
API void lite_reset(void* ctx,double fps);
API int lite_run(void* ctx,const unsigned char* bgr,int w,int h,int stride,double* result,int capacity,double* timing);
API void lite_destroy(void* ctx);
API const char* lite_error();

API void lite_threads(void* ctx,int n);
