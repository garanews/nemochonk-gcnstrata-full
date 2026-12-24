// devmap.hpp — Z840 local patch (not upstream).
// strata-nemo is written for exactly four 16 GiB MI50s (four pipeline stages,
// one per device).  This shim keeps the four LOGICAL devices the engine sees
// and maps them onto fewer PHYSICAL GPUs, e.g. two 32 GiB MI50s:
//   NEMO_DEVMAP=0,0,1,1  -> stages 0,1 on HIP device 0; stages 2,3 on device 1
// Default: identity when 4+ GPUs are visible, 0,0,1,1 when exactly 2.
// Stage hand-offs go through pinned host memory and HIP events (no peer copies),
// so two stages on the same physical GPU need no further changes.
// Injected with `-include` for the strata-nemo target only.
#pragma once
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>

namespace nemo_devmap {
inline int (&table())[4] { static int t[4] = {-1, -1, -1, -1}; return t; }
inline thread_local int logical_current = -1;

inline void init() {
    static bool done = false;
    if (done) return;
    done = true;
    int phys = 0;
    if (hipGetDeviceCount(&phys) != hipSuccess) phys = 0;
    int* t = table();
    const char* e = std::getenv("NEMO_DEVMAP");
    if (e && *e) {
        int v[4], n = 0;
        const char* p = e;
        while (*p && n < 4) {
            char* end = nullptr;
            long x = std::strtol(p, &end, 10);
            if (end == p) break;
            v[n++] = (int) x;
            p = end;
            if (*p == ',') ++p;
        }
        bool ok = n == 4 && *p == 0;
        for (int i = 0; ok && i < 4; ++i) ok = v[i] >= 0 && v[i] < phys;
        if (!ok) {
            std::fprintf(stderr, "strata-nemo devmap: invalid NEMO_DEVMAP=\"%s\" (%d GPUs visible)\n", e, phys);
            std::abort();
        }
        for (int i = 0; i < 4; ++i) t[i] = v[i];
    } else if (phys == 2) {
        t[0] = 0; t[1] = 0; t[2] = 1; t[3] = 1;
    } else {
        for (int i = 0; i < 4; ++i) t[i] = i;  // upstream behaviour
    }
    std::fprintf(stderr, "strata-nemo devmap: logical->physical %d,%d,%d,%d (%d GPUs visible)\n",
                 t[0], t[1], t[2], t[3], phys);
}

inline int phys(int logical) {
    init();
    if (logical < 0 || logical > 3) return logical;  // let HIP report the error
    return table()[logical];
}

inline hipError_t set_device(int d) {
    hipError_t rc = hipSetDevice(phys(d));
    if (rc == hipSuccess) logical_current = d;
    return rc;
}

inline hipError_t get_device(int* d) {
    if (!d) return hipErrorInvalidValue;
    init();
    if (logical_current >= 0) { *d = logical_current; return hipSuccess; }
    int p = 0;
    hipError_t rc = hipGetDevice(&p);
    if (rc != hipSuccess) return rc;
    for (int i = 0; i < 4; ++i)
        if (table()[i] == p) { *d = i; return hipSuccess; }
    *d = p;
    return hipSuccess;
}

inline hipError_t get_device_count(int* n) {
    if (!n) return hipErrorInvalidValue;
    init();
    int p = 0;
    hipError_t rc = hipGetDeviceCount(&p);
    if (rc != hipSuccess) return rc;
    *n = (p >= 1) ? 4 : 0;  // the engine always sees four logical stages
    return hipSuccess;
}

inline hipError_t get_props(hipDeviceProp_t* prop, int d) {
    return hipGetDeviceProperties(prop, phys(d));  // may expand to hipGetDevicePropertiesR0600
}
}  // namespace nemo_devmap

#ifdef hipGetDeviceProperties
#undef hipGetDeviceProperties
#endif
#define hipSetDevice(d) nemo_devmap::set_device(d)
#define NEMO_PHYSICAL(d) nemo_devmap::phys(d)
#define hipGetDevice(p) nemo_devmap::get_device(p)
#define hipGetDeviceCount(p) nemo_devmap::get_device_count(p)
#define hipGetDeviceProperties(p, d) nemo_devmap::get_props(p, d)
