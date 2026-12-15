// src/model/read_settings.hpp - the file-read settings of the GPU replay, parsed in one place (Nyx review 01, B: the
// QE_READ_THREADS parse and the pool start were copied at six read sites in layer_replay.cpp; they are now
// Impl::read_pool() over this parse). Header-only and unit-tested
// (tests/unit/test_read_settings.cpp).
#pragma once
#include <algorithm>
#include <cstdlib>

namespace qe::model {

/// QE_READ_THREADS (`v`, nullptr when unset): the threads that read experts from the model file, started at the first
/// read. Default 12, at most 32; 0 or 1 reads on the CPU experts' pool instead.
inline int read_threads_from(const char* v) { return v != nullptr ? std::max(0, std::min(32, std::atoi(v))) : 12; }

}  // namespace qe::model
