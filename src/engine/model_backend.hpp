// The model backend for the serve loop (CUDA build): see model_backend.cpp for what it covers.
#pragma once
#include <memory>
#include <string>

#include "engine/protocol.hpp"
#include "engine/serve_loop.hpp"

namespace qe {

// Loads the model and placement from Strata's arguments. nullptr with `err` when it cannot start (the caller exits
// before READY, as serve expects of an engine that cannot serve).
std::unique_ptr<serve::Backend> make_model_backend(const protocol::EngineArgs& args, std::string& err);

}  // namespace qe
