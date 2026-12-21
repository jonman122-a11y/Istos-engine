# Istos Direct adapter

This module runs the [native Vulkan worker](../../src/vulkan_direct/README.md) on a single, trusted Qwen3-8B Q6_K GGUF. The adapter runs independently of the chat interface. The optional Python package `tokenizers` enables UTF-8 input and text decoding. Raw token IDs and GGUF validation can run without it. Text is passed through as written. The caller supplies any needed chat template, BOS and other control IDs.

## Commands

From the engine root after building, use a local path to the worker. The first command checks metadata and executable availability without opening a device. The inference commands launch a worker on the selected GPU. On a shared host, run inference through the host's normal GPU supervisor.

```sh
python -m tools.vulkan_direct model.gguf --binary direct-stage/bin/istos-direct.exe --check
python -m tools.vulkan_direct model.gguf --binary direct-stage/bin/istos-direct.exe --variant bridge --steps 32
python -m tools.vulkan_direct model.gguf --binary direct-stage/bin/istos-direct.exe --variant adaptive --ids 42 100
python -m tools.vulkan_direct model.gguf --binary direct-stage/bin/istos-direct.exe --variant bridge --resident
```

A one-shot text command reads a UTF-8 prompt on stdin until EOF. Resident mode accepts one UTF-8 JSON object per line, either `{"prompt":"Give a short example."}` or `{"ids":[42,100],"steps":8}`. Close stdin for a clean shutdown. Each response is one JSON object on stdout. Errors exit nonzero with a short code on stderr. A failed session cannot be reused.

## Python

```python
from tools.vulkan_direct import generate, inspect_model, session

model = "model.gguf"
exe = "direct-stage/bin/istos-direct.exe"
info = inspect_model(model, binary=exe)
with session(model, binary=exe, variant="bridge", context=512, steps=32) as send:
    first = send({"prompt": "Complete this sequence. 2, 4, 6,"})
    second = send({"ids": [42, 100], "steps": 8})
single = generate(model, "One independent prompt", binary=exe)
```

* Generation options include `binary`, `variant`, `context` (128–4096, default 512), `steps` (1–256, default 32), `reserve_mib` (default 2560), `gpu_index` (default 0), `profile` (default false), and `timeout` (default 120 seconds per request). CLI names use hyphens. Supply `binary` explicitly unless the worker sits beside the Python executable.
* Use `adaptive` on a new device. `ribbon` and `bridge` require the optimized 32-lane subgroup and FP16 cooperative paths. On the reference RTX 3090, Bridge is preferred. The default stays adaptive. Integer experiments `dot8`, `dotff`, `mma8`, `mmaff` and rounding control `round8` remain opt-in. They can change output and were slower than Bridge on the measured setup. The `ff` forms replace only feed-forward projections. All keep Bridge decode and check device support at runtime.
* The context includes the generation budget. Inputs are bounded to 16,384 UTF-8 bytes for text or valid vocabulary IDs. Decoding is greedy. No sampling, drafting, adapters, images or CPU placement. Inference reports `variant`, `device`, `allocated_bytes`, `kernel_dispatches`, `greedy_selection`, `profile_ms`, `input_tokens`, `tokens`, `finish`, `ids`, `text`, `load_ms`, `prefill_ms` and `decode_ms`. A raw-ID request returns null text. `verified_inference` remains false on metadata checks. Hardware feature flags alone cannot prove a particular shader ran.
* A session starts one worker, loads on the first request and returns `request_index`, `reused` and `reset_ms`. It resets conversation state each time. Reusing the worker preserves no chat history. A monitor context manager can be passed as `monitor=...` to observe the subprocess during the session.

## Offline checks

```sh
python -B -m unittest tools.vulkan_direct.test_direct_model tools.vulkan_direct.test_direct tools.vulkan_direct.test_resident -q
```

The tests use synthetic GGUF metadata and mock the worker. They cover tensor validation, command framing, result parsing and session reset/error handling. To check actual GPU execution, run matched raw-ID requests in fresh and resident modes and compare the complete token streams. Compare `kernel_dispatches` along with timing for each device and variant.
