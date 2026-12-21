# Istos CPU GGUF worker

This is an optional Windows x64 CPU path. It does not register a service, contact
a model hub, start a shell, load backend plugins or change the Qwen4 profiles.
The application must supply a trusted installation root and trusted local weights.
A dedicated process limits the impact of failures. It is not a sandbox for hostile
native model files. The accepted build targets AVX2 and BMI2. No GPU is required.

## Build and install

Use an x64 MSVC developer shell, CMake 3.22 or later, Ninja and a clean local
[llama.cpp](https://github.com/ggml-org/llama.cpp) checkout at
`d2640767401fd480bd939b18209b460b57a648a4`. The build checks the exact
revision and refuses edits in the dependency source. Use an empty output
directory. Set `LLAMA_SOURCE` to the local checkout and `GGUF_BUILD` to
the output directory.

```powershell
cmake -S src/gguf -B "$env:GGUF_BUILD" -G Ninja "-DLLAMA_SOURCE=$env:LLAMA_SOURCE" -DCMAKE_BUILD_TYPE=Release
cmake --build "$env:GGUF_BUILD" --target istos-gguf --parallel 4
ctest --test-dir "$env:GGUF_BUILD" -R gguf-protocol --output-on-failure
```

Keep the generated `bin/istos-gguf.exe` alongside its
`llama-cpp-LICENSE.txt` and `json-LICENSE.txt` notices when distributing it.

## Interface

Run `istos-gguf.exe <absolute-model-path> <context> <threads>` with UTF-8
standard input and output pipes. Wait for `{"type":"ready"}`. Send one
newline-terminated JSON request at a time, for example

```json
{"messages":[{"role":"user","content":"Give a short example."}],"max_tokens":16}
```

Read the response through its `done` frame before sending the next request.
Concatenate each `piece` frame's hex-decoded bytes or feed them to an
incremental UTF-8 decoder. A token piece can split a UTF-8 character.
Successful requests reuse the weights and clear the conversation state.
Close stdin to exit. For cancellation, timeouts, worker exit or an
`error` frame, terminate and reap the worker before starting a new process.

* Choose one local regular GGUF on a fixed or removable drive. No redirected
  paths, network shares, streams, split metadata or automatic sibling lookup.
  The same open file handle is used for the header and model. The host requires
  a memory-mappable decoder with a recognized chat template, vocabulary and
  end-of-turn token. Unsupported formats fail explicitly.
* The fixed llama.cpp renderers support ChatML-style text, Llama 3 Instruct
  and Gemma turns. Marker recognition chooses a renderer. No embedded Jinja
  executes. This does not promise exact rendering of arbitrary custom templates.
  ChatML templates advertising the thinking switch with a closing think marker
  receive a closed thinking prefix. This path has no tool execution or vision.
* Optional initial system, then alternating user and assistant text ending in
  a user request. Up to 64 messages, 256 KiB content and 1 MiB serialized input.
  Template control text is reserved. The host trims complete old pairs to fit.
  It preserves the system and latest user message and reserves all requested
  generation tokens. Too little room is an error. Context is 256–8192 tokens
  up to the model's trained context, threads 1–32, reply budget 1–4096 below
  context. The host emits at most 1 MiB of output bytes.
* Greedy token choice. The JSONL protocol uses ready, hex-encoded UTF-8 pieces,
  done and categorical error frames. Prompts and content are never command-line
  arguments. The adapter incrementally decodes across token boundaries.
* Returned `prompt_tokens` includes chat framing. `generated_tokens` includes
  an emitted end token when present. `prompt_tps` measures prompt evaluation
  through the first pick. `decode_tps` uses subsequent picks divided by elapsed
  generation time including streaming and returns zero with a single pick.
  Neither rate includes loading, rendering, tokenization or resetting KV.

The native self-test uses synthetic data to check built-in rendering, bounds,
trimming, rejection and the static CPU registry without opening a model. Test
real model tokenization, text quality, memory and speed separately.

The local model discovery request came from jonman122-a11y. Nyx specified the
Desktop interface, Hermes implemented and validated the native worker, and Sol
contributors reviewed the loader and template boundaries and built session tests.
