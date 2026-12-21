"""Build Istos CPU from a pinned local llama.cpp checkout. No network."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import tarfile

HERE = Path(__file__).resolve().parent
PIN = "d2640767401fd480bd939b18209b460b57a648a4"
ARCHIVE_BYTES = 44_247_040
ARCHIVE_SHA256 = "ede86204f83202370851a8dcdb52499c58ca0d5c0c6d84b33f4a0b029f60eb86"


def patch_once(path, original, replacement):
    text = path.read_text(encoding="utf8")
    if text.count(original) != 1:
        raise ValueError("unexpected upstream source " + path.name)
    path.write_text(text.replace(original, replacement), encoding="utf8", newline="\n")


def instrument(src):
    """Observe the pinned CPU dispatch loop without splitting the graph or changing its barriers."""
    cpu = src/"ggml/src/ggml-cpu/ggml-cpu.c"
    header = cpu.with_name("phase_trace.h")
    header.write_bytes((HERE/"phase_trace.h").read_bytes())
    patch_once(cpu, "void ggml_barrier(struct ggml_threadpool * tp) {",
               '#define ISTOS_GGML_PHASE_IMPL\n#include "phase_trace.h"\n'
               'static void istos_barrier_impl(struct ggml_threadpool * tp) {')
    chunk = "void ggml_threadpool_chunk_set(struct ggml_threadpool * tp, int value) {"
    patch_once(cpu, chunk, """void ggml_barrier(struct ggml_threadpool * tp) {
    struct istos_phases * p = istos_current;
    if (!p) { istos_barrier_impl(tp); return; }
    const int64_t before = ggml_time_us();
    istos_barrier_impl(tp);
    p->barrier += ggml_time_us() - before;
}

""" + chunk)
    start = "        // Try fused ops, fall back to normal compute"
    patch_once(cpu, start,
               "        struct istos_phases * trace = state->ith == 0 ? istos_current : NULL;\n"
               "        const int64_t began = trace ? ggml_time_us() : 0;\n" + start)
    end = """        if (node_n + 1 < cgraph->n_nodes) {
            ggml_barrier(state->threadpool);
        }"""
    patch_once(cpu, end, end + """
        if (trace) istos_cpu_record(trace, node, ggml_time_us() - began);""")
    # Include the unchanged final graph barrier just once, outside node dispatch.
    last = "    ggml_barrier(state->threadpool);\n\n#ifdef GGML_USE_CPU_RISCV64_SPACEMIT"
    patch_once(cpu, last, """    struct istos_phases * tail = state->ith == 0 ? istos_current : NULL;
    const int64_t began_tail = tail ? ggml_time_us() : 0;
    ggml_barrier(state->threadpool);
    if (tail) tail->other += ggml_time_us() - began_tail;

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT""")


def attach_vulkan(src):
    """A suffix of Qwen4 target blocks, excluding the output and MTP tail.

    The ordinary n_gpu_layers count starts at the output and can include
    unused draft blocks. Use the target count as the exclusive upper bound.
    Keep backend operation support checks and CPU fallback for each tensor.
    """
    model = src/"src/llama-model.cpp"
    patch_once(model, "const int i_gpu_start = std::max(n_layer_all + 1 - n_gpu_layers, 0);",
               """if (hparams.n_layer() != 40 || n_gpu_layers <= 0 || n_gpu_layers > 32)
        throw std::runtime_error("invalid Vulkan target span");
    const int i_gpu_start = int(hparams.n_layer()) - n_gpu_layers;""")
    # Never allow a failed placement to silently copy the whole host model.
    loader = src/"src/llama-model-loader.cpp"
    patch_once(loader, "if (buf_mmap && cur->data == nullptr) {",
               'if ((!buf_mmap || cur->data != nullptr) && (!cur->buffer || '
               'ggml_backend_buffer_is_host(cur->buffer))) { '
               'throw std::runtime_error("Vulkan requires mapped host weights"); }\n'
               '            if (buf_mmap && cur->data == nullptr) {')
    # Count enqueued matrix kernels, including expert products, on the actual
    # Vulkan graph. The caller reads the delta after synchronized generation.
    vk = src/"ggml/src/ggml-vulkan/ggml-vulkan.cpp"
    entry = "static ggml_status ggml_backend_vk_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {"
    patch_once(vk, entry, """static std::atomic<uint64_t> istos_vk_products{0};
extern "C" uint64_t istos_vk_count() { return istos_vk_products.load(std::memory_order_relaxed); }

""" + entry)
    hook = "        if (vk_perf_logger_enabled && enqueued) {"
    patch_once(vk, hook, """        if (enqueued && (cgraph->nodes[i]->op == GGML_OP_MUL_MAT ||
                         cgraph->nodes[i]->op == GGML_OP_MUL_MAT_ID)) {
            istos_vk_products.fetch_add(1, std::memory_order_relaxed);
        }
""" + hook)


def prepare(checkout, build, vulkan=False, llama_archive=None):
    if llama_archive is not None:
        with llama_archive.open("rb") as source:
            archive = source.read(ARCHIVE_BYTES + 1)
        if len(archive) != ARCHIVE_BYTES or hashlib.sha256(archive).hexdigest() != ARCHIVE_SHA256:
            raise ValueError("unexpected pinned llama.cpp archive digest")
    # Refuse a source tree reused from a different pin or with local edits.
    src = build / "llama-src"
    seal = build / "cpu-source.sha256"
    if not src.exists():
        data = build / "llama.tar"
        if llama_archive is None:
            subprocess.run(["git", "-C", checkout, "archive", "--format=tar", "-o", data,
                            PIN, "CMakeLists.txt", "LICENSE", "cmake", "include", "src", "vendor", "ggml"],
                           check=True)
        else:
            data.write_bytes(archive)
        src.mkdir()
        with tarfile.open(data) as tar:
            if any(not (f.isdir() or f.isfile()) for f in tar):
                raise ValueError("expected ordinary archive files")
            tar.extractall(src, filter="data")
        patch_once(src/"src/llama-model.cpp", "ml.init_mappings(true, use_mlock",
                   "ml.init_mappings(false, use_mlock")
        if vulkan:
            attach_vulkan(src)
        else:
            patch_once(src/"src/llama-model-loader.cpp", "if (buf_mmap && cur->data == nullptr) {",
                       'if (!buf_mmap || cur->data != nullptr) { throw std::runtime_error("CPU requires mapped weights"); }\n'
                       '            if (buf_mmap && cur->data == nullptr) {')
        instrument(src)
        seal.write_text(source_hash(src), encoding="ascii")
    if (seal.read_text(encoding="ascii") != source_hash(src) or
            (src/"ggml/src/ggml-cpu/phase_trace.h").read_bytes() != (HERE/"phase_trace.h").read_bytes()):
        raise ValueError("use a fresh build directory")


def source_hash(src):
    h = hashlib.sha256(PIN.encode())
    h.update(Path(__file__).read_bytes())
    for path in sorted(src.rglob("*")):
        if path.is_file():
            h.update(path.relative_to(src).as_posix().encode() + b"\0")
            h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--llama", type=Path, help="Local llama.cpp checkout containing the pinned commit")
    source.add_argument("--llama-archive", type=Path, help="Verified source archive from the pinned commit")
    p.add_argument("--build", required=True, type=Path)
    p.add_argument("--istos-src", type=Path, default=HERE.parent)
    p.add_argument("--cmake", required=True, type=Path)
    p.add_argument("--ninja", required=True, type=Path)
    p.add_argument("--vulkan-sdk", type=Path, help="Extracted Windows x64 Vulkan SDK root")
    p.add_argument("--limited-ws", action="store_true", help="Use a 7 GiB hard working-set maximum")
    args = p.parse_args()
    build = args.build.resolve()
    build.mkdir(parents=True, exist_ok=True)
    prepare(args.llama.resolve() if args.llama else None, build,
            vulkan=bool(args.vulkan_sdk), llama_archive=args.llama_archive)
    env = os.environ.copy()
    if args.vulkan_sdk:
        sdk = args.vulkan_sdk.resolve(strict=True)
        env["VULKAN_SDK"] = sdk.as_posix()
        env["PATH"] = os.pathsep.join((str(args.ninja.resolve(strict=True).parent),
                                      str(sdk / "Bin"), env["PATH"]))
        env["CMAKE_BUILD_PARALLEL_LEVEL"] = "2"

    def run(*command):
        subprocess.run([args.cmake.resolve(), *command], env=env, check=True,
                       creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS, timeout=1800)
    run("-S", HERE, "-B", build, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_TRY_COMPILE_CONFIGURATION=Release",
        "-DCMAKE_MAKE_PROGRAM=" + args.ninja.resolve().as_posix(),
        "-DISTOS_VULKAN=" + ("ON" if args.vulkan_sdk else "OFF"),
        "-DISTOS_LIMITED_WS=" + ("ON" if args.limited_ws else "OFF"),
        "-DISTOS_SRC=" + args.istos_src.resolve().as_posix())
    run("--build", build, "--parallel", "2", "--target", "istos-cpu")


if __name__ == "__main__":
    main()
