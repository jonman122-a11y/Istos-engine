"""Build Istos CPU from a pinned local llama.cpp checkout. No network."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tarfile

HERE = Path(__file__).resolve().parent
PIN = "d2640767401fd480bd939b18209b460b57a648a4"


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


def prepare(checkout, build):
    # Refuse a source tree reused from a different pin or with local edits.
    src = build / "llama-src"
    seal = build / "cpu-source.sha256"
    if not src.exists():
        data = build / "llama.tar"
        subprocess.run(["git", "-C", checkout, "archive", "--format=tar", "-o", data,
                        PIN, "CMakeLists.txt", "LICENSE", "cmake", "include", "src", "vendor", "ggml"],
                       check=True)
        src.mkdir()
        with tarfile.open(data) as tar:
            if any(not (f.isdir() or f.isfile()) for f in tar):
                raise ValueError("expected ordinary archive files")
            tar.extractall(src, filter="data")
        patch_once(src/"src/llama-model.cpp", "ml.init_mappings(true, use_mlock",
                   "ml.init_mappings(false, use_mlock")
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
    p.add_argument("--llama", required=True, type=Path)
    p.add_argument("--build", required=True, type=Path)
    p.add_argument("--istos-src", type=Path, default=HERE.parent)
    p.add_argument("--cmake", required=True, type=Path)
    p.add_argument("--ninja", required=True, type=Path)
    args = p.parse_args()
    build = args.build.resolve()
    build.mkdir(parents=True, exist_ok=True)
    prepare(args.llama.resolve(), build)

    def run(*command):
        subprocess.run([args.cmake.resolve(), *command], check=True,
                       creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS, timeout=1800)
    run("-S", HERE, "-B", build, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_TRY_COMPILE_CONFIGURATION=Release",
        "-DCMAKE_MAKE_PROGRAM=" + args.ninja.resolve().as_posix(),
        "-DISTOS_SRC=" + args.istos_src.resolve().as_posix())
    run("--build", build, "--parallel", "2", "--target", "istos-cpu")


if __name__ == "__main__":
    main()
