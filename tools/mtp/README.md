# Qwen4 MTP runtime files

These tools build the optional Istos draft layer for Qwen4-35B-A3B. Use Python 3.11 or newer on a little-endian machine. The fetcher uses the standard library. The builder requires NumPy. The GGUF mode also requires a `gguf` installation that can read and dequantize the Qwen4Exp tensors in the input file.

Run the following commands from this directory. Supply a binary shortlist for the same Qwen4 tokenizer as the target model. It must contain distinct little-endian signed 32-bit token IDs in shortlist order. The builder copies the bytes to `draft_vocab.bin`. A different shortlist can affect draft confidence, acceptance, and speed.

## Official BF16 MTP

The default revision is `e45bb9529f` in `Qwen/Qwen4-35B-A3B`, the December 7 MTP update. It contains 31 BF16 MTP tensors in shards 31–33. The fetcher uses HTTP 206 ranges for the shard headers and tensor data, around 1.72 GB in total. Keep the manifest alongside the tensor files to resume. The manifest records per-file SHA-256 hashes for integrity checks. Keep at least 3 GB of free disk space for the download and runtime files.

```sh
python qwen4_mtp_fetch.py --out ./mtp-bf16
python qwen4_mtp_rt.py --hf ./mtp-bf16 --draft-vocab ./draft-vocab.bin --out ./mtp-runtime
```

## MTP from a GGUF

Pass the shard that contains the embedded `blk.40` MTP layer. This option uses the draft weights already embedded in that GGUF. The `eh` embedding-first order is the default. Inspect the converter's tensor order before using `--eh-order he`.

```sh
python qwen4_mtp_rt.py --gguf ./model-with-mtp.gguf --draft-vocab ./draft-vocab.bin --out ./mtp-runtime
```

Use a new directory for `--out` when building. It receives `dense.txt`, `dense.bin`, `experts.bin` and `draft_vocab.bin`. Pass it to the Qwen4 build with `--mtp ./mtp-runtime --spec 3` to use a three-row verification window.

Artemis built the original Istos converters following Ares's MTP review and the maintainer's request to try Qwen's updated draft. The fetcher follows the ranged-read approach used by Strata's MTP fetch tool. Run the synthetic tests with `python -B -m unittest -v test_qwen4_mtp` from this directory. They use local fixtures and mocked HTTP responses.
