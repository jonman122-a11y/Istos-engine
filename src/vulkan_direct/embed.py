"""Compile and embed standalone Vulkan compute programs at build time."""

import subprocess
import sys
from pathlib import Path

PROGRAMS = {
    "q8Pack": ("q8pack", ""),
    "q8Round": ("q8pack", "ROUNDTRIP"),
    "intDot": ("intdot", ""),
    "intMma16": ("intmma", ""),
    "intMma8": ("intmma", "NARROW"),
    "intMma16Sat": ("intmma", "SAT"),
    "intMma8Sat": ("intmma", "NARROW SAT"),
    "intMma16Pad": ("intmma", "PAD32"),
    "intMma8Pad": ("intmma", "NARROW PAD32"),
    "intMma16PadSat": ("intmma", "PAD32 SAT"),
    "intMma8PadSat": ("intmma", "NARROW PAD32 SAT"),
    "dot128": ("q6", "ROW"),
    "dot32": ("q6", "SHORT"),
    "wide": ("q6", "WIDE"),
    "matrix16": ("q6", "COOP16"),
    "compact": ("q6", "COMPACT"),
    "reorder": ("planes", "REORDER"),
    "planes16": ("q6", "COOP16 PLANES"),
    "planesTile": ("q6", "TILED PLANES"),
    "planesWide": ("q6", "WIDE PLANES"),
    "pairWide": ("q6", "WIDE PAIR"),
    "pairPlanes": ("q6", "WIDE PAIR PLANES"),
    "twins": ("q6", "WIDE PAIR TWINS"),
    "slab": ("q6", "COOP16 SLAB"),
    "warps": ("q6", "COOP16 WARPS"),
    "deep": ("q6", "COOP16 WARPS SLAB"),
    "shallow": ("q6", "COOP16 WARPS COMPACT"),
    "reuse96": ("prefill", "REUSE96"),
    "halfslab": ("prefill", "HALFSLAB"),
    "panelpair": ("prefill", "HALFSLAB PANELPAIR"),
    "lookahead": ("prefill", "HALFSLAB LOOKAHEAD"),
    "ffnPack": ("prefill", "PREFILL_PACK_A"),
    "ffnWide": ("prefill", "HALFSLAB LOOKAHEAD FFN_WIDE"),
    "ffnStorage": ("prefill", "HALFSLAB FFN_DIRECT_A"),
    "ffnBoth": ("prefill", "HALFSLAB FFN_DIRECT_A FFN_WIDE"),
    "ffnBand": ("prefill", "HALFSLAB LOOKAHEAD FFN_BAND"),
    "ffnDigits": ("prefill", "HALFSLAB LOOKAHEAD FFN_DIGITS"),
    "ffnPairBits": ("prefill", "HALFSLAB LOOKAHEAD FFN_PAIRBITS"),
    "ffnPitch": ("prefill", "HALFSLAB LOOKAHEAD FFN_PITCH"),
    "ffnBandDigits": ("prefill", "HALFSLAB LOOKAHEAD FFN_BAND FFN_DIGITS"),
    "ffnBandPair": ("prefill", "HALFSLAB LOOKAHEAD FFN_BAND FFN_PAIRBITS"),
    "ffnMerged": ("prefill", "HALFSLAB LOOKAHEAD FFN_BAND FFN_PAIRBITS FFN_FUSED"),
    "q6Bits": ("q6", "WIDE PAIR TWINS PAIRBITS"),
    "q6BitsStep": ("q6", "WIDE PAIR TWINS PAIRBITS DYNAMIC"),
    "ffnTwinGate": ("q6", "WIDE PAIR FFTWIN"),
    "ffnHalfGate": ("q6", "WIDE PAIR FFHALF"),
    "ffnHalfDown": ("q6", "WIDE PAIR TWINS FFHALF"),
    "rowRms": ("short", "RMS"),
    "shortAttn": ("short", "ATTN"),
    "stepEmbedding": ("q6", "EMBED DYNAMIC"),
    "stepValue": ("q6", "WIDE PAIR TWINS DYNAMIC"),
    "stepRope": ("ops", "ROPE DYNAMIC"),
    "stepAttn": ("ops", "ATTN DYNAMIC"),
    "localAttn": ("ops", "ATTN LOCAL_SCORES"),
    "stepLocal": ("ops", "ATTN LOCAL_SCORES DYNAMIC"),
    "stepShuffleRope": ("ops", "ROPE DYNAMIC SHUFFLE"),
    "stepShuffleAttn": ("ops", "ATTN DYNAMIC SHUFFLE"),
    "smallShuffle": ("ops", "ATTN SHUFFLE LOCAL_SCORES"),
    "stepSmallShuffle": ("ops", "ATTN SHUFFLE LOCAL_SCORES DYNAMIC"),
    "duoAttn": ("ops", "ATTN SHUFFLE LOCAL_SCORES DUO"),
    "duoStep": ("ops", "ATTN SHUFFLE LOCAL_SCORES DYNAMIC DUO"),
    "stripesAttn": ("ops", "ATTN SHUFFLE LOCAL_SCORES STRIPES"),
    "stripesStep": ("ops", "ATTN SHUFFLE LOCAL_SCORES DYNAMIC STRIPES"),
    "weaveAttn": ("ops", "ATTN SHUFFLE LOCAL_SCORES DUO STRIPES"),
    "weaveStep": ("ops", "ATTN SHUFFLE LOCAL_SCORES DYNAMIC DUO STRIPES"),
    "ribbonAttn": ("ops", "ATTN SHUFFLE LOCAL_SCORES DUO ROLL"),
    "ribbonStep": ("ops", "ATTN SHUFFLE LOCAL_SCORES DYNAMIC DUO ROLL"),
    "rollAttn": ("ops", "ATTN SHUFFLE LOCAL_SCORES ROLL"),
    "rollStep": ("ops", "ATTN SHUFFLE LOCAL_SCORES DYNAMIC ROLL"),
    "key8Attn": ("ops", "ATTN SHUFFLE LOCAL_SCORES DUO ROLL KEY8"),
    "key8Step": ("ops", "ATTN SHUFFLE LOCAL_SCORES DYNAMIC DUO ROLL KEY8"),
    "prefix8Attn": ("ops", "ATTN SHUFFLE LOCAL_SCORES DUO ROLL KEY8 SOLO_PREFIX"),
    "prefix8Step": ("ops", "ATTN SHUFFLE LOCAL_SCORES DYNAMIC DUO ROLL KEY8 SOLO_PREFIX"),
    "channels": ("q6", "WIDE CHANNELS"),
    "packed": ("q6", "WIDE PAIR TWINS PACKED"),
    "fixedTwins": ("q6", "WIDE PAIR TWINS FIXED"),
    "fixedGate": ("q6", "WIDE PAIR FIXED"),
    "shuffleRms": ("ops", "NORM SHUFFLE"),
    "shuffleRope": ("ops", "ROPE SHUFFLE"),
    "shuffleAttn": ("ops", "ATTN SHUFFLE"),
    "matrix8": ("q6", "COOP8"),
    "vector64": ("q6", "VECTOR"),
    "panel96": ("q6", "PANEL"),
    "tile": ("q6", "TILED"),
    "embed": ("q6", "EMBED"),
    "rms": ("ops", "NORM"),
    "rope": ("ops", "ROPE"),
    "attention": ("ops", "ATTN"),
    "swiglu": ("ops", "SWIGLU"),
    "winner": ("ops", "WINNER"),
}


def main(compiler, output):
    source = Path(__file__).resolve().parent
    lines = [
        "#pragma once",
        "#include <cstdint>",
        "#include <vector>",
        "namespace shaders {",
    ]
    for name, (file, macro) in PROGRAMS.items():
        dest = output.with_name(name + ".spv")
        subprocess.run(
            [
                compiler,
                "--target-env=vulkan1.2"
                if file in {"prefill","intdot","intmma","q8pack"} or macro.startswith("COOP") or macro in ("VECTOR", "PANEL", "COMPACT")
                else "--target-env=vulkan1.1",
                "-O",
                *("-D" + flag for flag in macro.split()),
                str(source / (file + ".comp")),
                "-o",
                str(dest),
            ],
            check=True,
        )
        blob = dest.read_bytes()
        if len(blob) % 4 or int.from_bytes(blob[:4], "little") != 0x07230203:
            raise ValueError("invalid SPIR-V")
        lines.append(f"inline const std::vector<uint32_t> {name} = {{")
        for start in range(0, len(blob), 64):
            group = blob[start : start + 64]
            lines.append(
                "".join(
                    f"0x{int.from_bytes(group[i : i + 4], 'little'):08x}u,"
                    for i in range(0, len(group), 4)
                )
            )
        lines.append("};")
    lines.append("inline const char* name(const std::vector<uint32_t>* p) {")
    for name in PROGRAMS:
        lines.append(f'if(p==&{name}) return "{name}";')
    lines.extend(['return "unidentified";', "}"])
    output.write_text("\n".join(lines + ["}", ""]), encoding="ascii")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
