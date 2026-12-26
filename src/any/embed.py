"""Compile the general engine's Vulkan programs and embed them in a header."""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FORMATS = ("F32", "F16", "BF16", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ4_NL", "IQ4_XS",
           "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S")
PROGRAMS = {
    **{f"step_{q}": ("mul", f"STEP Q_{q}") for q in FORMATS},
    **{f"lane_{q}": ("mulstep", f"Q_{q}") for q in FORMATS},
    **{f"lane{rows}_{q}": ("mulstep", f"ROWS={rows} Q_{q}") for q in ("Q4_K", "Q6_K") for rows in (1, 2, 8)},   # for --speed
    **{f"few{rows}_{q}": ("mulfew", f"ROWS={rows} Q_{q}") for q in FORMATS for rows in (1, 2, 4)},
    # Int inputs: the codes times inputs held as signed bytes, which the program `bytes` makes (ops.comp).
    # One word shares them with nobody, so its lanes make them themselves.
    **{f"int{x}_{q}": ("mulfew", f"ROWS=4 TT={t} INT_IN LANES=128 Q_{q}") for q in ("Q4_K", "Q5_K", "Q6_K", "IQ4_XS") for x, t in (("x2", 2), ("x3", 3), ("x4", 4))},
    **{f"{x}int_{q}": ("mulfew", f"ROWS=4 INT_IN OWN {macro}LANES=128 Q_{q}") for q in ("Q4_K", "Q5_K", "Q6_K", "IQ4_XS") for x, macro in (("", ""), ("h", "SHORTIN "))},
    **{f"pair{rows}_{q}": ("mulfew", f"ROWS={rows} PAIR Q_{q}") for q in FORMATS for rows in (2, 8)},
    **{f"few{rows}x{tokens}_{q}": ("mulfew", f"ROWS={rows} TT={tokens} Q_{q}") for q in FORMATS for rows in (1, 4, 8) for tokens in (2,)},
    **{f"pairx2_{q}": ("mulfew", f"ROWS=4 TT=2 PAIR Q_{q}") for q in FORMATS},
    **{f"down_{q}": ("mulfew", f"ROWS=4 BLEND Q_{q}") for q in FORMATS},
    **{f"split_pair{rows}_{q}": ("mulfew", f"ROWS={rows} PAIR SPLIT Q_{q}") for q in FORMATS for rows in (2, 8)},
    **{f"split_down_{q}": ("mulfew", f"ROWS=4 BLEND SPLIT Q_{q}") for q in FORMATS},
    **{f"gate4_{q}": ("mulfew", f"ROWS=4 GATE Q_{q}") for q in FORMATS},
    **{f"gate4x2_{q}": ("mulfew", f"ROWS=4 TT=2 GATE Q_{q}") for q in FORMATS},
    # The same for inputs that are in half precision for certain (Model::send takes them then). Only those that were faster so,
    # and not F16: an AMD driver joins the two conversions there and the last bits differ.
    **{f"h{name}_{q}": ("mulfew", f"{macros} SHORTIN Q_{q}") for q in FORMATS if q not in ("Q6_K", "F16")
       for name, macros in (("few2", "ROWS=2"), ("few4", "ROWS=4"), ("gate4", "ROWS=4 GATE"), ("pair2", "ROWS=2 PAIR"), ("down", "ROWS=4 BLEND"))},
    # A window's too, where Q6_K gains as well.
    **{f"h{name}_{q}": ("mulfew", f"{macros} TT=2 SHORTIN Q_{q}") for q in FORMATS if q != "F16"
       for name, macros in (("few4x2", "ROWS=4"), ("few8x2", "ROWS=8"), ("gate4x2", "ROWS=4 GATE"), ("pairx2", "ROWS=4 PAIR"))},
    # The experts of IQ1 to IQ3 likewise, each lane making the bytes itself.
    **{f"{name}_{q}": ("mulfew", f"{macros} INT_IN OWN Q_{q}") for q in FORMATS if q[:3] in ("IQ1", "IQ2", "IQ3")
       for name, macros in (("intpair2", "ROWS=2 PAIR"), ("intpair8", "ROWS=8 PAIR"), ("intdown", "ROWS=4 BLEND"), ("hintdown", "ROWS=4 BLEND SHORTIN"),
                            ("intsplit_pair2", "ROWS=2 PAIR SPLIT"), ("intsplit_pair8", "ROWS=8 PAIR SPLIT"), ("intsplit_down", "ROWS=4 BLEND SPLIT"))},
    **{f"side_{q}": ("mulmany", f"Q_{q}") for q in FORMATS},
    **{f"sidegroup_{q}": ("mulmany", f"GROUP Q_{q}") for q in FORMATS},
    **{f"side{rows}x{tokens}_{q}": ("mulmany", f"ROWS={rows} TT={tokens} Q_{q}") for q in ("Q4_K", "Q6_K") for rows in (1, 2, 4) for tokens in (4, 8, 16)
       if (rows, tokens) != (2, 8)},   # for --speed
    "tile_F32": ("mulmany", "TILE Q_F32"),
    "square_F32": ("mulmany", "SQUARE Q_F32"),
    **{f"many_{q}": ("mul", f"Q_{q}") for q in FORMATS},
    **{f"coop_{q}": ("mulcoop", f"Q_{q}") for q in FORMATS},
    **{f"half_{q}": ("mulcoop", f"HALVED Q_{q}") for q in FORMATS},
    **{f"wide_{q}": ("mulcoop", f"WIDE Q_{q}") for q in FORMATS},
    **{f"halfwide_{q}": ("mulcoop", f"HALVED WIDE Q_{q}") for q in FORMATS},
    **{f"group_{q}": ("mul", f"GROUP Q_{q}") for q in FORMATS},
    **{f"halfgroup_{q}": ("mulcoop", f"GROUP HALVED Q_{q}") for q in FORMATS},
    **{name: ("ops", macro) for name, macro in {
        "bytes": "BYTES", "norm": "NORM", "writenorm": "WRITENORM", "copy": "COPY", "halve": "HALVE", "mix": "MIX2", "turn": "TURN", "store": "TURN PACKED", "score": "SCORE", "soft": "SOFT",
        "blend": "BLEND", "pick": "PICK", "pick32": "PICKAT=32", "pick64": "PICKAT=64", "merge": "MERGE", "place": "PLACE",
        "store8": "TURN KV8", "score8": "SCORE KV8", "blend8": "BLEND KV8", "score1": "SCORE1", "blend1": "BLEND1", "score18": "SCORE1 KV8", "blend18": "BLEND1 KV8", "conv": "CONV", "mamba": "MAMBA", "convkeys": "CONVKEYS", "normgate": "NORM GATE",
        "gather": "GATHER", "addgated": "ADDGATED", "tablegate": "TABLEGATE", "tableadd": "TABLEADD",
        "blockkeys": "BLOCKKEYS", "blockscore": "BLOCKSCORE", "choose": "CHOOSE", "chosen": "CHOSEN", "addruns": "ADDRUNS", "addgate": "ADDRUNS GATE", "cells": "CELLS", "chooselist": "CHOOSE LIST",
        "score1s": "SCORE1 SPLIT", "score18s": "SCORE1 SPLIT KV8", "score1sl": "SCORE1 SPLIT LIST", "score18sl": "SCORE1 SPLIT LIST KV8",
        "chunk1": "CHUNK", "chunk18": "CHUNK KV8", "chunk1l": "CHUNK LIST", "chunk18l": "CHUNK LIST KV8", "joinchunks": "JOINCHUNKS",
        "score1l": "SCORE1 LIST", "blend1l": "BLEND1 LIST", "score18l": "SCORE1 LIST KV8", "blend18l": "BLEND1 LIST KV8",
        "chunkm1l": "CHUNK LIST MANY", "chunkm18l": "CHUNK LIST MANY KV8", "chunkm1": "CHUNK MANY", "chunkm18": "CHUNK MANY KV8", "joinchunksm": "JOINCHUNKS MANY", "cellsm": "CELLS MANY", "blockscorem": "BLOCKSCORE MANY"}.items()},
    "delta": ("recur", ""), "delta_oct": ("recur", "OCT"), "delta_narrow": ("recur", "NARROW"),
    **{f"draft_{part.lower()}": ("draft", part) for part in ("PICK", "PICKALL", "GATE", "FETCH", "PACK")},
    **{f"near_{part.lower()}": ("nearest", part) for part in ("BLOCKS", "BAR", "TAKE")},
    "listcoop": ("listcoop", ""),
    # The head in two passes (guess.comp), and the present head for the rows that are left.
    "guess_length": ("guess", "LENGTH"), "guess_keep": ("guess", "KEEP"), **{f"guess{t}": ("guess", f"TT={t}" + (" ROWS=4 LANES=512" if t == 4 else "")) for t in (1, 2, 3, 4)},
    **{f"listx{t}_Q6_K": ("mulfew", f"ROWS=4 TT={t} INT_IN LANES=128 LIST Q_Q6_K") for t in (1, 2, 3, 4)},
    "match": ("attend", "MATCH"), "match8": ("attend", "MATCH KV8"), "take": ("attend", "TAKE"), "take8": ("attend", "TAKE KV8"),
}
# The experts' programs that copy the codebook into shared memory first. Only where that was faster: pair8 not for IQ3_S and IQ1_M, down not
# for IQ2_S; in whole numbers every one. IQ1_S was not measured.
for _parts, _formats in ((("pair8_", "split_pair8_"), ("IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS")),
                         (("down_", "hdown_", "split_down_"), ("IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ3_S")),
                         (("intpair8_", "intsplit_pair8_", "intdown_", "hintdown_", "intsplit_down_"), tuple(q for q in FORMATS if q[:3] in ("IQ1", "IQ2", "IQ3")))):
    for _name in (part + q for part in _parts for q in _formats):
        PROGRAMS[_name] = (PROGRAMS[_name][0], PROGRAMS[_name][1] + " STAGED")

# Where a lane has several sums to finish, neighbours split them (mulfew.comp, TREE). Programs of their own, with a t in front, for cards that
# can pass values between lanes and rows of more than eight groups; Model::send takes them then. The same bits. Not the gated ones: theirs differ.
for _name in [n for n, (file, _) in PROGRAMS.items() if file == "mulfew" and n.removeprefix("h").startswith(
        ("few4x2_", "few8x2_", "intx2_", "intx3_", "intx4_", "pairx2_", "pair8_", "down_", "intpair8_", "intdown_", "intsplit_pair8_", "intsplit_down_", "split_pair8_", "split_down_"))]:
    PROGRAMS["t" + _name] = (PROGRAMS[_name][0], PROGRAMS[_name][1] + " TREE")


def compile_one(compiler, source, name, output, extra=()):
    """One program of PROGRAMS, from the shaders in the folder `source`."""
    file, macros = PROGRAMS[name]
    subprocess.run([compiler, "--target-env=vulkan1.2" if file in ("mulcoop", "attend", "listcoop") else "--target-env=vulkan1.1", "-O",
                    *("-D" + macro for macro in (*macros.split(), *extra)), str(source / (file + ".comp")), "-o", str(output)], check=True)


def main(compiler, output):
    source = Path(__file__).resolve().parent
    lines = ["#pragma once", "#include <cstdint>", "#include <map>", "#include <string>", "#include <vector>",
             "namespace any::programs {"]
    built_as = {name: output.with_name(name + ".spv") for name in PROGRAMS}

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda name: compile_one(compiler, source, name, built_as[name]), PROGRAMS))
    for name in PROGRAMS:
        blob = built_as[name].read_bytes()
        words = [int.from_bytes(blob[i:i + 4], "little") for i in range(0, len(blob), 4)]
        lines.append(f"inline const std::vector<uint32_t> {name} = {{")
        lines += [",".join(f"{word:#x}u" for word in words[i:i + 24]) + "," for i in range(0, len(words), 24)]
        lines.append("};")
    lines.append("inline const std::map<std::string, const std::vector<uint32_t>*>& all() {")
    lines.append("static const std::map<std::string, const std::vector<uint32_t>*> found = {")
    lines += [f'{{"{name}", &{name}}},' for name in PROGRAMS]
    output.write_text("\n".join([*lines, "};", "return found;", "}", "}", ""]), encoding="ascii")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
