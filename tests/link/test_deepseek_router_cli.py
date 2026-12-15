"""Offline 1017 text-gate check. Add --pytorch in a torch-enabled CPU environment."""
import argparse
import subprocess


def router(executable, rows):
    return subprocess.run(
        [executable, "deepseek-router"],
        input="\n".join(rows) + "\n",
        text=True, capture_output=True, timeout=15,
    )


def pairs(line):
    fields = [item.split(":") for item in line.split()]
    return [int(field[0]) for field in fields], [float(field[1]) for field in fields]


def check_protocol(executable):
    zeros = " ".join(["0"] * 384)
    short = " ".join(["0"] * 383)
    result = router(executable, [zeros, zeros, short + " 1000"])
    assert result.returncode == 0, result.stderr
    first, second = result.stdout.splitlines()
    ids, weights = pairs(first)
    assert ids == list(range(6)) and all(abs(w - 0.25) < 1e-7 for w in weights)
    assert pairs(second)[0] == [383, 0, 1, 2, 3, 4]
    for invalid in ([], [zeros], [zeros, zeros + " 9"], [zeros, short],
                    [zeros, short + " 1e999"], [zeros, zeros + "abc"], [zeros, short + " nan"]):
        rejected = router(executable, invalid)
        assert rejected.returncode == 2 and not rejected.stdout, invalid


def check_pytorch(executable):
    import torch
    import torch.nn.functional as functional

    torch.set_num_threads(1)
    generator = torch.Generator(device="cpu").manual_seed(11731)
    logits = torch.randn((100, 384), generator=generator, device="cpu", dtype=torch.float32) * 2
    logits[-2] -= 30
    logits[-1] += 30
    bias = torch.randn((384,), generator=generator, device="cpu", dtype=torch.float32)

    # Official Gate.forward, starting at the projected/temperature-adjusted logits.
    raw = functional.softplus(logits).sqrt()
    indices = (raw + bias).topk(6, dim=-1).indices
    winners = raw.gather(1, indices)
    expected = winners / (winners.sum(dim=-1, keepdim=True) + 1e-20) * 1.5

    rows = [" ".join(format(value, ".9g") for value in row.tolist()) for row in [bias, *logits]]
    result = router(executable, rows)
    assert result.returncode == 0, result.stderr
    actual = result.stdout.splitlines()
    assert len(actual) == len(rows) - 1
    worst = 0.0
    for i, line in enumerate(actual):
        ids, weights = pairs(line)
        assert ids == indices[i].tolist(), (i, ids, indices[i].tolist())
        worst = max(worst, max(abs(a - b) for a, b in zip(weights, expected[i].tolist())))
    assert worst < 2e-7, worst
    print(f"PyTorch {torch.__version__} CPU: 600/600 expert IDs; max absolute weight difference {worst:.9g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable")
    parser.add_argument("--pytorch", action="store_true")
    args = parser.parse_args()
    check_protocol(args.executable)
    if args.pytorch:
        check_pytorch(args.executable)
