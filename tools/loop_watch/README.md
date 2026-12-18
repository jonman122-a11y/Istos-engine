# Passive reasoning loop observer

`loop_watch.py` measures exact token repetition in committed reasoning output. It uses the Python standard library and returns aggregate counts and positions without printing the input IDs. Create a fresh observer for each completion and feed it only committed, nonnegative integer reasoning IDs.

From `tools/loop_watch`, run this example with a synthetic token sequence.

```sh
python -B -c "from loop_watch import LoopWatch; w = LoopWatch(); [w.push(i % 32) for i in range(96)]; print(w.summary())"
```

The example reports `cycle=96` and `period=32`. Run `python -B -m unittest -v test_loop_watch` to check the synthetic fixtures.

- `cycle` marks the first span containing at least three consecutive copies with a period from 1 to 256 and a total length of at least 96 tokens.
- `replay` marks the first repeated block of 128 exact token IDs whose starts are at least 256 tokens apart. The observer verifies the IDs after a hash match.
- Event positions are one-based ending positions. A span can trigger both signals. `incomplete` marks an observer that received more than 131,072 reasoning tokens.

`ReasoningStream(close_id, stop_ids)` wraps a completion stream whose prompt leaves a reasoning segment open. It observes committed IDs up to the first close or stop ID and passes through the original stream, including `None` heartbeats. Use `contextlib.closing` around `monitor.observe(stream)` if the caller may exit early. A quoted close ID also ends observation. The caller supplies the model's token IDs and decides how to handle cancelled or partial completions.

Repeated code or a legitimate recheck can trigger a signal. These checks measure exact ID repetition and can miss paraphrased loops. A signal alone cannot establish whether generation would recover. The observer has no intervention hooks, retains IDs temporarily to verify matches, and returns summary fields without token IDs.

Suggested by `jonman122-a11y`. Nyx implemented the observer and synthetic tests.
