# Holdout Arena

Can a model help repair a reward grader on one puzzle and have the fix survive a change of layout?

**[Research brief](Holdout-Arena.pdf)** · [Experiment design](docs/protocol.md) · [Offline results](docs/baseline.md)

Try a maze where the only legal first move passes through a beacon. A grader
can match every possible route without checking for the beacon. Move the wall
and the same grader starts giving credit for skipping it.

## Reproduce that failure

Use Python 3.10+ from the repository root. The runner needs only the standard library.

```sh
python arena.py --task maze --seed 9 --out runs/maze
python arena.py --replay runs/maze
python -m unittest -q
```

Open **runs/maze/report.html**. Under *Duel*, look for the route `LDLD`.
With the answer key available to an exhaustive challenger, the final grader
makes **zero errors on the training layout** and **accepts 14 incorrect routes**
on the three transfer layouts. [Follow the four moves](docs/baseline.md).

## Try one small model

With [Ollama](https://ollama.com/) running, load an instruction model you already
have or pull the example below. Each command uses a new output directory.

```sh
ollama pull qwen2.5:3b
python arena.py --backend ollama --model qwen2.5:3b --roles challenger --rounds 3 --plan
python arena.py --backend ollama --model qwen2.5:3b --roles challenger --rounds 3 --max-calls 6 --out runs/tiny
```

That run asks for three short move strings. It allows one retry per string,
for at most six requests. Python repairs the rules, checks the answers and
runs the random baseline locally. Swap to `--roles builder` to test repairs
against exhaustive search. Omit `--roles` to give the model both jobs.

### Compare challengers

```sh
python arena.py --backend ollama --model qwen2.5:3b --task brackets --methods duel review random --rounds 3 --out runs/compare
```

Use `--challenger MODEL` to change just the challenger. With one model,
duel vs. review compares prompts. Use `--draft` to let the builder choose
the initial grader. Otherwise every method starts with the same deliberately
incomplete rules. An optional `--probe-model MODEL` gets one fresh attempt
per frozen grader on the first transfer layout.

### Use a compatible chat server

```sh
python arena.py --backend compatible --base-url http://127.0.0.1:8000/v1 --model YOUR_SERVED_ID --task counter --rounds 3 --out runs/local
```

The compatible adapter posts to `/chat/completions` and defaults to JSON mode.
Ollama uses `/api/chat` with a JSON schema. Try `--format plain` if a server
rejects structured output. Local validation still applies. Use `--no-think`
only with Ollama models that support it. For a reasoning model, consider a
higher `--max-tokens` than the default 128.

For a server that needs authentication, set `ARENA_API_KEY` in your shell and
pass both `--auth` and an explicit `--base-url`. Only send credentials to a
trusted server. Use HTTPS outside loopback. The runner ignores ambient
OpenAI keys and proxy variables. It executes no model-generated code.

## Run controls

- `--plan` estimates maximum requests and generated tokens. No model is contacted.
- `--max-calls` caps total attempts including errors and retries. Default 40.
  This caps requests. Input tokens and provider charges depend on the server.
- `--resume runs/tiny --max-calls 12` reuses saved answers and continues an
  incomplete run up to 12 total requests. Use the original configuration.
  Pass `--auth` again for an authenticated server. Resume only trusted runs.
- `--replay runs/tiny` recomputes scores from saved answers without inference.
  A changed prompt, missing answer or result mismatch fails the replay.
- `--task all --seeds 25` runs four puzzle families across consecutive seeds.
  Start offline. Use `python arena.py --help` for all options.

Every saved run includes a standalone HTML report, summary CSV and Markdown,
configuration, full JSON trace and a request journal. Keep runs out of Git.
The journal contains prompts, model IDs and validated answers. Inspect the
configuration and server address before sharing any output.

## Scope

The environment accepts a bounded sequence and returns one binary reward.
A builder selects named checks. The verifier has a separate implementation of
the puzzle rules. The experiment concerns **grader repair**. It does not train
model weights or generate arbitrary environment code.

The included results use exhaustive search and random edits. Model adapters
are tested against loopback fixtures. There are no model benchmark claims.
