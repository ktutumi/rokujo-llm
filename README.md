# 六畳LLM (rokujo-llm)

Benchmarks of local LLMs, measured by one tester with one protocol on hardware that the tester owns.

ローカルLLMの実測ベンチマークと解説記事のリポジトリです。

"六畳" (rokujo) is a six-tatami room, a common room size in a Japanese home.

Site: `https://rokujo-llm.ktutumi.dev` (not live yet)

## Status

The harness can measure one request at a time. See `harness/README.md`. No real server has been measured yet, so `data/runs/` holds no record. The site is not committed yet.

## Layout

| Path | Contents |
|---|---|
| `harness/` | Measurement scripts and fixed prompts |
| `data/runs/` | One JSON record per measurement run. The site reads these files. |
| `data/schema/` | JSON Schema of the run record |
| `logs/` | Raw logs of each run |
| `site/` | Source of the website |
| `LICENSES/` | License texts |

## Licenses

No single license covers the whole repository. Each path has its own terms.

| Path | License |
|---|---|
| `harness/` and the code under `site/` | MIT. See `LICENSES/MIT.txt`. |
| `data/` and `logs/` | CC BY 4.0. See `LICENSES/CC-BY-4.0.txt`. |
| Article text under `site/` | All rights reserved |
