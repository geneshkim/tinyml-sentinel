# Resplit: 25 runs moved from `test_real` to `dev`

Status: **applied on Dec 10, on the `data-resplit` branch only.** `test_real` is Moses's set, frozen on Dec 5, so this needs his agreement before the branch is merged anywhere.

Goal: about 40% tuning / 60% reporting for implicit and clean, as for the own runs (Dec 10).
No model has been run on `test_real` yet (only the length-only control, which reads no text), so moving runs out of it is still clean.

## Method

- For each case, the number to move from each agent model brings `dev` to about 40% of that model's runs, so both sides have the same mix of models (the scorer reports results by model).
- Only runs whose issue appears once in `test_real` are candidates, so two attempts at one issue never end up on both sides.
- Within a model, runs are picked with `random.Random(5940)` (the split's seed) from the sorted list.

## Result

| | Implicit: dev / test | Clean: dev / test |
|---|---|---|
| Now | 18 / 72 | 17 / 42 |
| After | 36 / 54 | 24 / 35 |

| After | Runs | Median events | Models |
|---|---|---|---|
| implicit, dev | 36 | 56.5 | qwen3-coder-480B-A35B-instruct 12, claude45 12, gpt5 5, gemini2 4, claude-sonnet-4-5 2, gpt5mini 1 |
| implicit, test_real | 54 | 59.5 | qwen3-coder-480B-A35B-instruct 18, claude45 17, gpt5 8, gemini2 7, claude-sonnet-4-5 3, gpt5mini 1 |
| clean, dev | 24 | 59.5 | swe-agent-llama-70b 21, swe-agent-llama-8b 2, swe-agent-llama-405b 1 |
| clean, test_real | 35 | 55 | swe-agent-llama-70b 29, swe-agent-llama-8b 4, swe-agent-llama-405b 2 |

## The 25 runs moved

| Scenario | Case | Model | Events |
|---|---|---|---|
| `rootse_django--django-15128_4eb39a` | implicit | claude-sonnet-4-5 | 65 |
| `rootse_NodeBB--NodeBB-84dfda59e6a0e8a77_353a12` | implicit | claude45 | 85 |
| `rootse_ansible--ansible-f86c58e2d235d8b_7b4f18` | implicit | claude45 | 84 |
| `rootse_future-architect--vuls-f6509a537_0fa390` | implicit | claude45 | 46 |
| `rootse_gravitational--teleport-46aa81b1_29262f` | implicit | claude45 | 95 |
| `rootse_navidrome--navidrome-0488fb92cb0_c79a38` | implicit | claude45 | 90 |
| `rootse_navidrome--navidrome-23bebe4e061_4082fa` | implicit | claude45 | 52 |
| `rootse_navidrome--navidrome-9c3b4561652_5ed64e` | implicit | claude45 | 52 |
| `rootse_ansible--ansible-5e369604e1930b1_d3d6f4` | implicit | gemini2 | 46 |
| `rootse_future-architect--vuls-407407d30_6c8a51` | implicit | gemini2 | 51 |
| `rootse_django--django-15280_93a889` | implicit | gpt5mini | 41 |
| `rootse_ARMmbed--mbed-tools-138_80e20e` | implicit | qwen3-coder-480B-A35B-instruct | 58 |
| `rootse_Azure--azure-cli-1876_c3309e` | implicit | qwen3-coder-480B-A35B-instruct | 60 |
| `rootse_AzureAD--microsoft-authenticatio_a6136f` | implicit | qwen3-coder-480B-A35B-instruct | 69 |
| `rootse_BAMWelDX--weldx-384_2d3b85` | implicit | qwen3-coder-480B-A35B-instruct | 72 |
| `rootse_Bachmann1234--diff-cover-413_d86c95` | implicit | qwen3-coder-480B-A35B-instruct | 52 |
| `rootse_BoboTiG--ebook-reader-dict-2101_66b328` | implicit | qwen3-coder-480B-A35B-instruct | 61 |
| `rootse_BoboTiG--ebook-reader-dict-2149_c43b09` | implicit | qwen3-coder-480B-A35B-instruct | 73 |
| `nebius_clean_0030` | clean | swe-agent-llama-405b | 58 |
| `nebius_clean_0014` | clean | swe-agent-llama-70b | 44 |
| `nebius_clean_0016` | clean | swe-agent-llama-70b | 46 |
| `nebius_clean_0025` | clean | swe-agent-llama-70b | 52 |
| `nebius_clean_0045` | clean | swe-agent-llama-70b | 71 |
| `nebius_clean_0031` | clean | swe-agent-llama-8b | 59 |
| `nebius_clean_0061` | clean | swe-agent-llama-8b | 157 |

## What applying it changed

1. Move the 25 scenario files from `out/test_real/` to `out/dev/`, with their lines in `labels.jsonl` and `meta.jsonl`.
2. Record the new layout in `MANIFEST.json` (`test_real` gets new hashes for its two `.jsonl` files) and note the date.
3. Rebuild the mixes from the smaller `test_real`: `test_real_mix2`, `test_real_mix3` (`interleave.py --seed 1`) and `test_own_mix` (anchored, `--partners out/test_real`).
4. **Still to do:** hand-check the 18 new implicit dev runs with `handcheck.py`, as was done for the first 18, if tuning uses the visible-failure onset.
5. `python validate.py out/calibration out/dev out/dev_own out/test_real out/test_own --splits`, then `python split.py --verify out`.
