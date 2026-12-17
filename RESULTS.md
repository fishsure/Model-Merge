# Five-expert results and scoring audit

[Original metrics](results/reference.json) preserve the historical scores. [Re-scored metrics](results/rescored.json) use the same saved generations with main-thread SynLogic verification. Only SynLogic accuracy and the derived five-domain mean change. All other metrics below come from the historical runs.

## Why two versions?

The pinned SynLogic `operation` verifier calls `math_verify.parse`. Its default signal timeout raises a ValueError outside the main thread, which the upstream verifier catches as a wrong answer. Replaying these puzzles in a worker thread reproduced the historical results. Running the verifier in the main thread recovered 6 or 7 correct answers per model out of 350. This is a scoring correction, not a gain from training. Use the same verification protocol for every model, including any newly evaluated experts.

We matched all 350 puzzle records by question and checked their metadata for each of the 14 runs. The public release contains aggregate numbers only. To audit your own cached responses, after preparing SynLogic run one of the following.

```bash
python rescore.py runs/ta_sum/synlogic
python rescore.py /path/to/verl/validation/0.jsonl
```

## Re-scored results

Accuracy and success rates are percentages. The last two columns give the previous SynLogic and average scores for comparison. Rankings from one rollout per item carry sampling and environment noise.

| Method | SKE | SynLogic | SW Score | SW Succ. | ALF Seen | ALF Unseen | WS Score | WS Succ. | Avg. | Old SynLogic | Old Avg. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| average | 60.25 | 60.57 | 2.38 | 0.00 | 59.29 | 58.96 | 68.13 | 64.50 | 48.89 | 58.86 | 48.54 |
| task_arithmetic | 68.89 | 67.43 | 35.87 | 60.47 | 82.14 | 82.09 | 82.97 | 80.00 | 71.78 | 65.71 | 71.44 |
| ties | 71.85 | 70.86 | 48.31 | 67.12 | 79.29 | 80.60 | 23.68 | 21.50 | 62.26 | 68.86 | 61.86 |
| dare_linear | 69.88 | 66.57 | 38.48 | 62.40 | 82.86 | 83.58 | 84.00 | 81.50 | 72.71 | 64.86 | 72.37 |
| dare_ties | 71.85 | 67.14 | 52.94 | 69.71 | 95.71 | 93.28 | 65.44 | 62.50 | 73.14 | 65.14 | 72.74 |
| ram | 69.63 | 70.86 | 46.18 | 65.70 | 81.43 | 85.82 | 43.60 | 41.00 | 66.16 | 68.86 | 65.76 |
| ram_plus | 73.33 | 71.43 | 46.91 | 66.19 | 82.86 | 82.84 | 40.32 | 38.00 | 66.36 | 69.43 | 65.96 |
| sce | 65.43 | 58.00 | 2.37 | 0.00 | 32.86 | 19.40 | 32.23 | 30.00 | 35.91 | 56.00 | 35.51 |
| resmerge | 62.22 | 59.71 | 2.37 | 0.00 | 62.86 | 61.19 | 78.81 | 75.50 | 51.89 | 58.00 | 51.55 |
| cusd_ta | 68.64 | 64.29 | 32.96 | 58.93 | 79.29 | 82.09 | 83.60 | 80.50 | 70.61 | 62.29 | 70.21 |
| dare_ties_svc | 70.12 | 68.29 | 47.30 | 66.74 | 93.57 | 88.81 | 75.41 | 73.00 | 73.87 | 66.57 | 73.52 |
| scf_rkl | 58.02 | 52.86 | 2.37 | 0.00 | 44.29 | 33.58 | 93.23 | 91.50 | 48.26 | 51.14 | 47.92 |
| ta_sum | 69.88 | 66.86 | 54.42 | 70.04 | 96.43 | 97.01 | 85.56 | 81.50 | 77.00 | 64.86 | 76.60 |
| ta_search | 69.63 | 66.00 | 53.69 | 68.83 | 96.43 | 96.27 | 88.04 | 84.50 | 77.06 | 64.00 | 76.66 |
