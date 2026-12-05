# TextureGeneralizationMambaIR v3 scripts

Run from the repository root or call scripts by absolute path.

1. `bash scripts/texture_generalization_v3/01_run_tests.sh GPU`
2. `bash scripts/texture_generalization_v3/02_start_smoke_screen.sh GPU`
3. After v2.1 finishes and its final EMA best is frozen, start the two-GPU
   continuation with `bash scripts/texture_generalization_v3/03_start_finetune_screen.sh 0,2`.
4. Run all five benchmarks with
   `bash scripts/texture_generalization_v3/04_test_all_screen.sh GPU`.
5. Inspect screens, GPUs and the latest log with
   `bash scripts/texture_generalization_v3/05_status.sh`.

The v3 run is an 80k low-learning-rate continuation from v2.1, not another
500k random-initialization run. Do not start it before component tests, smoke
training and a frozen final v2.1 checkpoint all pass.

The launcher verifies the frozen 445k checkpoint hash and its `params_ema`
payload before starting. It also enables BasicSR auto-resume, so rerunning the
same command resumes the latest v3 state instead of silently restarting.
