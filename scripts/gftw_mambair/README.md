# GFTW-MambaIR training scripts

All scripts activate the `sr` Conda environment and run from the repository
root. SwanLab credentials are never stored in this directory; complete
`swanlab login` once on the server before starting a cloud run.

## Main workflow

```bash
cd /home/guoshuaile/pyproject/MambaIR-main
bash scripts/gftw_mambair/00_check_environment.sh
bash scripts/gftw_mambair/01_run_component_tests.sh 1
bash scripts/gftw_mambair/02_start_full_screen.sh 1
bash scripts/gftw_mambair/04_status.sh
screen -r gftw_full_x4
```

Detach from screen with `Ctrl-A`, then `D`. Stop with
`06_stop_full.sh`. Resume from the latest `.state` checkpoint with
`03_resume_full_screen.sh`.

After training, run the five-dataset benchmark with
`07_test_all_screen.sh`. Run individual 500k ablations with:

```bash
bash scripts/gftw_mambair/08_start_ablation_screen.sh baseline 1
bash scripts/gftw_mambair/08_start_ablation_screen.sh fdsr 1
bash scripts/gftw_mambair/08_start_ablation_screen.sh ftg 1
bash scripts/gftw_mambair/08_start_ablation_screen.sh lrwb 1
```

Omit the GPU id to select the card with the most free memory automatically.
Do not launch multiple 500k runs on the same physical GPU.
