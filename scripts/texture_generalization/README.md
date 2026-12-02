# Texture-generalization v2 training

All commands activate Conda environment `sr`; physical GPUs `1,3` are the
default distributed pair. SwanLab
uses the server-side login cache and no API key is stored in this repository.

```bash
cd /home/guoshuaile/pyproject/MambaIR-main
bash scripts/texture_generalization/00_check_environment.sh
bash scripts/texture_generalization/01_run_component_tests.sh 3
bash scripts/texture_generalization/02_start_smoke_screen.sh 1,3
bash scripts/texture_generalization/05_status.sh
bash scripts/texture_generalization/03_start_full_screen.sh 1,3
```

Attach with `screen -r texture_gen_v2_1_full_x4`, detach with `Ctrl-A D`, stop
with `bash scripts/texture_generalization/06_stop.sh`, and resume from the
two-file checkpoint policy with `04_resume_full_screen.sh 1,3`. After training,
run `07_test_all_screen.sh 1` for Set5, Set14, B100, Urban100, and Manga109.
