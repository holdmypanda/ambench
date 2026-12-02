# State-based ACT for CabinetPickPlace

This policy learns from successful rollouts of the scripted FAHexa cabinet controller. It uses end-effector position, gripper width, can position, reset-time positions and elapsed episode time. The scene camera is optional and only records video.

Run these commands from the repository root with the AM-Bench Isaac Lab environment and LeRobot 0.4.4 active. Each collection batch increments the seed. Training holds out all episodes from the highest successful collection seed.

```bash
family=ambench_learn.policies.cabinet_act
run_dir=outputs/act/cabinet-from-scratch
python -m "$family.eval" --mode collect --seed 3100 --batches 4 --num-envs 12 --run-dir "$run_dir"
python -m "$family.train" --collection-seed 3100 --steps 5000 --batch-size 128 --run-dir "$run_dir"
python -m "$family.eval" --mode eval --seed 7300 --num-envs 12 --checkpoint "$run_dir/training/best.pt" --run-dir "$run_dir"
python -m "$family.eval" --mode eval --seed 8300 --num-envs 1 --video --checkpoint "$run_dir/training/best.pt" --run-dir "$run_dir"
```

On the vGPU used for the reference run, both simulator modes were launched with `--kit-args=--/rtx/verifyDriverVersion/enabled=false`.

The reference run used 36 successful training trajectories and 12 validation trajectories. At step 5,000 the held-out 95th percentile end-effector target error was 3.74 mm. In closed-loop evaluation, all 12 environments at reset seed 7300 and the single environment at seed 8300 opened the drawer, lifted the can and placed it on the drawer within the 60-second episode. Evaluation writes per-episode criteria and optional video under `evaluation/` in the run directory.
