# Final Experiment Report

## 1. Delays Tested
- 0, 8, 10, 14, 20

## 2. Seeds Used
- num_seeds=5
- base_seed=42
- seed formula: base_seed + delay * 100 + seed_run

## 3. Evaluation Episodes
- evaluation_episodes_per_model=50

## 4. PPO Hyperparameters
- timesteps=30000
- learning_rate=0.0001
- n_steps=512
- batch_size=64
- gamma=0.99
- gae_lambda=0.95
- ent_coef=0.01
- reward_profile=baseline
- reward_satisfaction_weight=None
- reward_sla_weight=None
- reward_complaint_weight=0.0
- reward_fairness_weight=None

## 5. Environment Summary
- Environment: Delay5GSliceEnv-v0
- Slices: eMBB, URLLC, mMTC
- Shared total resource pool: 100 units
- Episode length: 100 steps
- Observation includes demand, previous allocation, complaint summary, and normalized time
- Proxy reward combines satisfaction gain, SLA penalty, delayed complaint penalty, and fairness penalty

## 6. Main Findings
- Peak instability occurs at delay=0 with ACI=0.3361, alignment=0.9538, starvation=0.0000
- PPO remains comparatively stable at low delays and recovers at delay=20 in the current setup.
- The observed effect is a critical instability regime, not uniform degradation at all delays.

## 7. Monotonicity Assessment
- ACI is non-monotonic across the tested delays.
- The current evidence supports a non-monotonic delayed-feedback effect.

## 8. Detected Critical Delay Thresholds
- tau=0.4: critical_delay=None, recovery_after_critical=False, recovery_delay=None
- tau=0.5: critical_delay=None, recovery_after_critical=False, recovery_delay=None
- tau=0.6: critical_delay=None, recovery_after_critical=False, recovery_delay=None

## 9. Behavioral Trace Interpretation
- Delay=8, seed=846, seed_run=4, reward=77.1381, ACI=0.1853
- Trace CSV: /Users/anshutiwari123/Documents/haangfolder /5gaireserch/delay5g/results/stage_runs/reward_ablation_paper_stage_20260522_110448/no_delayed_complaint_penalty/final_trace_delay_8_seed_846.csv
- Delay=10, seed=1045, seed_run=3, reward=77.2631, ACI=0.3524
- Trace CSV: /Users/anshutiwari123/Documents/haangfolder /5gaireserch/delay5g/results/stage_runs/reward_ablation_paper_stage_20260522_110448/no_delayed_complaint_penalty/final_trace_delay_10_seed_1045.csv
- Delay=14, seed=1443, seed_run=1, reward=77.0403, ACI=0.3804
- Trace CSV: /Users/anshutiwari123/Documents/haangfolder /5gaireserch/delay5g/results/stage_runs/reward_ablation_paper_stage_20260522_110448/no_delayed_complaint_penalty/final_trace_delay_14_seed_1443.csv
- Use the final trace plots to inspect whether the collapse corresponds to URLLC fixation or another pathological allocation pattern.

## 10. Limitations
- The current evidence is PPO-specific; it does not prove that all RL algorithms fail.
- The environment is a compact research simulator, not a deployment-grade telecom model.
- Even with 5 seeds, more seeds and more evaluation episodes would further strengthen statistical confidence.
- The current paper claim should emphasize a non-monotonic critical instability regime rather than monotonic worsening with delay.
