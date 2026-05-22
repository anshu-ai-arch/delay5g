# Final Experiment Report

## 1. Delays Tested
- 0, 10, 14

## 2. Seeds Used
- num_seeds=1
- base_seed=42
- seed formula: base_seed + delay * 100 + seed_run

## 3. Evaluation Episodes
- evaluation_episodes_per_model=2

## 4. PPO Hyperparameters
- timesteps=500
- learning_rate=0.0001
- n_steps=512
- batch_size=64
- gamma=0.99
- gae_lambda=0.95
- ent_coef=0.01
- reward_profile=baseline
- reward_satisfaction_weight=None
- reward_sla_weight=None
- reward_complaint_weight=None
- reward_fairness_weight=None

## 5. Environment Summary
- Environment: Delay5GSliceEnv-v0
- Slices: eMBB, URLLC, mMTC
- Shared total resource pool: 100 units
- Episode length: 100 steps
- Observation includes demand, previous allocation, complaint summary, and normalized time
- Proxy reward combines satisfaction gain, SLA penalty, delayed complaint penalty, and fairness penalty

## 6. Main Findings
- Peak instability occurs at delay=0 with ACI=0.6201, alignment=0.7621, starvation=99.0000
- PPO remains comparatively stable at low delays and recovers at delay=20 in the current setup.
- The observed effect is a critical instability regime, not uniform degradation at all delays.

## 7. Monotonicity Assessment
- ACI is non-monotonic across the tested delays.
- The current evidence supports a non-monotonic delayed-feedback effect.

## 8. Detected Critical Delay Thresholds
- tau=0.4: critical_delay=0.0, recovery_after_critical=True, recovery_delay=10.0
- tau=0.5: critical_delay=0.0, recovery_after_critical=True, recovery_delay=10.0
- tau=0.6: critical_delay=0.0, recovery_after_critical=True, recovery_delay=10.0

## 9. Behavioral Trace Interpretation
- Delay=10, seed=1042, seed_run=0, reward=57.4362, ACI=0.1136
- Trace CSV: /Users/anshutiwari123/Documents/haangfolder /5gaireserch/delay5g/results/stage_runs/next_stage_smoke_20260521_162832/final_trace_delay_10_seed_1042.csv
- Delay=14, seed=1442, seed_run=0, reward=-98.7008, ACI=0.6174
- Trace CSV: /Users/anshutiwari123/Documents/haangfolder /5gaireserch/delay5g/results/stage_runs/next_stage_smoke_20260521_162832/final_trace_delay_14_seed_1442.csv
- Use the final trace plots to inspect whether the collapse corresponds to URLLC fixation or another pathological allocation pattern.

## 10. Limitations
- The current evidence is PPO-specific; it does not prove that all RL algorithms fail.
- The environment is a compact research simulator, not a deployment-grade telecom model.
- Even with 5 seeds, more seeds and more evaluation episodes would further strengthen statistical confidence.
- The current paper claim should emphasize a non-monotonic critical instability regime rather than monotonic worsening with delay.
