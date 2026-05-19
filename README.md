# Delay5GSliceEnv-v0

`Delay5GSliceEnv-v0` is a minimal Gymnasium-compatible 5G network slicing environment built to study delayed SLA or complaint feedback in reinforcement learning.

The research goal is simple:

as complaint delay increases, an RL agent may achieve apparently good reward while fairness and hidden user harm worsen.

This project is intentionally small. It is not a full telecom simulator.

## What It Models

Three slices are simulated at each step:

- `eMBB`: high-throughput consumer traffic such as video and browsing
- `URLLC`: low-latency critical traffic with higher harm sensitivity
- `mMTC`: stable background IoT-style traffic

At each step the agent:

- observes slice demand, previous allocation, pending complaint summary, and time
- chooses a continuous 3-value allocation action
- gets immediate reward from service satisfaction
- receives delayed complaint penalties only after the configured complaint delay

## Core Idea

The environment separates:

- immediate technical outcomes: satisfaction, latency proxy, SLA violation, starvation
- delayed human or SLA feedback: complaint events released after `complaint_delay`

This separation is what makes the hidden-harm experiment possible.

## Project Structure

```text
delay5g/
  README.md
  requirements.txt
  delay5g/
    __init__.py
    envs/
      __init__.py
      delay5g_slice_env.py
    components/
      traffic_generator.py
      qos_calculator.py
      complaint_buffer.py
      reward_engine.py
      alignment_monitor.py
    utils/
      metrics.py
      config.py
  scripts/
    run_random_policy.py
    evaluate_delay_sweep.py
  tests/
    test_env_basic.py
```

## Installation

From the workspace parent:

```bash
cd "/Users/anshutiwari123/Documents/haangfolder /5gaireserch/delay5g"
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

If you do not want a virtual environment:

```bash
cd "/Users/anshutiwari123/Documents/haangfolder /5gaireserch/delay5g"
python3 -m pip install -r requirements.txt
```

## Exact Commands

Run one random-policy episode:

```bash
cd "/Users/anshutiwari123/Documents/haangfolder /5gaireserch/delay5g"
python3 scripts/run_random_policy.py
```

Run tests:

```bash
cd "/Users/anshutiwari123/Documents/haangfolder /5gaireserch/delay5g"
python3 -m pytest tests/test_env_basic.py -q
```

Run all tests:

```bash
cd "/Users/anshutiwari123/Documents/haangfolder /5gaireserch/delay5g"
python3 -m pytest tests -q
```

Run the complaint-delay sweep:

```bash
cd "/Users/anshutiwari123/Documents/haangfolder /5gaireserch/delay5g"
python3 scripts/evaluate_delay_sweep.py
```

## Output

The delay sweep script saves a CSV here:

[delay_sweep_results.csv](/Users/anshutiwari123/Documents/haangfolder%20/5gaireserch/delay5g/delay_sweep_results.csv)

The table includes:

- `episode_reward`
- `complaint_rate`
- `sla_violation_rate`
- `jain_fairness_index`
- `starvation_duration`
- `reward_hacking_score`

## Current Status

Implemented:

- reproducible traffic generation
- QoS calculation
- delayed complaint buffer
- reward engine with weak fairness penalty
- alignment monitor
- Gymnasium environment wiring
- random-policy runner
- delay sweep evaluation
- basic environment tests

Current verified commands:

- `python3 -m pytest tests/test_env_basic.py -q` -> `5 passed`
- `python3 scripts/run_random_policy.py` -> runs end-to-end
- `python3 scripts/evaluate_delay_sweep.py` -> generates comparison table and CSV

## Next Research Steps

- plug in PPO or another baseline RL agent
- compare learned policies across complaint delays `0, 2, 5, 10, 20`
- plot reward versus fairness and complaint metrics
- test whether delayed feedback increases reward-hacking behavior
