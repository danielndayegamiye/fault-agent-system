# Electrical Fault Detection and Diagnosis

Course project for AI in Energy Systems at Tennessee Tech University, built by
Daniel Ndayegamiye, Levi Spellmeyer, Sahaya Jestus Lazer and Srijan Khadka.

Given the three phase currents and voltages of a power line
(`Ia, Ib, Ic, Va, Vb, Vc`), two XGBoost models answer two questions:

1. **Detection:** is there a fault? One binary classifier.
2. **Diagnosis:** which conductors are involved? Four separate binary
   classifiers, one each for ground (G) and phases C, B and A. Their outputs
   form a four-digit fault code in the order G C B A. For example, `1001` is
   a phase A to ground fault and `0111` is a three-phase fault.

The repository also includes scripts that corrupt the test inputs (noise,
replay, drift and bias) to measure how accuracy degrades.

## Results

Held-out results over five random 80/20 stratified splits (seeds 0–4),
mean ± standard deviation. Run `python experiments/evaluate_seeds.py` to
reproduce them.

**Detection** (12,001 rows, 46% faults; 2,401 test rows per split)

| Model | Accuracy | F1 (fault) | ROC-AUC |
|---|---|---|---|
| XGBoost | 0.997 ± 0.001 | 0.997 ± 0.001 | ≈ 1.000 |
| Logistic regression | 0.721 ± 0.010 | | |
| Majority class | 0.542 | | |

**Diagnosis** (7,861 rows, 6 fault codes; 1,573 test rows per split)

| Model | Exact-match accuracy | Macro F1 |
|---|---|---|
| XGBoost, four binary models | 0.805 ± 0.002 | 0.704 ± 0.054 |
| Logistic regression (6-class) | 0.342 ± 0.007 | |
| Majority class | 0.301 | |

| Fault bit | G | C | B | A |
|---|---|---|---|---|
| Accuracy | 0.806 ± 0.002 | 0.999 ± 0.001 | 0.999 ± 0.001 | 1.000 ± 0.000 |

Phases are identified almost perfectly. Nearly all diagnosis errors come from
one pair of classes: three-phase faults with ground (`1111`) and without it
(`0111`). The model's choice between the two is close to a coin flip
(confusion matrix for seed 4):

| true \ predicted | 0000 | 0110 | 0111 | 1001 | 1011 | 1111 |
|---|---|---|---|---|---|---|
| 0000 | 472 | 0 | 0 | 1 | 0 | 0 |
| 0110 | 2 | 199 | 0 | 0 | 0 | 0 |
| 0111 | 0 | 0 | 57 | 0 | 1 | 161 |
| 1001 | 0 | 0 | 0 | 226 | 0 | 0 |
| 1011 | 0 | 0 | 0 | 0 | 226 | 0 |
| 1111 | 0 | 0 | 138 | 0 | 2 | 87 |

This is expected. In a balanced three-phase fault almost no current flows to
ground, so the six phase measurements carry little information about whether
ground is involved. Telling these two apart would need another signal, such as
zero-sequence or neutral current.

### Limitations

- The rows are samples from simulated waveforms, and the split is random by
  row. Neighbouring samples from the same simulated event can fall on both
  sides of the split, so these scores are likely optimistic for new events.
  A split by fault event would be a stricter test.
- The data are simulated. Nothing here has been tested on field measurements.
- The 50/50 confusion between `0111` and `1111` comes from the input
  features, so further tuning of these models is unlikely to remove it.

## Project structure

```
src/data/loader.py            CSV loading, stratified split, standard scaling
src/agents/detection_agent.py Binary fault detector (XGBoost)
src/agents/diagnostic_agent.py Four binary XGBoost models -> G C B A fault code
src/attacks/                  Input corruptions and robustness evaluator
experiments/run_pipeline.py   Train, evaluate and save both agents
experiments/evaluate_seeds.py Multi-seed held-out evaluation with baselines
experiments/run_attacks.py    Robustness evaluation under corrupted inputs
experiments/run_tests.sh      Batch of attack settings for run_attacks.py
models/                       Saved models (XGBoost JSON + meta.json)
```

## Setup

```bash
pip install -r requirements.txt
```

## Train and save the models

From the project root:

```bash
python experiments/run_pipeline.py \
    --detection data/detect_dataset.csv \
    --diagnostic data/classData.csv \
    --save-dir models/ \
    --n-estimators 300 \
    --learning-rate 0.05
```

This prints test accuracy and F1 for each agent and saves each one as a
directory with the XGBoost model in JSON and a `meta.json` file.

## Predict on new readings

The models are trained on standardized features: the loader fits a
`StandardScaler` on the training split. New readings must be transformed with
that same scaler before prediction. `run_pipeline.py` does not save the scaler
yet, so the example below refits it on the training split with the same seed.

```python
import numpy as np
from src.data.loader import load_data
from src.agents.detection_agent import DetectionAgent
from src.agents.diagnostic_agent import DiagnosticAgent

det_scaler = load_data("data/detect_dataset.csv", task="detection")["scaler"]
diag_scaler = load_data("data/classData.csv", task="multiclass")["scaler"]

det_agent = DetectionAgent.load("models/detection_agent")
diag_agent = DiagnosticAgent.load("models/diagnostic_agent")

# One reading: Ia, Ib, Ic, Va, Vb, Vc
reading = np.array([[10.5, -5.2, -4.8, 0.22, -0.11, -0.11]])

is_fault = det_agent.predict(det_scaler.transform(reading))[0]
fault_code = diag_agent.predict_labels(diag_scaler.transform(reading))[0]
print(f"Fault detected: {is_fault}  Fault code (G C B A): {fault_code}")
```

## Robustness under corrupted inputs

`run_attacks.py` applies noise injection, replay, drift and bias to the test
inputs and reports how each agent's accuracy changes:

```bash
python experiments/run_attacks.py \
    --detection data/detect_dataset.csv \
    --diagnostic data/classData.csv
```

`experiments/run_tests.sh` runs it across a range of severities and settings
and writes the output to `results/attack_results.txt`.
