# Who should get the message? Uplift models vs a response model

![Who should get the message?](docs/cover.png)

[![CI](https://github.com/nastkalugi3/criteo-uplift-targeting/actions/workflows/ci.yml/badge.svg)](https://github.com/nastkalugi3/criteo-uplift-targeting/actions/workflows/ci.yml)

[Русская версия](README.ru.md) · Author: Anastasia Kalugina · Code: MIT

A message (an ad, an e-mail, a call) costs money. A **response model** sends it to the people
most likely to visit. An **uplift model** sends it to the people who visit *because of* the
message. This project checks, on Criteo's public randomised experiment with 13,979,592 users,
whether the uplift model is worth the extra complexity.

## Short answer

- **Yes, when the budget is small.** With messages for 10% of users the S-learner finds
  **621 extra visits per 100,000 users against 526** for the response model
  (+96, 95% CI [+70, +126]). At 20% and 30% the two are tied.
- **In money**, if one visit is worth 50 messages: **214 vs 170** per 1,000 users
  (in units of one message), at budgets of 8% and 13% chosen on validation. Messaging
  everyone loses 610. The value of a visit is an assumption; the table below varies it.
- **The plain A/B difference overstates the effect by about 40%**: 1.05 pp naive vs
  **0.75 pp** [0.71, 0.80] after correcting for the groups not being quite comparable.
- **Nobody reacts badly.** No decile shows a negative effect, so "do not disturb"
  segments are not supported by this data.
- **For conversions the response model is as good or better** (Qini 0.18 vs 0.17, tied).

![Gain curves](reports/figures/gain_curves.png)

## Data and checks before modelling

[Criteo Uplift Prediction Dataset v2.1](https://huggingface.co/datasets/criteo/criteo-uplift):
85% of users were eligible to see ads, 15% were held out. Outcomes: `visit` (4.70%) and
`conversion` (0.29%). The data are not stored here (CC BY-NC-SA 4.0); the code downloads
them and checks the SHA-256.

| Check | Result | What follows |
|---|---|---|
| Missing values, row count | 0 missing; 13,979,592 rows | as documented |
| Same feature vector in several rows | 2.8M rows (20%) share a vector with another row | split by a hash of the features, so a profile never sits in train and test |
| `exposure` (saw the ad) | only in the treated group, decided after treatment | not used: it would leak the answer |
| Can features predict treatment? | yes, slightly: AUC 0.511, propensity 0.82 to 0.96 | Criteo pooled several tests; all metrics use inverse-propensity weights |

Split: 50% train (6.99M), 20% validation (2.80M), 30% test (4.19M). The choices, metric and
selection rule were written into [PROTOCOL.md](PROTOCOL.md) and committed before training.

## Models

All on LightGBM with the same parameters, so the comparison is about the method:

| Model | Idea in one line |
|---|---|
| Response | P(visit); ignores treatment |
| S-learner | one model, treatment as a feature; uplift = prediction with minus without |
| T-learner | separate models for treated and control |
| X-learner | models what T leaves unexplained, blended by propensity |
| DR-learner | regression on a doubly robust pseudo-effect, cross-fitted |
| Random | a score that knows nothing; the floor |

Selection: the highest weighted Qini on validation (S-learner 0.0727; X 0.0704; DR 0.0712;
response 0.0683; T 0.0637). The test set was then opened once.

## Results on the test set (4.19M users)

Qini coefficient: 0 is random, 1 is a perfect order. Intervals: 200 paired Poisson-bootstrap
replicates.

| Model | Qini, weighted [95% CI] | Qini, plain | Extra visits per 100k at 10% | at 20% |
|---|---|---|---|---|
| **S-learner (chosen)** | **0.076** [0.071, 0.082] | 0.091 | **621** [589, 657] | 702 |
| X-learner | 0.077 [0.071, 0.082] | 0.092 | 627 | 706 |
| DR-learner | 0.076 [0.070, 0.081] | 0.090 | 606 | 704 |
| Response model | 0.073 [0.068, 0.078] | 0.086 | 526 [487, 570] | 689 |
| T-learner | 0.068 [0.063, 0.074] | 0.084 | 587 | 675 |
| Random | −0.002 [−0.005, 0.002] | −0.002 | 79 | 147 |

Paired difference from the response model, weighted Qini: S-learner +0.0033 [+0.0004, +0.0066];
X +0.0035 [−0.0002, +0.0071]; DR +0.0026 [−0.0003, +0.0059]; T −0.0047 [−0.0086, −0.0000].
So only the S-learner is (narrowly) better over the whole curve; the clear gain is at the top.
On test the X-learner is level with it (0.0766 vs 0.0765): the choice was made on validation
and not revised.

**Profit per 1,000 users** in units of one message, budget chosen on validation:

| One visit is worth | Message everyone | Response model | S-learner |
|---|---|---|---|
| 20 messages | −844 | 12 [6, 17] at 5% | **47** [42, 52] at 5% |
| 50 messages | −610 | 170 [149, 191] at 13% | **214** [197, 233] at 8% |
| 100 messages | −220 | 489 [437, 534] at 20% | 527 [493, 562] at 11% |
| 200 messages | +561 | 1,178 [1,074, 1,268] at 20% | 1,207 [1,111, 1,307] at 22% |

The cheaper a visit, the more the better ranking matters; at high values both models
simply message more people and the difference disappears.

## Where the model is right and where it is not

![Deciles](reports/figures/deciles.png)

- Calibration is good where it matters: top decile predicted 6.1 pp, measured 6.2 pp.
- Deciles 4 to 10 react by at most 0.13 pp. The model's negative predictions (decile 10,
  −0.04 pp) are not real: the measured effect there is +0.05 pp.
- The response model picks a different top: users who visit 32% of the time anyway, against
  23% in the S-learner's top decile. Part of its "best" users would come without the message.

Sanity checks: random score Qini −0.002 [−0.005, 0.002]; placebo (control users with a fake
treatment flag) −0.001 [−0.013, 0.013]. Both are zero, as they should be.

## Compared with public work on the same data

| Source (licence) | Their result | Ours | Comment |
|---|---|---|---|
| [Bytebard089/criteo-uplift](https://github.com/Bytebard089/criteo-uplift) (MIT) | S-learner best, weighted Qini 0.073; corrected effect 0.73 pp | 0.076; 0.75 pp | same conclusions, independent code; no response baseline there |
| [ModitMalhotra/uplift-bench](https://github.com/ModitMalhotra/uplift-bench) | all models tied with the response model on 400k test users | tied over the whole curve, better at 10% | our test set is 10 times larger, so the top difference becomes visible |
| [muyicao07/criteo-ab-uplift](https://github.com/muyicao07/criteo-ab-uplift) (MIT) | plain normalised Qini: X 0.090, response 0.084 | X 0.092, response 0.086 | close |

No code from these repositories was copied; they were used to set expectations and check results.

## Limitations

- Features are anonymised, so the model says *who* to target, not *why*.
- The weighting assumes the 12 features capture how the pooled tests differ. Naive, weighted
  and doubly robust estimates point the same way but this cannot be proven from the data.
- Criteo deliberately distorted the effect level of this file; absolute numbers describe the
  dataset, not advertising in general.
- The value of a visit is not in the data; the profit table shows four assumed values.
- The S-learner reached 598 of its 600-tree cap; it was not retuned after the test (see the protocol).

## Run

Python 3.12+, about 8 GB RAM; on 2 CPU cores training takes about 45 minutes and evaluation 15.

```bash
pip install -r requirements-dev.txt
PYTHONPATH=src python -m uplift_criteo.train      # download, split, fit, score
PYTHONPATH=src python -m uplift_criteo.evaluate   # select on validation, test once
PYTHONPATH=src python -m uplift_criteo.plots      # figures
pytest -q && ruff check .                          # 14 tests, lint
```

```
src/uplift_criteo/  config.py, data.py, learners.py, metrics.py, evaluate.py, plots.py
tests/              metrics vs scikit-uplift, learners on data with a known effect, pipeline
reports/            results.json, decile tables, curves, figures
notebooks/          01_results.ipynb: the results with comments
PROTOCOL.md         decisions fixed before training
```

Data: Diemert, Betlei, Renaudin, Amini. *A Large Scale Benchmark for Uplift Modeling.*
AdKDD 2018. Criteo AI Lab, CC BY-NC-SA 4.0.
