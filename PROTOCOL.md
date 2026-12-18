# Evaluation protocol

Written before any model was trained. Later changes are listed at the bottom with a reason.

**Question.** A message (ad) costs money. Which users should get it, so that the number of
*extra* visits caused by it is as large as possible?

**Baseline to beat.** A response model: P(visit | x), treatment ignored. Public work on this
dataset reports that it is close to uplift models, so beating random targeting is not enough.

| Choice | Decision | Reason |
|---|---|---|
| Outcome | `visit`; `conversion` is a secondary read-out of the same rankings | conversion is 0.29%, too rare to select models on |
| Forbidden column | `exposure` | it happens after treatment and exists only for treated users |
| Split | 50% train, 20% validation, 30% test by a hash of the 12 features | about 20% of rows share their feature vector with another row; identical users must not sit on both sides |
| Candidates | response, S-, T-, X-, DR-learner (LightGBM), random score | from simple to complex |
| Primary metric | Qini coefficient with inverse-propensity weights | the features slightly predict treatment in this file, so the plain Qini also rewards that imbalance |
| Also reported | plain Qini, extra visits per 100,000 users at 10/20/30% budget | comparable with public results; readable by a business owner |
| Selection | best primary metric on validation, then the test set is opened once | no tuning on test |
| Uncertainty | 200 Poisson-bootstrap replicates, same weights for all models (paired) | differences between models are much smaller than their separate intervals |
| "Better" means | the 95% interval of the paired difference excludes 0 | otherwise it is reported as a tie |
| Budget rule | share of users chosen on validation for a given value/cost ratio, applied to test | prices are not in the data, so the ratio is an assumption and is varied |

**Sanity checks.** Random score must give Qini near 0. Placebo: give control users a fake
treatment flag; the chosen model must give Qini near 0 there.

## Changes after the first run

None of the choices above was changed after the test set was opened.

One observation for the next run, not acted on: the S-learner stopped at 598 of the
600-tree cap, so it may be slightly under-fitted. Raising the cap now would mean tuning
after seeing the test result.
