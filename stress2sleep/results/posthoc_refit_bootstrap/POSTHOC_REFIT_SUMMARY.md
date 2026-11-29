# POST-HOC robustness check (not pre-specified): refit cluster bootstrap for the E12 and E14 TOST intervals

**Post-hoc, not pre-specified.** The pre-specified intervals keep the out-of-fold models fixed and resample participants only, which understates the uncertainty. Here every resample draws participants with replacement (n draws), re-runs leave-one-participant-out on the resample and recomputes the effect; all copies of a participant drawn more than once are held out together in the same fold, so no person is in both training and test. 500 resamples, seed 20240601, 90% percentile CI.

## E12: PMData ridge stress effect (SE points per stress level), bound +-0.50

- 16 participants, 1414 nights. Point estimate -0.017 (the pre-specified fixed-model estimate is -0.017).
- Pre-specified fixed-model 90% CI: -0.074 to +0.053 (width 0.127).
- **Refit bootstrap 90% CI: -0.240 to +0.267** (width 0.507; bootstrap mean -0.000, SD 0.162). **It lies inside +-0.50.** One-sided bootstrap p-values 0.0040 (lower) and 0.0060 (upper), TOST p = 0.0060.
- Permutation-null cross-check (199 permutations for E12, run here): null SD 0.166; estimate +-1.645 SD = -0.29 to +0.26, inside +-0.50.

## E14: LifeSnaps ridge tension effect (SE points, share 0 vs 1), bound +-0.80

- 31 participants, 1447 nights. Point estimate +0.032 (the pre-specified fixed-model estimate is +0.032).
- Pre-specified fixed-model 90% CI: +0.017 to +0.048 (width 0.031).
- **Refit bootstrap 90% CI: -0.320 to +0.388** (width 0.707; bootstrap mean +0.041, SD 0.219). **It lies inside +-0.80.** One-sided bootstrap p-values 0.0020 (lower) and 0.0020 (upper), TOST p = 0.0020.
- Permutation-null cross-check (199 permutations, from E14): null SD 0.269; estimate +-1.645 SD = -0.41 to +0.47, inside +-0.80.

Limitations: with 16 (E12) and 31 (E14) participants the bootstrap is approximate; each resample contains roughly 63% of the distinct participants, so the refit models are trained on fewer people than the original; the effect describes the model, not a causal effect.
