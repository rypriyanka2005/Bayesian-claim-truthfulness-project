# Part C: Quantile densities (Redivo, Viroli & Farcomeni 2023)

## 1. What a quantile distribution function is
A quantile function Q(u) = F^-1(u) gives the value x below which a share u of the data lies, for
u between 0 and 1. It describes a variable just as well as its density does, and the two are linked:
the density at x = Q(u) is f(Q(u)) = 1 / Q'(u). So any increasing Q (Q' > 0) defines a valid density,
without assuming a bell curve. In Naive Bayes we fit one Q per feature and class, turn it into
P(x | True) and P(x | False), and use the log ratio of the two as the evidence L_j.

## 2. What the paper does
**Estimation.** The paper uses a 4-parameter family, the generalised flattened logistic,
Q(u) = th0 + th1*u + th2*log(u) - th3*log(1-u). It is linear in the parameters, and the expected i-th
order statistic is a known linear combination of them (using digamma functions). So the parameters are
found by least squares of the sorted data on these expected order statistics, in closed form.
**Variable selection.** For each variable, a chi-squared test (4 degrees of freedom) checks whether the
parameters differ between the two classes. The p-values are corrected across variables with the
Benjamini-Hochberg (BH) procedure, and variables that do not differ are dropped.

## 3. How our version differs
| | Paper | Ours |
|---|---|---|
| Family | th0 + th1*u + th2*log(u) - th3*log(1-u) | th0 + th1*u - th2*log(1-u) + th3*log(u), with th1, th2, th3 >= 0 |
| Fitting | Ordinary least squares | Non-negative least squares (keeps Q' > 0, so the density is valid) |
| Variable test | Chi-squared test + BH | Both: the paper's chi-squared test (covariance from a parametric bootstrap) with BH, and our own permutation test (200 shuffles) with BH |

All fits are out-of-fold with speaker-grouped folds. Validation and test evidence uses a model fitted on
all of train only. Nothing was tuned on validation or test.

## 4. Results
**M4: full model with the 10 numeric columns replaced by each density's version**

| model | split | MCC | AUC | Brier | log_loss |
|---|---|---|---|---|---|
| M4 Gauss | valid | 0.23 | 0.67 | 0.249 | 0.798 |
| M4 Gauss | test | 0.234 | 0.671 | 0.252 | 0.795 |
| M4 Kde | valid | 0.232 | 0.672 | 0.249 | 0.795 |
| M4 Kde | test | 0.235 | 0.676 | 0.25 | 0.778 |
| M4 Quant | valid | 0.241 | 0.673 | 0.246 | 0.784 |
| M4 Quant | test | 0.214 | 0.669 | 0.252 | 0.789 |

**Variable test (features passing at 5%)**
- Permutation test, raw p < 0.05: sentiment_score, anger, joy, disgust, sad, cred_rate, lie_rate, log_total
- Permutation test, after BH: sentiment_score, anger, joy, disgust, sad, cred_rate, lie_rate, log_total
- Paper's chi-squared test, after BH: sentiment_score, anger, fear, disgust, sad, cred_rate, lie_rate, log_total
- Parametric-bootstrap p-value, after BH: sentiment_score, anger, fear, disgust, sad, cred_rate, lie_rate, log_total

The tests agree on seven features: sentiment_score, anger, disgust, sad, cred_rate, lie_rate and
log_total. They differ on two borderline cases: joy passes only the permutation test and fear passes
only the paper's chi-squared and bootstrap tests. sentiment_magnitude passes none.

**Evidence capacity J** (mean L_j on True minus mean L_j on False, out-of-fold)

| feature | J |
|---|---|
| cred_rate | 0.1466 |
| lie_rate | 0.1367 |
| anger | 0.0259 |
| log_total | 0.0128 |
| sad | 0.0105 |
| disgust | 0.0094 |
| sentiment_score | 0.0048 |
| fear | 0.0023 |
| joy | 0.0018 |
| sentiment_magnitude | 0.0015 |

**Conclusion.**The quantile density gives no clear gain over Gaussian or kernel densities. It is the
best of the three on validation (MCC 0.241, log-loss 0.784) but the worst on test MCC (0.214), and the
kernel density has the lowest test log-loss (0.778), so the differences are small and not consistent
across splits. The history features cred_rate and lie_rate carry by far the most evidence (J about
0.14 each). The affect features mostly pass the variable test (sentiment_score, anger, disgust and sad
in all three tests), so their True and False distributions do differ, but the evidence they add is
tiny (J at most 0.026). Statistically detectable is not the same as practically useful here.

## 5. Limitations
- Permutation p-values cannot go below 1/201 (about 0.005).
- History features are speaker-level, so claims by one speaker are not independent; shuffling claim
  labels ignores this, and both tests may be too optimistic for those features.
- cred_rate and lie_rate have many repeated values, but the quantile fit and the chi-squared test
  assume a continuous variable.
- The paper's test subsamples the larger class to equal size, so its p-values shift slightly with the seed.
- Our non-negativity constraint puts some parameters on the boundary, which makes the chi-squared
  approximation only rough; this is why we also report the bootstrap p-value.
