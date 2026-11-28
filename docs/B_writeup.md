# Member B: Feature selection and weighted evidence ensemble

## Methods

M3 calculates ROC AUC for each of the 17 training out-of-fold (OOF) evidence columns. For each candidate threshold (0, 0.505, 0.51, 0.52, 0.53, 0.54), it retains features whose AUC meets the threshold and scores the training rows as the training prior log-odds plus the retained LLR sum. The threshold is selected by minimum training OOF log-loss. The selected threshold was **0.54**, retaining `party`, `venue`, `anger`, `cred_rate`, `lie_rate`, and `text`. Validation and test are evaluated at score threshold zero and are not used for selection.

M5 groups those selected feature LLRs into history, context, affect, and text. It fits an intercept and four group weights by Bernoulli maximum likelihood using the project's hand-written Newton–Raphson helper. Training log-odds are generated with the five supplied speaker-grouped folds: each fold is scored using parameters fitted to the other four. The final fit uses all training rows for validation and test scores.

## Peretz et al. comparison

Peretz, Koren and Koren's 2024 Naive Bayes Enrichment Method (NBEM) invokes AutoTFS threshold learning to identify a significant feature subset. It assigns normalized rank-based weights to selected features and a base weight to unselected features, divides features into Boolean, categorical, and numerical subsets, trains a type-appropriate Naive Bayes model per subset, and combines their class predictions using the sum of feature weights for each type. The paper's binary-target output includes a factor of one third. The article cites AutoTFS but does not provide its complete selection procedure, so this project does not claim to reproduce AutoTFS or the full NBEM algorithm.

The notebook includes a **Peretz-style project adaptation**, explicitly not the original algorithm. It uses the M3-selected feature list and existing LLRs, applies the paper's normalized rank-weight expression to selected features and base weights to unselected features, and checks that all feature weights sum to one. Representation types are mapped consistently: categorical (`party`, `job`, `state`, `subject`, `venue`, `senti_label`), numerical (the ten continuous affect/history evidence columns), Boolean (none), and a separate project-specific text extension (`text`). Type weights are summed over those same feature subsets, and each type score includes only its mapped selected features. The type-weighted LLR is then calibrated with an intercept and scalar temperature using training OOF data to produce probability-compatible log-odds. This differs from the paper's type-specific NB class predictions and binary decision score. M5 instead groups features by evidence source (history/context/affect/text) and estimates four unrestricted group coefficients plus an intercept directly from the evidence sums. Both project models remain probabilistic; neither uses a sklearn classifier.

## Results

All values below are from the executed `code/B_ensemble.ipynb` and use the project metric names. Classification uses score threshold zero.

| Model | Split | Accuracy | Balanced accuracy | MCC | AUC | Brier | Log-loss |
|---|---|---:|---:|---:|---:|---:|---:|
| M3 AUC-selected features | Validation | 0.654716 | 0.606450 | 0.213562 | 0.674400 | 0.236687 | 0.729605 |
| M3 AUC-selected features | Test | 0.642463 | 0.614098 | 0.226157 | 0.670496 | 0.241506 | 0.738839 |
| M5 Original | Validation | 0.684334 | 0.563079 | 0.177762 | 0.674348 | 0.202858 | 0.590434 |
| M5 Original | Test | 0.666930 | 0.566235 | 0.185445 | 0.674046 | 0.210065 | 0.607182 |
| M5 Quantile | Validation | 0.685113 | 0.566714 | 0.183761 | 0.670811 | 0.203192 | 0.591073 |
| M5 Quantile | Test | 0.668508 | 0.571979 | 0.194134 | 0.673458 | 0.209812 | 0.606321 |
| Peretz-style project adaptation | Validation | 0.682775 | 0.553365 | 0.162166 | 0.670228 | 0.204130 | 0.594117 |
| Peretz-style project adaptation | Test | 0.656669 | 0.544224 | 0.140384 | 0.674370 | 0.210829 | 0.609677 |

M5 Quantile replaces the ten numerical LLR columns with C's supplied quantile LLR files, keeps the M3 feature set fixed, and refits the weighted model. Thus, the selected affect and history evidence use quantile estimates where applicable; no C density model is rerun.

For validation, M5 Original has AUC 0.674348 and log-loss 0.590434; M5 Quantile has AUC 0.670811 and log-loss 0.591073. For test, the corresponding values are 0.674046/0.607182 and 0.673458/0.606321. Quantile evidence slightly lowers AUC on both splits; log-loss is slightly worse on validation and slightly better on test.

The leave-one-group-out validation experiment refits the model for each case. Removing text caused the largest decline (AUC change -0.044146; log-loss change +0.020147). Removing history, context, or affect also slightly reduced AUC and increased log-loss. No group's removal improved either metric.

The learned M5 Original parameters are bias -0.566740, history 0.361858, context 0.545335, affect 0.168814, and text 0.213891. All four weights are positive and below one, shrinking the corresponding summed evidence relative to unit weights. Context has the largest fitted weight and affect the smallest; this coefficient comparison should be interpreted alongside the different scales and contents of each group's LLR sums.

The corrected Peretz-style project adaptation scored validation AUC/log-loss of 0.670228/0.594117 and test AUC/log-loss of 0.674370/0.609677. M5 Original had lower log-loss on both splits and higher validation AUC; the Peretz-style adaptation had a test AUC higher by 0.000324. The corrected adaptation's training-only calibration intercept and temperature were -0.578779 and 0.926866. Its active normalized type weights were categorical 0.298851, numerical 0.505747, and text extension 0.195402; Boolean has no current feature. Each active type weight sums only the M3-retained features represented in that type, matching the LLRs that enter its score. This is evidence for this dataset and implementation only, not a reproduction or general test of NBEM.

## Deliverables and checks

- `shared/results_B.csv`: same column schema as `shared/results_A.csv`, with M3, M5 Original, M5 Quantile, and Peretz-style adaptation validation/test rows.
- `shared/ensemble_scores_train_oof.csv`, `shared/ensemble_scores_valid.csv`, `shared/ensemble_scores_test.csv`: `ID,score` where score is M5 Original log-odds; training scores are supplied-fold OOF.
- `shared/weights_B.csv`: learned M5 Original bias, four weights, and selected M3 threshold.
- `outputs/figB_leave_one_group_out.png`: validation comparison for full M5 and four leave-one-group-out fits.

The full B notebook was executed after the exports were added. It checked results columns against A's results schema, verified score-file IDs and row order against the matching labels, checked all scores for NaN/infinity, verified the weights table shape, and confirmed the ablation figure exists. No data or notebook from A or C was modified, and no commit or push was made.
