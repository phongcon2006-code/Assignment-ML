# Urban infrastructure failure risk (CSCU9M5)

Can inspection data help identify city blocks that will have an infrastructure failure during the monitoring period? This project compared three models using data from 456 blocks. Logistic regression performed best in validation. On the 92 test blocks, it **caught 30 of 34 failures, missed 4 and raised 8 false alarms**.


## How the model was chosen

1. **Set aside the test blocks.** The analysis used 364 blocks to develop the models and reserved 92 for testing. Both groups had a similar proportion of failures. In the [dataset](urbandata.csv), `failure = 1` means the block had a failure during the monitoring period.
2. **Compare three models.** The analysis tried 74 combinations of settings across logistic regression (14), decision trees (30) and neural networks (30). For each combination, it divided the development data into five groups, trained on four and scored the fifth. Each group took a turn, and the process ran ten times. All combinations used the same splits.
3. **Choose a model using F1.** F1 balances how many actual failures the model catches with how often its alerts are correct. A score of 1 is perfect. Logistic regression had the highest average F1 (0.901), just ahead of the best tree and neural network (both 0.898). The chosen settings were an L1 penalty and `C = 0.3`, which left seven nonzero model weights.
4. **Check the chosen model on the test blocks.** After training on all 364 development blocks, logistic regression scored **0.833 F1** on the test set. With only 92 test blocks, the estimate is uncertain (95% interval of 0.73 to 0.92). The same test blocks were scored after each project version, although model selection used only development data.

## What changes when the alert threshold is lower?

The model raises an alert when a block's risk score reaches the threshold. To compare thresholds, each development block received ten scores from models trained on other blocks. The analysis averaged those scores to give each block one prediction. These predictions came from a separate validation run from the one used to choose the model.

| Alert threshold | Failures caught (out of 134) | Failures missed | False alarms |
|---|---:|---:|---:|
| 0.5 | 120 | 14 | 11 |
| 0.3 | 130 | 4 | 22 |

On these development blocks, lowering the threshold caught 10 more failures and produced 11 more false alarms.

## How the inspection data was prepared

- **Measurements.** The model used eight numeric measurements, including moisture stress. During validation, each training group supplied the median used to fill missing readings and the values used to put measurements on a common scale.
- **Material flexibility.** Most development readings were between 24.9 and 40.5. Two inspectors each recorded exactly 91.157913, suggesting a data-entry issue. The analysis treated readings above 60 as missing. Any cutoff inside the gap would flag the same two readings. Keeping them gave the same validation F1 because the chosen model gave flexibility zero weight.
- **Season and inspection time.** The analysis corrected two typos (`sumer` and `morni7ng`) and gave each season and inspection window its own yes/no indicator. Treating seasons as numbers from 1 to 4 reduced validation F1 from 0.901 to 0.873.
- **Inspector ID.** The model excluded this field because it identifies the person carrying out the inspection. Including it changed validation F1 only slightly, from 0.9008 to 0.9013.

## Other checks and limitations

- When the full selection process was repeated on five different training subsets, logistic regression won four times. The average F1 on the blocks set aside in those rounds was 0.874.
- When each inspector's blocks were held out in turn, F1 ranged from 0.82 to 1.00. Combining those predictions gave an F1 of 0.91.
- The model relies heavily on season. It often raises false alarms in summer, and the data includes only one winter failure. A separate check found that the apparent difference for night inspections could be explained by chance.
- Flexibility and debris tended to rise together, as did precipitation and asset density. Removing one measurement shifted weight to its partner with little change in F1. The weights alone cannot tell us which conditions cause failures.

## How to reproduce the results

The analysis was tested with Python 3.13. From the folder containing this README, install the dependencies and run the scripts in order.

```powershell
python -m pip install scikit-learn==1.6.0 pandas==2.3.3 numpy==2.2.1 python-pptx==1.0.2 Pillow lxml threadpoolctl
python analyse.py
python evaluate.py
```

| Script | What it produces |
|---|---|
| `analyse.py` | Cleans the data, compares models and saves the scores to [results.json](poster_evidence/results.json). Takes about four minutes. |
| `evaluate.py` | Runs the extra checks on the development blocks and saves them to [evidence.json](poster_evidence/evidence.json). Takes about one minute. |
