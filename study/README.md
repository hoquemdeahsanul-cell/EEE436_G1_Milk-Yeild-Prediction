# Milk yield prediction in crossbred dairy cows in Bangladesh
EEE436(1), Group 01 • Md Eahsanul Hoque, Md Iyanur Rahman, Md Sowad Molla

Estimate daily litres per cow from heat band and genetic group for milk collection planning. This is a new grouped analysis. Do not combine the results with the earlier row-split reports.

## Data
[Related Mendeley deposit](https://doi.org/10.17632/954f6g36sb.2) and [Savar study](https://doi.org/10.1016/j.anopes.2026.100139). Accessed 16 December 2026. See report for attribution and limits. data/source_train.csv and data/source_test.csv are the user-supplied three-column files. data/records.csv contains only the needed five columns of the supplied Excel workbook, with original animal codes. Reproduction requires no additional workbook. Optional reconstruction from the original 13-column file uses python extract.py "path/to/workbook.xlsx". This checks the two original sequences with split seed 42. Never use the source CSV membership as the validation split.
## Execution
Use Python 3.12 in the extracted root directory. The run used the CPU build of XGBoost 3.0.4. On Linux x86-64 xgboost-cpu==3.0.4 can replace xgboost==3.0.4. Install only one build.
```
python -m pip install -r requirements.txt
python study.py
python plots.py
python checks.py
python forest_check.py
```
Alternatively launch python -m notebook and run Grouped_Milk_Yield.ipynb top to bottom with study.py and plots.py in the same directory. Randomized searches take several minutes on some computers. All paths are relative.
## Analysis
The split function writes grouped_train.csv and grouped_test.csv in data/. Seed 436 assigns 7/3 cows per genetic group. Each outer validation fold holds out five animals. Forest and XGBoost are tuned on grouped inner folds. Test rows only score the selected procedure and fixed comparators. Earlier work already inspected the same source records. Reanalysis cannot replace a fresh external study.
## Outputs
results/ contains 7 PNGs, comparison.csv, folds.csv, both search tables, cells.csv, predictions.csv, importance.csv and errors by cow, group and band. Bias means observed minus predicted. Forest and XGB denote tuned models. Linear led CV at 0.4530 L and achieved 0.5071 L test MAE. XGBoost nearly tied on CV. The forest scored lowest test MAE at 0.5026 L. AI assisted with analysis, code and report. See the declaration at the end of the report.

## Additional checks
The training-only features and lookup validation results are in results/feature_cv.csv. The lookup test prediction is in all_predictions.csv. The 20,000 grouped draws use seed 436. The results/intervals.csv columns ML, MU and RL, RU are lower and upper 95% percentile limits for MAE and RMSE, respectively. The paired interval for linear minus lookup MAE is printed by checks.py. See flags.csv, eda.csv and forest_audit.csv for outlier, group and tree checks. The selected linear model is unchanged. Original test observations had been examined before this revision. No claim of a new external trial is made.
