# Predicting Crab Age: Comparative Analysis of Machine Learning Regression Models

A comparison of four regression models (Multiple Linear Regression, Random Forest, XGBoost, and Support Vector Regression) for predicting the age of farmed crabs from their physical measurements. Each model is evaluated with and without Principal Component Analysis (PCA).

Author: Matthew Rivers, University of Tampa (Data Science, DSC 201 Applied Data Science final project, December 2026)

## Motivation

Commercial crab farmers need to know when to harvest. Beyond a certain age, crabs add little physical growth, so harvesting at that point can cut hosting costs and raise profit. This project predicts age (in months) from physical attributes so that farmers can make that decision.

## Dataset

- **Source:** Kaggle, uploaded by Gursewak Singh Sidhu (`CrabAgePrediction.csv`). The file is not included in this repository. Download it from Kaggle and place it in the project root.
- **Size:** 3,893 crabs and 9 columns before cleaning.
- **Features:**
  - `Sex` (M, F, or I for indeterminate)
  - `Length`, `Diameter`, `Height` (feet)
  - `Weight`, `Shucked Weight`, `Viscera Weight`, `Shell Weight` (ounces)
- **Target:** `Age` (months, integer)

## Pipeline

1. **Cleaning**
   - Removed 2 crabs with `Height == 0`, which is physically impossible.
   - Removed 142 crabs where the shucked, viscera, and shell weights add up to more than the total `Weight`.
   - Final dataset: 3,749 crabs.
2. **Feature engineering**
   - One-hot encoded `Sex`, with Indeterminate as the baseline (`Sex_M`, `Sex_F`).
3. **Outliers**
   - 252 crabs fall outside the IQR bounds for `Age`. They were kept because they form a real older-crab group, and removing them would weaken predictions for older crabs.
4. **Preprocessing**
   - 80/20 train/test split (`random_state=42`).
   - `StandardScaler` and PCA are fit on the training data only, to avoid leakage.
   - PCA keeps 95% of the variance, which reduces the 9 features to 4 components.
5. **Tuning**
   - `RandomizedSearchCV` with 5-fold cross-validation, 20 iterations, and RMSE as the scoring metric.
   - Search grids were widened until the best values fell inside their ranges.
   - Multiple Linear Regression has no hyperparameters and was not tuned.
6. **Evaluation**
   - RMSE, MAPE, and R² on train and test sets.
   - 10 full replications (seeds 0 to 9). Each replication re-splits the data, re-scales, re-runs PCA, re-tunes, and re-evaluates.

## Results

### Mean test metrics over 10 replications

| Model | Input | Test RMSE (months) | Test MAPE (%) | Test R² |
|---|---|---|---|---|
| Multiple Linear Regression | No PCA (9 features) | 2.235 | 15.62 | 0.522 |
| Random Forest | No PCA (9 features) | **2.166** | 14.80 | 0.553 |
| XGBoost | No PCA (9 features) | 2.177 | 14.84 | 0.548 |
| SVR | No PCA (9 features) | 2.178 | **13.94** | 0.547 |
| Multiple Linear Regression | PCA (4 components) | 2.661 | 18.04 | 0.322 |
| Random Forest | PCA (4 components) | 2.447 | 16.72 | 0.429 |
| XGBoost | PCA (4 components) | 2.480 | 16.73 | 0.413 |
| SVR | PCA (4 components) | 2.428 | 15.20 | 0.438 |

### Findings

- **Best model:** The four non-PCA models are close together. Random Forest has the lowest mean test RMSE (2.17 months), and SVR has the lowest mean test MAPE (about 14%) and the most even train-to-test behavior. The RMSE gaps are too small to name one clear winner.
- **Best predictors:** Permutation importance on the Random Forest (non-PCA) model ranks `Shell Weight` first, with a test RMSE increase of about 1.38 months when shuffled. `Shucked Weight` is second, followed by `Height`, `Weight`, and `Viscera Weight`. `Length` and `Diameter` are nearly redundant (correlation about 0.99), so neither appears in the top five.
- **PCA effect:** PCA lowered accuracy for every model. Mean test RMSE rose and mean test R² fell. Multiple Linear Regression was hit hardest, which suggests that the compressed inputs remove information that a linear model depends on more than the other models do.
- **Overfitting:** Random Forest overfits the most. Its training R² is about 0.75, compared with about 0.55 on the test set. SVR and Linear Regression generalize more evenly.
- **Limitation:** All models explain only about half of the variation in age (R² of about 0.52 to 0.55).

## Ethical Considerations

- Errors are not symmetric. Underpredicting old crabs could delay harvest, and overpredicting young crabs could lead to harvesting too early.
- The data comes from one region (Boston, MA), so results should not be applied to other crab populations without further testing.
- Animal welfare should be weighed alongside farming goals.

## Future Work

- **Live-measurable features.** `Shell Weight`, `Shucked Weight`, and `Viscera Weight` require processing the crab, so a farmer cannot measure them on live animals. The most useful next step is retraining on features that can be measured on live crabs, such as length, diameter, and height.
- **More data.** Collect data across multiple farms and seasons, not only Boston, to improve generalization.
- **Model stability.** Address the Random Forest overfitting, for example with stronger regularization or a smaller `max_depth`.
