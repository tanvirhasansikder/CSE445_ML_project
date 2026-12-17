# Student Social Media Addiction Prediction

**CSE445 · North South University · Fall 2026**  
Md. Sabbir Hossain Tamim · Dataset preparation and analysis

We estimated each student's self-reported `Addicted_Score` on a scale observed from 2 to 9. The survey measures current responses. Testing whether the model can predict future difficulties would require follow-up data.

## Presentation guide

| Slide | What to show | Open on GitHub |
| --- | --- | --- |
| 5 · Survey checks | All 705 rows retained, 13 raw columns, no missing values or exact duplicate rows. Three unusual usage times were kept. | [Dataset inspection](notebooks/01_data_inspection.ipynb) |
| 5 · Preprocessing | Sections 2, 4, 5 and 6 show the split, country means, platform indicators and final array shapes. | [Preprocessing](notebooks/02_data_preprocessing.ipynb) |
| 6 · Input formats | Tabular models use 22 numeric inputs. The text branch uses sentences generated from survey answers and its own stratified split. | [Team preprocessing](https://github.com/tanvirhasansikder/CSE445_ML_project/blob/ca56dba51cd35fd55016de156e9dd10be1b051bb/src/preprocessing.py) · [Text templates](https://github.com/tanvirhasansikder/CSE445_ML_project/blob/ca56dba51cd35fd55016de156e9dd10be1b051bb/src/text_data.py) |
| 8 · TabSRALinear | The team model weights each feature for each student. Its feature contributions plus bias reproduce the prediction. | [Model definition](https://github.com/tanvirhasansikder/CSE445_ML_project/blob/ca56dba51cd35fd55016de156e9dd10be1b051bb/src/models/tabsra.py#L27-L56) · [Training and reconstruction](https://github.com/tanvirhasansikder/CSE445_ML_project/blob/ca56dba51cd35fd55016de156e9dd10be1b051bb/scripts/03_train_tabsra.py#L77-L119) |
| 10 · Evaluation | Compare regression in Table IV with classification at a score of 6 in Table VI. | [Team report](https://github.com/tanvirhasansikder/CSE445_ML_project/blob/ca56dba51cd35fd55016de156e9dd10be1b051bb/report/CSE445_Final_Report_Fall2026.pdf) · [Evaluation code](https://github.com/tanvirhasansikder/CSE445_ML_project/blob/ca56dba51cd35fd55016de156e9dd10be1b051bb/scripts/09_evaluate_all_models.py#L52-L62) |
| 13 · Conclusions | Compare Random Forest on numeric data with BiLSTM on templated text. The two tasks use different targets. | [Conclusion and limitations](documentation/conclusion.md) |

## From 13 columns to 22 features

Removing `Student_ID` and setting aside the target leaves 11 predictors. Replacing the single platform field with 12 binary indicators gives **11 − 1 + 12 = 22 features**. The other categorical fields each occupy one column.

The tabular split uses seed 42. Training has **493 rows**, validation has **71** and testing has **141**. We fit country means only on training scores. For 23 test records from countries absent in training, we used the training mean of 6.4523. A country represented once in training can reveal that row's own score. Out-of-fold encoding would reduce this risk.

## Reading the TabSRALinear results

The team's reported run used 32,429 parameters and stopped at epoch 207. Each result answers a different question.

| Task | Test results |
| --- | --- |
| How close was the predicted score? | R² 0.9357 · MAE 0.2966 · MSE 0.1609 |
| Was the score at least 6? | Accuracy 0.9787 · Precision 1.0000 · Recall 0.9659 · F1 0.9827 |

The cutoff gave 85 true positives, 53 true negatives, three missed positives and no false positives. These counts follow from the reported metrics and the 88 positive cases in the 141-row test set. The reconstruction check compares the sum of contributions plus bias with the model output. It does not measure error against the student's actual score.

The [guided breakpoint experiment](notebooks/03_ggpl_breakpoint_allocation.ipynb) is a separate five-feature follow-up. The TabSRALinear results above come from the team's attention model.

## Dataset

- **File:** `Students-Social-Media-Addiction-1.csv`
- **Size:** 705 student records and 13 columns
- **Data types:** 5 integer, 2 floating-point, and 6 text columns
- **Target for subsequent modeling:** `Addicted_Score`

| Column | Content |
| --- | --- |
| `Student_ID` | Student identifier |
| `Age` | Student age |
| `Gender` | Gender category |
| `Academic_Level` | Academic level |
| `Country` | Country label |
| `Avg_Daily_Usage_Hours` | Average daily social-media usage in hours |
| `Most_Used_Platform` | Most-used social-media platform |
| `Affects_Academic_Performance` | Yes/No response about academic impact |
| `Sleep_Hours_Per_Night` | Nightly sleep duration in hours |
| `Mental_Health_Score` | Recorded mental health score |
| `Relationship_Status` | Relationship category |
| `Conflicts_Over_Social_Media` | Recorded social-media conflict value |
| `Addicted_Score` | Recorded addiction score |

The dataset source, collection method, scoring definitions, and target construction still need to be documented from the original source. Observed score ranges should not be treated as documented scale limits.

## Running the notebooks

Open the repository root in a Jupyter environment using Python 3.10 or later. Install the dependencies in that environment.

```bash
python -m pip install numpy pandas matplotlib scikit-learn ipykernel
```

Use the [branch CSV](data/Students-Social-Media-Addiction-1.csv). Run each notebook from top to bottom. Notebook 02 writes `data/processed/sma10_processed.npz`. Notebook 03 reads the CSV independently. The team model links above point to the shared project revision used for the presentation.

## Dataset inspection

1. Loaded the dataset and previewed sample records.
2. Inspected column names, data types, and non-null counts.
3. Checked missing values, blank text, duplicate records, and repeated identifiers.
4. Inspected categorical labels and surrounding whitespace.
5. Reviewed numerical summary statistics and category counts.
6. Created an analysis copy with trimmed categorical values.
7. Visualized addiction scores, daily usage, and platform counts.
8. Examined daily usage against addiction score using a scatter plot.
9. Created a numerical correlation heatmap excluding `Student_ID`.
10. Inspected potential outliers using boxplots and the 1.5 × IQR rule.

## Data Quality Findings

| Check | Result |
| --- | --- |
| Missing values detected by `isna()` | 0 |
| Blank categorical entries after stripping spaces | 0 |
| Exact duplicate rows | 0 |
| Repeated student IDs | 0 |
| Duplicate occurrences excluding `Student_ID` | 1 |
| Categorical entries with surrounding whitespace | 705 in each of 6 columns |

Students **242 and 274** have identical values across the other 12 columns. Both records were retained because matching responses alone do not establish an error.

Column names were trimmed in `df`. A separate copy, `df_eda`, was created for exploration, and leading and trailing spaces were removed from its categorical values. Internal spaces in labels were preserved. No records were removed.

## Descriptive Statistics

| Variable | Mean | Median | Minimum | Maximum |
| --- | ---: | ---: | ---: | ---: |
| Age | 20.66 | 21.00 | 18.00 | 24.00 |
| Daily usage, hours | 4.92 | 4.80 | 1.50 | 8.50 |
| Sleep per night, hours | 6.87 | 6.90 | 3.80 | 9.60 |
| Mental health score | 6.23 | 6.00 | 4.00 | 9.00 |
| Social-media conflicts | 2.85 | 3.00 | 0.00 | 5.00 |
| Addiction score | 6.44 | 7.00 | 2.00 | 9.00 |

The most common addiction score is **7**.

## Exploratory Findings

### Sample Composition

- Gender counts are nearly balanced: **353 female** and **352 male** students.
- Academic levels include **353 undergraduates**, **325 graduates**, and **27 high school students**.
- Relationship categories include **384 single**, **289 in a relationship**, and **32 complicated**.
- Country representation is uneven, including countries represented by only one student.

### Platform Distribution

| Platform | Students |
| --- | ---: |
| Instagram | 249 |
| TikTok | 154 |
| Facebook | 123 |
| WhatsApp | 54 |
| Twitter | 30 |
| LinkedIn | 21 |
| WeChat | 15 |
| Snapchat | 13 |
| LINE | 12 |
| KakaoTalk | 12 |
| VKontakte | 12 |
| YouTube | 10 |

Instagram, TikTok, and Facebook together represent **74.6%** of the sample, calculated from their combined counts. These figures describe this dataset, not all students.

### Correlations with Addiction Score

These figures use all 705 records. Slide 11 uses the 493 training rows, which gives slightly different correlations.

| Variable | Pearson correlation |
| --- | ---: |
| Mental health score | -0.945 |
| Social-media conflicts | +0.934 |
| Daily usage hours | +0.832 |
| Sleep hours per night | -0.765 |
| Age | -0.166 |

Higher addiction scores are associated with lower mental health scores, more conflicts, greater daily usage, and fewer sleep hours. Age has a weak negative linear association. These relationships do not establish causation.

### Potential Outliers

For daily usage, Q1 is **4.10 hours**, Q3 is **5.80 hours**, and IQR is **1.70 hours**. The 1.5 × IQR boundaries are **1.55–8.35 hours**.

| Student ID | Daily usage, hours | Addiction score |
| --- | ---: | ---: |
| 7 | 1.5 | 2 |
| 487 | 8.4 | 9 |
| 497 | 8.5 | 9 |

These **3 records (0.43%)** were retained because statistical outliers are not necessarily data errors. The other five plotted numerical variables showed no outliers under this boxplot rule.

## Limitations and Modeling Handoff

- Representativeness of the wider student population has not been established.
- Small and unequal country, platform, and academic groups limit comparisons.
- Missing-value and duplicate checks do not establish that responses are accurate.
- The source documentation should be checked to determine how the target was constructed and whether any predictors contributed to it. Strong correlations alone do not prove leakage.
- Notebook 01 keeps the analysis copy in memory. Notebook 02 handles training, validation and test preparation.

## Outputs

Notebook 01 contains inspection results, written findings, a score-distribution bar chart, a daily-usage histogram, a platform-count chart, a usage-versus-score scatter plot, a correlation heatmap, and six numerical boxplots.
