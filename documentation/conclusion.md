# Conclusion

## How well could we predict the survey score?

The baseline Random Forest gave the most accurate estimates of students’ self-reported social media addiction scores on the 141-record test set. It achieved **R² = 0.9888** with a mean absolute error of **0.0552 score points**. When we used a score of 6 as the cutoff, it placed all 141 students on the correct side of that threshold. This result applies to the two score groups. Individual score predictions still had some error.

Across five repeats of five-fold cross-validation on all 705 records, Random Forest and Gradient Boosting performed similarly. Their mean R² values were 0.981 and 0.983, respectively. The small difference gives us little reason to prefer one model over the other based on prediction accuracy alone.

We also tested whether a model could classify students into low, medium and high score groups from sentences generated from their survey responses. The BiLSTM achieved the highest macro F1 among the text models (0.9937). Because the sentences followed a fixed template, this result tells us little about how the model would perform on students’ own writing.

## What do these results mean?

Mental health scores and the number of conflicts over social media were the strongest predictors. Both came from the same survey as the target score. A student who reports frequent conflicts may already be experiencing problems by the time the survey is taken. The results therefore support estimating a current survey score, but they do not establish whether the model can identify future difficulties or provide a clinical diagnosis.

A useful next step is to collect follow-up scores from students at several universities. We could then compare models trained with and without the mental health and conflict questions, using only information available at the first survey. Testing both models on later responses from a separate university would show how well the predictions hold up over time and across campuses.

[Project final report, Sections III and IV](https://github.com/tanvirhasansikder/CSE445_ML_project/blob/ca56dba51cd35fd55016de156e9dd10be1b051bb/report/CSE445_Final_Report_Fall2026.pdf)
