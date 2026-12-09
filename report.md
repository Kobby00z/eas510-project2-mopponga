# Does Expected Goals (xG) Predict Premier League Match Results Better Than Actual Goals?

Michael Oppong Ampadu
EAS 510
Project 2 Report

## Abstract
This project investigates whether expected goals(xG) provide better predictions of English Premier League match results than actual goals scored.
Actual goals measures the number of goals scored while expected goals estimates the quality of scoring opportunities that were created by a team. 
The dataset used for the project contains eight full Premier League seasons spanning from the 2014/15 season to 2021/22. After the data processing and 
feature engineering, 2,638 fixtures were left remaining. Out of this 2,638, 1,980 were used for training and the remaining 658 were used for testing. 
Two feature sets were created using the previous 5 matches played by each team. After that logistic regression and random forest models were trained and
evaluated using these feature sets, in comparison with a majority class baselin. The performance of the model was evaluated using accuracy, macro F1 
score and confusion matrices. The results from the model showed showed that expected goals performed better than actual goals in both evaluation 
metrics for both algorithms. Using expected goals with logistic regression produced an accuracy of 49.85% which was the highest. The highest macro F1
score was with random forest using expected goals and that was 0.4248. A big challenge for the model was with predicting draws, especially logistic 
regression. The findings from the experiment suggest that expected goals does indeed provide better predictions than actual goals scored. I would have
to do this project on a much larger scale to conclude that it would always produce the same result and should be taken for fact. I can only say that
the answer to the main question is yes, under the conditions of my experiment. 

## Introduction
Soccer has been my biggest interest for as long as I can remember. I love any kind of discussion about the sport. In recent times, one of the biggest
introductions has been Expected Goals or xG for short. Expected goals is a metric that measures the probability of a shot taken resulting in a goal. As 
a kid one thing that always fascinated me was the concept of "one season wonders". This basically refers to players who had a great season but never quite
reached the heights ever again. Discovering xG simplified this for me as I finally understood that they simply overperformed for a period and regressed
to the mean. It was never anything to marvel about but a fairly common thing to happen with a clear explanation. For individual players, expected goals
makes it easy to project how "dangerous" a forward is. Since 2017 when I first learned about it, I have always tracked it for my favorite players and
team, Chelsea. What initially made me curious was that even though Chelsea won the league, their expected goals tally was much lower than the team that
finished 3rd, Manchester City. Manchester City won the title the very next season very easily, and went on to win 6 in total over the 10 seasons after
while Chelsea have yet to come close after the 2017 title. There have been multiple examples of this which made me curious how good xG is as an indicator
of future performance. 
A big challenge with predicting matches is that the final score does not always reflect how the teams performed. One team can create many big chances and
still lose the game, while another could score from their one and only opportunity and win. Relying on actual goals can make one very susceptible to 
shooting variance. Expected goals provides a better representation of a team's underlying performance over a long period of time. Being a useful measure does
not mean that it's automatically better, which is why it needs to be tested.
The main question here is whether xG provides better predictions of Premier League match results than actual goals. My objective is to see which of these
two metrics contain more useful information for predicting match outcomes. The aim is to determine whether replacing goals with xG shows better predictions
in the same conditions and not to build the most accurate prediction model possible. 
To investigate this question, I made 2 feature sets using historical Premier League data. The first set uses actual goals scored and conceded, the second
uses expected goals and expected goals against. Both these sets are based on the average performance of each team over their previous 5 games. I selected
logistic regression and random forest as the machine learning algorithms using a majority class classifier as the baseline. 
The scope of this project is limited to the English Premier League using only 8 seasons of data. The models are designed to predict one of the three possible
match outcomes, a home win, a draw or an away win. Some other factors could also influence results such as injuries, transfers and many more, these are not included in the experiement.  

## Background
Expected goals estimates the probability of a shot resulting in a goal using factors like distance from goal, shooting angle and the body part being shot 
with. The numbers for any shot range from 0 to 1. For example a shot with an xG value of 0.23 means an estimated 23% chance of scoring. The total xG 
value for a team in a match is calculated by adding all these shots values together. Expected goals against follows the same concept but with shots taken
by the opposing team. Actual goals represents the final outcome of scoring opportunities, xG gives a representation of their quality(Mead et al.,2023).
Some previous research has investigated the performance of xG in predicting future matches. Mead et al(2023) used data from Wyscout and compared it's 
predictive ability against traditional ones like goals and shots. Their study used data from the top 5 European leagues and performances over the previous
6 matches of each team. They used a neural network to predict the outcomes and linear regression to predict the future goals per match. Their findings also
found that xG was better for predictions. Their findings provided a foundation for my project even though I went with different machine learning models 
and a more limited dataset.
Machine Learning helps to predict the outcome of games by learning patterns from historical data. Logistic regression is a classification model that
helps to estimate the probabilities of different match outcomes based on the input features. The other model used for the project, random forest, combines
multiple decision trees to make predictions. Random forest can capture more complex and non linear relationships. Using both allows for a comparison
between different classification approaches. It also helps to determine whether the advantage of xG is consistent across different algorithms rather than
being specified to one. 

## Data
The dataset used for this project was fully obtained from a public Github repository containing statistics collected from understat. The full original
dataset contains information for teams in  multiple European leagues from 2014 to 2013. I selected only English Premier league data for this investigation. 
The premier league portion of the dataset contains 201 CSV files and 7,118 team match records. Each CSV file represents an individual team in a particular
season, with each row showing a match played by that team. The records include match dates, whether the game was home or away, goals scored, goals
conceded, expected goals, expected goals against and a whole lot of other performance statistics.
When I first examined the dataset I noticed some inconsistencies in the number of records across seasons. A full premier league season contains 20 teams
all playing 38 matches which amounts to an expected 760 team match records. The final two seasons in the dataset contained 798 and 240 records respectively.
I decided to exclude these two to avoid any potential complications or inconsistencies further down the line. This reduced the dataset to 6,080 team match
records, covering 8 seasons from 2014/15 to 2021/22. 
For the variables selected, team names and identifiers were extracted from the CSV filenames and added to the dataset. Match dates were converted to 
date datetime format, the records were sorted consecutively within each team and season. I performed checks to identify any missing values in the relevant
variables I needed. No missing values were found in these checks. 
One of the biggest challenges was reconstructing individual fixtures as the data contained separate records for each team. I first separated home and away
records and then matched them based on the season, match dates and corresponding goals scored/conceded. This approach proved to be ineffective as multiple
matches could have the same scoreline or date. To resolve this I included an additional matching condition using xG and xGA with a numerical tolerance of 
0.00001. This removed the extras and returned the 3,040 fixtures needed. I was able to confirm that there were no unmatched records or duplicates or even
teams matched against themselves. Each season contained exactly 380 fixtures with every team playing each other once at home and a second time away. A 
potential limitation here is that I did not individually check every fixture against the real fixture list, I operated completely on the dataset. 
The sample dataset contains 40 CSV files covering the 2019/20 and 2020/21 seasons with a total of 1,520 team match records. These were selected to 
provide enough data for training and testing while maintaining chronological split. The sample uses the same data processing as the full dataset. The
conclusions for this project are based on the full dataset rather than the sample. 
The GitHub repository states that the project is shared under the MIT License for educational use.
Understat's redistribution permissions are still unverified.

## Methodology 
Two feature sets were created with each containing 4 input variables showing the attacking and defensive performances of the home and away teams. Both sets
were evaluated using the same fixtures, training and testing splits, model configurations and evaluation metrics. Keeping consistency here allowed 
the differences in predictive performance within each algorithm to be attributed to the choice of input features rather than any differences in how the
experiment was set up. 
I calculated the rolling averages of goals scored, conceded, expected goals and expected goals against. A five match window was selected to capture "recent"
form and help to reduce the influence of individual matches. The shift function was applied before the rolling averages to ensure current match statistics
were excluded. The rolling averages were calculated separately for every team and season to avoid carrying performances over across different seasons. 
Feature standardization was applied to logistic regression using StandardScaler to ensure that the differences in feature scales did not influence the 
model.
The target variable was created by comparing the actual goals scored by the home and away teams in each fixture. Three labels were assigned to represent
possible outcomes. These were H for home win, D for draw and A for away win. This allowed for a multiclass classification problem. The same target variable
was used on both features ets to ensure consistency.
The dataset was divided chronologically into training and testing sets rather than using a random split. The training set had six seasons from 2014/15
all the way to 2019/20 containing 1,980 fixtures. The testing set consisted of the 2020/21 and the 2021/22 seasons with 658 fixtures. I used chronological
splitting because match prediction involves using historical information to predict future results. Random splitting would have allowed the models to learn
from matches that occured after the ones they were trying to predict. I performed checks to ensure that there was no overlap between the two sets and that
all training fixtures occured before the testing fixtures. Identical splits were used for both feature sets also for a fair comparison. No separate
validation set was used as the main goal was to compare the two feature sets under fixed model configurations not to fully optimize any model.
I selected a majority class classifier as the baseline for evaluating the performance of the machine learning models. This classifier predicts the most
frequent outcome in the training data without considering any other inputs. The baseline predicted a home win for every fixture in the testing set since
home wins were the most common outcome in the training set. The goal here was to have a reference point and see whether the machine learning models could
provide better predictions than a simple one based on historical outcome. 
Logistic regression was selected because I felt it provides a simple approach to multiclass predictions. Random forest was the second approach because
it would help to find more complex relationships between the features. I implemented both algorithms using skikit learn library. For logistic regression, 
the iterations were set to 1,000. The decision trees in random forest were set to 100 and a random seed of 42 was used for reproducibility. Both the 
actual goals and expected goals feature sets were maintained on the same hyperparameters when training. 
The performance of the models were evaluated using accuracy, macro F1 and confusion matrices. Accuracy is a good measure of the overall outcomes that were
correctly predicted but that alone would not be enough to evaluate. I included macro F1 to account for performance across all three of the outcome classes
by calculating the average F1 score of each set class with equal weighting. I added confusion matrices to see the types of prediction errors made by each
model and also identify which outcomes were more difficult to predict. I think using all three of these evaluation metrics provided a comprehensive 
assessment on how the models performed. 
I implemented many measures to prevent data leakage throughout this experiment. The input features were based solely on matches played before the current
one being predicted. The current matches were used to reconstruct the fixtures and set target labels but they were not included as input features. Feature
standardization for logistic regression was also fitted solely on the training data. The model parameters, random seeds and experiment settings were stored
in a separate file. The required Python dependencies and versions are also documented. Both sample and full experiments follow the exact same procedures
with the instructions for reproducing the results listed in the README file.

## Results
The results presented here were obtained using the full dataset covering the eight seasons from 2014 to 2022. All the models were evaluated on the same
658 testing fixtures after training on the same 1,980 fixtures. Their performances were evaluated using accuracy and macro F1 score, the higher the 
score the better the performance. Confusion matrices also helped to examine performance over the three possible outcomes. The sample results are also available
in the repository.

**Table 1. Model performance on the full dataset**

| Model | Accuracy (%) | Macro F1 |
|---|---:|---:|
| Majority-class baseline | 40.73 | 0.1929 |
| Logistic regression - Goals | 48.18 | 0.3461 |
| Logistic regression - xG | **49.85** | 0.3654 |
| Random forest - Goals | 43.47 | 0.3818 |
| Random forest - xG | 48.78 | **0.4248** |

Higher values show better performance for both metrics
Bold values show the highest score for the metric

[Full model comparison results (CSV)](results/full/model_comparison.csv)

![Comparison of accuracy and macro F1 scores across the baseline, logistic regression and random forest models](results/full/model_comparison.png)

**Figure 1.** Comparison of model performance using actual goals and expected goals on the full data

All four trained models outperformed the majority class baseline in both evaluation metrics. Expected goals also outperformed the actual goals across bo>
machine learning algorithms. For logistic regression, replacing the actual goals with xG improved accuracy by 1.67 percentage points and macro f1 by
0.0193. Random forest showed a larger improvement with the accuracy going up by 5.32 percentage points and macro F1 increasing by 0.0430. Logistic
regression using xG provided the highest accuracy of 49.85% while random forest using xG gave the highest macro F1 score of 0.4248. Both results show a
consistent advantage from using xG to make predictions over actual goals scored. 
**Table 2. Improvements from using expected goals**

| Algorithm | Accuracy improvement (percentage points) | Macro F1 improvement |
|---|---:|---:|
| Logistic regression | +1.67 | +0.0193 |
| Random forest | +5.32 | +0.0430 |

[Full xG improvement results (CSV)](results/full/xg_improvements.csv)

One of the biggest differentiating factors between the models came with the confusion matrices. Neither logistic regression model predicted a single
draw even though there are 149 of them in the testing set. Replacing the actual goals with xG however improved the amount of correctly predicted away
wins from 90 to 108. Random forest performed much better when identifying draws, it rightly predicted 20 of them using actual goals and 27 of them using
xG. The random forest model using xG also rightly predicted 40 more home wins than with actual goals. It however predicted fewer correct away wins.
Despite the improvement predicting draws remain a massive problem for the models. The results from these show that it's important to evaluate performance
in other ways than relying on accuracy alone. 
![Confusion matrices comparing logistic regression and random forest using actual goals and expected goals](results/full/confusion_matrix_comparison.png)

**Figure 2.** Confusion matrices for the four trained models on the full testing dataset. Rows represent actual outcomes, columns are predicted outcomes

[Saved confusion matrices and evaluation results](results/full/)

Many challenges were faced when developing this project. The original idea of using a full 10 seasons worth of data was immediately scrapped as there were
inconsistencies in the Github dataset. The original source website Understat remains down from a cyberattack so there was no way to double check. I had
to exclude the final two seasons from the experiment. The first approach I made to reconstruct the fixtures also didn't work out. It produced 3,414 pairings
instead of the 3,040. Adding extra matching conditions using xG and xGA resolved this problem. Another challenge was the fact that logistic regression
did not predit a single draw during the model evaluation. This was the case with both feature sets. I considered replacing logistic regression with
another classification algorithm after that but I just decided to go ahead with random forest to see if it also produces similar output before making any
such changes. Random forest performed better in predicting draws and achieved higher macro F1 scores but it's overall accuracy was lower than logistic 
regression for the feature sets. In the end I decided to retain both because their strengths and weaknesses make for better comparison. 

The evaluation metrics and confusion matrices are saved as CSV files. The sample and full results are stored separately. The experimental conditions and model
hyperparameters, random seed and season boundaries are stored in the configuration file
- [Full experiment results](results/full/)
- [Sample experiment results](results/sample/)
- [Experimental configurations](config.py)
- [Reproduction instructions](README.md)

## Discussion
The results support the hypothesis that expected goals provide better predictions for premier league match results than actual goals for this experiment.
Both machine learning models achieved higher accuracy and macro F1 scores using expected goals. One possible explanation for this, which I have long
assumed is that expected goals provide a more consistent representation of a team's underlying performance by pointing out the quality of chances they
are creating over time. The findings here are also consistent with the work of James Mead, Anthony O'Hare and Paul McMenemy regarding how useful xG is for
predictions over actual goals. 
The biggest challenge as I previously stated was with predicting draws. An explanation for this is that they were the least frequent outcome in the training
dataset which led the models to favoring home or away wins. Another reason could be that the input features did not contain enough information to differentiate
between draws and other outcomes. When two teams with extremely similar recent performance face each other it doesn't necessarily mean it would lead to a
draw. Even though random forest did better at predicting draws it still performed very poorly. The best model only identified 27 out of 149 draws. I think 
the take away here is that relying only on recent attacking and defensive performances isn't enough for predicting all three match outcomes to a high 
level. 
An interesting tradeoff was that even though logistic regression scored higher accuracy for both feature sets, random forest achieved higher macro F1 scores.
If accuracy was the only way to evaluate the model logistic regression would be considered the better algorithm. Despite the higher accuracy it's inability
to predict draws was a very massive weakness. Random forest showed better performance across the outcome classes as measured by macro F1 despite giving
up some accuracy points. The takeaway here also was the importance of selecting the right evaluation metrics and also considering the different aspects
of model performance before drawing any conclusions.
I think there are many positive results from this experiment but there's also a lot of limitations. Firstly the dataset that I used was limited to the
Premier League which means the findings may not apply to other leagues. The models also relied on a very limited amount of input features. A lot of things
can influence results such as injuries or transfers or even lineup changes. Other rolling window sizes were not used so the models may not have achieved 
their best performance. Another potential limitation is that the fixtures I reconstructed were not verified against a full list of games from a different
source. 
The biggest lesson I've learned from this project is the importance of data preparation and selecting appropriate evaluation metrics. Especially seeing
the difficulty of producing draws I can see the importance of considering performance across individual outcome classes. In future experiments I think I'll
try different rolling window sizes and class balancing techniques to determine whether prediction performance could be improved. I would also consider 
adding more features like a way to add team strength and player availability. Evaluating the models across more leagues and different chronological splits
would help determine if the findings are consistent when under different conditions. 

## Conclusion
In conclusion, this project investigated whether xG provides better predictions of Premier League match results than actual goals. The results showed
improvement from xG over actual goals in both accuracy and macro F1 across both machine learning algorithms. Logistic regression using xG achieved the
highest accuracy of 49.85% while random forest using xG achieved the highest macro F1 score of 0.4248. Despite this, predicting draws remained a major
challenge, showing the limitations of relying on just recent attacking and defensive performances. All in all, the findings support xG over actual goals 
for match prediction. More research would be needed to fully conclude whether this holds up across different datasets and experimental configurations.

## References
James Mead, Anthony O'Hare, Paul McMenemy (2023).
Expected goals in football: Improving model performance and
demonstrating value. PLOS ONE, 18(4), e0282295.
https://doi.org/10.1371/journal.pone.0282295

mhsendur. European Football Data (2014–2023)
from Understat [Dataset]. GitHub.
https://github.com/mhsendur/understat-football-data-2014-2023

Scikit-learn developers. (n.d.). Logistic regression.
   https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression

Scikit-learn developers. (n.d.). RandomForestClassifier.
https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html

Scikit-learn developers. (n.d.). StandardScaler.
https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html

Scikit-learn developers. (n.d.). Classification metrics.
https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics

Pandas development team. (n.d.). Windowing operations.
https://pandas.pydata.org/docs/user_guide/window.html

## Contributions and AI assistance
ChatGPT was used to assist in debugging and explaining Python code. It also assisted with Git commands and organizing the repository and structure,
especially the requirements section. The suggestions were checked by executing the code and examining terminal outputs.  
