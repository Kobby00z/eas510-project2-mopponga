Michael Oppong Ampadu
EAS 510 Project 2

# Does Expected Goals predict Premier League match results better than actual goals?
My project 2 investigates whether expected goals provides better prediction than actual goals for the results of English Premier League games.
I constructed 2 feature sets using each team's previous 5 matches. There are 20 teams in the league each season.
The feature sets are actual goals scored and conceded, then expected goals and expected goals against. 

Logistic regression and random forest models are trained and then evaluated using both feature sets. A majority class classifier is also added as a baseline
Th prediction task is a three-class classification problem: H for home win, D for draw and A for away win

I evaluated the performance of the models on accuracy, macro f1 score and confusion matrices. I also used separate training and testing splits to prevent future info from entering the training data

The complete project can be found at [report.md](report.md).

#### Summary
The experiment had 2,638 premier league games. I used 1,980 of them for training and 658 to test
The expected goals feature set performed better than actual goals in both accuracy and macro f1 for logistic regression and random forest
Using expected goals with logistic regression produced the highest accuracy and random forest using expected goals produced the highest macro f1 score
These results suggest that expected goals does provide better predictions than actual goals for future games, at least under the conditions used in this>
[Full experiment results](results/full/model_comparison.csv)

### Dataset
# Data Source
The data used for this project is from the Github repository: https://github.com/mhsendur/understat-football-data-2014-2023
It was originally scraped from Understat.com
The repo says it is shared under the MIT license for educational use. I cannot find any information on Understat's redistribution terms 

# Full dataset
I used 8 complete premier league seasons from the 2014/15 season to 2021/22
I took away the last 2 seasons from the dataset because the total number of games didn't match up to the expected amount
The seasons I ended up going with had 6,080 team match records which comes out to 3,040 unique fixtures.
After constructing the rolling features 2,638 matches were available for training and testing

# Sample dataset
The sample dataset has 40 csv files from 2019/20 and 2020/21 seasons
The exact same processing, feature engineering and model configurations are used for both experiments
330 games were available for training and 328 for testing after constructing the rolling features
I chose 2 consecutive seasons to reduce the data size while maintaining chronological training and testing

### Environment and dependencies
The entire project was developed and tested in Codio
Operating system: Ubuntu 22.04.3 LTS
Python version: 3.11.2
Architecture: x86_64

The main python libraries used were:
Numpy: 2.4.6 
Pandas: 3.1.1
SciPy: 1.17.1
Sci-kit learn: 1.9.1 
Matplotlib: 3.11.2
All can be found in [requirements.txt](requirements.txt)
Both experiments run on a CPU and do not require a GPU, API keys or paid services

## Installation

Clone the GitHub repository:

```bash
git clone https://github.com/Kobby00z/eas510-project2-mopponga.git
cd eas510-project2-mopponga
```

Create a Python virtual environment:

```bash
python3 -m venv .venv
```

Activate the virtual environment:

```bash
source .venv/bin/activate
```

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```
### Running sample experiment 
Install the required dependencies then run
```bash
python main.py
```
No additional downloads are required

# Expected results

Majority class baseline: 0.3872 for accuracy, 0.1861 for macro F1 
Logistic regression (Goals): 0.4573, 0.3211 
Logistic regression (xG): 0.4787, 0.3432 
Random forest (Goals): 0.3902, 0.3408 
Random forest (xG): 0.4055, 0.3681 

The saved sample results:
[Model comparison](results/sample/model_comparison.csv)
[Model comparison figure](results/sample/model_comparison.png)
[Confusion matrices](results/sample/confusion_matrix_comparison.png)
The evaluation metrics are printed in the terminal
and saved in results/sample/

### Running the full experiment
Download the dataset: https://github.com/mhsendur/understat-football-data-2014-2023
Place the downloaded zip file in the project root directory and extract by running
```bash
python -m zipfile -e football_data_csv.zip data/raw
```

After installing required dependencies and extracting, run
```bash
python main.py --full
```
The saved full experiment results:

[Model comparison](results/full/model_comparison.csv)
[Model comparison figure](results/full/model_comparison.png)
[Confusion matrices](results/full/confusion_matrix_comparison.png)
The extracted CSV files should be located in
data/raw/football_data_csv

The evaluation metrics are printed in the terminal
and saved in results/full

### Experiment Configurations
The experiment settings are stored in [config.py](config.py)
Both experiments use the same settings:
Rolling window: 5 previous matches
Random seed: 42
Random forest estimators: 100
Logistic regression maximum iterations: 1000
Fixture matching tolerance: 0.00001
Target classes: H, D and A

The sample model is trained on 2019/20 and tested on 2020/21 seasons. It also contains 330 fixtures for training, 328 for testing
The full model trained on 2014/15 to 2019/20 and tested on 2020/21 to 2021/22. 1980 fixtures for training, 658 for testing

Repeated runs in Codio produced the same evaluation
metrics. There might be some differences across different execution environments

###
Sample experiment has a runtime of 9.07 seconds and peak memory of 167.48 MiB
Full experiment has a runtime of 11.37 seconds and peak memory of 196.85 MiB
This runtime does not include time to install dependencies or downloading the dataset

