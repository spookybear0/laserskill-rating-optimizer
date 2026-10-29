# Laserforce Rating Optimizer

![build](https://github.com/ucsb-cscs1l-f26/chloe-rating-optimizer/actions/workflows/python-build.yml/badge.svg)

Command line interface to optimize and compare models that assign ratings to players of Laserforce laser tag to predict future game outcomes.

## Project Info

The goal of this project is to find the model that most accurately predicts the winner of future games based on past data. When choosing an algorithm we will also consider the tradeoff between performance and accuracy. Choosing the right dataset for optimization is important for efficiency and avoiding overfitting. This project can be generalized to any model and dataset for any use case.

## Motivation

To find the best possible model for [Laserforce Ranking](https://github.com/spookybear0/laserforce_ranking) to improve it's goal of finding players accurate skill for the purpose of predicting future game outcomes and team building. This project allows me to test and compare new and existing models automatically.

## Example Results (Brier Skill Score)

![](docs/img/model_comparison.png)
![](docs/img/mvp_model_optimization_history.png)

## Models

### Control

The control model serves as a baseline and always predict any team, in a game of two teams, to have a 50% chance of winning. Any model we use must be more accurate than this model to be worth using.

<!--### MVP-->
<!--### (other new models)>-->

### OpenSkill

OpenSkill is an open-source implementation of Microsoft's [TrueSkill](https://trueskill.org/) algorithm. OpenSkill provides three models: PlackettLuce, BradleyTerry, and ThurstoneMosteller. Partial models are also provided, but since competitive Space Marines 5 only has two teams, they are equivalent.

This family of models only considers the overall outcome of the game, taking a list of teams (containing a list of players) and the winner as the input. Some variations of the model can consider per-player weights and win margins. For this project we will not consider these features. OpenSkill models have parameters for how luck based the game is and how much a player's skill changes between games.

### Encounter-Based (Modified OpenSkill)

The encounter-based models use OpenSkill as a backend, but also considers every "encounter" in the game. An encounter consists of an event such as a zap or a missile. More complicated encounters can be used but need to be a proven metric that contributes to game wins. Using encounters is a way to measure player's skill independent of their team's performance. For each encounter, the "winner" of it gains rating and the "loser" loses rating depending on the difference of the player's ratings.

## Tech Stack

* [Python 3.14](https://www.python.org/downloads/release/python-3149/)
* [SciPy](https://github.com/scipy/scipy) - Optimization algorithms
* [OpenSkill](https://github.com/vivekjoshy/openskill.py) - Base rating system
* [Seaborn](https://github.com/mwaskom/seaborn) - Plotting

## Installation

* Clone repository
* Initialize submodules

    ```bash
    git submodule update --init --recursive
    ```
* Install Python >= 3.14
* Create a virtual environment (optional)

    ```bash
    python -m venv .venv
    ```
* Install dependencies

    ```bash
    pip install -r requirements.txt
    ```
* Run program

    ```bash
    python main.py (arguments)
    ```

## Usage

### Save Dataset

* main.py save_dataset [options]

* **Options**
  * --name TEXT (Name of the dataset to save, will be saved as datasets/{name}.pkl)

  * --site_id TEXT (Filter games by site_id)

  * --start_time TEXT (Filter games by start_time (YYYY-MM-DD))

  * --end_time TEXT (Filter games by end_time (YYYY-MM-DD))

### Optimize

* main.py optimize [options]

* **Description**
  * Optimizes 

* **Options**
  * --model [control|encounter_pl|encounter_bt|encounter_tm|openskill_pl|openskill_bt|openskill_tm]

  * --plot (Flag, Plot optimization history)

  * --dataset TEXT (Dataset to use for optimization, located at datasets/{dataset}.pkl)

  * --max_iter INTEGER (Maximum number of iterations for optimization)

### Compare

* main.py compare [options]

* **Description**
  * Generates a plot comparing previously optimized models to their non optimized versions, and to each other.
  * Takes in which dataset the models were optimized on and the dataset to compare them with
    * This is useful for performance reasons, when you want to train on a smaller dataset

* **Options**
  * --dataset TEXT (Dataset to use for comparison, located at datasets/{dataset}.pkl)
  
  * --param_dataset TEXT (Dataset to use for getting most recent parameters for each model, located at datasets/{param_dataset}.pkl)

<!--## Specification>
 
<!--
Using scipy.optimize.minimize

Only optimizing model on sm5 global (non arena specific), role independent ratings (for now)

Considerations:
    * which site should we select to test initially on?
    * when we compare model predictions to actual results,
      should we consider how close the game was versus the prediction?
    * should we rate all games in the sample first, then check model accuracy?
      or should we treat the model as if it's learning in real time
    * jupyter?
    * in addition to optimizing variables for models to maximize accuracy, should
      we also try multiple models?
    * rewrite research paper showing model comparison and training
    * compare speed between models
    * Use openskill weight/win margin feature as another model to compare with
-->