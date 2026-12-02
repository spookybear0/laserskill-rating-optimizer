# Design Document — LaserSkill Rating Optimizer

**Name:** Chloe Carroll
**Course:** CSCS 1L
**Date:** 12/1/2026

## 1. What the Project Does

LaserSkill Rating Optimizer is a command-line program that tests and compares different ways of rating Laserforce players. Its goal is to find a rating system that does a good job predicting the winners of future games.

The repository includes LaserSkill as a Git submodule. LaserSkill is a separate project that stores Laserforce game and player information. The optimizer uses the submodule's code to access that data and test rating models.

## 2. System Design

The project has three main parts:

```mermaid
flowchart TD
    A[LaserSkill database] --> B[Rating Optimizer]
    B --> C[Saved game datasets]
    C --> D[Rating models]
    D --> E[Prediction results and graphs]
```

- **LaserSkill submodule:** A separate project included inside this repository. It stores game, team, player, and event information, and provides the database/application code used by the optimizer.
- **Rating Optimizer:** The main project in this repository. It loads LaserSkill's game data, runs rating models, and compares their predictions.
- **Datasets and results:** Saved datasets and graphs make it possible to compare models.

The optimizer can be run from the command line using `main.py`. Its main commands are `save_dataset`, `optimize`, and `compare`.

## 3. How the Design Developed

The project was built in stages:

1. **Set the goal:** Compare rating systems based on how well they predict game winners.
2. **Reuse existing data:** Use the game information already collected by LaserSkill instead of creating a separate database.
3. **Create a baseline:** Add a simple model that always predicts a 50% chance of winning. Other models should perform better than this.
4. **Add rating models:** Test OpenSkill models and versions that also use player encounters, such as hits and missiles.
5. **Optimize settings:** Use Optuna to search for model settings that improve predictions.
6. **Compare results:** Run models on datasets and create graphs to compare their performance.

## 4. Important Decisions

| Decision | Reason |
|---|---|
| Include LaserSkill as a Git submodule | Reuse its existing database, data collection, and application code instead of duplicating them. |
| Use a 50/50 baseline | Provides a simple standard to compare against. |
| Test multiple OpenSkill models | Allows different rating approaches to be compared. |
| Test encounter-based models | Includes individual events, not just the final team result. |
| Use Optuna for optimization | Automatically tests different model settings. |
| Save datasets and results | Makes it easier to repeat tests and compare models. |

**Other decisions from the project board or notes:** 

* Decided to not compare model speed as it wasn't a relevant enough factor to consider
* Pivoted to use techniques to avoid overfitting to be entirely sure that the model works on unseen data.
* Updated parent project (LaserSkill) to allow importing of all games since 2021.

## 5. Libraries and Tools

The project uses these main libraries:

- **Python:** Main programming language.
- **OpenSkill:** Provides the base player-rating algorithms.
- **Optuna:** Tests different model settings to find better ones.
- **Seaborn:** Creates graphs for comparing results.
- **Pandas:** Helps work with data.
- **Click:** Provides command-line commands and options.
- **Django:** Used by the LaserSkill submodule to work with its database and application.

The LaserSkill subproject also has it's own dependencies, including `laserforce.py` for Laserforce data, `Jinja2` and `django-htmx` for web pages, `pytest` for testing, and database/server packages such as `psycopg`, `uvicorn`, and `gunicorn`.

## 6. Problems and How They Were Handled

| Problem | How it was handled |
|---|---|
| Different rating models need to be compared fairly. | Use the same saved datasets to test the models. |
| A model needs a basic comparison point. | Use the 50/50 control model. |
| Model settings can affect prediction results. | Use Optuna to test different settings. |
| Game results do not show every player's individual contribution. | Test encounter-based models that also use events such as hits and missiles. |

**Other problems you personally encountered:**

* Tried to use log loss and a metric than fell back to brier score because log loss overpunished the model

## 7. Evaluation

1. **Prediction accuracy:** How well does each model predict which team will win?  
   **Results:** ![](img/model_comparison.png)

2. **Performance:** How long does it take to run or optimize each model?  
   **Results:** Depending on computer performance it can take anywhere from 20 minutes to 2 hours to find the optimal parameters for a model.

3. **Usefulness:** Do the ratings seem useful for comparing players and building balanced teams in LaserSkill?  
   **Results:** I built a matchmaker aimed at using the ratings to balance teams for social night games and generally compare players well (the generally acknowledged best player is actually #1 in my system).

**Overall evaluation:**

It worked well making the project a CLI which made it easy to use. One of the main parts of this project was modifying the rewritten version of LaserSkill to add the features required by this program to work. The optimized model was then released on the actual website and is being used by real laser tag players.

## 8. What Is Still Missing or Could Be Improved

Possible future improvements are comparing model speed, writing up results in a research-style format, and adding helper Jupyter notebooks.