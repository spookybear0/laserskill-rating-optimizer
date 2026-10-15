import sys
import os
import types
import django

# set up submodule

inner_folder = os.path.abspath(os.path.join("laserforce_ranking", "laserforce_ranking"))

submodule_package = types.ModuleType("laserforce_ranking")
submodule_package.__path__ = [inner_folder]

sys.modules["laserforce_ranking"] = submodule_package
if inner_folder not in sys.path:
    sys.path.insert(0, inner_folder)

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "laserforce_ranking.settings")
django.setup()


from laserforce_ranking.rating import BETA, KAPPA, TAU, FEED, SM5_HIT_WEIGHT_MU, SM5_HIT_WEIGHT_SIGMA, SM5_HIT_MEDIC_WEIGHT_MU, SM5_HIT_MEDIC_WEIGHT_SIGMA, SM5_MISSILE_WEIGHT_MU, SM5_MISSILE_WEIGHT_SIGMA, SM5_MISSILE_MEDIC_WEIGHT_MU, SM5_MISSILE_MEDIC_WEIGHT_SIGMA
from scipy.optimize import minimize
from laserforce_ranking.models import SM5Game
import random
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import polars as pl
import math

"""
Random sample a % of games from a single site, sorted by date played.

(we don't want all games to be checked for performance reasons)

This sample should be used for all tests of model performane.
"""

# get the sample

sample_rate = 0.5

n = int(SM5Game.objects.filter(site_id="4-43").count() * sample_rate)

dataset = SM5Game.objects.filter(site_id="4-43").order_by("start_time")

sample = random.sample(list(dataset), n)


def model_performance(
        BETA: float, KAPPA: float, TAU: float, FEED: float,
        SM5_HIT_WEIGHT_MU: float, SM5_HIT_WEIGHT_SIGMA,
        SM5_HIT_MEDIC_WEIGHT_MU: float, SM5_HIT_MEDIC_WEIGHT_SIGMA: float,
        SM5_MISSILE_WEIGHT_MU: float, SM5_MISSILE_WEIGHT_SIGMA: float,
        SM5_MISSILE_MEDIC_WEIGHT_MU: float, SM5_MISSILE_MEDIC_WEIGHT_SIGMA: float
    ):
    """
    Function that measures the performance of the rating model
    by comparing model predictions to actual results.

    returns a NEGATIVE float percentage, where a lower (more negative) value indicates better performance.
    (the negative is used because the optimization function minimizes the value, so we want to minimize the error)

    when used as a positive percentage, a value of 100% (1.00) would indicate perfect predictions.
    """

    fitness = 0.0

    # set up model and parameters

    # loop through the sample of games and rate each game,
    # while keeping track of player's ratings
    # use what the model's learned this far to predict the outcome.

    # then compare that to the actual outcome and update the fitness score accordingly.
    # (fitness score is impacted by how far off the model's prediction was from the actual outcome)

    return -(1 / (1 + math.exp(BETA)))

history = []

def callback(xk):
    # get values back into variables

    params = {
        "BETA": xk[0],
        "KAPPA": xk[1],
        "TAU": xk[2],
        "FEED": xk[3],
        "SM5_HIT_WEIGHT_MU": xk[4],
        "SM5_HIT_WEIGHT_SIGMA": xk[5],
        "SM5_HIT_MEDIC_WEIGHT_MU": xk[6],
        "SM5_HIT_MEDIC_WEIGHT_SIGMA": xk[7],
        "SM5_MISSILE_WEIGHT_MU": xk[8],
        "SM5_MISSILE_WEIGHT_SIGMA": xk[9],
        "SM5_MISSILE_MEDIC_WEIGHT_MU": xk[10],
        "SM5_MISSILE_MEDIC_WEIGHT_SIGMA": xk[11]
    }

    value = model_performance(**params)*-1

    history.append(value)

    ax.clear()

    sns.lineplot(x=range(len(history)), y=history, ax=ax, color="blue")

    ax.set_title("Model Performance Over Time")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Model Accuracy (higher is better)")

    # set value formatting to percentage

    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0, decimals=1))

    plt.draw()
    plt.pause(0.1)

plt.ion()

sns.set_theme(style="darkgrid")
fig, ax = plt.subplots(figsize=(8, 5))

# these are the initial guesses for the parameters, which will be optimized by the minimize function.
# these were either taken (or slightly modified) from trueskills default model parameters
# or optimized manually by looking at ranking accuracy or by guessing
variable_guess = [
    BETA,
    KAPPA,
    TAU,
    FEED,
    SM5_HIT_WEIGHT_MU,
    SM5_HIT_WEIGHT_SIGMA,
    SM5_HIT_MEDIC_WEIGHT_MU,
    SM5_HIT_MEDIC_WEIGHT_SIGMA,
    SM5_MISSILE_WEIGHT_MU,
    SM5_MISSILE_WEIGHT_SIGMA,
    SM5_MISSILE_MEDIC_WEIGHT_MU,
    SM5_MISSILE_MEDIC_WEIGHT_SIGMA
]

a = minimize(
    lambda x: model_performance(*x),
    variable_guess,
    method='Nelder-Mead',
    options={'disp': True, 'maxiter': 50},
    callback=callback
)
print(a)



plt.ioff()
plt.show() 