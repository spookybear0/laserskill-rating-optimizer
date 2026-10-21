import sys
import os
import types
import django
from models.base import BaseModel, ControlModel
from models.encounter import EncounterPlackettLuceModel, EncounterBradleyTerry, EncounterThurstoneMosteller
from models.openskill import PlackettLuceModel, BradleyTerryModel, ThurstoneMostellerModel
import logging
logging.disable()

# set up submodule

inner_folder = os.path.abspath(os.path.join("laserforce_ranking", "laserforce_ranking"))

submodule_package = types.ModuleType("laserforce_ranking")
submodule_package.__path__ = [inner_folder]

sys.modules["laserforce_ranking"] = submodule_package
if inner_folder not in sys.path:
    sys.path.insert(0, inner_folder)

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "laserforce_ranking.settings")
django.setup()

from laserforce_ranking.rating import BETA, KAPPA, TAU, SM5_HIT_WEIGHT_MU, SM5_HIT_WEIGHT_SIGMA, SM5_HIT_MEDIC_WEIGHT_MU, SM5_HIT_MEDIC_WEIGHT_SIGMA, SM5_MISSILE_WEIGHT_MU, SM5_MISSILE_WEIGHT_SIGMA, SM5_MISSILE_MEDIC_WEIGHT_MU, SM5_MISSILE_MEDIC_WEIGHT_SIGMA
import scipy.optimize
import seaborn as sns
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import math
import csv
from data import load_dataset, save_dataset
import time


dataset_name = "loveland_recent6m"
dataset = load_dataset(f"datasets/{dataset_name}.pkl")

plt.ion()

sns.set_theme(style="darkgrid")
fig, ax = plt.subplots(figsize=(8, 5))



param_names = [
    "BETA",
    "KAPPA",
    "TAU",
    "SM5_HIT_WEIGHT_MU",
    "SM5_HIT_WEIGHT_SIGMA",
    "SM5_HIT_MEDIC_WEIGHT_MU",
    "SM5_HIT_MEDIC_WEIGHT_SIGMA",
    "SM5_MISSILE_WEIGHT_MU",
    "SM5_MISSILE_WEIGHT_SIGMA",
    "SM5_MISSILE_MEDIC_WEIGHT_MU",
    "SM5_MISSILE_MEDIC_WEIGHT_SIGMA"
]

history = []
last_iter_t = time.time()
last_value = None
value_unchanged_count = 0

def callback(xk, perf, param_names, plot: bool = False):
    global history, last_iter_t, last_value, value_unchanged_count

    model_name = perf.__self__.__name__.split('.')[0]

    # name of model
    csv_name = f"results/{model_name.lower()}_{dataset_name}_history.csv"

    # get values back into variables
    params = {k: v for k, v in zip(param_names, xk)}

    value = perf(dataset, **params)

    if last_value and math.isclose(value, last_value, rel_tol=1e-6):
        value_unchanged_count += 1

        if value_unchanged_count >= len(param_names) * 2:
            print(f"Value unchanged for {value_unchanged_count} iterations, stopping optimization.")
        return

    value_unchanged_count = 0
    last_value = value

    print(f"Callback called with parameters: {xk}")
    print(f"Time since last iteration: {time.time() - last_iter_t:.2f} seconds")
    last_iter_t = time.time()

    # write to csv file
    with open(csv_name, mode="a", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([value] + list(params.values()))


    history.append(value)

    if plot:
        draw_plot(model_name)

def draw_plot(model_name: str = "Model"):
    ax.clear()

    sns.lineplot(x=range(len(history)), y=history, ax=ax, color="blue")

    ax.set_title(f"{model_name} Optimization History (Lower is Better)")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Model Error (Brier Score)")

    
    ax.yaxis.set_major_formatter(mtick.FormatStrFormatter('%.4f'))

    plt.draw()
    plt.pause(0.5)

# these are the initial guesses for the parameters, which will be optimized by the minimize function.
# these were either taken (or slightly modified) from trueskills default model parameters
# or optimized manually by looking at ranking accuracy or by guessing
encounter_guess = [
    BETA,
    KAPPA,
    TAU,
    SM5_HIT_WEIGHT_MU,
    SM5_HIT_WEIGHT_SIGMA,
    SM5_HIT_MEDIC_WEIGHT_MU,
    SM5_HIT_MEDIC_WEIGHT_SIGMA,
    SM5_MISSILE_WEIGHT_MU,
    SM5_MISSILE_WEIGHT_SIGMA,
    SM5_MISSILE_MEDIC_WEIGHT_MU,
    SM5_MISSILE_MEDIC_WEIGHT_SIGMA
] # brier: 0.2220, accuracy: 0.7490


encounter_bounds = [
    (0, math.inf), # BETA
    (0, math.inf), # KAPPA
    (0, math.inf), # TAU
    (0, math.inf), # SM5_HIT_WEIGHT_MU
    (0, math.inf), # SM5_HIT_WEIGHT_SIGMA
    (0, math.inf), # SM5_HIT_MEDIC_WEIGHT_MU
    (0, math.inf), # SM5_HIT_MEDIC_WEIGHT_SIGMA
    (0, math.inf), # SM5_MISSILE_WEIGHT_MU
    (0, math.inf), # SM5_MISSILE_WEIGHT_SIGMA
    (0, math.inf), # SM5_MISSILE_MEDIC_WEIGHT_MU
    (0, math.inf)  # SM5_MISSILE_MEDIC_WEIGHT_SIGMA
]

def optimize_model(model: BaseModel, dataset: list, variable_guess: list, bounds: list, param_names: list, plot: bool = False):
    global history
    csv_name = f"results/{model.__name__.lower()}_{dataset_name}_history.csv"

    if not os.path.exists(csv_name):
        os.makedirs(os.path.dirname(csv_name), exist_ok=True)
        with open(csv_name, mode="w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["Model Error (Brier Score)"] + param_names)

    history = []

    # import history from csv (first value of each row is the model performance score)

    with open(csv_name, mode="r") as file:
        reader = csv.reader(file)
        rows = list(reader)
        for row in rows[1:]: # skip header
            if len(row) > 0:
                history.append(float(row[0]))

        if len(rows) > 1:
            variable_guess = [float(x) for x in rows[-1][1:]]
            print(f"Starting from last best parameters: {variable_guess}")
            if plot:
                draw_plot()
        else:
            print(f"No previous parameters found, starting from default parameters: {variable_guess}")

    output = scipy.optimize.minimize(
        lambda x: model.model_performance(dataset, *x),
        variable_guess,
        method="Nelder-Mead",
        options={"maxiter": 500},
        callback=lambda xk: callback(xk, model.model_performance, param_names, plot),
        bounds=bounds
    )
    print(output)

    if plot:
        plt.ioff()
        plt.show()


def main():
    #optimize_model(ControlModel, dataset, [0], [(-1, 1)], ["x"], plot=True)
    #optimize_model(TMPart, dataset, encounter_guess[:3], encounter_bounds[:3], param_names[:3], plot=True)
    #encounter_guess = [5.937271206966615,0.00011056740693882609,0.04525675598138701,0.024981397649725824,0.011071059175776322,0.0630063294062375,0.006851733723855686,0.04667632890468193,0.0006741263810145885,0.1400563896707604,0.013359352142931744]
    #EncounterPlackettLuceModel.model_performance(dataset, *encounter_guess) # 0.2192 -> 0.2177
    optimize_model(EncounterPlackettLuceModel, dataset, encounter_guess, encounter_bounds, param_names, plot=False)

if __name__ == "__main__":
    main()