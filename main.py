import sys
import os
import types
import django
from models.base import BaseModel, ControlModel
from models.encounter import EncounterPlackettLuceModel, EncounterBradleyTerry, EncounterThurstoneMosteller
from models.openskill import PlackettLuceModel, BradleyTerryModel, ThurstoneMostellerModel
import click
import logging
import pandas as pd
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
from collections import OrderedDict
from typing import Optional
import time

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

def callback(xk, perf, param_names, dataset, dataset_name, plot: bool = False):
    global history, last_iter_t, last_value, value_unchanged_count

    model_name = perf.__self__.__name__.split('.')[0]

    # name of model
    csv_name = f"results/{model_name.lower()}_{dataset_name}_history.csv"

    # get values back into variables
    params = {k: v for k, v in zip(param_names, xk)}

    value = perf(dataset, **params)

    if last_value and math.isclose(value, last_value, rel_tol=1e-6):
        # ignore this callback if the value hasn't changed significantly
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
    global history

    sns.set_theme(style="dark", context="talk")

    fig, ax = plt.gcf(), plt.gca()
    history = [1 - x / 0.25 for x in history]
    
    ax.clear()

    sns.set_theme(style="darkgrid", context="talk", rc={
        "figure.facecolor": "#000000", # Outside border color
        "axes.facecolor": "#000000",   # Grid background color
        "grid.color": "#FFFFFF",       # Grid lines
        "text.color": "white",
        "axes.labelcolor": "white",
        "xtick.color": "white",
        "ytick.color": "white"
    })

    # 6. Apply background overrides directly to existing fig/ax (safeguard for plt.gcf/gca)
    fig.set_facecolor("#000000")
    ax.set_facecolor("#000000")

    # set text color to white for all text elements in the plot

    for text in ax.texts:
        text.set_color("white")

    for text in fig.texts:
        text.set_color("white")

    # title text color

    ax.title.set_color("white")

    # axis label color

    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")

    # grid line color

    ax.grid(color="#FFFFFF", linestyle="-", linewidth=0.5, alpha=0.5)

    sns.lineplot(
        x=range(len(history)),
        y=history,
        ax=ax,
        color="#5da4f8",
        linewidth=4
    )

    ax.set_title(f"{model_name} Optimization History")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Brier Skill Score (Higher is Better)")

    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0))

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
]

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

def optimize_model(model: BaseModel, dataset: list, dataset_name: str, variable_guess: list, bounds: list, param_names: list, max_iter: int, plot: bool = False):
    global history

    ax, fig = plt.subplots(figsize=(8, 5))
    plt.ion()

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
        options={"maxiter": max_iter},
        callback=lambda xk: callback(xk, model.model_performance, param_names, dataset, dataset_name, plot),
        bounds=bounds
    )
    print(output)

    if plot:
        plt.ioff()
        plt.show()

@click.group("rating_optimizer")
def cli():
    pass

@cli.command("optimize")
@click.option("--model", type=click.Choice(["control", "encounter_pl", "encounter_bt", "encounter_tm", "openskill_pl", "openskill_bt", "openskill_tm"]), default="encounter_pl")
@click.option("--plot", is_flag=True, default=True, help="Plot optimization history")
@click.option("--dataset", default="loveland_recent6m", help="Dataset to use for optimization, located at datasets/{dataset}.pkl")
@click.option("--max_iter", default=100, help="Maximum number of iterations for optimization")
def optimize_command(model: str, plot: bool, dataset: str, max_iter: int = 100):
    if plot:
        plt.ion()
        sns.set_theme(style="darkgrid")

    dataset_name = dataset
    click.echo(f"Optimizing model {model} using dataset {dataset_name}")

    dataset = load_dataset(f"datasets/{dataset_name}.pkl")

    click.echo(f"Loaded dataset {dataset_name} with {len(dataset)} games")

    if model == "control":
        # add initial params to the csv file if it doesn't exist
        if not os.path.exists(f"results/controlmodel_{dataset_name}_history.csv"):
            with open(f"results/controlmodel_{dataset_name}_history.csv", mode="w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["Model Error (Brier Score)", "x"])
                writer.writerow([ControlModel.model_performance(dataset, 0), 0])
        
        optimize_model(ControlModel, dataset, dataset_name, [0], [(-1, 1)], ["x"], max_iter, plot=plot)
    elif model in ["encounter_pl", "encounter_bt", "encounter_tm"]:
        if model == "encounter_pl":
            model_class = EncounterPlackettLuceModel
        elif model == "encounter_bt":
            model_class = EncounterBradleyTerry
        elif model == "encounter_tm":
            model_class = EncounterThurstoneMosteller
    
        # add initial params to the csv file if it doesn't exist
        if not os.path.exists(f"results/{model_class.__name__.lower()}_{dataset_name}_history.csv"):
            with open(f"results/{model_class.__name__.lower()}_{dataset_name}_history.csv", mode="w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["Model Error (Brier Score)"] + param_names)
                writer.writerow([model_class.model_performance(dataset, *encounter_guess)] + encounter_guess)

        optimize_model(model_class, dataset, dataset_name, encounter_guess, encounter_bounds, param_names, max_iter, plot=plot)
    elif model in ["openskill_pl", "openskill_bt", "openskill_tm"]:
        if model == "openskill_pl":
            model_class = PlackettLuceModel
        elif model == "openskill_bt":
            model_class = BradleyTerryModel
        elif model == "openskill_tm":
            model_class = ThurstoneMostellerModel

        # add initial params to the csv file if it doesn't exist
        if not os.path.exists(f"results/{model_class.__name__.lower()}_{dataset_name}_history.csv"):
            with open(f"results/{model_class.__name__.lower()}_{dataset_name}_history.csv", mode="w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["Model Error (Brier Score)"] + param_names[:3])
                writer.writerow([model_class.model_performance(dataset, *encounter_guess[:3])] + encounter_guess[:3])

        optimize_model(model_class, dataset, dataset_name, encounter_guess[:3], encounter_bounds[:3], param_names[:3], max_iter, plot=plot)

@cli.command("save_dataset")
@click.option("--name", help="Name of the dataset to save, will be saved as datasets/{name}.pkl")
@click.option("--site_id", default=None, help="Filter games by site_id")
@click.option("--start_time", default=None, help="Filter games by start_time (YYYY-MM-DD)")
@click.option("--end_time", default=None, help="Filter games by end_time (YYYY-MM-DD)")
def save_dataset_command(name: str, site_id: Optional[str], start_time: Optional[str], end_time: Optional[str]):
    from laserforce_ranking.models import SM5Game

    games = SM5Game.objects.filter(ranked=True).order_by("start_time")

    if site_id:
        games = games.filter(site_id=site_id)

    if start_time:
        games = games.filter(start_time__gte=start_time)
    
    if end_time:
        games = games.filter(start_time__lte=end_time)

    save_dataset(f"datasets/{name}.pkl", games)
    
    click.echo(f"Saved dataset {name} with {games.count()} games to datasets/{name}.pkl")

@cli.command("compare")
@click.option("--dataset", default="loveland_recent6m", help="Dataset to use for comparison, located at datasets/{dataset}.pkl")
@click.option("--param_dataset", default=None, help="Dataset to use for getting most recent parameters for each model, located at datasets/{param_dataset}.pkl")
def compare_command(dataset: str, param_dataset: Optional[str]):
    sns.set_theme("talk", "darkgrid")
    plt.style.use("dark_background")

    click.echo(f"Comparing models using dataset {dataset}{f' and parameters from dataset {param_dataset}' if param_dataset else ''}")

    param_dataset = param_dataset or dataset
    
    # for file in results/

    results = OrderedDict()

    # non optimized

    for file in os.listdir("results"):
        if file.endswith(f"{param_dataset}_history.csv"):
            model_name = file.split("_")[0].removesuffix("model")
            with open(os.path.join("results", file), mode="r") as f:
                reader = csv.reader(f)
                rows = list(reader)
                if len(rows) > 1:
                    score = 1 - float(rows[1][0]) / 0.25
                    if not results.get(model_name):
                        results[model_name] = [score, None]
                    else:
                        results[model_name][0] = score

                    if model_name not in ["control"]:
                        score_opt = 1 - float(rows[-1][0]) / 0.25
                        results[model_name][1] = score_opt

    # to pandas
    plot_data = []
    for model, scores in results.items():
        if scores[1] is not None:
            plot_data.append({"Model": model, "Score": scores[1], "Type": "Optimized"})
        plot_data.append({"Model": model, "Score": scores[0], "Type": "Non-Optimized"})

    df_plot = pd.DataFrame(plot_data)

    # sort by score
    df_plot = df_plot.sort_values(by="Score", ascending=False)

    # paired bar chart
    fig, ax = plt.subplots(figsize=(11, 6))

    sns.barplot(
        data=df_plot,
        y="Model",
        x="Score",
        hue="Type",
        ax=ax,
        palette=sns.color_palette("bright", 2),
        dodge=True,
    )

    title_suffix = (
        f"\n(optimized using: {param_dataset})"
        if param_dataset != dataset
        else ""
    )
    ax.set_title(f"Model Performance Comparison on {dataset}{title_suffix}")
    ax.set_ylabel("Model")
    ax.set_xlabel("Brier Skill Score (Higher is Better)")
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0))

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    cli()
