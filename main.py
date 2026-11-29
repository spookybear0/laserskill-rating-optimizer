import sys
import os
import types
import django
from models.base import BaseModel, ControlModel
from models.encounter import EncounterPlackettLuceModel, EncounterBradleyTerryModel, EncounterThurstoneMostellerModel
from models.openskill import PlackettLuceModel, BradleyTerryModel, ThurstoneMostellerModel
import click
import logging
import pandas as pd
logging.disable()

# set up submodule

inner_folder = os.path.abspath(os.path.join("laserskill", "laserskill"))

submodule_package = types.ModuleType("laserskill")
submodule_package.__path__ = [inner_folder]

sys.modules["laserskill"] = submodule_package
if inner_folder not in sys.path:
    sys.path.insert(0, inner_folder)

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "laserskill.settings")
django.setup()

import seaborn as sns
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from data import load_dataset, save_dataset
from collections import OrderedDict
from typing import Optional, List
from laserskill.models import SM5Game
import optuna

model_short_names = {
    "ControlModel": "control",
    "EncounterPlackettLuceModel": "encounter_pl",
    "EncounterBradleyTerryModel": "encounter_bt",
    "EncounterThurstoneMostellerModel": "encounter_tm",
    "PlackettLuceModel": "openskill_pl",
    "BradleyTerryModel": "openskill_bt",
    "ThurstoneMostellerModel": "openskill_tm"
}

models = {
    "control": ControlModel,
    "encounter_pl": EncounterPlackettLuceModel,
    "encounter_bt": EncounterBradleyTerryModel,
    "encounter_tm": EncounterThurstoneMostellerModel,
    "openskill_pl": PlackettLuceModel,
    "openskill_bt": BradleyTerryModel,
    "openskill_tm": ThurstoneMostellerModel
}

# default parameters for each model
BETA = 25 / 6
TAU = 25 / 275
SM5_HIT_WEIGHT_MU = 0.02
SM5_HIT_WEIGHT_SIGMA = 0.01
SM5_HIT_MEDIC_WEIGHT_MU = 0.04
SM5_HIT_MEDIC_WEIGHT_SIGMA = 0.01
SM5_MISSILE_WEIGHT_MU = 0.05
SM5_MISSILE_WEIGHT_SIGMA = 0.01
SM5_MISSILE_MEDIC_WEIGHT_MU = 0.1
SM5_MISSILE_MEDIC_WEIGHT_SIGMA = 0.01

models_default_params = {
    "control": {},
    "encounter_pl": {
        "BETA": BETA,
        "TAU": TAU,
        "SM5_HIT_WEIGHT_MU": SM5_HIT_WEIGHT_MU,
        "SM5_HIT_SIGMA_RATIO": SM5_HIT_WEIGHT_SIGMA / SM5_HIT_WEIGHT_MU,
        "SM5_HIT_MEDIC_MU_MULT": SM5_HIT_MEDIC_WEIGHT_MU / SM5_HIT_WEIGHT_MU,
        "SM5_HIT_MEDIC_SIGMA_MULT": SM5_HIT_MEDIC_WEIGHT_SIGMA / SM5_HIT_WEIGHT_SIGMA,
        "SM5_MISSILE_MU_MULT": SM5_MISSILE_WEIGHT_MU / SM5_HIT_WEIGHT_MU,
        "SM5_MISSILE_SIGMA_MULT": SM5_MISSILE_WEIGHT_SIGMA / SM5_HIT_WEIGHT_SIGMA,
    },
    "openskill_pl": {"BETA": BETA, "TAU": TAU},
}
models_default_params.update({
    "encounter_bt": models_default_params["encounter_pl"],
    "encounter_tm": models_default_params["encounter_pl"],
    "openskill_bt": models_default_params["openskill_pl"],
    "openskill_tm": models_default_params["openskill_pl"],
})

study = None

def callback(study: optuna.Study, trial: optuna.Trial, plot: bool = False):
    model_name = study.study_name.split("_")[0]

    params = trial.params

    # get past values, make sure it's always going up (don't plot if the value goes down or is the same)

    values = []
    trial_nums = []
    current_best = float("-inf")

    for trial in study.trials:
        if trial.state != optuna.trial.TrialState.COMPLETE:
            continue
            
        val = trial.value
        
        if val > current_best:
            current_best = val
            
            values.append(current_best)
            trial_nums.append(trial.number)

    if plot:
        draw_plot(values, trial_nums, model_name)



def draw_plot(past_values: List[float], trial_nums: List[int], model_name: str = "Model"):
    sns.set_theme(style="dark", context="talk")

    fig, ax = plt.gcf(), plt.gca()
    
    ax.clear()

    sns.set_theme(style="darkgrid", context="talk", rc={
        "figure.facecolor": "#000000",
        "axes.facecolor": "#000000",
        "grid.color": "#FFFFFF",
        "text.color": "white",
        "axes.labelcolor": "white",
        "xtick.color": "white",
        "ytick.color": "white"
    })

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
        x=trial_nums,
        y=past_values,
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


def optimize_model(model: BaseModel, dataset: list, dataset_name: str, max_iter: int, plot: bool = False):
    global study

    ax, fig = plt.subplots(figsize=(11, 6))
    plt.ion()

    study = optuna.create_study(
        study_name=f"{model.__name__}_{dataset_name}_optimization",
        storage=f"sqlite:///results/{dataset_name}.db",
        load_if_exists=True,
        direction="maximize"
    )
    
    study.optimize(
        lambda trial: model.model_performance(dataset, trial),
        n_trials=max_iter,
        callbacks=[lambda study, trial: callback(study, trial, plot)],
        show_progress_bar=True
    )

    if plot:
        plt.ioff()
        plt.show()

@click.group("rating_optimizer")
def cli():
    pass

@cli.command("optimize")
@click.option("--model", type=click.Choice(["control", "encounter_pl", "encounter_bt", "encounter_tm", "openskill_pl", "openskill_bt", "openskill_tm"]), default="encounter_pl")
@click.option("--plot_off", is_flag=True, default=False, help="Disable plot optimization history")
@click.option("--dataset", default="loveland_recent6m", help="Dataset to use for optimization, located at datasets/{dataset}.pkl")
@click.option("--max_iter", default=100, help="Maximum number of iterations for optimization")
def optimize_command(model: str, plot_off: bool, dataset: str, max_iter: int = 100):
    plot = not plot_off
    if plot:
        plt.ion()
        sns.set_theme(style="darkgrid")

    dataset_name = dataset
    click.echo(f"Optimizing model {model} using dataset {dataset_name}")

    dataset = load_dataset(f"datasets/{dataset_name}.pkl")

    click.echo(f"Loaded dataset {dataset_name} with {len(dataset)} games")

    if model == "control":
        optimize_model(ControlModel, dataset, dataset_name, max_iter, plot=plot)
    elif model in ["encounter_pl", "encounter_bt", "encounter_tm"]:
        model_class = models[model]
        
        optimize_model(model_class, dataset, dataset_name, max_iter, plot=plot)
    elif model in ["openskill_pl", "openskill_bt", "openskill_tm"]:
        model_class = models[model]
        
        optimize_model(model_class, dataset, dataset_name, max_iter, plot=plot)

@cli.command("save_dataset")
@click.option("--name", help="Name of the dataset to save, will be saved as datasets/{name}.pkl")
@click.option("--site_id", default=None, help="Filter games by site_id")
@click.option("--start_time", default=None, help="Filter games by start_time (YYYY-MM-DD)")
@click.option("--end_time", default=None, help="Filter games by end_time (YYYY-MM-DD)")
def save_dataset_command(name: str, site_id: Optional[str], start_time: Optional[str], end_time: Optional[str]):
    games = SM5Game.objects.filter(ranked=True).order_by("start_time")

    if site_id:
        games = games.filter(site_id=site_id)

    if start_time:
        games = games.filter(start_time__gte=start_time)
    
    if end_time:
        games = games.filter(start_time__lte=end_time)

    click.echo(f"Saving dataset {name} with {games.count()} games to datasets/{name}.pkl")

    # create directory if it doesn't exist

    if not os.path.exists("datasets"):
        os.makedirs("datasets")

    save_dataset(games, f"datasets/{name}.pkl")
    
    click.echo(f"Saved dataset {name} with {games.count()} games to datasets/{name}.pkl")

@cli.command("compare")
@click.option("--dataset", default="loveland_recent6m", help="Dataset to evaluate on, located at datasets/{dataset}.pkl")
@click.option("--param_dataset", default=None, help="Dataset DB to pull best parameters from, located at results/{param_dataset}.db")
def compare_command(dataset: str, param_dataset: Optional[str]):
    sns.set_theme("talk", "darkgrid")
    plt.style.use("dark_background")

    param_dataset = param_dataset or dataset
    click.echo(
        f"Comparing models using dataset '{dataset}'"
        f"{f' with parameters from {param_dataset}.db' if param_dataset != dataset else ''}"
    )

    # load --dataset
    target_games = load_dataset(f"datasets/{dataset}.pkl")
    storage_url = f"sqlite:///results/{param_dataset}.db"

    results = OrderedDict()

    # find all studies inside results/{param_dataset}.db
    summaries = optuna.get_all_study_summaries(storage=storage_url)

    for summary in summaries:
        study_name = summary.study_name
        # get model_name from "{model_name}_{param_dataset}_optimization"
        suffix = f"_{param_dataset}_optimization"
        if not study_name.endswith(suffix):
            continue

        model_name = study_name[: -len(suffix)]
        if model_name not in globals():
            click.echo(f"Skipping unknown model class: {model_name}")
            continue

        model_class = globals()[model_name]
        study = optuna.load_study(study_name=study_name, storage=storage_url)

        # get performance for default params
        unopt_params = models_default_params[model_short_names[model_name]]
        unopt_score = model_class.model_performance(
            target_games, optuna.trial.FixedTrial(unopt_params)
        )

        # get performance for best params
        completed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if completed_trials and unopt_params:
            best_trial = study.best_trial
            if param_dataset == dataset:
                opt_score = best_trial.value
            else:
                opt_score = model_class.model_performance(
                    target_games, optuna.trial.FixedTrial(best_trial.params)
                )
            best_params = best_trial.params
        else:
            opt_score = None
            best_params = {}

        results[model_name] = (unopt_score, opt_score)

        opt_str = f"{opt_score:.4f}" if opt_score is not None else "N/A"
        print(f"Model: {model_name} | Optimized Score: {opt_str} | Default Score: {unopt_score:.4f}")
        if best_params:
            print(f"Best Parameters: {best_params}")

    # create a dataframe for plotting
    plot_data = []
    for model, (unopt_score, opt_score) in results.items():
        clean_name = model.replace("Model", "")
        if opt_score is not None:
            plot_data.append({"Model": clean_name, "Score": opt_score, "Type": "Optimized"})
        plot_data.append({"Model": clean_name, "Score": unopt_score, "Type": "Default"})

    df_plot = pd.DataFrame(plot_data).sort_values(by="Score", ascending=False)

    # plot the results using seaborn barplot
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

    title_suffix = f"\n(parameters tuned on: {param_dataset})" if param_dataset != dataset else ""
    ax.set_title(f"Model Performance Comparison on {dataset}{title_suffix}")
    ax.set_ylabel("Model")
    ax.set_xlabel("Brier Skill Score (Higher is Better)")
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0))

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    cli()
