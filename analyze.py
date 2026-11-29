from collections import defaultdict, Counter
from typing import List, Any
import numpy as np
import optuna

def analyze_encounter_trial(trial: optuna.trial.Trial, model_cls: Any, dataset: List[Any]) -> None:
    p = trial.params

    hit_mu = p["SM5_HIT_WEIGHT_MU"]
    hit_sigma = hit_mu * p["SM5_HIT_SIGMA_RATIO"]

    medic_mu = hit_mu * p["SM5_HIT_MEDIC_MU_MULT"]
    medic_sigma = hit_sigma * p["SM5_HIT_MEDIC_SIGMA_MULT"]

    missile_mu = hit_mu * p["SM5_MISSILE_MU_MULT"]
    missile_sigma = hit_sigma * p["SM5_MISSILE_SIGMA_MULT"]

    missile_medic_mu = hit_mu * p["SM5_MISSILE_MU_MULT"] * p["SM5_HIT_MEDIC_MU_MULT"]
    missile_medic_sigma = hit_sigma * p["SM5_MISSILE_SIGMA_MULT"] * p["SM5_HIT_MEDIC_SIGMA_MULT"]

    margin = p.get("SM5_MARGIN", 0.0)

    model = model_cls(
        p["BETA"], p["TAU"],
        hit_mu, hit_sigma,
        medic_mu, medic_sigma,
        missile_mu, missile_sigma,
        missile_medic_mu, missile_medic_sigma,
        margin=margin,
    )

    warmup_end = int(len(dataset) * model.train_split[0])
    val_end = int(len(dataset) * (model.train_split[0] + model.train_split[1]))

    y_pred = []
    for i, game in enumerate(dataset[:val_end]):
        if i >= warmup_end:
            prob_team1, _ = model.predict(game)
            y_pred.append(prob_team1)
        model.rate(game)

    # prediction confidence stats/spread
    y_pred = np.array(y_pred)
    print("--- Prediction Confidence (y_pred) ---")
    print(f"Min: {y_pred.min():.3f} | 10th%: {np.percentile(y_pred, 10):.3f} | "
        f"Median: {np.median(y_pred):.3f} | 90th%: {np.percentile(y_pred, 90):.3f} | Max: {y_pred.max():.3f}")

    # player mu/sigma spread
    mus = np.array([data["global"]["sm5"]["mu"] for data in model.players.values()])
    sigmas = np.array([data["global"]["sm5"]["sigma"] for data in model.players.values()])
    print("\n--- Player mu Spread ---")
    print(f"Mean: {mus.mean():.2f} | Std: {mus.std():.2f} | Min: {mus.min():.2f} | "
        f"10th%: {np.percentile(mus, 10):.2f} | 90th%: {np.percentile(mus, 90):.2f} | Max: {mus.max():.2f}")
    print(f"Mean Sigma: {sigmas.mean():.2f} (Min: {sigmas.min():.2f}, Max: {sigmas.max():.2f})")

    # print the top 10 players by ordinal

    top_players = sorted(
        model.players.items(),
        key=lambda x: x[1]["global"]["sm5"]["mu"] - 3 * x[1]["global"]["sm5"]["sigma"],
        reverse=True
    )[:10]

    print("\n--- Top 10 Players by Ordinal (mu - 3*sigma) ---")
    print(f"{'Player ID':<15} {'Ordinal':<15} {'mu':<10} {'sigma':<10}")
    for player_id, data in top_players:
        mu = data["global"]["sm5"]["mu"]
        sigma = data["global"]["sm5"]["sigma"]
        ordinal = mu - 3 * sigma
        print(f"{player_id:<15} {ordinal:<15.2f} {mu:<10.2f} {sigma:<10.2f}")

    check_per_site_drift(model, dataset[:val_end], min_games=10)

    # test convergence speed

    test_convergence_speed(model, dataset[:val_end], block_size=250)

    # compute

    compute_rating_confidence_threshold(model, dataset[:val_end])

def check_per_site_drift(model, dataset, min_games: int = 10):
    """
    Analyzes whether global ratings (mu) are drifting onto different scales per site.
    """
    
    player_site_counts = defaultdict(Counter)

    # games played per site per player
    for game in dataset:
        site = getattr(game, "site_id", None) or getattr(game, "site", "unknown")
        for pid in (game.team1_ids + game.team2_ids):
            if pid is not None:
                player_site_counts[pid][site] += 1

    # give each player a "home site" and find travelers
    site_mus = defaultdict(list)
    site_sigmas = defaultdict(list)
    site_travelers = Counter()

    for pid, counts in player_site_counts.items():
        total_games = sum(counts.values())
        if total_games < min_games or pid not in model.players:
            continue

        home_site, home_games = counts.most_common(1)[0]
        mu = model.players[pid]["global"]["sm5"]["mu"]
        sigma = model.players[pid]["global"]["sm5"]["sigma"]

        site_mus[home_site].append(mu)
        site_sigmas[home_site].append(sigma)

        # count as a "traveler" if they played at least 2 games away from home site
        if (total_games - home_games) >= 2:
            site_travelers[home_site] += 1

    # comparison table
    print(f"{'Site ID':<15} | {'Active':>6} | {'Travelers':>9} | {'Mean mu':>8} | {'Median mu':>9} | {'90th% mu':>8} | {'Mean Sigma':>10}")
    print("-" * 82)

    for site in sorted(site_mus.keys(), key=lambda s: len(site_mus[s]), reverse=True):
        mus = np.array(site_mus[site])
        sigmas = np.array(site_sigmas[site])
        n_active = len(mus)
        n_trav = site_travelers[site]
        trav_pct = (n_trav / n_active) * 100 if n_active else 0.0

        print(
            f"{str(site):<15} | {n_active:>6} | {f'{n_trav} ({trav_pct:.0f}%)':>9} | "
            f"{mus.mean():>8.2f} | {np.median(mus):>9.2f} | {np.percentile(mus, 90):>8.2f} | {sigmas.mean():>10.2f}"
        )

def test_convergence_speed(model, dataset: list, block_size: int = 250):
    """
    Tests how quickly player ratings converge with more games played.
    Also shows how the model's predictive performance (Brier Skill Score) evolves over time in blocks of games.
    """
    player_games = defaultdict(int)
    
    # track sigma and delta mu by number of games played
    sigma_by_exp = defaultdict(list)
    delta_mu_by_exp = defaultdict(list)

    block_preds = []
    block_trues = []

    print(f"{'Game Window':<15} | {'Block BSS':>10} | {'Cumulative BSS':>14} | {'Active Players':>14}")
    print("-" * 62)

    all_preds = []
    all_trues = []

    for i, game in enumerate(dataset):
        # predict game outcome before update
        prob_team1, _ = model.predict(game)
        if game.winner == game.team1_enum:
            actual = 1.0
        elif game.winner == game.team2_enum:
            actual = 0.0
        else:
            actual = 0.5

        block_preds.append(prob_team1)
        block_trues.append(actual)
        all_preds.append(prob_team1)
        all_trues.append(actual)

        # save previous mu values for participants before update
        participants = [pid for pid in (game.team1_ids + game.team2_ids) if pid is not None]
        prev_mu = {
            pid: model.players[pid]["global"]["sm5"]["mu"]
            for pid in participants
            if pid in model.players
        }

        # rate
        model.rate(game)

        # record convergence after each game for each participant
        for pid in participants:
            if pid not in model.players:
                continue
            player_games[pid] += 1
            g_count = player_games[pid]

            new_mu = model.players[pid]["global"]["sm5"]["mu"]
            new_sigma = model.players[pid]["global"]["sm5"]["sigma"]
            old_mu = prev_mu.get(pid, 25.0)

            sigma_by_exp[g_count].append(new_sigma)
            delta_mu_by_exp[g_count].append(abs(new_mu - old_mu))

        # compute Brier Skill Score for the block and cumulative
        if (i + 1) % block_size == 0 or (i + 1) == len(dataset):
            bp, bt = np.array(block_preds), np.array(block_trues)
            ap, at = np.array(all_preds), np.array(all_trues)

            block_bss = 1.0 - (np.mean((bp - bt) ** 2) / np.mean((0.5 - bt) ** 2))
            cum_bss = 1.0 - (np.mean((ap - at) ** 2) / np.mean((0.5 - at) ** 2))

            start_idx = i + 1 - len(block_preds)
            print(
                f"{f'{start_idx}-{i+1}':<15} | {block_bss:>10.4f} | {cum_bss:>14.4f} | {len(model.players):>14}"
            )
            block_preds.clear()
            block_trues.clear()

    # compute convergence stats by games played
    print("\n--- Player Convergence by Games Played ---")
    print(f"{'Games Played':<14} | {'Sample Size':>11} | {'Mean Sigma':>10} | {'Mean |Δmu|':>11}")
    print("-" * 55)
    for milestone in [1, 2, 5, 10, 20, 50, 100, 200]:
        if milestone in sigma_by_exp:
            sigs = np.array(sigma_by_exp[milestone])
            dmus = np.array(delta_mu_by_exp[milestone])
            print(
                f"{milestone:<14} | {len(sigs):>11} | {sigs.mean():>10.2f} | {dmus.mean():>11.3f}"
            )

SIGMA_INIT = 25.0 / 3.0 # 8.333 (default trueskill sigma)
SIGMA_FLOOR = 1.50 # practical veteran floor

def sigma_to_confidence(sigma: float) -> float:
    var_init = SIGMA_INIT ** 2
    var_floor = SIGMA_FLOOR ** 2
    conf = (var_init - sigma ** 2) / (var_init - var_floor)
    return float(np.clip(conf, 0.0, 1.0) * 100.0)

def compute_rating_confidence_threshold(model, dataset: list):
    """
    Finds the average number of games required to reach 75%, 80%, and 90% rating confidence.
    """
    player_game_count = {}
    games_to_target = {75: [], 80: [], 90: [], 95: [], 97: [], 99: []}

    for game in dataset:
        model.rate(game)
        for pid in (game.team1_ids + game.team2_ids):
            if pid is None or pid not in model.players:
                continue

            player_game_count[pid] = player_game_count.get(pid, 0) + 1
            g = player_game_count[pid]
            sigma = model.players[pid]["global"]["sm5"]["sigma"]
            conf = sigma_to_confidence(sigma)

            for target in (75, 80, 90, 95, 97, 99):
                # Record first game where player crosses `target`% confidence
                if conf >= target and not any(p == pid for p, _ in games_to_target[target]):
                    games_to_target[target].append((pid, g))

    print("--- Games to Reach Rating Confidence Thresholds ---")
    for target in (75, 80, 90, 95, 97, 99):
        vals = [g for _, g in games_to_target[target]]
        if vals:
            print(f"{target}% Confidence: Median = {np.median(vals):.0f} games | Mean = {np.mean(vals):.1f} games (n={len(vals)} players)")