import pandas as pd
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)

from src.analysis import PublicTransportAnalysis, ScoreFormula
import src.config as cfg


def validation_1(results = None):
    df = pd.DataFrame(
        data = [
            [1, 0, 0, 0, 2],
            [0, 2, 0, 0, 1],
        ],
    columns=["origin_x", "origin_y", "destination_x", "destination_y", "duration"])
    df["size"] = 1

    analysis = PublicTransportAnalysis()
    new_results = []
    for method in [ScoreFormula.TIME, ScoreFormula.VELOCITY, ScoreFormula.DISTANCE_WEIGHT_VELOCITY, ScoreFormula.HARMONIC_TIME, ScoreFormula.TIME_DISTANCE]:
        _df = analysis.calculate_score(df, method, flag_normalize=False)
        score1 = _df.loc[(_df["origin_x"] == 1) & (_df["origin_y"] == 0), cfg.SCORE_COLUMN].values[0]
        score2 = _df.loc[(_df["origin_x"] == 0) & (_df["origin_y"] == 2), cfg.SCORE_COLUMN].values[0]
        new_results.append((str(method), score2 > score1, f"Score 1: {score1}, Score 2: {score2}"))
    new_results = pd.DataFrame(new_results, columns=["method", "check1", "desc1"])
    if results is not None:
        return results.join(new_results, on="method", how="outer")
    else:
        return new_results

def validation_2(results):
    df = pd.DataFrame(
        data = [
            [1, 0, 0, 0, 1],
            [0, 100, 0, 0, 99],
        ],
    columns=["origin_x", "origin_y", "destination_x", "destination_y", "duration"])
    df["size"] = 1

    analysis = PublicTransportAnalysis()
    new_results = []
    for method in [ScoreFormula.TIME, ScoreFormula.VELOCITY, ScoreFormula.DISTANCE_WEIGHT_VELOCITY, ScoreFormula.HARMONIC_TIME, ScoreFormula.TIME_DISTANCE]:
        _df = analysis.calculate_score(df, method, flag_normalize=False)
        score1 = _df.loc[(_df["origin_x"] == 0) & (_df["origin_y"] == 100), cfg.SCORE_COLUMN].values[0]
        score2 = _df.loc[(_df["origin_x"] == 1) & (_df["origin_y"] == 0), cfg.SCORE_COLUMN].values[0]
        new_results.append((str(method), score2 > score1, f"Score 1: {score1}, Score 2: {score2}"))
    new_results = pd.DataFrame(new_results, columns=["method", "check2", "desc2"])
    if results is not None:
        return results.merge(new_results, on="method", how="outer")
    else:
        return new_results

def validation_3(results):
    df = pd.DataFrame(
        data = [
            [0, 0, 0, 0.99, 0.99],
            [0, 0, 0, 0, None],
            [0, 1, 0, 0, 1],
            [0, 1, 0, 0.99, 0.01],
            [0.5, 1, 0, 0, 4],
            [0.5, 1, 0, 0.99, 4],
        ],
    columns=["origin_x", "origin_y", "destination_x", "destination_y", "duration"])
    df["size"] = 1

    analysis = PublicTransportAnalysis()
    new_results = []
    for method in [ScoreFormula.TIME, ScoreFormula.VELOCITY, ScoreFormula.DISTANCE_WEIGHT_VELOCITY, ScoreFormula.HARMONIC_TIME, ScoreFormula.TIME_DISTANCE]:
        _df = analysis.calculate_score(df, method, flag_normalize=False)
        score1 = _df.loc[(_df["origin_x"] == 0) & (_df["origin_y"] == 0), cfg.SCORE_COLUMN].values[0]
        score2 = _df.loc[(_df["origin_x"] == 0) & (_df["origin_y"] == 1), cfg.SCORE_COLUMN].values[0]
        new_results.append((str(method), (abs(score2 - score1) / score1) < 0.1, f"Score 1: {score1}, Score 2: {score2}"))
    new_results = pd.DataFrame(new_results, columns=["method", "check3", "desc3"])
    if results is not None:
        return results.merge(new_results, on="method", how="outer")
    else:
        return new_results

if __name__ == "__main__":
    df = validation_1()
    df = validation_2(df)
    df = validation_3(df)
    print(df)
