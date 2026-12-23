"""Compare des modèles de prédiction de loyer sur les annonces collectées par data.py."""
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CSV = "annonces_appartements.csv"
NUMERIC = ["Pièces", "Bains", "Surface", "surface_par_piece"]
FEATURES = NUMERIC + ["Gouvernorat"]


def load_data(path=CSV):
    """Charge les annonces, retire les doublons et les valeurs impossibles."""
    df = pd.read_csv(path).drop_duplicates()
    df = df.dropna(subset=["Prix", "Surface", "Pièces", "Bains", "Gouvernorat"])
    df = df[
        df["Prix"].between(150, 10000)
        & df["Surface"].between(20, 500)
        & df["Pièces"].between(1, 10)
        & df["Bains"].between(0, 5)
    ].copy()
    df["surface_par_piece"] = df["Surface"] / df["Pièces"]
    return df


def build(model):
    """Le gouvernorat est encodé en one-hot : son code n'a pas d'ordre."""
    return make_pipeline(
        make_column_transformer(
            (StandardScaler(), NUMERIC),
            (OneHotEncoder(handle_unknown="ignore"), ["Gouvernorat"]),
        ),
        model,
    )


MODELS = {
    "Moyenne (référence)": DummyRegressor(),
    "Régression linéaire": LinearRegression(),
    "Forêt aléatoire": RandomForestRegressor(
        n_estimators=300, min_samples_leaf=5, random_state=0
    ),
}


def evaluate(df):
    cv = KFold(n_splits=5, shuffle=True, random_state=0)
    rows = {}
    for name, model in MODELS.items():
        scores = cross_validate(
            build(model), df[FEATURES], df["Prix"], cv=cv,
            scoring=("r2", "neg_mean_absolute_error"),
        )
        rows[name] = {
            "R2": scores["test_r2"].mean(),
            "MAE (TND)": -scores["test_neg_mean_absolute_error"].mean(),
        }
    return pd.DataFrame(rows).T.round(2)


def predict(model, pieces, bains, surface, gouvernorat):
    row = pd.DataFrame(
        [[pieces, bains, surface, surface / pieces, gouvernorat]], columns=FEATURES
    )
    return model.predict(row)[0]


def main():
    df = load_data()
    print(f"{len(df)} annonces après nettoyage\n")
    print(evaluate(df).to_string())

    model = build(MODELS["Régression linéaire"]).fit(df[FEATURES], df["Prix"])
    print("\nExemples :")
    for args in [(2, 1, 70, "Ariana"), (3, 1, 90, "Tunis"), (4, 2, 120, "Sousse")]:
        print(f"  {args} -> {predict(model, *args):.0f} TND")


if __name__ == "__main__":
    main()
