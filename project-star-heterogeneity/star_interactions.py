"""
Does the small-class effect differ across students? Prespecified interaction
regressions on the Tennessee Project STAR experiment.

My section of a four-person group project (Econometric Theory and Machine
Learning, UNSW, 2026). Teammates built the cleaned analysis sample and the
average treatment effects; this script reproduces my heterogeneity analysis.

Input: a CSV of kindergarten students with columns
    z_read, z_math   standardised reading and maths scores
    Small            1 if randomly assigned to a small class, else 0
    age              age in years at the start of kindergarten
    lunch            'free' or 'non-free'
    gender           'male' or 'female'
    ethnicity        'cauc', 'afam', 'asian', 'hispanic', 'amindian', 'other'
    school_id        school identifier (used for school fixed effects)

The course-prepared extract is not redistributed here. Public Project STAR
data is available from the Harvard Dataverse (STAR, Achilles et al.).

Usage:  python star_interactions.py path/to/star_sample.csv
"""
import sys

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Centre age so the Small coefficient is the effect at the average age
    df["age_c"] = df["age"] - df["age"].mean()
    # Only 18 students are Asian, Hispanic, American Indian or other, and all
    # three Hispanic students were in small classes, so Small x Hispanic cannot
    # be estimated. Collapse the rare groups into one "other" category.
    df["eth3"] = df["ethnicity"].replace(
        {"asian": "other", "hispanic": "other", "amindian": "other"}
    )
    return df


SPECS = {
    "Age (centred)": "Small * age_c",
    "Free lunch": "Small * C(lunch, Treatment('non-free'))",
    "Gender": "Small * C(gender, Treatment('male'))",
    "Ethnicity": "Small * C(eth3, Treatment('cauc'))",
}
OUTCOMES = {"Reading": "z_read", "Mathematics": "z_math"}


def clean_label(term: str) -> str:
    if "[T." in term:
        return "Small x " + term.split("[T.")[1].rstrip("]")
    return "Small x age (per year)"


def run(df: pd.DataFrame):
    """Eight regressions: each characteristic x each outcome, with school
    fixed effects and HC1 robust standard errors."""
    models, rows = {}, []
    for out_name, y in OUTCOMES.items():
        for char_name, rhs in SPECS.items():
            m = smf.ols(f"{y} ~ {rhs} + C(school_id)", data=df).fit(cov_type="HC1")
            models[(out_name, char_name)] = m
            ci = m.conf_int()
            for t in [t for t in m.params.index if t.startswith("Small:")]:
                rows.append({
                    "Outcome": out_name,
                    "Characteristic": char_name,
                    "Interaction": clean_label(t),
                    "Coef": m.params[t],
                    "SE": m.bse[t],
                    "CI low": ci.loc[t, 0],
                    "CI high": ci.loc[t, 1],
                    "p-value": m.pvalues[t],
                    "N": int(m.nobs),
                })
    return models, pd.DataFrame(rows)


def joint_ethnicity_tests(models):
    """Wald F-test that all Small x ethnicity interactions are zero."""
    out = {}
    for out_name in OUTCOMES:
        m = models[(out_name, "Ethnicity")]
        terms = [t for t in m.params.index if t.startswith("Small:")]
        R = np.zeros((len(terms), len(m.params)))
        for i, t in enumerate(terms):
            R[i, list(m.params.index).index(t)] = 1
        w = m.wald_test(R, use_f=True, scalar=True)
        out[out_name] = (float(w.statistic), int(w.df_num), int(w.df_denom), float(w.pvalue))
    return out


def subgroup_effects(models):
    """Implied small-class effect for each subgroup (main effect + interaction)."""
    rows = []
    for out_name in OUTCOMES:
        for char_name, groups in [("Free lunch", ["free"]), ("Gender", ["female"]), ("Ethnicity", ["afam"])]:
            m = models[(out_name, char_name)]
            rows.append({"Outcome": out_name, "Group": f"{char_name}: reference", "Effect (SD)": m.params["Small"]})
            for g in groups:
                term = [t for t in m.params.index if t.startswith("Small:") and f"[T.{g}]" in t][0]
                rows.append({"Outcome": out_name, "Group": f"{char_name}: {g}",
                             "Effect (SD)": m.params["Small"] + m.params[term]})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    data = prepare(pd.read_csv(sys.argv[1]))
    models, table = run(data)
    pd.set_option("display.width", 140)
    print(table.round(3).to_string(index=False))
    print()
    for k, (F, d1, d2, p) in joint_ethnicity_tests(models).items():
        print(f"{k}: joint F-test, all ethnicity interactions = 0: F({d1}, {d2}) = {F:.2f}, p = {p:.3f}")
    print()
    print(subgroup_effects(models).round(3).to_string(index=False))
