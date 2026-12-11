"""
Which risk factors price Meta Platforms (META)? CAPM vs Fama-French
three- and five-factor models, plus momentum and oil, on daily data.

My section (APT / multi-factor models) of a four-person group project in
Financial Econometrics (UNSW, 2026). Rewritten here as a standalone script.

Data (downloaded at run time):
  - META and CL=F (WTI crude futures) daily prices from Yahoo Finance (yfinance)
  - Fama-French 5 factors (2x3) and momentum, daily, from Kenneth French's
    data library

Method:
  - Daily excess return of META on each factor set, OLS with Newey-West (HAC)
    standard errors, 5 lags
  - Compare CAPM, FF3, FF5, FF5+MOM, FF5+OIL, FF5+MOM+OIL on one common sample
    using adjusted R2, AIC and BIC
  - Diagnostics on the chosen model: VIFs, Jarque-Bera, White, Breusch-Godfrey

Usage:  python meta_factor_models.py [start] [end]
        defaults: 2012-05-21 to 2026-09-29
"""
import io
import sys
import zipfile
import urllib.request

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_white, acorr_breusch_godfrey
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import jarque_bera

HAC_LAGS = 5
FF3 = ["Mkt_RF", "SMB", "HML"]
FF5 = FF3 + ["RMW", "CMA"]
FF_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"


# ----------------------------------------------------------------- data
def _french_daily(name: str) -> pd.DataFrame:
    """Read a daily CSV from Kenneth French's library (values in percent)."""
    raw = urllib.request.urlopen(FF_URL + name).read()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        text = z.read(z.namelist()[0]).decode("latin-1")
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip()[:8].isdigit()) - 1
    body = []
    for l in lines[start:]:
        if l.strip() == "" and body:
            break
        body.append(l)
    df = pd.read_csv(io.StringIO("\n".join(body)), index_col=0)
    df.index = pd.to_datetime(df.index.astype(str).str.strip(), format="%Y%m%d")
    df.columns = [c.strip().replace("-", "_") for c in df.columns]
    return df / 100.0


def load_data(start="2012-05-21", end="2026-09-29") -> pd.DataFrame:
    import yfinance as yf

    px = yf.download(["META", "CL=F"], start=start, end=pd.Timestamp(end) + pd.Timedelta(days=1),
                     auto_adjust=True, progress=False)["Close"]
    ff = _french_daily("F-F_Research_Data_5_Factors_2x3_daily_CSV.zip")
    mom = _french_daily("F-F_Momentum_Factor_daily_CSV.zip")
    mom.columns = ["MOM"]

    meta_ret = px["META"].pct_change()
    oil = px["CL=F"]
    # WTI traded below zero on 20-21 April 2020; percentage changes are meaningless there
    oil = oil.where(oil > 0)
    oil_ret = oil.pct_change(fill_method=None)
    oil_ret.loc["2020-04-20":"2020-04-22"] = np.nan

    df = pd.concat([meta_ret.rename("META"), oil_ret.rename("OIL"), ff, mom], axis=1, join="inner")
    df["EXRET"] = df["META"] - df["RF"]
    return df.loc[start:end].dropna()


# ------------------------------------------------------------- analysis
def fit(df: pd.DataFrame, factors):
    X = sm.add_constant(df[factors])
    return sm.OLS(df["EXRET"], X).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})


def compare_models(df: pd.DataFrame) -> pd.DataFrame:
    sets = {
        "CAPM": ["Mkt_RF"], "FF3": FF3, "FF5": FF5,
        "FF5+MOM": FF5 + ["MOM"], "FF5+OIL": FF5 + ["OIL"], "FF5+MOM+OIL": FF5 + ["MOM", "OIL"],
    }
    rows = []
    for name, f in sets.items():
        m = fit(df, f)
        rows.append({"Model": name, "Adj R2": m.rsquared_adj, "AIC": m.aic, "BIC": m.bic, "n": int(m.nobs)})
    return pd.DataFrame(rows).set_index("Model")


def diagnostics(df: pd.DataFrame, factors) -> dict:
    X = sm.add_constant(df[factors])
    plain = sm.OLS(df["EXRET"], X).fit()
    jb_p = jarque_bera(plain.resid)[1]
    white_p = het_white(plain.resid, X)[1]
    bg_p = acorr_breusch_godfrey(plain, nlags=HAC_LAGS, result_object=False)[1]
    vifs = {c: variance_inflation_factor(X.values, i) for i, c in enumerate(X.columns) if c != "const"}
    return {"Jarque-Bera p": float(jb_p), "White p": float(white_p), "Breusch-Godfrey p": float(bg_p),
            "kurtosis": float(pd.Series(plain.resid).kurt() + 3), "VIF": {k: round(float(v), 2) for k, v in vifs.items()}}


def main(df: pd.DataFrame):
    m5 = fit(df, FF5)
    print("Five-factor model, HAC(5) standard errors")
    print(pd.DataFrame({"coef": m5.params, "z": m5.tvalues, "p": m5.pvalues}).round(4))
    print(f"n = {int(m5.nobs)}, R2 = {m5.rsquared:.3f}, adj R2 = {m5.rsquared_adj:.3f}, "
          f"F = {m5.fvalue:.1f}, annualised alpha = {m5.params['const'] * 252:.1%}")
    beta_z = (m5.params["Mkt_RF"] - 1) / m5.bse["Mkt_RF"]
    print(f"Test beta = 1: z = {beta_z:.2f}\n")

    comp = compare_models(df)
    print(comp.round(4))
    best = comp["BIC"].idxmin()
    print(f"\nBest model on BIC: {best}\n")
    print("Diagnostics on FF5:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in diagnostics(df, FF5).items()})


if __name__ == "__main__":
    args = sys.argv[1:]
    main(load_data(*args) if args else load_data())
