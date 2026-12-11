# Financial econometrics portfolio

Three applied econometrics projects from my UNSW Econometrics and Finance degree (2026), rewritten as standalone code.

| Project | Methods | Headline |
| --- | --- | --- |
| [Meta factor models](meta-factor-models/) | Fama-French 3/5-factor, momentum, oil factor, HAC errors, AIC/BIC model selection | Five-factor model explains 35% of Meta's daily excess returns vs 29% for CAPM; beta 1.15 |
| [Project STAR: who gains from small classes?](project-star-heterogeneity/) | Randomised experiment, interaction regressions, school fixed effects, joint Wald tests | Small classes help African American students most in reading (0.33 vs 0.15 SD) |
| [Forecasting an ABS export series](abs-export-forecasting/) | ETS, STL decomposition + ARIMA, train/test evaluation, residual diagnostics | STL-ARIMA preferred, but a structural break after 2020 defeats both models |

Python: `pip install -r requirements.txt`. R: `fpp3`, `readabs`, `tidyverse`.

---

## Meta factor models

My section (the APT / multi-factor part) of a four-person Financial Econometrics project on Meta Platforms. It uses daily data from 21 May 2012 to 29 September 2026, 3,606 days in total.

| Factor | Coefficient | z | Reading |
| --- | --- | --- | --- |
| Alpha | 0.0004 | 1.18 | Not significant: the model prices Meta |
| Market (beta) | 1.147 | 31.20 | Amplifies market moves; significantly above 1 (z = 3.99) |
| SMB (size) | -0.137 | -1.98 | Large-cap tilt |
| HML (value) | -0.367 | -5.64 | Behaves like a growth stock |
| RMW (profitability) | 0.112 | 1.28 | Expected sign, not significant |
| CMA (investment) | -0.929 | -7.27 | Strongest tilt: an aggressive investor |

| Model | Adj R2 | BIC |
| --- | --- | --- |
| CAPM | 0.286 | -17,520.6 |
| FF3 | 0.331 | -17,738.8 |
| **FF5 (selected)** | **0.349** | **-17,820.9** |
| FF5 + momentum | 0.348 | -17,812.8 |
| FF5 + oil | 0.348 | -17,812.7 |

**What the numbers say:**
- Momentum and oil add nothing; oil's loading has p = 0.96.
- Oil does move with the stock market, but that link is already captured by the market factor.

**Checks on the chosen model:**
- Multicollinearity is mild: VIFs are 1.1 to 1.9.
- Residuals are fat-tailed (kurtosis 36), which is why the standard errors are HAC.
- Loadings shift a lot after mid-2019. Beta moves from 0.83 to 1.24.

The script downloads Yahoo Finance prices and Kenneth French's factor data, so a re-run will move slightly with data revisions.

## Project STAR: who gains from small classes?

My section (prespecified heterogeneity) of a four-person Econometric Theory and Machine Learning project on the Tennessee STAR class-size experiment. Teammates handled data preparation, average treatment effects, a causal forest and the prediction models, where XGBoost won.

**Method:**
- Eight regressions: one per characteristic (age, free lunch, gender, ethnicity) for each outcome (reading, maths).
- School fixed effects and HC1 robust standard errors.
- Age is centred. Rare ethnic groups are pooled, because all three Hispanic students were in small classes, which makes the full model rank-deficient.

| Outcome | Interaction | Coefficient | p |
| --- | --- | --- | --- |
| Reading | Small x African American | 0.185 | 0.005 |
| Reading | Small x free lunch | 0.114 | 0.063 |
| Maths | Small x female | -0.135 | 0.028 |

**Results:**
- The joint test that all ethnicity interactions are zero rejects for reading (F = 4.03, p = 0.018) but not for maths (p = 0.78).
- Implied small-class gains in reading are 0.33 SD for African American students and 0.15 SD for white students.
- With eight tests, the evidence is suggestive rather than conclusive.

## Forecasting an ABS monthly export series

An individual R project on ABS series A1827876W: monthly exports of special transactions and commodities not classified by kind, from 2010 to 2025. The data comes straight from the ABS through `readabs`.

**How the models were compared:**
- ETS(M,A,M) was fitted against an STL decomposition with an ARIMA(1,0,1) on the seasonally adjusted component.
- Both were trained on data before 2020 and tested on 2020 onwards.
- In-sample fit is almost identical: RMSE 17.50 vs 17.52.

**What happened out of sample:**
- STL-ARIMA wins narrowly on the test set: RMSE 56.05 vs 56.70.
- It also suits a series whose seasonality is weak.
- Both models miss badly after a structural break in the series. This is a useful lesson in how far historical patterns can be trusted.

*Aneeq Mohamed, UNSW Economics (Econometrics and Finance).*
