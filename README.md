# When should a marketing model say “I don’t know”?

**When marketing channels overlap heavily, a simple regression claimed that 4.4% of the budget
shifts it recommended were wrong. The real error was 32.5%.**

![Claimed and actual error of 90% confident budget shifts, for a simple regression and a Bayesian model at four levels of channel overlap](results/charts/hero.png)

- **What the rule achieved.** Each model gets a confidence threshold tuned on separate companies. On
  fresh ones at mild overlap, it cut the regression’s error from 21.6% to 3.4% and the Bayesian
  model’s from 7.6% to 1.1%. At high overlap no threshold could be shown to be safe, so the rule
  says “test first” instead.
- **What it cost.** Caution earns less. At mild overlap the Bayesian model keeps 38% of the possible
  gain, against 65% if it always acted on its best guess.
- **Where it failed.** With hidden demand, the same thresholds let through 24.5% and 19.7% wrong
  moves. With a confident wrong prior, the Bayesian model was wrong 28.3% of the time.
  
**[Open the live app](https://overlap-confidence.streamlit.app)**

**Read more:** [one-page PDF](report/one_page.pdf) · [notebook 1, the data](notebooks/01_data_and_curves.ipynb) · [notebook 2, one company](notebooks/02_two_models_one_company.ipynb) · [notebook 3, the results](notebooks/03_reading_the_results.ipynb) · [run the app](#run-it-yourself)

> **This is synthetic data.** Every company here is simulated. Counting wrong decisions needs the
> right answer, and real sales data never gives it. The error rates describe this simulation, not
> any real business.

## The question

Rep visits, email, webinars, congresses and display ads often run together, around the same
campaign. When everything moves at once, sales data cannot easily say which channel did the work. A
model will still say “move £4k a week from reps to email, 90% confident”.

This project counts how often that advice is wrong, and builds a rule for when a model should refuse
to give it.

## Why confident advice goes wrong

![Weekly spend of one company with independent channels and with channels that move together](results/charts/company_overlap.png)

*From [notebook 1](notebooks/01_data_and_curves.ipynb).*

Overlap does not make a regression lie. Give it the true response curves, and its 90% ROI intervals
simply grow about three times wider. They still contain the truth about 90% of the time.

![The width of an honest 90% ROI interval grows with overlap for all five channels](results/charts/overlap_and_certainty.png)

*From [notebook 1](notebooks/01_data_and_curves.ipynb).*

The damage happens one step later. “90% confident” limits how often a model acts wrongly across all
decisions, including the many where it stays quiet. **It does not limit how often it is wrong when
it acts.** With weak data few real effects reach 90%, so lucky mistakes make up a large share of
those that do. Statisticians call this a sign error (Gelman and Carlin, 2014).

Picking the best-looking of 20 shifts is not the cause either. A shift fixed in advance, before
looking at the data, is wrong at least as often.

## The rule

| Verdict | When |
|---|---|
| **Move** | The chance of a gain reaches the threshold, and the expected gain is at least £1k a week |
| **Test first** | Not a Move, but at least a 1 in 3 chance that the gain is £1k a week or more |
| **Hold** | Everything else |

Here it is for one simulated company at overlap 0.8, with the true gains shown underneath:

![A 5 by 5 grid of verdicts per model, from channel to channel, with the true gain of each shift](results/charts/one_company_truth.png)

*From [notebook 2](notebooks/02_two_models_one_company.ipynb).*

### How much confidence to demand

*To be wrong at most 10% of the time at this overlap, demand this much confidence from this model.*

| | Overlap 0 | Overlap 0.5 | Overlap 0.8 | Overlap 0.95 |
|---|---|---|---|---|
| Simple regression | 95% | 99.5% | never move | never move |
| Bayesian model | 90% | 95% | never move | never move |

On fresh companies these thresholds gave the regression a real error of 11.3% at overlap 0, slightly
over the target, and 3.4% at 0.5. The Bayesian model had 7.2% and 1.1%.

“Never move” means that 300 calibration companies could not show any threshold to be safe. It does
not prove that all of them are dangerous. At overlap 0.8 the Bayesian model was wrong in 1 of 41
calibration moves at a 95% threshold, but 41 moves cannot prove an error below 10%.

![Actual error against how often each model acts, over 12 thresholds, at four overlap levels](results/charts/trade_off.png)

*From [notebook 3](notebooks/03_reading_the_results.ipynb).*

**At high overlap, most of the Bayesian model’s advantage comes from saying “I don’t know”.** At a
90% threshold it is wrong 8.7% of the time and acts in 23% of companies. Loosened until it acts
about as often as the regression, in 71% of companies, it is wrong 24.1% of the time.

## Breaking it on purpose

![Claimed and actual error under normal conditions, hidden demand and a wrong prior](results/charts/stress.png)

*From [notebook 3](notebooks/03_reading_the_results.ipynb).*

- **Hidden demand.** Spend rises when market demand rises, and nobody tells the model. Both models
  act more often than before, claim an error that is no larger, and are wrong far more often. A
  model cannot doubt what it cannot see.
- **A confident wrong prior.** The Bayesian model starts out sure that reps and congresses work and
  digital does not. At overlap 0.5 it then acts in 84% of companies and claims a 0.9% error. At
  overlap 0.8 and a 90% threshold it is wrong 40.6% of the time, worse than the simple regression
  that has no priors at all.

## How far to trust the ROI ranges

![How often each model's 90% ROI interval contains the true ROI, by channel and overlap](results/charts/roi_coverage.png)

*From [notebook 3](notebooks/03_reading_the_results.ipynb).*

The simple regression’s 90% ROI intervals contain the true ROI 82% of the time without overlap and
90% at overlap 0.95, but by then a typical interval is £11 wide per £1 spent and says almost
nothing. The Bayesian intervals contain it 96% to 99% of the time, so they err on the safe side. A
channel’s contribution in a normal week is its ROI times its planned spend, so the same holds for
contribution.

## Predictions, written first

[`predictions.md`](predictions.md) was written before the calibration batch, with a rule for marking
each prediction. [`results/run_log.csv`](results/run_log.csv) shows the order of events, with
fingerprints that would reveal a later edit.

| Prediction | Result |
|---|---|
| The regression's gap grows with overlap | Right |
| The Bayesian model has a smaller gap, but acts less | Right |
| Tuned thresholds keep the actual error near 10% on fresh companies | Right |
| Hidden demand breaks both models, even with tuned thresholds | Right |
| A confident wrong prior breaks the Bayesian model | Right |

One change was made to the plan. The stress tests were meant for overlap 0.8 only. Calibration then
showed that the tuned rule never moves there, so it could not be stress tested. Overlap 0.5 was
added before any test company was made, and the run log records it.

## Method in ten lines

1. Simulate companies with five channels, 156 weeks of data and true returns drawn at random.
2. Set how strongly the channels move together: overlap 0, 0.5, 0.8 or 0.95.
3. Turn spend into sales with carryover, diminishing returns, a season and 6% noise.
4. Fit a simple regression that assumes one curve for every channel.
5. Fit a Bayesian model in [PyMC-Marketing](https://www.pymc-marketing.io/) that learns the curves.
6. Score all 20 ways to move £4k a week from one channel to another.
7. Act on the shift with the largest expected gain among those that reach the threshold.
8. Count how often that shift truly gains nothing, and compare with what the model claimed.
9. Tune the threshold on 300 calibration companies per level, freeze it, then test on 300 fresh
   ones.
10. Repeat with hidden demand and with a confident wrong prior, without re-tuning.

Every setting is in [`src/config.py`](src/config.py). The Bayesian model's starting beliefs
deliberately differ from how the truth is drawn, because a model that shares the simulator's beliefs
would look perfect for free.

## Run it yourself

You need Python 3.12 or newer. Check yours with `python --version`, then open a terminal in this
folder.

```bash
# Mac or Linux
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-model.txt
```

```bat
:: Windows
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-model.txt
```

This was tested on Linux with Python 3.12 and 3.13. Every pinned package also has a ready-made build
for Windows, for Apple Silicon Macs and for Python 3.14, but those were not tested here. Older Intel
Macs are not supported by some of the pinned packages.

**In a few minutes**, from the saved raw results:

```bash
pytest -m "not slow"                  # the tests, about a minute
python -m src.summarise               # rebuild every table
python -m src.charts                  # redraw the charts
python -m src.make_pdf                # rebuild the one-page PDF
jupyter lab                           # open the notebooks, then Run All
streamlit run app/app.py              # the app
python -m src.run_batch --check 5     # re-fit 5 saved companies and compare
```

To put the app online, push this folder to a public GitHub repository and create an app on
[Streamlit Community Cloud](https://share.streamlit.io) with `app/app.py` as its main file. It
installs only `app/requirements.txt`, so it never needs PyMC.

**From nothing**, all 3,700 Bayesian fits:

```bash
python -m src.run_batch --timing      # how long would it take on this computer?
```

<details>
<summary>The full list of commands</summary>

Delete the files in `results/raw/` first, then run these in order. Every batch saves after each fit,
so you can stop with Ctrl+C and run the same command again. On two processor cores it took about six
and a half hours. More cores make it proportionally faster.

```bash
python -m src.pilot
python -m src.run_batch --batch control --workers 4
python -m src.run_batch --batch calibration --workers 4
python -m src.tune
python -m src.run_batch --batch test --workers 4
python -m src.run_batch --batch hidden_demand --workers 4
python -m src.run_batch --batch wrong_prior --workers 4
python -m src.summarise
```

</details>

**Will you get the same numbers?** Every table and chart built from the saved results comes out the
same. The Bayesian fits use fixed random seeds, but they are sampled, so another processor gives
slightly different draws. To measure how much that matters, all 300 test fits at overlap 0.8 were
repeated with a different processor setting. The claimed chances moved by about 0.01, the
recommendation stayed the same in 296 of 300 companies, and the Bayesian error came out at 8.6%
instead of 8.7%. `python -m src.run_batch --check 5` runs the same comparison on your computer.

## What is in the folder

| Path | What it holds |
|---|---|
| `src/` | All the code. `config.py` holds every setting, and each file starts by saying what it does |
| `notebooks/` | Three notebooks, already run |
| `results/raw/` | One row per shift, company and model |
| `results/summary/` | The small tables behind every chart and number |
| `results/charts/` | The figures the notebooks draw, plus three checks of the model on an easy company |
| `results/run_log.csv` | What ran and when, with fingerprints of the predictions and thresholds |
| `app/` | The Streamlit app. It reads `results/summary` and never fits a model |
| `report/one_page.pdf` | The one-page summary |
| `tests/` | 63 tests, including checks against PyMC-Marketing's own functions |
| `predictions.md` | What was expected, written before the calibration batch |

## Limits

- **The data is synthetic.** Every setting is an assumption, and none is an estimate from real data.
- **The Bayesian model is given the right curve shapes.** Real curves are unknown, so real errors
  are probably higher.
- **Refusing does not fix hidden demand or a wrong prior.** The model does not know what it cannot
  see.
- **The thresholds were tuned where the truth is known.** On real data they are only as good as the
  match between the simulation and the company.
- **Only one fixed shift is judged:** £4k a week between two channels, not a full budget plan.
- **“Test first” is not selective.** At high overlap it marks about half of all shifts. Ranking them
  is the next step.
- **The market is simple.** One brand and one country, weekly national data, no competitors, no
  price changes, no channel that helps another, and an effect that reaches sales directly. Spend on
  congresses is uneven but never zero, which is kinder than real life.

## What comes next

Feed the results of “Test first” experiments back into the model, which PyMC-Marketing supports
through `add_lift_test_measurements`, and count how many experiments it takes to turn “I don’t know”
into a safe Move.

## Papers

The ideas are known. This project combines them to count wrong decisions and to test a rule that can
refuse.

- Chan and Perry (2017), [Challenges and Opportunities in Media Mix
  Modeling](https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/2d0395bc7d4d13ddedef54d744ba7748e8ba8dd1.pdf).
  Names correlated channels, short data and hidden demand as core problems.
- Smith and Winkler (2006), [The Optimizer’s
  Curse](https://fds.duke.edu/db/aas/stat/faculty/bob.winkler/publications/278471). Why the
  best-looking option tends to disappoint.
- Gelman and Carlin (2014), [Beyond Power
  Calculations](https://sites.stat.columbia.edu/gelman/research/published/PPS551642_REV2.pdf). Sign
  errors among results that pass a bar.
- Jin and others (2017), [Bayesian Methods for Media Mix Modeling with Carryover and Shape
  Effects](https://research.google/pubs/bayesian-methods-for-media-mix-modeling-with-carryover-and-shape-effects/).
  The model structure, and how priors weigh on short data.
- Geifman and El-Yaniv (2017), [Selective Classification for Deep Neural
  Networks](https://arxiv.org/abs/1705.08500). Pick a target error, then let the model refuse until
  it meets it.
- Zhang and others (2024), [Media Mix Model Calibration With Bayesian
  Priors](https://research.google/pubs/media-mix-model-calibration-with-bayesian-priors/). Priors on
  return on spend.

Three recent preprints are close to this work. The first two score how well the returns themselves
are estimated, and the third studies what a model learns when budgets follow its advice:

- Quintero and Lesaffre (2026), [Spending patterns, panel size, and ROI recovery in Bayesian
  marketing mix models](https://arxiv.org/abs/2612.22312)
- Chen and Lim (2026), [When Predictive Fit Misleads](https://arxiv.org/abs/2611.06111)
- Orduz and De Rosa (2026), [Earning and Learning in Marketing Mix
  Models](https://arxiv.org/abs/2612.13736)

