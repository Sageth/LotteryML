![Tests](https://img.shields.io/badge/tests-passing-brightgreen)
![Coverage](https://img.shields.io/badge/coverage-93%25-brightgreen)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL%20v3-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)

# Machine Learning Lottery

## Purpose
This project explores statistical modeling, entropy analysis, and feature engineering on lottery draw data.  
It’s a sandbox for experimentation — not a system for beating randomness.  
If you win anything, consider it luck, not a guarantee.

---

# Setup

## 1. Create your virtual environment
uv is recommended (it installs the Python version pinned in `.python-version` for you):

```shell
uv sync
```

## 2. Create a `.env` file in the project root
```dotenv
GITHUB_TOKEN=<your github PAT>
GITHUB_REPO_PATH=<local path where you cloned the repository>
GITHUB_REMOTE_REPO=LotteryML
GITHUB_OWNER=<your github username>

# Optional: only needed if you use --automerge or automated commits
GIT_SIGNING_KEY=<your github signing key>
GIT_SIGN_COMMITS=true
```
The .env file is automatically loaded by lottery.py.

## 3. How to run
```shell
python lottery.py <GAMEDIRECTORY>
```
Example:
```shell
python lottery.py NJ_Pick6
```

### Force Retraining
```shell
python lottery.py NJ_Cash4Life --force-retrain
```

### Dry run (no export)
```shell
python lottery.py NJ_Cash5 --dry-run
```

### Test mode (disable filtered checks)
```shell
python lottery.py Powerball --test-mode
```

### Accuracy evaluation (overall)
```shell
python lottery.py NJ_Cash4Life --accuracy
```

### Regime-aware accuracy evaluation
```shell
python lottery.py MegaMillions --accuracy-regimes
```

### Generate predictions and auto-commit to github
```shell
python lottery.py NJ_Cash4Life --force-retrain --automerge
```

### Fetch the latest winning numbers automatically
```shell
python lottery.py NJ_Pick6 --update-data
```
Appends draws newer than the source CSV's last row from the NJ Lottery public API (covers all games, including multi-state ones).

### Predict multiple upcoming draw dates
```shell
python lottery.py Powerball --draws 3
```
Writes one prediction file per scheduled draw date (per the game's `draw_days` config), so live accuracy scoring matches each file to its actual draw.

## Scratch-off odds
```shell
python scratchoffs.py                          # every game on sale
python scratchoffs.py --min-top-prize 100000   # only top prizes of $100,000 or more
python scratchoffs.py --price 5 --limit 20     # only $5 tickets, 20 rows per table
python scratchoffs.py --budget 100             # what $100 buys in each game
python scratchoffs.py --save                   # also save today's snapshot
```
Ranks NJ scratch-offs on sale three ways: top-prize odds per ticket, top-prize odds per dollar, and expected return per dollar across all prizes. It also flags games with no top prizes left. Games with 85% or more of their small prizes paid may already be sold out, so they are listed separately instead of ranked.

| Option | Default | Description |
|---|---|---|
| `--min-top-prize DOLLARS` | 0 | Only games whose advertised top prize is at least this |
| `--price DOLLARS` | all | Only this ticket price |
| `--budget DOLLARS` | off | Replace the three tables with one: what this amount buys in each game |
| `--limit N` | 10 | Rows per table |
| `--save` | off | Write today's snapshot |
| `--snapshot-dir DIR` | `NJ_Scratchoffs/snapshots` | Where snapshots are read and written |

### Example output
From `python scratchoffs.py --min-top-prize 100000 --limit 3`:
```text
NJ scratch-offs on sale, 2026-12-26: 57 games, 42 match your filters.

Most likely to win a top prize with one ticket (sorted by Now 1 in)
Game                                 Price             Top prize      Left  Sold  Launch 1 in    Now 1 in                   Range    $ per top Return       Ends
#1996 $250,000 Crossword               $10              $250,000       2/6   73%      611,365     500,618         476,880-527,976    5,006,177   0.71          -
#1972 Cash Fever                       $10              $500,000       2/3   71%    1,235,560     535,694         513,891-542,487    5,356,938   0.78          -
#2014 Crossword Xtreme                 $30              $600,000       3/3    9%      616,640     560,162         559,224-560,397   16,804,855   0.76          -

Best top-prize chance for the money (sorted by $ per top)
Game                                 Price             Top prize      Left  Sold  Launch 1 in    Now 1 in                   Range    $ per top Return       Ends
#2004 Holiday Dough                     $5              $200,000       3/3   55%    1,327,380     594,833         550,440-612,143    2,974,166   0.73          -
#1973 Jersey Dog                        $5              $200,000       2/3   72%    1,605,320     683,446         609,374-695,075    3,417,229   0.72          -
#1969 LOTERIA Grande                    $5              $100,000       3/3   48%    1,564,940     807,650         785,603-818,847    4,038,252   0.69          -

Most money back on average, all prizes (sorted by Return, not top-prize odds)
Game                                 Price             Top prize      Left  Sold  Launch 1 in    Now 1 in                   Range    $ per top Return       Ends
#1962 Jersey Riches                    $30           $3,000,000*       2/3   58%    2,195,347   1,380,893     1,376,674-1,386,202   41,426,804   0.78          -
#1972 Cash Fever                       $10              $500,000       2/3   71%    1,235,560     535,694         513,891-542,487    5,356,938   0.78          -
#2001 $1,000,000 Payday                $30           $1,000,000*       8/9   17%    1,029,858     958,986         957,903-959,961   28,769,582   0.76          -

Hidden by --min-top-prize, but with better top-prize odds: #1911 $50,000 Jumbo Bucks ($10, top prize $50,000), 1 in 140,277 per ticket

NEAR SELL-OUT: odds unreliable, not ranked
  #1938 $1,000,000 Spectacular ($10, top prize $1,000,000*): 1/4 left, 88% of small prizes paid
  #1990 Ruby 7's ($10, top prize $500,000): 1/3 left, 86% of small prizes paid

AVOID: no top prizes left
  #1976 Crossword Bonanza ($20, top prize $400,000)

Ends is when the lottery stops distributing the game; '-' means not announced.
Tickets sold are estimated from small prizes cashed, which lags real sales.
'Left' means unclaimed and excludes claims in progress; a winning ticket may already
be sold. The odds do not account for either effect. * marks prizes whose
cash value is lower than advertised.
Return is the estimated prize value per $1 spent, before tax. Below 1.00 loses money.
```
`Now 1 in` is the estimated odds of a top prize per ticket, `Range` is how much the small-prize tiers disagree, and `$ per top` is the ticket spend per remaining top prize. `Return` is the estimated value of all remaining prizes per $1 spent, including rare jackpots, so a typical ticket returns less. `Ends` is when the lottery stops distributing the game, or `-` if that isn't announced. With saved snapshots from an earlier day, two more columns appear: estimated tickets `Sold/day` and `Sells out in`.

The lottery publishes tickets printed but not tickets sold. Sales are estimated from the share of prizes of $100 or less already paid, which lags real sales. "Left" means unclaimed, so a winning ticket may already be sold. Every game still returns less than it costs on average.

### Spending a set amount
`--budget` shows one table, sorted by the chance of at least one top prize from all the tickets that amount buys. From `python scratchoffs.py --min-top-prize 500000 --budget 100 --limit 3`:
```text
NJ scratch-offs on sale, 2026-12-26: 57 games, 22 match your filters.

Most likely to win a top prize with $100 (sorted by Win 1 in)
Game                                 Price Tickets   Spend             Top prize  Cash value      Left  Sold    Win 1 in  Avg back       Ends
#1972 Cash Fever                       $10      10    $100              $500,000    $500,000       2/3   71%      53,569    $77.56          -
#1929 $500,000 Lion's Share            $10      10    $100              $500,000    $500,000       1/3   73%     100,615    $66.45          -
#1971 AC Night$                        $10      10    $100              $500,000    $500,000       1/3   73%     100,739    $70.82          -

Hidden by --min-top-prize, but with better top-prize odds: #1996 $250,000 Crossword ($10, top prize $250,000), 1 in 50,062 for $100
```
Only whole tickets count, so `Spend` can be less than the budget. `Avg back` is the average prize value for that spend, including rare jackpots, so most people get back less. If `--min-top-prize` hides a game with better odds whose top prize is at least half the minimum, the report names it.

### Daily tracking (optional)
You don't need this to choose a ticket; it only adds sales history.

Every run makes one live call for current totals. The feed has no history, so sales speed and top-prize claim dates come from the snapshots that `--save` writes to `NJ_Scratchoffs/snapshots/YYYY-MM-DD.json`. Running it again the same day replaces that day's file; a missed day can't be recovered.

To collect them daily, add this to `lottery-cron.sh` before the loop that runs the games (`lottery-cron-example.sh` already has it):
```shell
"${UV_RUN[@]}" "$GIT_DIR/scratchoffs.py" --save --min-top-prize 100000
```
The filters only change the report; the snapshot always holds every game on sale. `scratchoffs.py` does not commit anything itself: the next game run with `--automerge` commits the snapshot. Use `--save` on one machine only, so two machines never create the same file.

## Configuration
Each game has a config.json in its directory.
These configs are clean, minimal, and JSON‑native.

Required fields
## Required fields

| Field                 | Description                               |
|-----------------------|-------------------------------------------|
| ball_game_range_high  | Highest number in the main draw           |
| ball_game_range_low   | Lowest number in the main draw            |
| game_balls            | List of ball positions (e.g., [1,2,3,4,5]) |
| game_balls_extra_high | Highest extra-ball number                 |
| game_balls_extra_low  | Lowest extra-ball number                  |
| game_extra_col        | Column name in the dataset                |
| game_extra_name       | Name of the extra ball (PowerBall, MegaBall, CashBall) |
| game_has_extra        | Whether the game has a bonus ball         |
| mean_allowance        | Allowed deviation from mean of sums       |
| mode_allowance        | Allowed deviation from mode of sums       |
| model_save_path       | Directory for saved models                |
| no_duplicates         | Whether main balls must be unique         |
| train_ratio           | Train/test split ratio                    |

## Optional fields

| Field                    | Default        | Description                                                                 |
|--------------------------|----------------|-----------------------------------------------------------------------------|
| accuracy_allowance       | 0.0            | Min model accuracy delta vs. baseline to accept a retrained model           |
| calibration_ratio        | 0.15           | Fraction of training data held out for post-hoc temperature calibration     |
| entropy_high_threshold   | auto (p66)     | Entropy value above which regime=2 (high); auto-computed if omitted         |
| entropy_low_threshold    | auto (p33)     | Entropy value below which regime=0 (low); auto-computed if omitted          |
| entropy_windows          | [10, 25, 50]   | Window sizes for multi-scale Shannon entropy features                       |
| freq_decay               | 0.97           | Exponential decay factor for recency-weighted frequency features            |
| include_extra_in_sum     | false          | Whether extra ball contributes to the sum filter                            |
| input_sample_window      | 10             | Number of recent rows used to build the inference input vector              |
| lag_window               | 5              | Number of prior draws included as lag features                              |
| max_prediction_retries   | 20             | Max retries per prediction run before skipping                              |
| min_confidence           | 0.01           | Minimum per-ball confidence threshold to accept a prediction                |
| no_duplicates            | true           | Whether to reject predictions containing duplicate ball values              |
| prediction_smoothing     | 0.3            | Uniform mixture weight α: `p = (1-α)*model + α*uniform` (prevents mode collapse) |
| regime_temperatures      | {0:0.8,1:1.2,2:1.6} | Sampling temperature per entropy regime (higher = more diverse)      |
| test_prediction_runs     | 10             | Number of prediction runs generated per date                                |
| draw_days                | all days       | Weekday names the game draws on, e.g. `["Monday", "Thursday", "Saturday"]`  |
| fetch_game_name          | (none)         | Game name in the NJ Lottery API (e.g. `"Pick 6"`); required for `--update-data` |

---

## Adding new features (conventions)

When adding a feature section to `lib/data/features.py`:

1. **Add columns to the `new_cols` dict — never assign to `data[...]` directly.**
   All engineered columns are attached in a single `pd.concat` at the end of
   `engineer_features`. Per-column inserts fragment the DataFrame (pandas
   `PerformanceWarning`) and slow everything downstream. The dict's insertion
   order defines the feature order models are trained on.
2. **Features must be leak-free.** Row *i* may only be computed from rows
   0..*i−1* — use `shift(1)`, cumulative sums shifted by one, or online state
   updated *after* reading. Anything that peeks at the current or future rows
   inflates accuracy without real predictive power.
3. **Saved models retrain automatically** when the feature set changes
   (`build_models` validates each loaded model's feature signature at load
   time), so feature PRs don't require a manual `--force-retrain` on other
   machines — though a one-time `--force-retrain` is still useful so the
   per-ball models pick up the new features immediately.

---

## License

LotteryML is licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**.

You are free to:

✅ Use this code for personal and commercial purposes  
✅ Modify the code  
✅ Distribute copies  

However:

❗ If you modify and run this code as part of a **public service** (API, web app, hosted platform), you must also release the source code of your modifications under AGPL-3.0.

See [LICENSE.md](LICENSE) for full terms.

This license was chosen to encourage open collaboration and ensure that improvements remain available to the community.

---
## Disclaimer
There is no guarantee that you will win anything and this code is a personal learning experiment. You may lose real 
money using this script to play the lottery. There is no warranty and the code is provided AS-IS. Play at your own risk,
discretion, and cost. If this works and you win, consider yourself extremely lucky.

LotteryML is an open exploration of statistical modeling for inherently random games.**

The lottery is not solvable — the purpose is to explore statistical edges, entropy reduction, and better feature engineering.

Gambling problem? Call 1-800-GAMBLER (https://www.1800gambler.net/)