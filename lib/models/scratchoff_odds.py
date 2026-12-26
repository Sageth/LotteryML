# lib/models/scratchoff_odds.py
#
# Estimate current top-prize odds for scratch-offs from prizes remaining.
#
# Tickets sold are not published. Small prizes are spread through the print run
# and cashed steadily, so the share of them already paid approximates the share
# of tickets sold. This runs LOW: tickets are cashed after they are bought and
# some never are. "Left" likewise means unclaimed, not unsold: a winner may
# already be in someone's drawer, which matters most late in a game's run.
# Neither effect is in the low/high range, which only reflects disagreement
# between prize tiers.

import re

LOW_TIER_MAX = 100      # dollars; prizes up to this size are the sales proxy
MIN_TIER_WINNERS = 2000  # tiers smaller than this are too noisy for the range
SALES_WINDOW_DAYS = 7
# Paid share never reaches 100% because some small prizes are never cashed: games
# past their distribution date on 2026-12-21 mostly sat between 0.70 and 0.96
# (earlier $250,000 Crossword editions: 0.83 and 0.85). Past this point a game may
# already be sold out, so "tickets left" and any odds built on it are unreliable.
NEAR_SELLOUT_SHARE = 0.85
HIGHEST_FIRST = {"return_per_dollar", "top_cash"}  # every other sort key is lowest first


def _left(tier):
    # paid and claimed overlap, so take the larger rather than the sum.
    return max(0, tier["winning"] - max(tier["paid"], tier["claimed"]))


def _advertised(tier):
    """Headline prize in dollars; annuities report a lower cash amount."""
    match = re.search(r"\$([\d,]+)", tier["label"] or "")
    headline = float(match.group(1).replace(",", "")) if match else 0.0
    return max(headline, tier["amount"])


def analyze_game(game):
    """Return the odds summary for one game, or None if sales can't be estimated."""
    tiers = game["tiers"]
    low = [t for t in tiers if t["amount"] <= LOW_TIER_MAX and t["winning"] > 0]
    if not low:
        return None
    sold = min(1.0, sum(t["paid"] for t in low) / sum(t["winning"] for t in low))
    shares = [min(1.0, t["paid"] / t["winning"]) for t in low
              if t["winning"] >= MIN_TIER_WINNERS] or [sold]

    top_amount = max(t["amount"] for t in tiers)
    top_tiers = [t for t in tiers if t["amount"] == top_amount]
    top_total = sum(t["winning"] for t in top_tiers)
    top_left = sum(_left(t) for t in top_tiers)
    printed, price = game["printed"], game["price"]
    remaining = printed * (1 - sold)

    def one_in(share):
        # Odds can't be better than one prize per ticket.
        return max(1.0, printed * (1 - share) / top_left) if top_left else None

    odds = one_in(sold)
    return {
        "id": game["id"],
        "name": game["name"],
        "price": price,
        "ends": game.get("ends"),
        "top_label": top_tiers[0]["label"],
        "top_value": max(_advertised(t) for t in top_tiers),
        "top_cash": top_amount,
        "top_left": top_left,
        "top_total": top_total,
        "sold_share": sold,
        "near_sellout": sold >= NEAR_SELLOUT_SHARE,
        "tickets_sold": printed * sold,
        "tickets_left": remaining,
        "launch_odds": printed / top_total if top_total else None,
        "odds": odds,
        "odds_best": one_in(max(shares + [sold])),
        "odds_worst": one_in(min(shares + [sold])),
        "cost_per_top": odds * price if odds else None,
        "return_per_dollar": (sum(t["amount"] * _left(t) for t in tiers) / remaining / price
                              if remaining > 0 else None),
    }


def analyze_games(games, min_top_prize=0, price=None):
    results = (analyze_game(g) for g in games)
    return [r for r in results if r and r["top_value"] >= min_top_prize
            and (price is None or r["price"] == price)]


def _best_first(rows, by):
    # Ties, such as equal jackpots, go to the better top-prize chance per dollar.
    return sorted(rows, key=lambda r: (-r[by] if by in HIGHEST_FIRST else r[by],
                                       r["cost_per_top"]))


def rank(results, by="cost_per_top"):
    """
    Best first. `by` is "cost_per_top" (top-prize chance per dollar),
    "return_per_dollar" (all prizes) or "top_cash" (largest cash top prize).
    Leaves out games with no top prize left, and games near sell-out, whose
    odds would look best for being wrong.
    """
    return _best_first((r for r in results if r["top_left"] and not r["near_sellout"]), by)


def budget_plan(results, budget, by="budget_odds"):
    """
    What `budget` dollars buys in each ranked game, best first. `by` is
    "budget_odds" (a top prize from all the tickets) or any key rank() takes.
    Only whole tickets count, so the order can differ from "cost_per_top".
    """
    plans = []
    for r in rank(results):
        tickets = int(budget // r["price"])
        if tickets:
            spent = tickets * r["price"]
            plans.append({**r, "tickets": tickets, "spent": spent,
                          "budget_odds": max(1.0, r["odds"] / tickets),
                          "expected_back": spent * r["return_per_dollar"]})
    return _best_first(plans, by)


def sales_rates(snapshots, window=SALES_WINDOW_DAYS):
    """
    Estimated tickets sold per day for each game in the newest snapshot, as
    {id: {"per_day", "days", "days_left"}}.

    Uses the newest snapshot at least `window` days old, else the oldest one
    available. Daily changes track cashing rather than sales, so short spans
    are noisy; callers should show `days`. `days_left` is an upper estimate,
    because the paid share stops short of 100%; it is None near sell-out.
    """
    if len(snapshots) < 2:
        return {}
    latest_day, latest = snapshots[-1]
    rates = {}
    for game in latest:
        history = [(day, g) for day, games in snapshots[:-1] for g in games
                   if g["id"] == game["id"]]
        if not history:
            continue
        old_enough = [h for h in history if (latest_day - h[0]).days >= window]
        then_day, then_game = old_enough[-1] if old_enough else history[0]
        now, then = analyze_game(game), analyze_game(then_game)
        if not now or not then:
            continue
        days = (latest_day - then_day).days
        per_day = max(0.0, now["tickets_sold"] - then["tickets_sold"]) / days
        rates[game["id"]] = {
            "per_day": per_day,
            "days": days,
            "days_left": (now["tickets_left"] / per_day
                          if per_day and not now["near_sellout"] else None),
        }
    return rates


def top_prize_claims(snapshots):
    """
    Top prizes claimed between snapshots, oldest first. `date` is the snapshot
    that first shows the claim; `tickets_left` is the estimate on that date.
    """
    events, previous = [], {}
    for day, games in snapshots:
        for game in games:
            now = analyze_game(game)
            if not now:
                continue
            before = previous.get(game["id"])
            if before and now["top_left"] < before["top_left"]:
                events.append({
                    "date": day, "id": now["id"], "name": now["name"],
                    "top_label": now["top_label"],
                    "claimed": before["top_left"] - now["top_left"],
                    "top_left": now["top_left"],
                    "tickets_left": now["tickets_left"],
                })
            previous[game["id"]] = now
    return events
