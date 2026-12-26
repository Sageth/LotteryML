#!/usr/bin/env python3
"""Rank NJ Lottery scratch-offs by jackpot chance, return or payout, from prizes remaining."""

import argparse
import math
import sys

from lib.data.scratchoffs import (DEFAULT_SNAPSHOT_DIR, fetch_scratchoffs, load_snapshots,
                                  now_eastern, save_snapshot)
from lib.models.scratchoff_odds import (analyze_games, budget_plan, rank, sales_rates,
                                        top_prize_claims)


# switch: (title, sort key and column, sort key and column with --budget)
ORDERS = {
    "jackpot": ("Best chance of a top prize for the money",
                ("cost_per_top", "$ per top"), ("budget_odds", "Win 1 in")),
    "roi": ("Best average return per dollar, all prizes",
            ("return_per_dollar", "Return"), ("return_per_dollar", "Return")),
    "payout": ("Largest cash top prize",
               ("top_cash", "Cash value"), ("top_cash", "Cash value")),
}


def _table(title, rows, rates):
    print(f"\n{title}")
    print(f"{'Game':<36} {'Price':>5} {'Top prize':>21} {'Cash value':>11} {'Left':>9} {'Sold':>5} "
          f"{'Launch 1 in':>12} {'Now 1 in':>11} {'Range':>23} {'$ per top':>12} "
          f"{'Return':>6} {'Ends':>10}"
          + (f" {'Sold/day':>9} {'Sells out in':>12}" if rates else ""))
    for r in rows:
        rate = rates.get(r["id"])
        per_day = f"{rate['per_day']:,.0f}" if rate else "-"
        days_left = f"{rate['days_left']:,.0f} days" if rate and rate["days_left"] is not None else "-"
        span = f"{r['odds_best']:,.0f}-{r['odds_worst']:,.0f}"
        value = f"{r['return_per_dollar']:.3f}" if r["return_per_dollar"] is not None else "-"
        print(f"{'#' + r['id'] + ' ' + r['name']:<36} {'$' + format(r['price'], 'g'):>5} "
              f"{r['top_label']:>21} {'$' + format(r['top_cash'], ',.0f'):>11} "
              f"{str(r['top_left']) + '/' + str(r['top_total']):>9} "
              f"{r['sold_share']:>5.0%} {r['launch_odds']:>12,.0f} {r['odds']:>11,.0f} "
              f"{span:>23} {r['cost_per_top']:>12,.0f} {value:>6} {r['ends'] or '-':>10}"
              + (f" {per_day:>9} {days_left:>12}" if rates else ""))


def _budget_table(title, plans):
    print(f"\n{title}")
    print(f"{'Game':<36} {'Price':>5} {'Tickets':>7} {'Spend':>7} {'Top prize':>21} "
          f"{'Cash value':>11} {'Left':>9} {'Sold':>5} {'Win 1 in':>11} {'Avg back':>9} "
          f"{'Return':>6} {'Ends':>10}")
    for p in plans:
        print(f"{'#' + p['id'] + ' ' + p['name']:<36} {'$' + format(p['price'], 'g'):>5} "
              f"{p['tickets']:>7,} {'$' + format(p['spent'], ',g'):>7} {p['top_label']:>21} "
              f"{'$' + format(p['top_cash'], ',.0f'):>11} "
              f"{str(p['top_left']) + '/' + str(p['top_total']):>9} {p['sold_share']:>5.0%} "
              f"{p['budget_odds']:>11,.0f} {'$' + format(p['expected_back'], ',.2f'):>9} "
              f"{p['return_per_dollar']:>6.3f} {p['ends'] or '-':>10}")


def report(snapshots, min_top_prize=0, price=None, limit=10, budget=None, order="jackpot"):
    day, games = snapshots[-1]
    results = analyze_games(games, min_top_prize, price)
    rates = sales_rates(snapshots)
    print(f"NJ scratch-offs on sale, {day}: {len(games)} games, {len(results)} match your filters.")

    title, (key, column), (budget_key, budget_column) = ORDERS[order]
    if budget:
        plans = budget_plan(results, budget, budget_key)
        if plans:
            _budget_table(f"{title}, with ${budget:,g} (sorted by {budget_column})", plans[:limit])
        else:
            print(f"\nNo ranked game matching your filters costs ${budget:,g} or less.")
    elif rank(results):
        _table(f"{title} (sorted by {column})", rank(results, key)[:limit], rates)

    late = [r for r in results if r["top_left"] and r["near_sellout"]]
    if late:
        print("\nNEAR SELL-OUT: odds unreliable, not ranked")
        for r in late:
            print(f"  #{r['id']} {r['name']} (${r['price']:g}, top prize {r['top_label']}): "
                  f"{r['top_left']}/{r['top_total']} left, {r['sold_share']:.0%} of small prizes paid"
                  + (f", ends {r['ends']}" if r["ends"] else ""))

    gone = [r for r in results if not r["top_left"]]
    if gone:
        print("\nAVOID: no top prizes left")
        for r in gone:
            print(f"  #{r['id']} {r['name']} (${r['price']:g}, top prize {r['top_label']})"
                  + (f", ends {r['ends']}" if r["ends"] else ""))

    shown = {r["id"] for r in results}
    claims = [c for c in top_prize_claims(snapshots) if c["id"] in shown]
    if claims:
        print("\nTop prizes claimed since tracking began (latest 10)")
        for c in claims[-10:]:
            print(f"  {c['date']}  #{c['id']} {c['name']}: {c['claimed']} x {c['top_label']}, "
                  f"{c['top_left']} left, ~{c['tickets_left']:,.0f} tickets left")

    if rates and not budget:
        print(f"\nSold/day is averaged over up to {max(r['days'] for r in rates.values())} "
              "day(s) of snapshots;\n'Sells out in' is an upper estimate.")
    print("\nEnds is when the lottery stops distributing the game; '-' means not announced.\n"
          "Tickets sold are estimated from small prizes cashed, which lags real sales.\n"
          "'Left' means unclaimed and excludes claims in progress; a winning ticket may already\n"
          "be sold. The odds do not account for either effect. * marks prizes whose\n"
          "cash value is lower than advertised.")
    if budget:
        print("Win 1 in is the odds of at least one top prize from all the tickets together.\n"
              "Avg back is the average prize value for that spend, before tax. It includes rare\n"
              "jackpots, so most people get back less.")
    print("Return is the estimated prize value per $1 spent, before tax. Below 1.00 loses money.")


def _positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def _positive_dollars(value):
    number = float(value)
    if not (math.isfinite(number) and number > 0):
        raise argparse.ArgumentTypeError("must be more than 0")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    order = parser.add_mutually_exclusive_group()
    order.add_argument("--jackpot", dest="order", action="store_const", const="jackpot",
                       default="jackpot",
                       help="Rank by top-prize chance for the money (default)")
    order.add_argument("--roi", dest="order", action="store_const", const="roi",
                       help="Rank by average return per dollar, all prizes")
    order.add_argument("--payout", dest="order", action="store_const", const="payout",
                       help="Rank by cash value of the top prize")
    parser.add_argument("--min-top-prize", type=float, default=0, metavar="DOLLARS",
                        help="Only games whose advertised top prize is at least this (e.g. 100000)")
    parser.add_argument("--price", type=float, metavar="DOLLARS", help="Only this ticket price")
    parser.add_argument("--budget", type=_positive_dollars, metavar="DOLLARS",
                        help="Rank by what this amount buys in whole tickets")
    parser.add_argument("--limit", type=_positive_int, default=10, help="Rows shown (default 10)")
    parser.add_argument("--save", action="store_true",
                        help="Save today's snapshot (use on the one machine that runs daily)")
    parser.add_argument("--snapshot-dir", default=DEFAULT_SNAPSHOT_DIR)
    args = parser.parse_args(argv)

    now = now_eastern()
    try:
        games = fetch_scratchoffs(now)
    except (OSError, ValueError) as e:
        print(f"[ERROR] Could not fetch scratch-off data: {e}", file=sys.stderr)
        return 1

    today = now.date()
    if args.save:
        print(f"[INFO] Saved {save_snapshot(games, today, args.snapshot_dir)}")
    history = [s for s in load_snapshots(args.snapshot_dir) if s[0] < today]
    report(history + [(today, games)], args.min_top_prize, args.price, args.limit, args.budget,
           args.order)
    return 0


if __name__ == "__main__":
    sys.exit(main())
