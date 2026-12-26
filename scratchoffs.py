#!/usr/bin/env python3
"""Rank NJ Lottery scratch-offs by top-prize odds and return, estimated from prizes remaining."""

import argparse
import sys

from lib.data.scratchoffs import (DEFAULT_SNAPSHOT_DIR, fetch_scratchoffs, load_snapshots,
                                  now_eastern, save_snapshot)
from lib.models.scratchoff_odds import analyze_games, rank, sales_rates, top_prize_claims


def _table(title, rows, rates):
    print(f"\n{title}")
    print(f"{'Game':<36} {'Price':>5} {'Top prize':>21} {'Left':>9} {'Sold':>5} "
          f"{'Launch 1 in':>12} {'Now 1 in':>11} {'Range':>23} {'$ per top':>12} "
          f"{'Return':>6} {'Ends':>10}"
          + (f" {'Sold/day':>9} {'Sells out in':>12}" if rates else ""))
    for r in rows:
        rate = rates.get(r["id"])
        per_day = f"{rate['per_day']:,.0f}" if rate else "-"
        days_left = f"{rate['days_left']:,.0f} days" if rate and rate["days_left"] is not None else "-"
        span = f"{r['odds_best']:,.0f}-{r['odds_worst']:,.0f}"
        value = f"{r['return_per_dollar']:.2f}" if r["return_per_dollar"] is not None else "-"
        print(f"{'#' + r['id'] + ' ' + r['name']:<36} {'$' + format(r['price'], 'g'):>5} "
              f"{r['top_label']:>21} {str(r['top_left']) + '/' + str(r['top_total']):>9} "
              f"{r['sold_share']:>5.0%} {r['launch_odds']:>12,.0f} {r['odds']:>11,.0f} "
              f"{span:>23} {r['cost_per_top']:>12,.0f} {value:>6} {r['ends'] or '-':>10}"
              + (f" {per_day:>9} {days_left:>12}" if rates else ""))


def report(snapshots, min_top_prize=0, price=None, limit=10):
    day, games = snapshots[-1]
    results = analyze_games(games, min_top_prize, price)
    rates = sales_rates(snapshots)
    print(f"NJ scratch-offs on sale, {day}: {len(games)} games, {len(results)} match your filters.")

    if rank(results):
        _table("Best top-prize odds per ticket", rank(results)[:limit], rates)
        _table("Best top-prize odds per dollar", rank(results, "cost_per_top")[:limit], rates)
        _table("Best expected return per dollar, all prizes",
               rank(results, "return_per_dollar")[:limit], rates)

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

    if rates:
        print(f"\nSold/day is averaged over up to {max(r['days'] for r in rates.values())} "
              "day(s) of snapshots;\n'Sells out in' is an upper estimate.")
    print("\nEnds is when the lottery stops distributing the game; '-' means not announced.\n"
          "Tickets sold are estimated from small prizes cashed, which lags real sales.\n"
          "'Left' means unclaimed and excludes claims in progress; a winning ticket may already\n"
          "be sold. The range does not cover either effect. * marks prizes whose\n"
          "cash value is lower than advertised.\n"
          "Return is the estimated prize value per $1 spent, before tax. Below 1.00 loses money.")


def _positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-top-prize", type=float, default=0, metavar="DOLLARS",
                        help="Only games whose advertised top prize is at least this (e.g. 100000)")
    parser.add_argument("--price", type=float, metavar="DOLLARS", help="Only this ticket price")
    parser.add_argument("--limit", type=_positive_int, default=10, help="Rows per table (default 10)")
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
    report(history + [(today, games)], args.min_top_prize, args.price, args.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
