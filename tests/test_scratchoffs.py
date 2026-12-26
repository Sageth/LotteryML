import json
from datetime import date, datetime
from zoneinfo import ZoneInfo

import pytest

import lib.data.scratchoffs as data
import scratchoffs as cli
from lib.models.scratchoff_odds import (analyze_game, analyze_games, budget_plan, rank,
                                        sales_rates, top_prize_claims)

NOW = datetime(2026, 12, 21, 12, tzinfo=ZoneInfo("America/New_York"))
NOW_MS = int(NOW.timestamp() * 1000)
DAY_MS = 86_400_000


def _api_game(game_id="1", **overrides):
    game = {
        "gameId": game_id, "gameName": f"Game {game_id}", "validationStatus": "ACTIVE",
        "ticketPrice": 1000, "launchDate": NOW_MS - DAY_MS,
        "endDistributionDate": NOW_MS + DAY_MS,
        "disableDate": NOW_MS + DAY_MS, "totalTicketsPrinted": 100_000,
        "prizeTiers": [
            {"prizeAmount": 1000, "prizeDescription": "$10", "winningTickets": 20_000,
             "paidTickets": 10_000, "claimedTickets": 3},
            {"prizeAmount": 50_000_000, "prizeDescription": "$500,000", "winningTickets": 4,
             "paidTickets": 1, "claimedTickets": 2},
        ],
    }
    game.update(overrides)
    return game


def _game(game_id="1", paid=10_000, top_paid=2, price=10.0, label="$500,000", amount=500_000.0):
    return {
        "id": game_id, "name": f"Game {game_id}", "price": price, "printed": 100_000,
        "tiers": [
            {"amount": 10.0, "label": "$10", "winning": 20_000, "paid": paid, "claimed": 0},
            {"amount": amount, "label": label, "winning": 4, "paid": top_paid, "claimed": 0},
        ],
    }


def _patch(monkeypatch, payload):
    monkeypatch.setattr(data, "_http_get_json", lambda url: payload)


# --- fetching ---------------------------------------------------------------

def test_fetch_keeps_only_games_on_sale_and_converts_cents(monkeypatch):
    _patch(monkeypatch, {"games": [
        _api_game("2"), _api_game("1"),
        _api_game("3", validationStatus="DISABLED"),
        _api_game("4", launchDate=NOW_MS + 1),
        _api_game("5", endDistributionDate=NOW_MS),
        _api_game("6", validationStatus="CLOSED", prizeTiers=None),
        _api_game("7", prizeTiers=None),
    ]})
    games = data.fetch_scratchoffs(NOW)
    assert [g["id"] for g in games] == ["1", "2"]
    assert games[0]["price"] == 10
    assert games[0]["tiers"][1]["amount"] == 500_000


@pytest.mark.parametrize("payload", [
    {"games": []}, {}, [], {"games": None}, {"games": [{"gameId": "1"}]},
    {"games": [_api_game()], "nextPageUrl": "/page/2"},
])
def test_fetch_rejects_unusable_feed(monkeypatch, payload):
    _patch(monkeypatch, payload)
    with pytest.raises(ValueError):
        data.fetch_scratchoffs(NOW)


def test_end_date_is_kept_only_when_announced(monkeypatch):
    _patch(monkeypatch, {"games": [_api_game("1"), _api_game("2", disableDate=NOW_MS + 400 * DAY_MS)]})
    assert [g["ends"] for g in data.fetch_scratchoffs(NOW)] == [None, "2026-12-22"]


# --- snapshots --------------------------------------------------------------

def test_snapshot_round_trip_overwrites_same_day_and_ignores_other_files(tmp_path):
    directory = tmp_path / "snaps"
    assert data.load_snapshots(directory) == []
    data.save_snapshot([_game(paid=1)], date(2026, 12, 22), directory)
    data.save_snapshot([_game(paid=2)], date(2026, 12, 21), directory)
    data.save_snapshot([_game(paid=3)], date(2026, 12, 22), directory)
    (directory / "notes.json").write_text("not a snapshot")
    assert data.load_snapshots(directory) == [
        (date(2026, 12, 21), [_game(paid=2)]), (date(2026, 12, 22), [_game(paid=3)])]


# --- odds -------------------------------------------------------------------

def test_odds_from_prizes_remaining():
    r = analyze_game(_game())
    assert r["sold_share"] == 0.5
    assert r["launch_odds"] == 25_000
    assert r["odds"] == 25_000  # half the tickets and half the prizes are gone
    assert r["cost_per_top"] == 250_000
    # (10,000 x $10 + 2 x $500,000) / 50,000 tickets / $10
    assert r["return_per_dollar"] == pytest.approx(2.2)


def test_paid_and_claimed_overlap_uses_the_larger():
    game = _game(top_paid=1)
    game["tiers"][1]["claimed"] = 3
    assert analyze_game(game)["top_left"] == 1


def test_range_reflects_tier_disagreement_and_ignores_small_tiers():
    game = _game()
    game["tiers"] += [
        {"amount": 20.0, "label": "$20", "winning": 20_000, "paid": 12_000, "claimed": 0},
        {"amount": 50.0, "label": "$50", "winning": 10, "paid": 0, "claimed": 0},
    ]
    r = analyze_game(game)
    assert r["odds_best"] == pytest.approx(20_000)
    assert r["odds_worst"] == pytest.approx(25_000)
    assert r["odds_best"] < r["odds"] < r["odds_worst"]


def test_no_top_prizes_left_has_no_odds_and_is_not_ranked():
    r = analyze_game(_game(top_paid=4))
    assert (r["top_left"], r["odds"], r["cost_per_top"]) == (0, None, None)
    assert rank([r]) == []


def test_sold_out_estimate_does_not_divide_by_zero():
    r = analyze_game(_game(paid=20_001))
    assert r["tickets_left"] == 0
    assert r["odds"] == 1
    assert r["return_per_dollar"] is None


def test_game_without_small_prizes_is_skipped():
    game = _game()
    game["tiers"] = game["tiers"][1:]
    assert analyze_game(game) is None
    assert analyze_games([game]) == []


def test_annuity_filter_uses_advertised_prize():
    games = [_game(label="$1,000,000*", amount=595_300.0)]
    assert len(analyze_games(games, min_top_prize=1_000_000)) == 1
    assert analyze_games(games, min_top_prize=1_000_001) == []


def test_price_filter_and_both_rankings():
    results = analyze_games([_game("1", top_paid=0, price=30.0), _game("2", price=5.0)])
    assert [r["id"] for r in rank(results, "odds")] == ["1", "2"]
    assert [r["id"] for r in rank(results)] == ["2", "1"]
    assert [r["id"] for r in analyze_games([_game("1"), _game("2", price=5.0)], price=5)] == ["2"]


def test_return_and_payout_rank_highest_first():
    results = analyze_games([_game("small", top_paid=0, amount=100_000.0),
                             _game("big", top_paid=3), _game("big-likelier", top_paid=2),
                             _game("gone", top_paid=4, amount=1e6)])
    assert [r["id"] for r in rank(results, "return_per_dollar")] == ["big-likelier", "big", "small"]
    # Equal jackpots go to the better chance.
    assert [r["id"] for r in rank(results, "top_cash")] == ["big-likelier", "big", "small"]
    plans = budget_plan(results, 100, "top_cash")
    assert [p["id"] for p in plans] == ["big-likelier", "big", "small"]


def test_near_sellout_boundary_is_flagged_and_not_ranked():
    below, at = analyze_games([_game("1", paid=16_999), _game("2", paid=17_000)])
    assert (below["near_sellout"], at["near_sellout"]) == (False, True)
    assert [r["id"] for r in rank([below, at])] == ["1"]


def test_budget_counts_whole_tickets_only():
    # The $30 game is cheaper per top prize, but $100 buys only 3 of its tickets.
    results = analyze_games([_game("a", price=30.0, top_paid=1), _game("b", price=20.0, top_paid=2),
                             _game("dear", price=200.0), _game("late", paid=18_000)])
    results[0]["odds"], results[0]["cost_per_top"] = 1_380_000, 41_400_000
    results[1]["odds"], results[1]["cost_per_top"] = 2_200_000, 44_000_000
    assert [r["id"] for r in rank(results[:2], "cost_per_top")] == ["a", "b"]
    plans = budget_plan(results, 100)
    assert [(p["id"], p["tickets"], p["spent"]) for p in plans] == [("b", 5, 100), ("a", 3, 90)]
    assert plans[0]["budget_odds"] == pytest.approx(440_000)
    assert plans[1]["expected_back"] == pytest.approx(90 * results[0]["return_per_dollar"])


# --- history ----------------------------------------------------------------

def test_sales_rate_uses_window_then_falls_back_to_oldest():
    snaps = [(date(2026, 12, 1), [_game(paid=0)]),
             (date(2026, 12, 13), [_game(paid=8_000)]),
             (date(2026, 12, 20), [_game(paid=9_000)]),
             (date(2026, 12, 21), [_game(paid=10_000)])]
    rate = sales_rates(snaps)["1"]
    # 2,000 more prizes paid at 5 tickets per prize, over 8 days
    assert rate["days"] == 8
    assert rate["per_day"] == pytest.approx(1_250)
    assert rate["days_left"] == pytest.approx(40)
    assert sales_rates(snaps[2:])["1"]["days"] == 1


def test_days_left_is_withheld_near_sellout():
    rate = sales_rates([(date(2026, 12, 20), [_game(paid=17_000)]),
                        (date(2026, 12, 21), [_game(paid=18_000)])])["1"]
    assert rate["per_day"] == pytest.approx(5_000)
    assert rate["days_left"] is None


def test_sales_rate_without_usable_history():
    today = (date(2026, 12, 21), [_game()])
    assert sales_rates([today]) == {}
    assert sales_rates([(date(2026, 12, 20), [_game("9")]), today]) == {}
    flat = sales_rates([(date(2026, 12, 20), [_game()]), today])["1"]
    assert (flat["per_day"], flat["days_left"]) == (0, None)


def test_top_prize_claims_are_dated():
    events = top_prize_claims([(date(2026, 12, 19), [_game(top_paid=1)]),
                               (date(2026, 12, 20), [_game(top_paid=1)]),
                               (date(2026, 12, 21), [_game(top_paid=3)])])
    assert len(events) == 1
    assert events[0]["date"] == date(2026, 12, 21)
    assert (events[0]["claimed"], events[0]["top_left"]) == (2, 1)
    assert events[0]["tickets_left"] == 50_000


def test_report_lists_near_sellout_separately(capsys):
    cli.report([(date(2026, 12, 21), [{**_game(paid=18_000), "ends": "2026-12-22"}])])
    out = capsys.readouterr().out
    assert "NEAR SELL-OUT" in out and "2/4 left, 90% of small prizes paid, ends 2026-12-22" in out
    assert "sorted by" not in out


def test_default_report_is_one_table_ranked_per_dollar(capsys):
    # Game 1 has better odds per ticket, game 2 per dollar.
    cli.report([(date(2026, 12, 21), [_game("1", top_paid=0, price=30.0), _game("2", price=5.0)])])
    out = capsys.readouterr().out
    assert out.count("sorted by") == 1
    assert out.count("#1 Game 1") == out.count("#2 Game 2") == 1
    assert out.index("#2 Game 2") < out.index("#1 Game 1")


def test_budget_report_is_one_table(capsys):
    snaps = [(date(2026, 12, 20), [_game(paid=9_000)]), (date(2026, 12, 21), [_game()])]
    cli.report(snaps, budget=100)
    out = capsys.readouterr().out
    assert out.count("sorted by") == 1 and "with $100 (sorted by Win 1 in)" in out
    assert "2,500" in out and "$220.00" in out  # 25,000 / 10 tickets; $100 x 2.2
    assert "Sold/day" not in out


def test_budget_below_every_price_says_so(capsys):
    cli.report([(date(2026, 12, 21), [_game()])], budget=5)
    out = capsys.readouterr().out
    assert "costs $5 or less" in out and "sorted by" not in out


# --- command ----------------------------------------------------------------

def test_cli_saves_snapshot_and_reports(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "now_eastern", lambda: NOW)
    data.save_snapshot([_game("1", paid=9_000, top_paid=1), _game("2")],
                       date(2026, 12, 20), tmp_path)
    gone = _api_game("2")
    gone["prizeTiers"][1]["paidTickets"] = 4
    _patch(monkeypatch, {"games": [_api_game("1"), gone]})

    assert cli.main(["--save", "--snapshot-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert len(json.loads((tmp_path / "2026-12-21.json").read_text())) == 2
    assert "AVOID" in out and "#2 Game 2" in out
    assert "5,000" in out  # sold/day
    assert "2026-12-21  #1 Game 1: 1 x $500,000, 2 left" in out


def test_cli_writes_nothing_without_save(tmp_path, monkeypatch, capsys):
    _patch(monkeypatch, {"games": [_api_game(launchDate=0, endDistributionDate=4e12)]})
    assert cli.main(["--snapshot-dir", str(tmp_path)]) == 0
    assert list(tmp_path.iterdir()) == []
    out = capsys.readouterr().out
    assert "Ends" in out and "Sold/day" not in out


@pytest.mark.parametrize("budget", [[], ["--budget", "100"]])
@pytest.mark.parametrize("switch,first", [([], "3"), (["--jackpot"], "3"), (["--roi"], "2"),
                                          (["--payout"], "1")])
def test_cli_switches_choose_the_order(tmp_path, monkeypatch, capsys, switch, first, budget):
    def game(game_id, prize, left):
        g = _api_game(game_id, launchDate=0, endDistributionDate=4e12)
        g["prizeTiers"][1].update(prizeAmount=prize * 100, winningTickets=left, paidTickets=0,
                                  claimedTickets=0)
        return g
    # 1 has the largest jackpot, 2 the best return, 3 the best jackpot chance.
    _patch(monkeypatch, {"games": [game("1", 500_000, 1), game("2", 200_000, 4),
                                   game("3", 1_000, 50)]})
    assert cli.main([*switch, *budget, "--snapshot-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert out.count("sorted by") == 1
    ids = [line.split()[0] for line in out.splitlines() if line.startswith("#")]
    assert len(ids) == 3 and ids[0] == f"#{first}"


def test_cli_rejects_two_orders():
    with pytest.raises(SystemExit):
        cli.main(["--roi", "--payout"])


@pytest.mark.parametrize("value", ["0", "-5", "nan", "inf", "abc"])
def test_cli_rejects_bad_budget(value):
    with pytest.raises(SystemExit):
        cli.main([f"--budget={value}"])


def test_cli_fetch_failure_exits_nonzero_without_snapshot(tmp_path, monkeypatch, capsys):
    def fail(url):
        raise OSError("HTTP Error 403")
    monkeypatch.setattr(data, "_http_get_json", fail)
    assert cli.main(["--save", "--snapshot-dir", str(tmp_path)]) == 1
    assert list(tmp_path.iterdir()) == []
    assert "403" in capsys.readouterr().err
