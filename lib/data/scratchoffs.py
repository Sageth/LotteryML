# lib/data/scratchoffs.py
#
# Fetch NJ Lottery scratch-off (instant game) prize data and keep one dated
# snapshot per day.
#
# The endpoint is undocumented. It reports tickets *printed* and, per prize
# tier, winning / paid / claimed counts. It does NOT report tickets sold or
# remaining; lib/models/scratchoff_odds.py estimates those. It only ever shows
# current totals, so day-over-day history exists only in our snapshots.
#
# Amounts in the feed are in cents. Annuity prizes (descriptions ending "*" or
# "A MONTH/LIF") carry an amount below the advertised figure.

import json
import os
import re
import urllib.request
from datetime import date, datetime
from zoneinfo import ZoneInfo

# The API answers 403 without the size parameter.
SCRATCHOFF_API_URL = "https://www.njlottery.com/api/v1/instant-games/games/?size=1000"
DEFAULT_SNAPSHOT_DIR = os.path.join("NJ_Scratchoffs", "snapshots")
_HEADERS = {"User-Agent": "scratchoff-odds/1.0", "Accept": "application/json"}
_REQUEST_TIMEOUT = 30
_SNAPSHOT_NAME = re.compile(r"^\d{4}-\d{2}-\d{2}\.json$")
_EASTERN = ZoneInfo("America/New_York")


def _http_get_json(url):
    request = urllib.request.Request(url, headers=_HEADERS)
    with urllib.request.urlopen(request, timeout=_REQUEST_TIMEOUT) as resp:
        return json.loads(resp.read().decode("utf-8"))


def now_eastern():
    return datetime.now(_EASTERN)


def _is_on_sale(game, now_ms):
    """Active, launched, and still inside the lottery's distribution window."""
    return (game["validationStatus"] == "ACTIVE"
            and game["launchDate"] <= now_ms < game["endDistributionDate"]
            and bool(game["prizeTiers"])
            and game["totalTicketsPrinted"] > 0)


def _end_date(game):
    """
    The announced end of distribution as YYYY-MM-DD, or None if not announced.

    Until an end is announced the feed holds a placeholder about five years after
    launch, with endDistributionDate equal to disableDate. On 2026-12-21 that was
    56 of 67 games on sale; the other 11, and all 61 ended games, had the two
    dates over a year apart.
    """
    end = game["endDistributionDate"]
    if end == game["disableDate"]:
        return None
    return datetime.fromtimestamp(end / 1000, tz=_EASTERN).date().isoformat()


def _slim(game):
    return {
        "id": game["gameId"],
        "name": game["gameName"],
        "price": game["ticketPrice"] / 100,
        "printed": game["totalTicketsPrinted"],
        "ends": _end_date(game),
        "tiers": [
            {
                "amount": t["prizeAmount"] / 100,
                "label": t["prizeDescription"],
                "winning": t["winningTickets"],
                "paid": t["paidTickets"],
                "claimed": t["claimedTickets"],
            }
            for t in game["prizeTiers"]
        ],
    }


def fetch_scratchoffs(now=None):
    """
    Return the scratch-offs currently on sale. Raises on network failure, a
    changed response shape, or an empty result, so a broken feed can never be
    saved as a snapshot.
    """
    now_ms = (now or now_eastern()).timestamp() * 1000
    payload = _http_get_json(SCRATCHOFF_API_URL)
    try:
        if payload.get("nextPageUrl"):
            raise ValueError("Scratch-off feed is now paginated; results would be incomplete.")
        games = [_slim(g) for g in payload["games"] if _is_on_sale(g, now_ms)]
    except (AttributeError, KeyError, TypeError) as e:
        raise ValueError(f"Scratch-off feed changed shape: {e!r}") from e
    if not games:
        raise ValueError("Scratch-off feed returned no games on sale.")
    return sorted(games, key=lambda g: g["id"])


def save_snapshot(games, day, directory=DEFAULT_SNAPSHOT_DIR):
    """Write <directory>/YYYY-MM-DD.json, replacing any earlier run that day."""
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"{day.isoformat()}.json")
    tmp = path + ".tmp"
    # One game per line keeps files small and daily git diffs readable.
    lines = ",\n".join(json.dumps(g, separators=(",", ":")) for g in games)
    with open(tmp, "w") as f:
        f.write(f"[\n{lines}\n]\n")
    os.replace(tmp, path)
    return path


def load_snapshots(directory=DEFAULT_SNAPSHOT_DIR):
    """Return [(date, games), ...] oldest first."""
    if not os.path.isdir(directory):
        return []
    snapshots = []
    for name in sorted(n for n in os.listdir(directory) if _SNAPSHOT_NAME.match(n)):
        with open(os.path.join(directory, name)) as f:
            snapshots.append((date.fromisoformat(name[:-5]), json.load(f)))
    return snapshots
