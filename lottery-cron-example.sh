#!/usr/bin/env bash

GIT_DIR="/home/$USER/Documents/github/LotteryML"
# Run through uv so the repo's own .venv (pinned by uv.lock) is always used.
UV_RUN=(uv run --frozen --project "$GIT_DIR" python)
CURRENT_DAY=$(date +%A)
SSH_AUTH_SOCK="/run/user/$(id -u)/gnupg/S.gpg-agent.ssh"

cd "$GIT_DIR" || exit 1

# ----------------------------------------
# Function to run a game
# ----------------------------------------
run_game() {
    local game="$1"
    "${UV_RUN[@]}" "$GIT_DIR/lottery.py" "$game" --force-retrain --automerge
}

# ----------------------------------------
# Schedule: day → games
# ----------------------------------------
declare -A SCHEDULE

SCHEDULE["Sunday"]="NJ_Cash4Life NJ_Cash5 NJ_Millionaire4Life"
SCHEDULE["Monday"]="NJ_Cash4Life NJ_Cash5 NJ_Millionaire4Life NJ_Pick6 Powerball"
SCHEDULE["Tuesday"]="NJ_Cash4Life NJ_Cash5 NJ_Millionaire4Life Megamillions"
SCHEDULE["Wednesday"]="NJ_Cash4Life NJ_Cash5 NJ_Millionaire4Life Powerball"
SCHEDULE["Thursday"]="NJ_Cash4Life NJ_Cash5 NJ_Millionaire4Life NJ_Pick6"
SCHEDULE["Friday"]="NJ_Cash4Life NJ_Cash5 NJ_Millionaire4Life Megamillions"
SCHEDULE["Saturday"]="NJ_Cash4Life NJ_Cash5 NJ_Millionaire4Life NJ_Pick6 Powerball"

# ----------------------------------------
# Daily scratch-off snapshot. Runs first so the games' --automerge commits it.
# ----------------------------------------
"${UV_RUN[@]}" "$GIT_DIR/scratchoffs.py" --save --min-top-prize 100000

# ----------------------------------------
# Run today's games
# ----------------------------------------
for game in ${SCHEDULE[$CURRENT_DAY]}; do
    run_game "$game"
done

exit 0

