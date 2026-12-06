# shellcheck shell=bash disable=SC2034
# Sourced by the other remote/*.sh scripts (run them from anywhere).
# Remote compute server for simulations: see AGENTS.md ("Remote simulation
# server"). Rules: everything on the server lives under $RROOT; never write
# outside it, never sudo; results are copied back here (the server is compute
# only).
REMOTE=protectdr@ranking.cse.iitb.ac.in
RROOT=/home/protectdr/neel
RREPO=$RROOT/accel-sim-framework
RRESULTS=$RROOT/results          # EXP_ROOT on the server (scratch)
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
HERE=$REPO/util/afm_experiments/remote

# Password auth without printing the password: ssh asks $SSH_ASKPASS, which
# reads the gitignored file $REPO/server_password.
[ -f "$REPO/server_password" ] || { echo "missing $REPO/server_password" >&2; exit 1; }
export SSH_ASKPASS=$HERE/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=${DISPLAY:-:0}
SSH_OPTS="-o PreferredAuthentications=password,keyboard-interactive -o NumberOfPasswordPrompts=1 -o ServerAliveInterval=30"

# Returns ssh's exit status (not grep's: grep -v fails on empty output).
rssh() {
  ssh $SSH_OPTS "$REMOTE" "$@" 2>&1 | grep -v '^Warning: Permanently added'
  return "${PIPESTATUS[0]}"
}
rrsync() { rsync -a -e "ssh $SSH_OPTS" "$@"; }
