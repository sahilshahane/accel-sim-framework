#!/bin/sh
# SSH_ASKPASS helper: prints the server password from the gitignored repo file
# server_password (never echo it anywhere else).
exec cat "$(dirname "$0")/../../../server_password"
