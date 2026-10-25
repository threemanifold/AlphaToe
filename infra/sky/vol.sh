#!/usr/bin/env bash
# The RunPod network volume (az-vol, EU-RO-1) through its S3-compatible API, no pod needed.
# Needs RUNPOD_S3_ACCESS_KEY / RUNPOD_S3_SECRET_KEY in .env (console: Credentials -> S3 API Keys).
#   infra/sky/vol.sh ls [path]            infra/sky/vol.sh cp s3://.../file ./dir
#   infra/sky/vol.sh sync s3://.../checkpoints/run_x ./checkpoints/run_x        (any `aws s3` subcommand)
set -euo pipefail
cd "$(dirname "$0")/../.."
set -a; source .env; set +a
VOL=beeersunsq; DC=EU-RO-1; EP="https://s3api-$(echo "$DC" | tr 'A-Z' 'a-z').runpod.io/"
export AWS_ACCESS_KEY_ID="$RUNPOD_S3_ACCESS_KEY" AWS_SECRET_ACCESS_KEY="$RUNPOD_S3_SECRET_KEY"
cmd="${1:-ls}"; shift || true
if [ "$cmd" = "ls" ]; then
  path="${1:-}"; shift || true
  exec uvx --from awscli aws s3 ls --region "$DC" --endpoint-url "$EP" "s3://$VOL/$path" "$@"
fi
exec uvx --from awscli aws s3 "$cmd" --region "$DC" --endpoint-url "$EP" "$@"
