#!/bin/sh
# Apply database migrations, then start the server.
# PostgreSQL readiness is guaranteed by docker-compose's health-check condition;
# the retry loop is a second safety net (e.g. when run outside compose).
set -e

attempt=1
until alembic upgrade head; do
  if [ "$attempt" -ge 10 ]; then
    echo "Migrations failed after $attempt attempts" >&2
    exit 1
  fi
  echo "Database not ready (attempt $attempt), retrying in 3s..." >&2
  attempt=$((attempt + 1))
  sleep 3
done

exec "$@"
