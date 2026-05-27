#!/bin/sh
# Docker healthcheck script — used as a fallback if curl is unavailable.
# Preferred: the CMD in the Dockerfile uses curl directly.

set -e
curl --fail --silent --max-time 5 http://localhost:8000/health \
  | grep -q '"status":"healthy"'
