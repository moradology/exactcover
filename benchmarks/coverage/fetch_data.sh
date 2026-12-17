#!/bin/sh
# Natural Earth 1:50m admin-0 countries (public domain), ~3 MB.
set -eu
mkdir -p data
curl -fsS -o data/ne_50m_admin_0_countries.geojson \
  "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_admin_0_countries.geojson"
