#!/usr/bin/env bash
set -e
sudo cp seizure.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable seizure.service
sudo systemctl restart seizure.service
sudo systemctl status seizure.service --no-pager
