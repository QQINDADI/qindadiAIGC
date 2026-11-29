#!/bin/sh
cd /app
pip install -r requirements.txt
exec gunicorn -c gunicorn.conf.py web_app:app
