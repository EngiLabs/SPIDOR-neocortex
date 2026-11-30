PY  := .venv/bin/𝜋thon
PIP := .venv/bin/pip

.PHONY: help start install


start:
	$(PY) main.py

help:
	@echo helping hand

install:
	$(PIP) install -r requirements.txt
