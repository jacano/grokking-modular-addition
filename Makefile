# Every command this repository needs, in one place.
#
#     make help
#
# The whole experiment is src/: the task, the model, the training loop, the figures
# and the command line. `make` alone compiles and checks the style.
#
# Needs the .NET SDK 11 or newer. The first build downloads libtorch, which is a
# few hundred megabytes.

DOTNET ?= dotnet
ARGS   ?=

.DEFAULT_GOAL := validate

.PHONY: help build lint format validate run control seeds checks figures clean publish status

help:
	@echo make build      compile in Release
	@echo make validate   build and check the formatting
	@echo make run        the full run: 12,000 steps, about 15 seconds
	@echo make control    the run without weight decay: the rule never arrives
	@echo make seeds      the five seed runs behind the README, about 75 seconds
	@echo make checks     the nine comparisons of the README, about 2 minutes
	@echo make figures    redraw the three CSV charts from runs/grokking.csv
	@echo make clean      remove the build output
	@echo make publish MESSAGE=what changed   validate, commit and push
	@echo make status     show the working tree and the branch
	@echo Extra flags go through ARGS, as in: make run ARGS=--seed 7

build:
	$(DOTNET) build -c Release

# dotnet format is the linter of a .NET repository: it checks the style of the
# whole project. `make format` writes the files instead of checking them.
lint:
	$(DOTNET) format --verify-no-changes

format:
	$(DOTNET) format

validate: build lint

run: build
	$(DOTNET) run -c Release --no-build -- $(ARGS)

# The same run with the decay set to zero. It memorizes the train set and never
# learns the rule. It writes over the artifacts of `make run`, so the recipe puts
# the committed ones back when it finishes: the log is the result, and the table of
# the two runs is in the README. Commit the run before you try this, or the copy it
# puts back is the previous one.
control: build
	$(DOTNET) run -c Release --no-build -- --wd 0 $(ARGS)
	git checkout -- runs figures

seeds: build
	$(DOTNET) run -c Release --no-build -- --seed 42 --out runs/seeds/grokking-seed-42.csv --no-figures
	$(DOTNET) run -c Release --no-build -- --seed 7 --out runs/seeds/grokking-seed-7.csv --no-figures
	$(DOTNET) run -c Release --no-build -- --seed 1 --out runs/seeds/grokking-seed-1.csv --no-figures
	$(DOTNET) run -c Release --no-build -- --seed 2 --out runs/seeds/grokking-seed-2.csv --no-figures
	$(DOTNET) run -c Release --no-build -- --seed 3 --out runs/seeds/grokking-seed-3.csv --no-figures

# One setting changed in each run. The data behind the comparisons of the README.
CHECK = $(DOTNET) run -c Release --no-build -- --no-figures --out runs/checks
checks: build
	$(CHECK)/no-decay.csv --wd 0
	$(CHECK)/batch-32.csv --batch 32
	$(CHECK)/batch-64.csv --batch 64
	$(CHECK)/batch-256.csv --batch 256
	$(CHECK)/batch-512.csv --batch 512
	$(CHECK)/framework-init.csv --framework-init
	$(CHECK)/adamw.csv --adamw
	$(CHECK)/readout-first.csv --readout-at 0
	$(CHECK)/readout-last.csv --readout-at 1

figures: build
	$(DOTNET) run -c Release --no-build -- --figures

clean:
	$(DOTNET) clean

publish: validate
	git add -A
	git commit -m "$(MESSAGE)"
	git push

status:
	git status --short
	git branch --show-current
