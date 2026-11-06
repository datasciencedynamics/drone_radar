# Makefile
# ------------------------------------------------------------------------------
# GLOBALS
# ------------------------------------------------------------------------------
PROJECT_NAME = drone_radar
PYTHON_VERSION = 3.11
PYTHON_INTERPRETER = python
VENV_DIR = drone_venv
CONDA_ENV_NAME = conda_drone_radar
MAKEFILE_DIR := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))
PROJECT_DIRECTORY := $(abspath $(MAKEFILE_DIR))
export PYTHONPATH := $(PROJECT_DIRECTORY)

############################### Data Globals ###################################

# Karlsson (KTH) 77 GHz FMCW radar dataset, Zenodo v2.0 (.npy format)
ZENODO_RECORD = 5896641
DATA_FILE = data_SAAB_SIRS_77GHz_FMCW.npy
DATA_MD5 = 01d66ba7b1ccc04477a9e69b2813f251

############################## Training Globals ################################

# Binary target: drone (1) vs. bird (0); humans and corner reflector dropped
OUTCOMES = drone_outcome
# Models to loop over (lr = logistic regression, svm, xgb = XGBoost, nb = Naive Bayes)
MODELS = lr svm xgb nb
# Resampling pipelines
PIPELINES = orig over
SCORING = average_precision
PRETRAINED ?= 0  # 0 if you want to train the models, 1 if calibrate pretrained

# Drone types held out one at a time for leave-one-drone-out (LODO) evaluation
DRONES = D1 D2 D3 D4 D5 D6

############################# Explainer Globals ################################

EXPLAN_OUTCOME = drone_outcome # explainer outcome variable


# ------------------------------------------------------------------------------
# COMMANDS
# ------------------------------------------------------------------------------
.PHONY: init_config
init_config:
	@CURRENT_DIR=$$(sed -n 's/^PROJECT_DIRECTORY = //p' Makefile); \
	\
	read -p "Enter project name: " project_name; \
	read -p "Enter Python version (e.g., 3.10.12): " python_version; \
	read -p "Enter Python interpreter (default: python): " python_interpreter; \
	read -p "Enter virtual environment directory name: " venv_dir; \
	read -p "Enter conda environment name: " conda_env; \
	python_interpreter=$${python_interpreter:-python}; \
	\
	if [ -d "$$CURRENT_DIR" ] && [ "$$CURRENT_DIR" != "$$project_name" ]; then \
		mv "$$CURRENT_DIR" "$$project_name"; \
	fi; \
	\
	# Cross-platform sed command (works on both macOS and Linux) \
	if [ "$$(uname)" = "Darwin" ]; then \
		sed -i '' \
			-e "s/^PROJECT_NAME = .*/PROJECT_NAME = $${project_name}/" \
			-e "s/^PYTHON_VERSION = .*/PYTHON_VERSION = $${python_version}/" \
			-e "s/^PYTHON_INTERPRETER = .*/PYTHON_INTERPRETER = $${python_interpreter}/" \
			-e "s/^VENV_DIR = .*/VENV_DIR = $${venv_dir}/" \
			-e "s/^CONDA_ENV_NAME = .*/CONDA_ENV_NAME = $${conda_env}/" \
			-e "s|^PROJECT_DIRECTORY = .*|PROJECT_DIRECTORY = $${project_name}|" \
			Makefile; \
	else \
		sed -i \
			-e "s/^PROJECT_NAME = .*/PROJECT_NAME = $${project_name}/" \
			-e "s/^PYTHON_VERSION = .*/PYTHON_VERSION = $${python_version}/" \
			-e "s/^PYTHON_INTERPRETER = .*/PYTHON_INTERPRETER = $${python_interpreter}/" \
			-e "s/^VENV_DIR = .*/VENV_DIR = $${venv_dir}/" \
			-e "s/^CONDA_ENV_NAME = .*/CONDA_ENV_NAME = $${conda_env}/" \
			-e "s|^PROJECT_DIRECTORY = .*|PROJECT_DIRECTORY = $${project_name}|" \
			Makefile; \
	fi; \
	\
	# Replace project name in Python files and other text files only \
	if [ "$$(uname)" = "Darwin" ]; then \
		find "./$$project_name" -type f \( -name "*.py" -o -name "*.txt" -o -name "*.md" -o -name "*.yaml" -o -name "*.json" \) -exec sed -i '' "s/$$CURRENT_DIR/$$project_name/g" {} \;; \
	else \
		find "./$$project_name" -type f \( -name "*.py" -o -name "*.txt" -o -name "*.md" -o -name "*.yaml" -o -name "*.json" \) -exec sed -i "s/$$CURRENT_DIR/$$project_name/g" {} \;; \
	fi; \
	\
	echo "Configuration updated successfully. Folder '$$CURRENT_DIR' -> '$$project_name'."

.PHONY: check_vars
check_vars:
	@echo "Dummy configuration detected."
	@echo ""
	@echo "Please update the following variables in your Makefile before proceeding:"
	@echo " - PROJECT_NAME"
	@echo " - PYTHON_VERSION"
	@echo " - VENV_DIR"
	@echo " - CONDA_ENV_NAME"
	@echo " - OUTCOMES"
	@echo " - MODELS"
	@echo " - PIPELINES"
	@echo " - SCORING"
	@echo " - DRONES"
	@echo " - EXPLAN_OUTCOME"
	@echo ""
	@echo "Once you've replaced the dummy values, you can run your full pipeline commands safely."

## Print conda environment creation command
create_conda_env:
	@echo "Run 'conda create -n $(CONDA_ENV_NAME) python=$(PYTHON_VERSION)' to create conda environment"

## Create the virtual environment
create_venv:
	$(PYTHON_INTERPRETER) -m venv $(VENV_DIR)
	@echo "Virtual environment created with $(PYTHON_INTERPRETER)$(PYTHON_VERSION)"

## Print venv activation commands
activate_venv:
	@echo "Run 'conda deactivate' to deactivate the $(CONDA_ENV_NAME) conda environment"
	@echo "Run 'source $(VENV_DIR)/bin/activate' to activate the virtual environment (Unix)"
	@echo "Run '$(VENV_DIR)\\Scripts\\activate' to activate the virtual environment (Windows)"

## Remove the virtual environment
clean_venv:
	rm -rf $(VENV_DIR)
	@echo "Virtual environment removed"

## Install Python dependencies
.PHONY: requirements
requirements:
	$(PYTHON_INTERPRETER) -m pip install -U pip
	$(PYTHON_INTERPRETER) -m pip install -r requirements.txt

## Delete all compiled Python files
.PHONY: clean
clean:
	find . -type f -name "*.py[co]" -delete
	find . -type d -name "__pycache__" -delete

## Create folders, conda env, and venv
setup_dir_venv: create_folders create_conda_env create_venv activate_venv

## Launch the MLflow UI
.PHONY: mlflow_ui
mlflow_ui:
	mlflow ui --backend-store-uri mlruns --host 0.0.0.0 --port 5501

#################################################################################
# PROJECT RULES                                                                 #
#################################################################################

################################################################################
################################ Folder Creation  ##############################
################################################################################

## Create project folder structure
.PHONY: create_folders
create_folders:
# Create data subdirectories
	mkdir -p data/external data/interim data/processed data/raw
	mkdir -p models/results models/eval models/eval/lodo
	mkdir -p modeling preprocessing
	mkdir -p core
	mkdir -p notebooks

	touch data/raw/.gitkeep
	touch data/interim/.gitkeep
	touch data/processed/.gitkeep
	touch models/results/.gitkeep
	touch models/eval/.gitkeep

	touch modeling/__init__.py
	touch preprocessing/__init__.py
	touch core/__init__.py
	touch notebooks/.gitkeep

# Create models subdirectories for each outcome
	@for outcome in $(OUTCOMES); do \
		mkdir -p models/results/$$outcome; \
		mkdir -p models/eval/$$outcome; \
		mkdir -p models/eval/lodo/$$outcome; \
	done

## Delete processed outputs only (keeps the 1.6 GB raw download)
clean_processed:
	@echo "Cleaning processed data..."
	rm -rf data/interim/* data/processed/*
	touch data/interim/.gitkeep data/processed/.gitkeep

################################################################################
################################ Data Generation ###############################
################################################################################

## Download radar .npy + ReadMe from Zenodo, verify md5, save segment metadata
.PHONY: data_gen
data_gen:
	$(PYTHON_INTERPRETER) $(PROJECT_DIRECTORY)/preprocessing/data_gen.py \
		--zenodo-record $(ZENODO_RECORD) \
		--data-file $(DATA_FILE) \
		--md5 $(DATA_MD5) \
		--raw-data-path ./data/raw \
		--output-data-file ./data/processed/segments.parquet \
	2>&1 | tee data/processed/data_gen.txt

## Filter to drones vs. birds, drop edge-truncated segments, build target
.PHONY: data_prep_preprocessing
data_prep_preprocessing:
	$(PYTHON_INTERPRETER) $(PROJECT_DIRECTORY)/preprocessing/preprocessing.py \
		--input-data-file ./data/processed/segments.parquet \
		--raw-data-file ./data/raw/$(DATA_FILE) \
		--output-data-file ./data/processed/df_drone_bird.parquet \
		--data-path ./data/processed \
	2>&1 | tee data/processed/preprocessing.txt

## Compute micro-Doppler features, save X, y, and group ids (drone type, measurement)
.PHONY: feat_gen
feat_gen:
	$(PYTHON_INTERPRETER) $(PROJECT_DIRECTORY)/preprocessing/feat_gen.py \
		--input-data-file ./data/processed/df_drone_bird.parquet \
		--raw-data-file ./data/raw/$(DATA_FILE) \
		--data-path ./data/processed \
	2>&1 | tee data/processed/feat_gen.txt

## Run data_gen, preprocessing, and feat_gen in sequence
preproc_pipeline: data_gen data_prep_preprocessing feat_gen

################################################################################
################################# Training #####################################
################################################################################

## Train every model in MODELS across PIPELINES (override: make train_models MODELS=svm)
train_models:
	@echo "Pretrained is set to: $(PRETRAINED)"
	@for outcome in $(OUTCOMES); do \
		for model in $(MODELS); do \
			for pipeline in $(PIPELINES); do \
				mkdir -p models/results/$$outcome; \
				"$(PYTHON_INTERPRETER)" $(PROJECT_DIRECTORY)/modeling/train.py \
					--model-type "$$model" \
					--pipeline-type "$$pipeline" \
					--features-path ./data/processed/X.parquet \
					--labels-path ./data/processed/y_$$outcome.parquet \
					--groups-path ./data/processed/groups.parquet \
					--outcome "$$outcome" \
					--pretrained "$(PRETRAINED)" \
					--scoring "$(SCORING)" \
					2>&1 | tee models/results/$$outcome/$${model}_$$pipeline$$( [ "$(PRETRAINED)" -eq 1 ] && echo "_prefit" ).txt; \
			done; \
		done; \
	done

################################################################################
############################## Model Evaluation ################################
################################################################################

## Standard evaluation (grouped by measurement to avoid leakage) incl. calibration
eval_models:
	@for outcome in $(OUTCOMES); do \
		for model in $(MODELS); do \
			for pipeline in $(PIPELINES); do \
				$(PYTHON_INTERPRETER) $(PROJECT_DIRECTORY)/modeling/evaluation.py \
				--model-type $$model \
				--pipeline-type $$pipeline \
				--features-path ./data/processed/X.parquet \
				--labels-path ./data/processed/y_$$outcome.parquet \
				--groups-path ./data/processed/groups.parquet \
				--outcome $$outcome \
				--scoring $(SCORING) \
				2>&1 | tee models/eval/$$outcome/$${model}_eval_$$pipeline.txt; \
			done; \
		done; \
	done

## Leave-one-drone-out: train without one drone type, test on it (all models)
eval_lodo:
	@for outcome in $(OUTCOMES); do \
		for model in $(MODELS); do \
			for drone in $(DRONES); do \
				$(PYTHON_INTERPRETER) $(PROJECT_DIRECTORY)/modeling/eval_lodo.py \
				--model-type $$model \
				--holdout-drone $$drone \
				--features-path ./data/processed/X.parquet \
				--labels-path ./data/processed/y_$$outcome.parquet \
				--groups-path ./data/processed/groups.parquet \
				--outcome $$outcome \
				--scoring $(SCORING) \
				--output-path ./models/eval/lodo/$$outcome \
				2>&1 | tee models/eval/lodo/$$outcome/$${model}_lodo_$$drone.txt; \
			done; \
		done; \
	done

################################################################################
########## Preprocessing, Feature Generation, Training and Evaluation ##########
################################################################################

## Full run: preprocessing, training, standard eval, and LODO eval
preproc_train_eval: preproc_pipeline train_models eval_models eval_lodo

################################################################################
#################### Best Model Explainer and Explanations #####################
################################################################################

## Identify the best model and fit the explainer
.PHONY: model_explainer
model_explainer:
	@for outcome in $(EXPLAN_OUTCOME); do \
		$(PYTHON_INTERPRETER) $(PROJECT_DIRECTORY)/modeling/explainer.py \
			--input-data-file ./data/processed/X.parquet \
			--outcome $$outcome \
			--metric-name "K-Fold Average Precision" \
			--mode max; \
	done

## Generate SHAP explanations for the best model
.PHONY: model_explanations
model_explanations:
	@for outcome in $(EXPLAN_OUTCOME); do \
		$(PYTHON_INTERPRETER) $(PROJECT_DIRECTORY)/modeling/explanations_training.py \
			--features-path ./data/processed/X.parquet \
			--labels-path ./data/processed/y_$$outcome.parquet \
			--outcome $$outcome \
			--metric-name "K-Fold Average Precision" \
			--mode max \
			--top-n 5 \
			--hold-out "kfold" \
			--shap-val-flag 1 \
			--explanations-path ./data/processed/shap_predictions_$$outcome.csv; \
	done

## Run explainer and explanations in sequence
model_explaining: model_explainer model_explanations

#################################################################################
# Self Documenting Commands                                                     #
#################################################################################

.DEFAULT_GOAL := help

define PRINT_HELP_PYSCRIPT
import re, sys; \
lines = '\n'.join([line for line in sys.stdin]); \
matches = re.findall(r'\n## (.*)\n[\s\S]+?\n([a-zA-Z_-]+):', lines); \
print('Available rules:\n'); \
print('\n'.join(['{:25}{}'.format(*reversed(match)) for match in matches]))
endef
export PRINT_HELP_PYSCRIPT

help:
	@$(PYTHON_INTERPRETER) -c "${PRINT_HELP_PYSCRIPT}" < $(MAKEFILE_LIST)