# Pneumonia chest X-ray classification

Trains a binary convolutional classifier on NORMAL and PNEUMONIA chest images.

## Setup and execution

Use Python 3.11 and a separate virtual environment for this project. Run commands from this folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python check_inputs.py
python -m jupyterlab
```

On Windows, activate with `.venv\Scripts\activate`. For notebooks, select this environment’s kernel and execute from the top in a fresh kernel. The first code cell exposes `INPUT_PATHS` where old machine-specific paths existed. `PROJECT_DATA_DIR` changes the base for those configured paths; remaining relative paths use the notebook working directory.

## Notebooks

- [pneumonia-chest-x-ray-classification-cnn.ipynb](pneumonia-chest-x-ray-classification-cnn.ipynb)

## Inputs

Supply these inputs yourself; no dataset is downloaded automatically:

- `chest_xray/train/`
- `chest_xray/test/`

## Outputs

An in-memory CNN, learning curves, and evaluation metrics.

## Implementation and limitations

Each split needs NORMAL and PNEUMONIA subdirectories. The 64/128/256/512 convolution stack and five-epoch experiment are retained. The test split doubles as validation in the historical workflow; hold out another split for a final performance claim.

Reusable model/analysis functions live in `experiment_pneumonia_chest_x_ray_classification_cnn.py`. Notebooks retain the experiment sequence, training, and visual narrative.

## Verification

The workspace regression suite checks source/notebook validity and selected behavior with bundled or synthetic inputs. Full experiment training and historical metric reproduction are not implied. See the workspace `REFACTOR_REPORT.md` for exact test coverage and unresolved runtime requirements.

## Original references

These links were retained from the original project notes; availability and licensing must be checked by the person obtaining the data.

- https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia
