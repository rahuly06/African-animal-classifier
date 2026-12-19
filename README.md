# African wildlife classification with ResNet18

Upload one image to a local FastAPI service to classify it as a rhinoceros, buffalo, forest elephant, lion or zebra. The model returns one label per image, even for an unfamiliar animal.

## Try the classifier

From the repository root in an activated Python environment, run

```sh
python -m pip install -r app/requirements.txt
python -m uvicorn app.app:app --host 127.0.0.1
```

Open [the interactive API](http://127.0.0.1:8000/docs), expand **POST /predict**, choose **Try it out**, and upload a photograph in the `file` field. The response includes a zero-based `class_index` and a human-readable `class_name`.

The [API](app/app.py) loads `app/resnet18_african_animals.pth` on CPU using a path relative to the repository root. Starting inside `app/` will break that path.

## From baseline to deployment

1. [Baseline CNN](main.ipynb) explores training a classifier from scratch on web-sourced images.
2. [Transfer learning](main%20-%20transfer%20learning.ipynb) adapts ResNet18 to the five classes. The original experiment reported **93% accuracy**. The original summary does not specify the evaluation split.
3. [Serving code](app/) applies image transforms and returns the highest-scoring class. [Container files](deployment/) cover a separate deployment experiment.

The repository includes both image archives and extracted images. The API only needs the serving code, dependencies and trained weights.
