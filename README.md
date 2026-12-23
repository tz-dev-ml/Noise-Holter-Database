# ECG noise classification

I trained a one-dimensional convolutional neural network (CNN) to classify five-second ECG segments as **Clean**, **N1** (moderate noise) or **N2** (severe noise). I measured how often the model detected severe noise and how often it flagged clean segments as noisy.

[Open the notebook](ecg_noise.ipynb) to see the training run, test results and a single prediction.

## Results

I evaluated the CNN on **1,725 test segments**. It classified 1,414 correctly (81.97% accuracy, 74.91% macro F1) and detected **78 of 170 N2 segments** (45.88% recall).

| Actual / Predicted | Clean | N1 | N2 |
| --- | ---: | ---: | ---: |
| Clean | 895 | 2 | 0 |
| N1 | 209 | 441 | 8 |
| N2 | 21 | 71 | 78 |

I counted two kinds of errors separately.

- **Severe noise.** The model missed 92 N2 segments, classifying 71 as N1 and 21 as Clean. It flagged 8 N1 segments as N2.
- **Any noise.** The model classified 230 of 828 noisy segments as Clean. It flagged 2 of 897 clean segments as noisy.

Of the 1,125 segments the CNN classified as Clean, **230 (20.44%)** had an N1 or N2 annotation. The model's predictions should be interpreted as classifications of the dataset's signal-quality labels. I have not validated the model for clinical use.

## Training and model selection

I trained the CNN on the ECG waveform and its first differences. At each epoch, I sampled one five-second window per lead and randomly flipped its polarity. I balanced the classes by weighting the loss and split each segment's weight across its leads. For prediction, I averaged the model's logits for both polarities of the first lead before applying softmax.

During development, I compared three N2 score multipliers across three validation folds. I kept all windows and leads from each recording in the same fold.

| N2 multiplier | Validation macro F1 | N2 misses | N2 false alarms |
| --- | ---: | ---: | ---: |
| 1.00 | 87.42% | 224 | 205 |
| 1.25 | 87.61% | 187 | 238 |
| 1.50 | 87.59% | 163 | 265 |

I chose **1.5** to reduce missed N2 segments. Across the validation folds, this yielded 61 more N2 detections and 60 additional false alarms compared with 1.0. The prediction code multiplies the N2 score by 1.5 before selecting the highest-scoring class. The adjusted scores are not probabilities.

## Dataset and limitations

I used the [PhysioNet Noise Holter Database v1.0.0](https://physionet.org/content/noise-holter-database/1.0.0/). The training group contains variable-length segments. The test group contains five-second segments.

| Set | Recording IDs | Segments used | Exclusions |
| --- | --- | ---: | --- |
| Training | 001-197 | 4,389 | 16 shorter than five seconds |
| Testing | 198-316 | 1,725 | 125 listed segments missing from my copy |

I used recording IDs to approximate the [original study's split](https://cinc.org/2026/Program/accepted/312_Preprint.pdf). I could not verify patient independence from the public IDs. I also used these recordings in earlier experiments, so this evaluation is retrospective.

The study reported 82.1% accuracy and 43.18% N2 recall on 1,850 segments. Its three class F1 scores average 72.84%. I reweighted my results to match the study's class proportions, yielding an estimated 82.15% accuracy and 74.97% macro F1.

All 125 missing segments came from recording IDs 233–240. Reweighting assumes similar difficulty within each class, which I could not verify for those segments. I report unweighted counts throughout the results section.

## Run locally

I tested these commands on Windows with Python 3.14 and PowerShell. Extract the database beside the scripts so that `noise-holter-database-1.0.0` contains `RECORDS` and `wfdb_files`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe test.py
.\.venv\Scripts\python.exe predict.py noise-holter-database-1.0.0/wfdb_files/198-001.hea
```

Training creates `model.pt`. Testing prints the confusion matrix and error counts. For another prediction, supply a WFDB header and its matching signal file with at least five seconds of 200 Hz ECG. No label is required.

To run the notebook instead, select the same virtual environment as the kernel after installing the dependencies.


## Dataset source

Download the [Noise Holter Database v1.0.0 from PhysioNet](https://physionet.org/content/noise-holter-database/1.0.0/) and extract it beside these scripts as `noise-holter-database-1.0.0/`. The project uses its own train/test split, selected by recording ID ranges as described above. The dataset is distributed under the [Open Data Commons Attribution License v1.0](https://opendatacommons.org/licenses/by/1-0/). Please cite the dataset as requested by PhysioNet.
