# 🗣️ Dysarthria Detection from Voice (CNN + LSTM)

## Overview
This project listens to a short voice clip and predicts whether the speech is **dysarthric** (slurred because of muscle or nerve problems) or not.

> **Note on the name:** the repository is called "Detection of muscle dystrophy", but the model does **not** diagnose muscular dystrophy or measure severity. The dataset has no labels for either. It detects dysarthria, a speech sign that can appear with several muscle and nerve conditions. This is a learning project, not a medical tool.

## Dataset
Speech clips from the TORGO data on Kaggle: [Dysarthria Detection](https://www.kaggle.com/datasets/iamhungundji/dysarthria-detection)

| Class | Clips used |
|---|---|
| `dysarthria_female` | 483 |
| `dysarthria_male` | 500 |
| `non_dysarthria_female` | 500 |
| `non_dysarthria_male` | 500 |
| **Total** | **1,983** |

The clips were split at random: 1,586 for training and 397 for testing.

## How it works
1. Load each clip at 22,050 Hz with librosa.
2. Compute 40 MFCCs and average them over the whole clip, so one clip becomes 40 numbers.
3. Two 1D convolution layers (64 and 128 filters) look for patterns in those numbers.
4. An LSTM layer (64 units) reads the result.
5. Dense layers with 30% dropout and a softmax give one of the 4 classes.

## Result
| Model | Test accuracy | Test loss |
|---|---|---|
| CNN + LSTM | 94.46% (397 clips) | 0.304 |

## Limitations
- **The same speakers can be in both training and test**, because the clips were split at random. Accuracy on new people is probably lower.
- **Averaging the MFCCs removes the time order**, so the LSTM reads across the 40 coefficients, not through time.
- **There is no separate validation set.** The test clips were also monitored during training.
- Training accuracy reached about 99.9%, which suggests some overfitting.

## Next steps
- Split by speaker, so that test speakers are never heard in training.
- Keep the MFCC sequence instead of averaging it.
- Use separate training, validation and test sets.

## Files
| Path | What it is |
|---|---|
| `code/code.ipynb` | Feature extraction, training, evaluation and a small Tkinter app |
| `mfcc_features.csv` | The 40 averaged MFCCs and the label for each clip |
| `model/` | The trained model and the class names |
| `output/` | Screenshots of the app |

## Running it
```bash
git clone https://github.com/Jitendar-369/Detection-of-muscle-dystrophy.git
cd Detection-of-muscle-dystrophy
pip install -r requirements.txt
```
Open `code/code.ipynb` in Jupyter. The notebook looks for `mfcc_features.csv` and the model files in its own folder, so copy them into `code/` first. To extract features again, download the dataset and change the dataset path. The last cell opens a window where you can upload a clip and see the prediction.

## License
This project is licensed under the **MIT License**.

## Contact
For any questions or collaboration, reach out to [bhuvanjitendar@gmail.com].
