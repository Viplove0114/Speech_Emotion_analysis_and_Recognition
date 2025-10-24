# Speech Emotion Recognition

## Project Overview

A deep learning model that recognizes emotions from speech using CNN architecture. The system analyzes audio files and classifies them into 8 emotional states: neutral, calm, happy, sad, angry, fear, disgust, and surprise.

## Key Features

### Dataset link: https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio/code


### Datasets
- **RAVDESS** - Ryerson Audio-Visual Database
- **CREMA-D** - Crowd-sourced Emotional Multimodal Actors Dataset
- **TESS** - Toronto Emotional Speech Set  
- **SAVEE** - Surrey Audio-Visual Expressed Emotion

### Audio Processing
- Feature extraction using librosa:
  - Zero Crossing Rate
  - Chroma STFT
  - MFCC (Mel-frequency cepstral coefficients) 
  - RMS Energy
  - Mel Spectogram

### Data Augmentation
- Noise injection
- Time stretching
- Pitch scaling

### Model Architecture 
- 1D Convolutional Neural Network
- 4 Conv1D layers with max pooling
- Dropout layers for regularization
- Dense layers for final classification

## Results

- **Test Accuracy**: 61%
- **Best Performance**: 
  - Surprise emotion detection
  - Anger emotion detection
- Full metrics available in confusion matrix and classification report

## Installation

```bash
pip install librosa==0.8.1
pip install numpy>=1.19.2 
pip install pandas>=1.2.4
pip install scikit-learn>=0.24.2
pip install tensorflow>=2.5.0
pip install keras>=2.4.3
pip install matplotlib>=3.4.2
pip install seaborn>=0.11.1
```

## Usage

1. Clone the repository
2. Install dependencies
3. Run the Jupyter notebook
4. Follow the step-by-step implementation:
   - Data loading and preprocessing
   - Feature extraction
   - Model training
   - Evaluation and testing

## Future Improvements

- [ ] Implement additional feature extraction methods
- [ ] Explore more data augmentation techniques  
- [ ] Test alternative model architectures
- [ ] Expand training dataset
- [ ] Hyperparameter optimization

## References

- [Audio Feature Extraction Tutorial](https://medium.com/heuristics/audio-signal-feature-extraction-and-clustering-935319d2225)
- [RAVDESS Dataset](https://zenodo.org/record/1188976)
- [SER Research Paper](https://ieeexplore.ieee.org/document/9280201)