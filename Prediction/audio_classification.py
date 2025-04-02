# Audio Classification
import numpy as np
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
from tensorflow.keras.models import load_model
from audio_features import extract_mfcc_single, Config, compute_nfft
import json
import sys

def audio_pred(audio_path):
    class_mapping = {'plastic': 0, 'metal': 1, 'paper': 2, 'composite': 3, 'glass': 4}
    # Example usage for single file
    config = Config(nfilt=40, nfeat=20, nfft=compute_nfft(48000), rate=48000)

    audio = extract_mfcc_single(audio_path, config, 233, -127.77810334218239, 82.62392272611731)
    
    # Load image model
    audio_model = load_model(r'C:\Users\Vagos\Desktop\Thesis\Recyclable-Garbage-Classification\NeuralNetwork\audionn\checkpoints_all\0_val_acc0.818_test_acc0.839_nfilt40_nfeat20_nfft65536_rate48000_untouched_audio.keras')
                            
    # Predict
    audio_pred = audio_model.predict(audio, verbose=0)
    
    # Normalize the prediction from 0 to 1 
    predicted_class = audio_pred.tolist()

    min_val = np.min(predicted_class)
    max_val = np.max(predicted_class)
    normalized_prediction = (predicted_class - min_val) / (max_val - min_val)
    
    return normalized_prediction.tolist(), class_mapping

# Example usage
if __name__ == '__main__':
    
    # audio_path = r'C:\Users\Vagos\Desktop\Thesis\Recyclable-Garbage-Classification\dataset\audio\untouched_audio\1a_M01T1L1C0D0.wav'
    audio_path = sys.argv[1]
    predicted_class, class_mapping = audio_pred(audio_path)

    # Return JSON output
    print(json.dumps({"prediction": predicted_class, "class_mapping": class_mapping}, indent=4))