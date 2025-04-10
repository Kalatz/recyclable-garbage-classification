# Audio Classification
from matplotlib.pyplot import cla
import numpy as np
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
from tensorflow.keras.models import load_model
from audio_features import extract_mfcc_single, Config, compute_nfft
import json
import sys

def audio_pred(audio_path):
    class_mapping = {'plastic': 0, 'metal': 1, 'paper': 2, 'composite': 3, 'glass': 4}
    fill_class_mapping =  {'Yes': 0, 'No-N/a': 1}
    
    # Example usage for single file
    config = Config(nfilt=40, nfeat=20, nfft=compute_nfft(48000), rate=48000)

    audio = extract_mfcc_single(audio_path, config, 233, -127.77810334218239, 82.62392272611731)
    
    # Load image model
    audio_model = load_model(r'C:\Users\vkala\Documents\Recyclable-Garbage-Classification\NeuralNetwork\weights\0_val_acc0.818_test_acc0.839_nfilt40_nfeat20_nfft65536_rate48000_untouched_audio.keras') #! Change this path to your model path
    audio_fill_model = load_model(r'C:\Users\vkala\Documents\Recyclable-Garbage-Classification\NeuralNetwork\weights\s_val_acc0.857_test_acc0.897_nfilt40_nfeat20_nfft65536_rate48000_untouched_audio.keras') #! Change this path to your model path                        
    
    # Predict
    audio_pred = audio_model.predict(audio, verbose=0)
    audio_fill_pred = audio_fill_model.predict(audio, verbose=0)
    
    # Normalize the prediction from 0 to 1 
    probability_prediction = audio_pred.tolist()
    fill_probability_prediction = audio_fill_pred.tolist()


    min_val = np.min(probability_prediction)
    max_val = np.max(probability_prediction)
    normalized_probability_prediction = (probability_prediction - min_val) / (max_val - min_val)
    # fill_min_val = np.min(fill_probability_prediction)
    # fill_max_val = np.max(fill_probability_prediction)
    # fill_normalized_probability_prediction = (fill_probability_prediction - fill_min_val) / (fill_max_val - fill_min_val)    
    
    #  Predicted class
    predicted_class_num = np.argmax(normalized_probability_prediction, axis=1)
    predicted_class = list(class_mapping.keys())[list(class_mapping.values()).index(predicted_class_num[0])]
    fill_predicted_class_num = np.argmax(fill_probability_prediction, axis=1)
    fill_predicted_class = list(fill_class_mapping.keys())[list(fill_class_mapping.values()).index(fill_predicted_class_num[0])]
        
    return normalized_probability_prediction.tolist(), class_mapping, predicted_class, fill_probability_prediction, fill_class_mapping, fill_predicted_class

# Example usage
if __name__ == '__main__':
    
    # audio_path = r'C:\Users\vkala\Documents\Recyclable-Garbage-Classification\dataset\audio\1a_M01T1L1C0D0.wav' #! Change this to your audio path
    audio_path = sys.argv[1]
    probability_prediction, class_mapping, predicted_class, fill_probability_prediction, fill_class_mapping, fill_predicted_class = audio_pred(audio_path)

    # Return JSON output
    print(json.dumps({"Material" : {"prediction_probabilities": probability_prediction, "class_mapping": class_mapping, "predicted_class": predicted_class}, "fill" : {"prediction_probabilities": fill_probability_prediction, "class_mapping": fill_class_mapping, "predicted_class": fill_predicted_class}}, indent=4))