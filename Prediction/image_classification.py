# Image Classification
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np
from tensorflow.keras.models import load_model
import json
import sys
import tensorflow as tf
import os
from pathlib import Path


def _resolve_path(env_name, fallback_relative):
    """Resolve a model path from environment variable or repo-relative fallback."""
    if env_name in os.environ and os.environ[env_name]:
        return os.environ[env_name]
    repo_root = Path(__file__).resolve().parent.parent
    return str(repo_root / fallback_relative)


def img_pred(image_path):
    """Predict material probabilities and class label from a single image."""
    # Class mapping dict
    class_mapping = {'compound': 0, 'glass': 1, 'metal': 2, 'paper': 3, 'plastic': 4}
    
    image_model = load_model(
        _resolve_path(
            "IMAGE_MODEL_PATH",
            Path("NeuralNetwork") / "colorimg" / "checkpoints" / "acc0.852_fold_4_Oversampling.keras",
        )
    )
 
    # Load the image with the target size
    img = load_img(image_path)
    # Convert the image to a numpy array
    img_array = img_to_array(img)
    # Normalize the image (assuming your model expects values between 0 and 1)
    img_array = img_array / 255.0
    # Add a batch dimension (model expects input shape of (1, height, width, channels))
    
    img_array = np.expand_dims(img_array, axis=0)
    
    # Convert to tensor
    img_tensor = tf.convert_to_tensor(img_array, dtype=tf.float32)
    
    # Predict
    image_pred = image_model.predict(img_tensor, verbose=0)
    
    # Normalize the prediction from 0 to 1 
    probability_prediction = image_pred.tolist()

    min_val = np.min(probability_prediction)
    max_val = np.max(probability_prediction)
    normalized_probability_prediction = (probability_prediction - min_val) / (max_val - min_val)

    #  Predicted class
    predicted_class_num = np.argmax(normalized_probability_prediction, axis=1)
    predicted_class = list(class_mapping.keys())[list(class_mapping.values()).index(predicted_class_num[0])]
    
    return normalized_probability_prediction.tolist(), class_mapping, predicted_class

# Example usage
if __name__ == '__main__':
    image_path = sys.argv[1]
    probability_prediction, class_mapping, predicted_class = img_pred(image_path)

    # Return JSON output
    print(json.dumps({"prediction_probabilities": probability_prediction, "class_mapping": class_mapping, "predicted_class": predicted_class}, indent=4))