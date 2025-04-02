# Image Classification
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np
import numpy as np
from tensorflow.keras.models import load_model
import json
import sys

def img_pred(image_path):
    # Class mapping dict
    class_mapping = {'compound': 0, 'glass': 1, 'metal': 2, 'paper': 3, 'plastic': 4}
    
    # Load the image with the target size
    img = load_img(image_path)
    # Convert the image to a numpy array
    img_array = img_to_array(img)
    # Normalize the image (assuming your model expects values between 0 and 1)
    img_array = img_array / 255.0
    # Add a batch dimension (model expects input shape of (1, height, width, channels))
    
    img_array = np.expand_dims(img_array, axis=0)
  
    image_model = load_model(r'C:\Users\Vagos\Desktop\Thesis\Recyclable-Garbage-Classification\NeuralNetwork\colorimg\checkpoints\acc0.852_fold_4_Oversampling.keras')

    # Predict
    image_pred = image_model.predict(img_array, verbose=0)
    
    # Normalize the prediction from 0 to 1 
    predicted_class = image_pred.tolist()

    min_val = np.min(predicted_class)
    max_val = np.max(predicted_class)
    normalized_prediction = (predicted_class - min_val) / (max_val - min_val)
    
    return normalized_prediction.tolist(), class_mapping

# Example usage
if __name__ == '__main__':
    
    #image_path = r'C:\Users\Vagos\Desktop\Thesis\Recyclable-Garbage-Classification\dataset\color_img\1ic_M01T1L1C0D0.png'
    image_path = sys.argv[1]
    predicted_class, class_mapping = img_pred(image_path)
    
    # Return JSON output
    print(json.dumps({"prediction": predicted_class, "class_mapping": class_mapping}, indent=4))