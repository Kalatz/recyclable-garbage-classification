from calendar import c
import subprocess
import json
import numpy as np

def run_script(command):
    """Runs a script in a separate process and captures its output."""
    
    result = subprocess.run(command, shell=True, capture_output=True, text=True)
    
    return result.stdout.strip(), result.stderr.strip()

def predictions(audio_path, image_path):
    # Define paths to Python in the two environments
    NNENV_PYTHON = "C:\\Users\\vkala\\AppData\\Local\\miniconda3\\envs\\nnenv\\python.exe" #! Change this to your actual environment path
    GPU_NNENV_PYTHON = "C:\\Users\\vkala\\AppData\\Local\\miniconda3\\envs\\gpu_nnenv\\python.exe" #! Change this to your actual environment path

    # Run audio classification
    audio_command = f"{NNENV_PYTHON} C:\\Users\\vkala\\Documents\\Recyclable-Garbage-Classification\\Prediction\\audio_classification.py {audio_path}" #! Change this to your actual script path
    audio_output, audio_error = run_script(audio_command)

    # Run image classification
    image_command = f"{GPU_NNENV_PYTHON} C:\\Users\\vkala\\Documents\\Recyclable-Garbage-Classification\\Prediction\\image_classification.py {image_path}" #! Change this to your actual script path
    image_output, image_error = run_script(image_command)

    # Process outputs
    try:
        audio_result = json.loads(audio_output)
    except json.JSONDecodeError:
        audio_result = {"error": "Invalid JSON from audio script"}
        print("Error in audio classification script output:", audio_error)

    try:
        image_result = json.loads(image_output)
    except json.JSONDecodeError:
        image_result = {"error": "Invalid JSON from image script"}
        print("Error in image classification script output:", image_error)

    # Combine results
    final_output = {
        "audio_prediction": audio_result,
        "image_prediction": image_result
    }

    return final_output

def combine_predictions(final_output):
    # Extract predictions and mappings
    audio_pred = np.array(final_output["audio_prediction"]["Material"]["prediction_probabilities"][0])
    image_pred = np.array(final_output["image_prediction"]["prediction_probabilities"][0])

    audio_mapping = final_output["audio_prediction"]["Material"]["class_mapping"]
    image_mapping = final_output["image_prediction"]["class_mapping"]

    # Define a common class order
    common_classes = ["plastic", "metal", "paper", "composite", "glass"]

    # Align image prediction order
    image_pred_reordered = np.zeros_like(audio_pred)
    for class_name in common_classes:
        if class_name in image_mapping and class_name in audio_mapping:
            audio_index = audio_mapping[class_name]
            image_index = image_mapping[class_name]
            image_pred_reordered[audio_index] = image_pred[image_index]

    # Combine predictions (e.g., averaging)
    final_prediction = (audio_pred + image_pred_reordered) / 2

    # Ensure final_prediction is in the same order as common_classes
    final_prediction_ordered = [final_prediction[audio_mapping[class_name]] for class_name in common_classes]
    audio_prediction_ordered = [audio_pred[audio_mapping[class_name]] for class_name in common_classes]
    image_prediction_ordered = [image_pred_reordered[audio_mapping[class_name]] for class_name in common_classes]

    final_class = common_classes[np.argmax(final_prediction_ordered)]

    # Output the final decision
    final_decision = {
        "final_probabilities": final_prediction_ordered,
        "predicted_class": final_class,
        "fill_predicted_class": final_output["audio_prediction"]["fill"]["predicted_class"],
        "audio_probabilities": audio_prediction_ordered,
        "image_probabilities": image_prediction_ordered,
        "Probability mapping": common_classes
    }

    return final_decision

# Example usage
if __name__ == "__main__":
    prediction_result = predictions(
        audio_path=r'C:\Users\vkala\Documents\Recyclable-Garbage-Classification\dataset\audio\1a_M01T1L1C0D0.wav', #! Change this to audio path
        image_path=r'C:\Users\vkala\Documents\Recyclable-Garbage-Classification\dataset\color_img\1ic_M01T1L1C0D0.png' #! Change this to image path
    )
    combined_result = combine_predictions(prediction_result)
    print("Combined Results:", combined_result)
    print("Material Prediction:", combined_result["predicted_class"])
    print("Fill Prediction:", prediction_result["audio_prediction"]["fill"]["predicted_class"])
    print("Class Mapping:", combined_result["Probability mapping"])
    print("Final Probabilities:", combined_result["final_probabilities"])
    print("Audio Probabilities:", combined_result["audio_probabilities"])
    print("Image Probabilities:", combined_result["image_probabilities"])
    print("Audio Prediction:", prediction_result["audio_prediction"]["Material"])
    print("Image Prediction:", prediction_result["image_prediction"])
    print("Audio Fill Prediction:", prediction_result["audio_prediction"]["fill"])