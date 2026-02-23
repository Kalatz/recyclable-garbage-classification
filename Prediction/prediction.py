import subprocess
import json
import numpy as np
import os
import sys
from pathlib import Path

def run_script(command):
    """Execute a subprocess command and return stripped stdout/stderr."""
    
    result = subprocess.run(command, capture_output=True, text=True)
    
    return result.stdout.strip(), result.stderr.strip()

def predictions(audio_path, image_path):
    """Run audio and image classifiers and return their JSON-decoded outputs."""
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent

    nnenv_python = os.environ.get("NNENV_PYTHON", sys.executable)
    gpu_nnenv_python = os.environ.get("GPU_NNENV_PYTHON", sys.executable)
    audio_classification_path = script_dir / "audio_classification.py"
    image_classification_path = script_dir / "image_classification.py"

    # Run audio classification
    audio_command = [str(nnenv_python), str(audio_classification_path), str(audio_path)]
    audio_output, audio_error = run_script(audio_command)
    
    # Run image classification
    image_command = [str(gpu_nnenv_python), str(image_classification_path), str(image_path)]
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
    """Align class orders and average audio/image probabilities into one decision."""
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
    repo_root = Path(__file__).resolve().parent.parent
    prediction_result = predictions(
        audio_path=repo_root / 'dataset' / 'audio' / 'untouched_audio' / '1a_M01T1L1C0D0.wav',
        image_path=repo_root / 'dataset' / 'color_img' / '1ic_M01T1L1C0D0.png'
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