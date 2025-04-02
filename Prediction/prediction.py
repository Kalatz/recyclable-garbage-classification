import subprocess
import json
import numpy as np

def run_script(command):
    """Runs a script in a separate process and captures its output."""
    
    result = subprocess.run(command, shell=True, capture_output=True, text=True)
    
    return result.stdout.strip()

def prediction(audio_path, image_path):
    # Define paths to Python in the two environments
    NNENV_PYTHON = "C:\\Users\\Vagos\\miniconda3\\envs\\nnenv\\python.exe" # Change this to your actual path
    GPU_NNENV_PYTHON = "C:\\Users\\Vagos\\miniconda3\\envs\\gpu_nnenv\\python.exe" # Change this

    # Run audio classification
    audio_command = f"{NNENV_PYTHON} C:\\Users\\Vagos\\Desktop\\Thesis\\Recyclable-Garbage-Classification\\Prediction\\audio_classification.py {audio_path}"
    audio_output = run_script(audio_command)
    # Run image classification
    image_command = f"{GPU_NNENV_PYTHON} C:\\Users\\Vagos\\Desktop\\Thesis\\Recyclable-Garbage-Classification\\Prediction\\image_classification.py {image_path}"
    image_output = run_script(image_command)
    # Process outputs
    try:
        audio_result = json.loads(audio_output)
    except json.JSONDecodeError:
        audio_result = {"error": "Invalid JSON from audio script"}

    try:
        image_result = json.loads(image_output)
    except json.JSONDecodeError:
        image_result = {"error": "Invalid JSON from image script"}

    # Combine results
    final_output = {
        "audio_prediction": audio_result,
        "image_prediction": image_result
    }

    return final_output

def combine_predictions(final_output):
    # Extract predictions and mappings
    audio_pred = np.array(final_output["audio_prediction"]["prediction"][0])
    image_pred = np.array(final_output["image_prediction"]["prediction"][0])

    audio_mapping = final_output["audio_prediction"]["class_mapping"]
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
    final_class = common_classes[np.argmax(final_prediction)]

    # Output the final decision
    final_decision = {
        "final_probabilities": final_prediction.tolist(),
        "predicted_class": final_class
    }

    # Convert to JSON string if needed
    # final_json_output = json.dumps(final_decision, indent=4)

    return final_decision

if __name__ == "__main__":
    prediction_result = prediction(
        audio_path=r'C:\Users\Vagos\Desktop\Thesis\Recyclable-Garbage-Classification\dataset\audio\untouched_audio\1a_M01T1L1C0D0.wav',
        image_path=r'C:\Users\Vagos\Desktop\Thesis\Recyclable-Garbage-Classification\dataset\color_img\1ic_M01T1L1C0D0.png'
    )
    combined_result = combine_predictions(prediction_result)
    print(combined_result["predicted_class"])