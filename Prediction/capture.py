from textwrap import fill
import cv2
import time
import os
import numpy as np
import pyrealsense2 as rs
import pyaudio
import wave
import keyboard
import sys
import logging
sys.path.append(r"C:\Users\vkala\Documents\Recyclable-Garbage-Classification\Prediction")
from prediction import predictions, combine_predictions, run_script
sys.path.append(r"C:\Users\vkala\Documents\Recyclable-Garbage-Classification\Capture")
from Helper import check_camera, check_microphone, change_last_file_name, delete_placeholder

depth = check_camera()
color = check_camera()
audio = check_microphone()  

# Directory info
current_directory = os.getcwd()
predict_data_folder = os.path.join(current_directory, 'predict_data')

# Create subfolders within the predict_data folder
subfolders = ['depth_img', 'depth_video', 'color_img', 'color_video', 'audio']
for subfolder in subfolders:
    subfolder_path = os.path.join(predict_data_folder, subfolder)
    os.makedirs(subfolder_path, exist_ok=True)

num_files = len(os.listdir(predict_data_folder+"/color_video"))
file_counter = num_files + 1

# Configure logging
logging.basicConfig(
    filename=os.path.join(predict_data_folder, 'predictions.log'),
    level=logging.INFO,
    format='%(asctime)s - %(message)s'
)

# Configure depth and color streams
pipeline = rs.pipeline()
config = rs.config()

# Get device product line for setting a supporting resolution
pipeline_wrapper = rs.pipeline_wrapper(pipeline)
pipeline_profile = config.resolve(pipeline_wrapper)
device = pipeline_profile.get_device()

# Load camera settings
advance_mode = rs.rs400_advanced_mode(device)
with open(r"..\Capture\CameraSettings.json") as json_file:
    json_str = json_file.read()
    advance_mode.load_json(json_str)
    json_file.close()  

if depth:
    config.enable_stream(rs.stream.depth, 848, 480, rs.format.z16, 30)
    
    # Define the video writer for depth frames
    depth_file = os.path.join(predict_data_folder, 'depth_video', f'placeholder.avi')
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    depth_video_writer = cv2.VideoWriter(depth_file, fourcc, 30.0, (848, 480))
    
if color:
    config.enable_stream(rs.stream.color, 848, 480, rs.format.bgr8, 30)
    
    # Define the video writer for color frames
    color_file = os.path.join(predict_data_folder, 'color_video', f'placeholder.avi')
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    color_video_writer = cv2.VideoWriter(color_file, fourcc, 30.0, (848, 480))

# Audio recording setup
if audio:
    CHUNK = 1536
    FORMAT = pyaudio.paInt16
    CHANNELS = 1
    RATE = 48000
    audio_frames = []

    audio_recorder = pyaudio.PyAudio()
    audio_stream = audio_recorder.open(format=FORMAT,
                                       channels=CHANNELS,
                                       rate=RATE,
                                       input=True,
                                       frames_per_buffer=CHUNK)

# Start streaming
pipeline.start(config)

recording = False

while True:
    # Wait for a coherent pair of frames: depth and color
    frames = pipeline.wait_for_frames()

    if recording:
        # Depth capture
        depth_frame = frames.get_depth_frame()
        
        # Filters      
        hole_filling = rs.hole_filling_filter()
        depth_frame = hole_filling.process(depth_frame)

        # Convert images to numpy arrays
        depth_image = np.asanyarray(depth_frame.get_data())

        # Apply colormap on depth image (image must be converted to 8-bit per pixel first)
        depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.045), cv2.COLORMAP_JET)
        depth_video_writer.write(depth_colormap)
        
        # Color capture
        color_frame = frames.get_color_frame()
        color_image = np.asanyarray(color_frame.get_data())
        color_video_writer.write(color_image)
        
        # Audio capture
        audio_data = audio_stream.read(CHUNK)
        audio_frames.append(audio_data)

    if keyboard.is_pressed('esc') and not recording:
        print("Esc key pressed. Exiting the loop.")
        if audio:
            # Save audio
            audio_stream.stop_stream()
            audio_stream.close()
        
        # Stop streaming
        pipeline.stop()
        if depth:
            depth_video_writer.release()
        if color:
            color_video_writer.release()
            
        # Delete Placeholder
        delete_placeholder(predict_data_folder,'depth_video')
        delete_placeholder(predict_data_folder, 'color_video')
        delete_placeholder(predict_data_folder, 'depth_img')
        delete_placeholder(predict_data_folder, 'color_img')
        delete_placeholder(predict_data_folder, 'audio')  
              
        break

    if keyboard.is_pressed('s') and not recording:  # Start recording
        print("Recording started.")
        start_time = time.time()
        recording = True
    elif recording and time.time() - start_time > 2:  # Stop recording

        pipeline.stop()
        
        # Save audio
        audio_stream.stop_stream()
        audio_stream.close()

        audio_file = os.path.join(predict_data_folder, 'audio', f'placeholder.wav')
        wf = wave.open(audio_file, 'wb')
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(audio_recorder.get_sample_size(FORMAT))
        wf.setframerate(RATE)
        wf.writeframes(b''.join(audio_frames))
        wf.close()
        audio_frames = []     
        
        # Depth video save
        depth_image_file = os.path.join(predict_data_folder, 'depth_img', f'placeholder.png')
        cv2.imwrite(depth_image_file, depth_image)
        depth_video_writer.release() 
        
        # Color video save    
        color_image_file = os.path.join(predict_data_folder, 'color_img', f'placeholder.png')
        cv2.imwrite(color_image_file, color_image)
        color_video_writer.release()

        print("Recording stopped. Running prediction...")
        
        # Run prediction
        start_prediction_time = time.time()
        prediction_result = predictions(audio_path=audio_file, image_path=color_image_file)
        end_prediction_time = time.time()
        prediction_duration = end_prediction_time - start_prediction_time

        # Logging
        combined_result = combine_predictions(prediction_result)
        predicted_class = combined_result['predicted_class']
        fill_predicted_class = combined_result['fill_predicted_class']
        final_probabilities = [round(v, 3) for v in combined_result['final_probabilities']]
        audio_probabilities = [round(v, 3) for v in combined_result['audio_probabilities']]
        image_probabilities = [round(v, 3) for v in combined_result['image_probabilities']]
        class_mapping_ledger = combined_result['Probability mapping']
        
        img_color_pred = prediction_result["image_prediction"]["predicted_class"]
        audio_pred = prediction_result["audio_prediction"]["Material"]["predicted_class"]
        fill_audio_pred = prediction_result["audio_prediction"]["fill"]["predicted_class"]
        fill_audio_probabilities = prediction_result["audio_prediction"]["fill"]["prediction_probabilities"]
        
        
        
        # Log the results using combined predictions
        logging.info(
            f"File Num {file_counter}| Prediction Time: {prediction_duration:0.2f}\n"
            f"\tPredicted Class: * {predicted_class.upper()} *  | Fill Predicted Class: {fill_predicted_class}\n"
            f"\tFinal Probabilities:\n"
            f"\t\t{', '.join([f'{cls}: {prob:0.3f}' for cls, prob in zip(class_mapping_ledger, final_probabilities)])}\n"
            f"\tAudio Prediction: * {audio_pred.upper()} * | Audio Probabilities:\n"
            f"\t\t{', '.join([f'{cls}: {prob:0.3f}' for cls, prob in zip(class_mapping_ledger, audio_probabilities)])}\n"
            f"\tImage Prediction: * {img_color_pred.upper()} *  | Image Probabilities:\n"
            f"\t\t{', '.join([f'{cls}: {prob:0.3f}' for cls, prob in zip(class_mapping_ledger, image_probabilities)])}\n"
            f"\tFill Audio Prediction: {fill_audio_pred} | Probability: {max(fill_audio_probabilities[0]):0.3f}\n" 
            )
        
        if fill_predicted_class == 'Yes':
            contamination = "contaminated"
        else:
            contamination = "not_contaminated"
   
        print(f"Predicted Classes: {predicted_class}, {contamination}")
                 
        # Change the last file name to the predicted class
        change_last_file_name(predict_data_folder + '/depth_img', f'{file_counter}_{predicted_class}_{contamination}.png')
        change_last_file_name(predict_data_folder + '/color_img', f'{file_counter}_{predicted_class}_{contamination}.png')
        change_last_file_name(predict_data_folder + '/depth_video', f'{file_counter}_{predicted_class}_{contamination}.avi')
        change_last_file_name(predict_data_folder + '/color_video', f'{file_counter}_{predicted_class}_{contamination}.avi')
        change_last_file_name(predict_data_folder + '/audio', f'{file_counter}_{predicted_class}_{contamination}.wav')        
        
        file_counter += 1
       
        recording = False
        pipeline.start(config)
        
        # Define the video writer for depth frames
        depth_file = os.path.join(predict_data_folder, 'depth_video', f'placeholder.avi')
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        depth_video_writer = cv2.VideoWriter(depth_file, fourcc, 30.0, (848, 480))            
        config.enable_stream(rs.stream.depth, 848, 480, rs.format.z16, 30)
        depth_video_writer = cv2.VideoWriter(depth_file, fourcc, 30.0, (848, 480))

        # Define the video writer for color frames
        color_file = os.path.join(predict_data_folder, 'color_video', f'placeholder.avi')
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        color_video_writer = cv2.VideoWriter(color_file, fourcc, 30.0, (848, 480))
        config.enable_stream(rs.stream.color, 848, 480, rs.format.bgr8, 30)
        color_video_writer = cv2.VideoWriter(color_file, fourcc, 30.0, (848, 480))

        # Audio recording setup
        CHUNK = 1536
        FORMAT = pyaudio.paInt16
        CHANNELS = 1
        RATE = 48000
        audio_frames = []
    
        audio_recorder = pyaudio.PyAudio()
        audio_stream = audio_recorder.open(format=FORMAT,
                                           channels=CHANNELS,
                                           rate=RATE,
                                           input=True,
                                           frames_per_buffer=CHUNK)