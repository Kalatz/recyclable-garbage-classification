# %%
import tkinter as tk
import pandas as pd
import csv
import cv2
import pyaudio
import shutil
import os
import json

# %%
class DataLabelingWindow:
    def __init__(self):
        data = {'Material': 'Polyethylene Terephthalate (PET)', 'Top/Cap': 'No-N/a', 'Label': 'No-N/a', 'Contaminates': 'No-N/a', 'Deformation': 'No-N/a'}
        master = tk.Tk()
        master.title("Data Labeling Window")
        self.master = master
        self.data = data
        self.choices = {'Material': [
            'Polyethylene Terephthalate (PET)', 'High Density Polyethylene (HDPE)', 'Polyvinyl Chloride (PVC)', 'Low Density Polyethylene (LDPE)', 'Polypropylene (PP)', 'Polystyrene (PS)', 'Other Plastic (Other)',
            'Cardboard (PAP)', 'Paperboard (PAP)', 'Paper (PAP)',
            'Steel (FE)', 'Aluminium (ALU)',
            'Clear Glass (GL)', 'Green Glass (GL)', 'Brown Glass (GL)',
            'Paper/Cardboard + Plastic (C/PAP)', 'Paper/Cardboard + Plastic + Aluminum (C/PAP)',
            'Plastic + Aluminium (C/PE)',
        ],
                        'Top/Cap': ['No-N/a', 'Yes'],
                        'Label': ['No-N/a', 'Yes'],
                        'Contaminates': ['No-N/a', 'Yes'],
                        'Deformation': ['No-N/a', 'Yes']}
        
        self.interpreter = Interpreter()  # Initialize the Interpreter

        self.labels = []
        self.option_menus = []
        self.label_string = None  # Initialize label_string attribute

        self.create_widgets()

    def create_widgets(self):
        for i, (key, value) in enumerate(self.data.items()):
            label = tk.Label(self.master, text=key)
            label.grid(row=i, column=0, padx=5, pady=5)
            self.labels.append(label)

            var = tk.StringVar(self.master)
            var.set(value)
            option_menu = tk.OptionMenu(self.master, var, *self.choices[key])
            option_menu.grid(row=i, column=1, padx=5, pady=5)
            self.option_menus.append(var)

        submit_button = tk.Button(self.master, text="Submit", command=self.submit)
        submit_button.grid(row=len(self.data), columnspan=2, padx=5, pady=10)

    def submit(self):
        labels = [var.get() for var in self.option_menus]

        # Return the label string
        self.master.quit()  # Stop the main loop
        self.master.destroy()  # Close the window
        self.label_string = f"M{self.interpreter.get_key(labels[0])}T{self.interpreter.get_key(labels[1])}L{self.interpreter.get_key(labels[2])}C{self.interpreter.get_key(labels[3])}D{self.interpreter.get_key(labels[4])}"

    def label(self):
        self.master.mainloop()  # Start the Tkinter event loop
        return self.label_string # Call the submit method and return its result

# %%
class Interpreter:
    def __init__(self):
        self.interpreter = {
            "01": "Polyethylene Terephthalate (PET)",
            "02": "High Density Polyethylene (HDPE)",
            "03": "Polyvinyl Chloride (PVC)",
            "04": "Low Density Polyethylene (LDPE)",
            "05": "Polypropylene (PP)",
            "06": "Polystyrene (PS)",
            "07": "Other Plastic (Other)",
            "20": "Cardboard (PAP)",
            "21": "Paperboard (PAP)",
            "22": "Paper (PAP)",
            "40": "Steel (FE)",
            "41" : "Aluminium (ALU)",
            "70" : "Clear Glass (GL)",
            "71" : "Green Glass (GL)",
            "72" : "Brown Glass (GL)",
            "81" : "Paper/Cardboard + Plastic (C/PAP)",
            "84" : "Paper/Cardboard + Plastic + Aluminum (C/PAP)",
            "90" : 'Plastic + Aluminium (C/PE)',
            "0" : "No-N/a", "1": "Yes", 
            "M" : "Material", "T" : "Top/Cap" , "L" : "Label", "C" : "Contaminates", "D" : "Deformation",
            "M0" : "Plastic",
            "M4" : "Metal",
            "M7" : "Glass",
            "M8" : "Pap Composite",
            "M9" : "Plastic Composite"
        }

    def get_value(self, key):
        return self.interpreter.get(key)

    def get_key(self, value):
        for k, v in self.interpreter.items():
            if v == value:
                return k
                
    def description(self, string):
        print(f"{self.interpreter.get(string[0:2])} {self.interpreter.get(string[0])} {self.interpreter.get(string[1:3])} \n"
              f"{self.interpreter.get(string[4])} {self.interpreter.get(string[3])}\n"
              f"{self.interpreter.get(string[6])} {self.interpreter.get(string[5])}\n"
              f"{self.interpreter.get(string[8])} {self.interpreter.get(string[7])}\n"
              f"{self.interpreter.get(string[10])} {self.interpreter.get(string[9])}")
        return None
        
    def save_to_csv(self, csv_file_path, string, file_counter, item):
        with open(csv_file_path, mode='a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([
                file_counter, 
                item, 
                self.interpreter.get(string[1:3]), 
                self.interpreter.get(string[4]), 
                self.interpreter.get(string[6]), 
                self.interpreter.get(string[8]), 
                self.interpreter.get(string[10])
            ])
            
    def reverse_from_dataframe_row(self, row, datatype):
        """
        Reconstructs the full file name from a DataFrame row.
        The name will include the file_counter (or ID) and descriptions in a structured format.
        Example output: "1ic_M01T1L0C1D0"
        """
        if datatype not in ["a", "ic", "id", "vc", "vd", "none"]:
            raise ValueError("Invalid datatype. Allowed values are: 'a', 'ic', 'id', 'vc', 'vd', 'none'.")

        # Extract key values for each column
        file_counter = row['ID']  # Extract the ID or file counter
        material = self.get_key(row['Material'])  # M (e.g., M01 for HDPE)
        top = self.get_key(row['Top/Cap'])      # T (e.g., T0 for No Top)
        label = self.get_key(row['Label'])    # L (e.g., L0 for No Label)
        contaminates = self.get_key(row['Contaminates'])  # C (e.g., C1 for Yes)
        deformation = self.get_key(row['Deformation'])   # D (e.g., D0 for No Deformation)

        # Construct the name with the format: <ID>ic_M<Material>T<Top>L<Label>C<Contaminates>D<Deformation>
        full_name = f"{file_counter}{datatype}_M{material}T{top}L{label}C{contaminates}D{deformation}"

        # Add the appropriate file extension based on datatype
        if datatype in ["ic", "id"]:
            full_name += ".png"
        elif datatype == "a":
            full_name += ".wav"
        elif datatype == "vd":
            full_name += ".avi"
        elif datatype == "none":
            full_name = f"M{material}T{top}L{label}C{contaminates}D{deformation}"
        return full_name
# %%
def change_last_file_name(folder_path, new_name):
    # Get list of files in the folder
    files = os.listdir(folder_path)
    
    # Filter out directories
    files = [f for f in files if os.path.isfile(os.path.join(folder_path, f))]
    
    if not files:
        print("Folder is empty.")
        return
    
    # Find the most recently modified file
    most_recent_file = max(files, key=lambda f: os.path.getmtime(os.path.join(folder_path, f)))
    
    # Rename the file
    old_file_path = os.path.join(folder_path, most_recent_file)
    new_file_path = os.path.join(folder_path, new_name)
    
    os.rename(old_file_path, new_file_path)

# %%
def delete_placeholder(subfolder):
    # Construct the full path to the subfolder
    dataset_folder = "..\dataset"
    subfolder_path = os.path.join(dataset_folder, subfolder)

    # Get a list of all files in the subfolder
    files_in_subfolder = os.listdir(subfolder_path)

    # Iterate through each file in the subfolder
    for file_name in files_in_subfolder:
        # Check if the file name starts with _{file_counter} pattern
        if file_name.startswith(f'placeholder'):
            # Construct the full file path
            file_path = os.path.join(subfolder_path, file_name)

            # Delete the file
            os.remove(file_path)

# %%
def check_camera():
    # Attempt to access the camera
    cap = cv2.VideoCapture(0)  # 0 for the default camera, you can change it if needed

    # Check if the camera is opened
    if cap.isOpened():
        # Release the camera
        cap.release()
        return True
    else:
        raise Exception("Camera not detected or unable to access the camera.")

# %%
def check_microphone():
    audio = pyaudio.PyAudio()

    try:
        # Open a stream for recording
        stream = audio.open(format=pyaudio.paInt16, channels=1, rate=44100, input=True)
        stream.close()
        return True
    except Exception as e:
        audio.terminate()
        raise Exception("Microphone not detected.")

# %%
def backup_folder(file_counter):
    # Ask if the user wants to backup a folder
    response = input(f"There are {file_counter} examples at the dataset. If you want to backup the dataset type yes:")
    
    if response.lower() == 'yes':
        current_directory = os.getcwd()
        folder_path = os.path.join(current_directory, 'dataset')
        
        if not os.path.exists(folder_path):
            print("The specified folder does not exist.")
            return
                       
        # Default backup location: Documents directory
        backup_location = os.path.join(os.path.expanduser("~"), "Documents", "Backup")
        
        backup_folder_path = os.path.join(backup_location, "Backup_" + str(file_counter))
        
        # Check if the backup folder already exists
        if os.path.exists(backup_folder_path):
            print("Backup folder already exists.")
            return
    
        try:
            # Copy the contents of the original folder to the backup folder
            shutil.copytree(folder_path, backup_folder_path)
            
            print("Backup created successfully at", backup_folder_path)
        except Exception as e:
            print("An error occurred:", e)
    else:
        print("No backup performed.")
        return

# %%
def item_counts():
    
    # Read dataset csv
    input_file = 'dataset/dataset.csv'
    df = pd.read_csv(input_file)
    
    # Count the occurrences of each unique item in the first column
    item_counts = df.iloc[:, 1].value_counts().reset_index()
    item_counts.columns = ['item_name', 'number_of_samples']
    
    # Save the results to a JSONL file
    output_file = 'dataset/item_counts.jsonl'
    with open(output_file, 'w') as f:
        for _, row in item_counts.iterrows():
            json_record = row.to_dict()
            f.write(json.dumps(json_record) + '\n')
    
    print(f"Unique items list been saved to {output_file}")


