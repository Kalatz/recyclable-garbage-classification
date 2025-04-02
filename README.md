# Recyclable Garbage Classification

This repository contains the code and resources for my thesis on recyclable garbage classification. The project involves data collection, preprocessing, and training machine learning models to classify different types of recyclable garbage.

## Table of Contents

- [Recyclable Garbage Classification](#recyclable-garbage-classification)
  - [Table of Contents](#table-of-contents)
  - [Project Structure](#project-structure)
  - [Installation](#installation)
  - [Usage](#usage)
    - [Data Collection](#data-collection)
    - [Data Preprocessing](#data-preprocessing)
    - [Model Training](#model-training)
    - [Evaluation](#evaluation)
  - [Contributing](#contributing)
  - [License](#license)

## Project Structure

- `Capture/`: Contains scripts for capturing and processing data.
- `DataExploration/`: Contains scripts and data for exploring the dataset.
- `NeuralNetwork/`: Contains scripts and models for training neural networks.
- `dataset/`: Contains the dataset and processed data files.
- `.gitignore`: Specifies files and directories to be ignored by git.
- `README.md`: This file.

## Installation

To set up the project, follow these steps:

1. Clone the repository:
    ```sh
    git clone https://github.com/yourusername/Recyclable-Garbage-Classification.git
    cd Recyclable-Garbage-Classification
    ```

2. Install the required dependencies:
    ```sh
    pip install -r requirements.txt
    ```

## Usage

### Data Collection

The `Capture/Helper.py` script contains functions for capturing and processing data. For example, the `item_counts` function reads a dataset CSV file, counts the occurrences of each unique item, and saves the results to a JSONL file.

### Data Preprocessing

Data preprocessing scripts can be found in the `DataExploration/` directory. These scripts help in cleaning and preparing the data for model training.

### Model Training

The `NeuralNetwork/` directory contains scripts and models for training neural networks. You can find different models and their checkpoints in this directory.

### Evaluation

Evaluation scripts and notebooks can be found in the `DataExploration/` directory. These scripts help in evaluating the performance of the trained models.

## Contributing

Contributions are welcome! Please follow these steps to contribute:

1. Fork the repository.
2. Create a new branch (`git checkout -b feature-branch`).
3. Make your changes.
4. Commit your changes (`git commit -m 'Add some feature'`).
5. Push to the branch (`git push origin feature-branch`).
6. Open a pull request.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.