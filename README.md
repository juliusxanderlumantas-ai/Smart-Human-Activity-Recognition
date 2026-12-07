# Smart Human Activity Recognition System

### Subject-Wise Activity Classifier & Interactive Analytics Dashboard

**CpE Elective 1 – Final Project**

Caraga State University – Cabadbaran Campus

Bachelor of Science in Computer Engineering

1st Semester, A.Y. 2026–2027

---

## 1. Project Overview

The Smart Human Activity Recognition System is a machine learning-based application designed to recognize and classify six daily physical activities using preprocessed smartphone sensor features from the UCI Human Activity Recognition Using Smartphones dataset.

The system compares two machine learning algorithms, K-Nearest Neighbors (KNN) and Random Forest, to determine which model provides better classification performance. Model selection is performed using a subject-wise validation approach to reduce data leakage and ensure a more reliable evaluation.

The selected model is integrated into an interactive Streamlit web application that allows users to predict physical activities using saved records, upload CSV files, visualize model performance, and review prediction history.

The system recognizes the following six physical activities:

- Walking
- Walking Upstairs
- Walking Downstairs
- Sitting
- Standing
- Laying

---

## 2. Problem Statement

Recognizing human physical activities from smartphone sensor data can be challenging because of the high dimensionality of sensor features, similarities between certain body movements, and overlapping sensor windows.

Traditional random data splitting may introduce data leakage when records from the same participant appear in both training and evaluation datasets. This can result in overly optimistic model performance.

Additionally, stationary activities such as sitting and standing may produce similar sensor patterns, making them difficult to distinguish.

This project addresses these challenges by implementing a subject-wise machine learning classification approach and developing an interactive application for activity recognition and performance analysis.

---

## 3. Project Objectives

### General Objective

To develop a machine learning-based human activity recognition system that classifies physical activities using smartphone sensor features and provides an interactive platform for prediction and performance visualization.

### Specific Objectives

- Classify six daily physical activities using preprocessed smartphone sensor features.
- Compare the classification performance of K-Nearest Neighbors and Random Forest.
- Implement subject-wise training, validation, and testing to prevent participant-level data leakage.
- Select the best-performing model using validation weighted F1-score.
- Evaluate the selected model using the official test dataset containing unseen volunteers.
- Develop an interactive Streamlit application for saved-record prediction and batch CSV classification.
- Present model performance through evaluation metrics, charts, and confusion matrices.
- Identify the limitations of the current prototype and opportunities for future development.

---

## 4. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Interactive web application |
| Scikit-learn | Machine learning and model evaluation |
| Pandas | Dataset processing and CSV management |
| NumPy | Numerical operations |
| Joblib | Model serialization and loading |
| Visual Studio Code | Source code development |
| GitHub | Source code management and project documentation |

---

## 5. Dataset

The project uses the UCI Human Activity Recognition Using Smartphones dataset.

The original UCI files remain in `data/UCI HAR Dataset/` in the local development environment. This project does not replace the original dataset files or recompute the 561 engineered features.

### Official Dataset Source

UCI Machine Learning Repository – Human Activity Recognition Using Smartphones

https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones

### Dataset Information

| Dataset Property | Description |
|---|---|
| Total sensor windows | 10,299 |
| Total features | 561 |
| Total volunteers | 30 |
| Participant ages | 19–48 years old |
| Activity classes | 6 |
| Official training records | 7,352 |
| Official test records | 2,947 |
| Sampling frequency | 50 Hz |
| Window duration | 2.56 seconds |
| Window overlap | 50% |
| Smartphone | Samsung Galaxy S II |
| Smartphone placement | Waist-mounted |
| Sensors | Accelerometer and gyroscope |
| Feature scaling | -1 to 1 |

According to the original dataset documentation by Anguita et al. (2013):

- Thirty volunteers performed six physical activities.
- A Samsung Galaxy S II smartphone was fixed on each participant's waist.
- Accelerometer and gyroscope signals were recorded at 50 Hz.
- Activities were performed under controlled conditions and labeled using video recordings.
- Sensor signals were divided into 2.56-second windows with 50% overlap.
- Each window contains 561 engineered features.
- The published dataset separates training and test participants.

### Activity Distribution

| Activity | Number of Records |
|---|---:|
| Walking | 1,722 |
| Walking Upstairs | 1,544 |
| Walking Downstairs | 1,406 |
| Sitting | 1,777 |
| Standing | 1,906 |
| Laying | 1,944 |
| **Total** | **10,299** |

### Dataset Limitations

- Data collection was conducted under controlled experimental conditions rather than unrestricted daily living.
- The smartphone was placed on the waist. Other positions, such as pockets, bags, or hands, are outside the original training setup.
- Participants were adults aged 19–48.
- The dataset does not specifically represent elderly individuals.
- The system has not been evaluated on elderly participants.
- The classifier processes engineered feature rows rather than raw live sensor readings.

---

## 6. Data Preparation and Subject-Wise Splitting

The project follows the official UCI dataset partition and creates an additional validation split from the official training participants.

| Dataset Partition | Volunteers | Sensor Windows |
|---|---:|---:|
| Model fitting | 16 | 5,551 |
| Validation | 5 | 1,801 |
| Official test | 9 | 2,947 |
| **Total** | **30** | **10,299** |

All sensor windows belonging to the same volunteer remain within the same partition during model selection.

This approach reduces the risk of data leakage caused by overlapping sensor windows and participant-specific movement patterns.

After selecting the best-performing algorithm, the model is retrained using all 21 official training volunteers and all 7,352 official training records.

The nine official test volunteers remain excluded from model selection and training.

---

## 7. Machine Learning Algorithms

### K-Nearest Neighbors (KNN)

K-Nearest Neighbors is a supervised machine learning classification algorithm that predicts an activity based on the labels of its nearest training examples.

The project uses five nearest neighbors (`n_neighbors=5`) as its baseline configuration.

KNN provides a straightforward comparison model because it classifies activities based on similarities between sensor feature vectors.

### Random Forest

Random Forest is a supervised machine learning algorithm that combines multiple decision trees to produce a classification result.

The project uses a Random Forest classifier containing 100 decision trees.

Random Forest can capture nonlinear relationships between sensor features and physical activity classes.

Based on the validation results, Random Forest was selected as the final model because it achieved the highest weighted F1-score.

---

## 8. Machine Learning Protocol

The `train_model.py` script keeps the official test volunteers out of model selection.

The machine learning workflow follows these steps:

1. Load the original UCI HAR training and test datasets.
2. Separate the official training volunteers into fitting and validation groups.
3. Keep all windows from an individual volunteer within the same partition.
4. Train KNN and Random Forest using the fitting dataset.
5. Evaluate both algorithms using the validation dataset.
6. Compare accuracy, precision, recall, and weighted F1-score.
7. Select the model with the highest validation weighted F1-score. Accuracy is used as a tie-breaker.
8. Retrain a new copy of the selected algorithm using the complete official training dataset.
9. Evaluate the retrained model on the official test dataset.
10. Save the trained model, evaluation metrics, per-activity results, and confusion matrices.

Validation confusion matrices are generated for both algorithms.

The official test confusion matrix is generated only for the selected model.

The results in `model_results.csv` are produced by the training script and are not manually entered.

The `test_all.py` script independently repeats the final test evaluation of the saved `model.joblib` file. It does not participate in model selection.

---

## 9. Evaluation Metrics

The following evaluation metrics are used to measure classification performance.

### Accuracy

Accuracy represents the proportion of records that were classified correctly.

### Precision

Precision measures how often the model is correct when it predicts a particular activity.

### Recall

Recall measures how successfully the model identifies records that actually belong to a particular activity.

### Weighted F1-Score

The weighted F1-score combines precision and recall while considering the number of records belonging to each activity class.

This metric is used for model selection because the dataset contains unequal numbers of records across its six activity classes.

### Training Time

Training time measures the number of seconds required to fit a machine learning model.

### Prediction Time

Prediction time measures the number of seconds required to classify records in the corresponding evaluation dataset.

The reported execution times depend on the hardware, software environment, and number of evaluated records.

---

## 10. Model Performance Results

### Validation Comparison and Official Test Evaluation

| Model | Evaluation Split | Accuracy | Precision | Recall | Weighted F1 |
|---|---|---:|---:|---:|---:|
| KNN (k=5) | Validation | 90.62% | 90.96% | 90.62% | 90.49% |
| Random Forest (100 trees) | Validation | 93.11% | 93.84% | 93.11% | 92.90% |
| Random Forest (Final Refit) | Official Test | 92.57% | 92.70% | 92.57% | 92.55% |

### Training and Prediction Times

| Model | Training Time (s) | Prediction Time (s) |
|---|---:|---:|
| KNN (k=5) | 0.1039 | 0.2887 |
| Random Forest (100 trees) | 1.1691 | 0.0455 |
| Random Forest (Final Refit) | 1.6259 | 0.0459 |

Random Forest outperformed KNN across all four validation metrics.

Although Random Forest required more training time, its prediction time was lower than KNN's on the same validation dataset.

Random Forest was selected based on its validation weighted F1-score of 92.90% and retrained using the complete official training dataset.

The final model achieved an official test accuracy of 92.57% on 2,947 sensor windows from nine previously unseen volunteers.

The official test results were not used to select the winning algorithm.

---

## 11. Per-Activity Classification Results

The following table presents the final Random Forest model's official test performance for each activity.

| Activity | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Walking | 88.77% | 97.18% | 92.78% | 496 |
| Walking Upstairs | 89.53% | 88.96% | 89.24% | 471 |
| Walking Downstairs | 96.81% | 86.67% | 91.46% | 420 |
| Sitting | 91.39% | 88.59% | 89.97% | 491 |
| Standing | 89.76% | 92.29% | 91.01% | 532 |
| Laying | 100% | 100% | 100% | 537 |

### Official Test Confusion Matrix

Rows represent actual activities, while columns represent predicted activities.

| Actual / Predicted | Walking | Upstairs | Downstairs | Sitting | Standing | Laying |
|---|---:|---:|---:|---:|---:|---:|
| Walking | 482 | 8 | 6 | 0 | 0 | 0 |
| Walking Upstairs | 46 | 419 | 6 | 0 | 0 | 0 |
| Walking Downstairs | 15 | 41 | 364 | 0 | 0 | 0 |
| Sitting | 0 | 0 | 0 | 435 | 56 | 0 |
| Standing | 0 | 0 | 0 | 41 | 491 | 0 |
| Laying | 0 | 0 | 0 | 0 | 0 | 537 |

### Key Findings

- Random Forest achieved an overall official test accuracy of 92.57%.
- Laying was the strongest activity class, with all 537 records correctly classified.
- Walking and stair-related activities achieved recall scores ranging from 86.67% to 97.18%.
- Walking downstairs had the lowest recall at 86.67%.
- Sitting and standing were the most frequently confused activity pair.
- Fifty-six sitting records were incorrectly classified as standing.
- Forty-one standing records were incorrectly classified as sitting.
- Sitting and standing accounted for 97 combined misclassifications.

These misclassifications represent incorrect model predictions rather than software errors or application malfunctions.

Similar sensor patterns between stationary activities may contribute to the difficulty of distinguishing sitting from standing.

---

## 12. Smartphone Sensors and Feature Extraction

The original dataset uses two primary smartphone sensors.

### Accelerometer

The accelerometer measures acceleration along three spatial axes. It provides information about body movement, gravity, and changes in motion.

### Gyroscope

The gyroscope measures rotational movement and provides information about changes in smartphone orientation and body motion.

### Engineered Features

The model uses 561 engineered features extracted from smartphone sensor signals.

These features include:

- Body acceleration
- Gravity acceleration
- Angular velocity
- Jerk signals
- Time-domain statistical measurements
- Frequency-domain measurements
- Fast Fourier Transform (FFT) features
- Orientation and angle measurements

The application displays a preview of the first 120 features of a selected record while using all 561 features during classification.

### Important Sensor Limitation

Direct smartphone accelerometer and gyroscope access is not available in the current Streamlit application.

The prediction and upload screens classify saved or uploaded 561-feature records. They do not perform real-time physical activity monitoring.

A live sensor implementation would require a compatible smartphone data collection pipeline, including 50 Hz signal capture, filtering, windowing, and feature extraction before the resulting feature vector could be passed to the trained model.

This live sensor pipeline is not implemented in the current prototype.

---

## 13. System Architecture

The system consists of three main components.

### Offline Model Training

The `train_model.py` script handles dataset loading, subject-wise validation, model training, algorithm selection, final evaluation, and model serialization.

### Model Inference

The trained Random Forest model is stored in `model.joblib`.

The application loads the saved model and validates input records before performing activity classification.

### Interactive Web Application

The `app.py` file contains the Streamlit interface, which provides activity prediction, CSV uploads, performance visualization, and prediction history.

### System Workflow

1. Load the UCI HAR dataset.
2. Prepare subject-wise fitting and validation partitions.
3. Train and compare KNN and Random Forest.
4. Select the best-performing model.
5. Retrain and evaluate the selected model.
6. Save the trained model and evaluation results.
7. Load the saved model into the Streamlit application.
8. Accept saved or uploaded feature records.
9. Predict physical activities.
10. Display prediction results and visual analytics.

---

## 14. Application Features

The application provides six interactive pages through its navigation sidebar.

### 1. Dashboard

The Dashboard introduces the system, displays supported activities, presents saved official test scores, and summarizes dataset information and limitations.

### 2. Predict Activity

The Predict Activity page allows users to select a saved demonstration record and classify its physical activity using the trained Random Forest model.

Its features include:

- Activity-based record selection
- Random record selection
- Optional user guesses
- Predicted activity
- Confidence visualization
- Sensor feature preview
- Session prediction statistics

### 3. Upload Records

The Upload Records page allows users to upload compatible CSV files containing the required engineered sensor features.

The system validates the uploaded data, performs batch classification, and displays the resulting activity predictions.

Users can also export prediction results.

### 4. Model Performance

The Model Performance page presents the saved machine learning evaluation results.

Its features include:

- KNN and Random Forest validation comparison
- Official test accuracy
- Weighted precision, recall, and F1-score
- Per-activity classification results
- Validation confusion matrices
- Official test confusion matrix
- Performance visualization charts

### 5. Prediction History

The Prediction History page records predictions made during the current application session.

Users can review, download, or clear their prediction history.

### 6. Dataset and Sensors

The Dataset and Sensors page provides information about the original UCI HAR dataset, smartphone sensors, engineered features, collection conditions, and system limitations.

It also explains why the current application does not directly receive live smartphone sensor readings.

### Demonstration Records

The saved demonstration records originate from the validation volunteers within the official training partition.

Because the final model is subsequently retrained using all official training volunteers, agreement on demonstration records must not be interpreted as independent official test accuracy.

The official test performance is reported separately on the Model Performance page.

---

## 15. Installation and Setup

### Prerequisites

Before running the application, ensure that the following are installed:

- Python 3.10–3.12
- Git or GitHub Desktop (optional)
- Visual Studio Code or another Python-compatible editor (optional)

### Step 1: Download or Clone the Repository

Clone the repository using:

```bash
git clone https://github.com/juliusxanderlumantas-ai/Smart-Human-Activity-Recognition.git
```

Open the downloaded project directory:

```bash
cd Smart-Human-Activity-Recognition
```

Alternatively, download the project using GitHub's Code menu and select Download ZIP.

### Step 2: Download the Dataset

Download the original dataset from:

https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones

Extract the dataset and place it inside the following project directory:

```text
data/UCI HAR Dataset/
```

Ensure that the dataset contains its original training and testing files, including:

```text
data/UCI HAR Dataset/train/X_train.txt
data/UCI HAR Dataset/train/y_train.txt
data/UCI HAR Dataset/train/subject_train.txt
data/UCI HAR Dataset/test/X_test.txt
data/UCI HAR Dataset/test/y_test.txt
data/UCI HAR Dataset/test/subject_test.txt
```

Keep the remaining original dataset files in their corresponding locations.

The complete original dataset is available through the official source and may not be included directly in the GitHub repository due to file-size limitations.

### Step 3: Install Required Dependencies

Open a terminal inside the project directory and run:

```bash
python -m pip install -r requirements.txt
```

---

## 16. How to Run the System

### Step 1: Train and Evaluate the Models

```bash
python train_model.py
```

The training script generates the trained model and supporting evaluation artifacts, including:

- `model.joblib`
- `model_results.csv`
- `per_class_metrics.csv`
- `selection_summary.json`
- Confusion matrix images and tables
- `demo_samples.csv`
- `sample_upload.csv`

If any generated artifacts are missing from the downloaded repository, run the training script after setting up the original dataset.

### Step 2: Run the Optional Final Evaluation

```bash
python test_all.py
```

This script checks the saved model using the official test dataset.

### Step 3: Start the Streamlit Application

```bash
streamlit run app.py
```

If the Streamlit command is not recognized, use:

```bash
python -m streamlit run app.py
```

To launch the application using port 8510:

```bash
python -m streamlit run app.py --server.port 8510
```

### Step 4: Open the Application

Open the local URL displayed in the terminal.

Default Streamlit URL:

http://localhost:8501

Alternative port used during development:

http://localhost:8510

The Smart Human Activity Recognition dashboard should appear once the application starts successfully.

### Step 5: Stop the Application

Press `Ctrl + C` inside the terminal to stop the Streamlit server.

---

## 17. Project Files

| File or Directory | Description |
|---|---|
| `app.py` | Main Streamlit application |
| `train_model.py` | Model training, validation, selection, and testing |
| `test_all.py` | Final evaluation of the saved model |
| `model.joblib` | Saved Random Forest classification model |
| `model_results.csv` | Validation and official test evaluation results |
| `demo_samples.csv` | Saved activity demonstration records |
| `sample_upload.csv` | Example CSV input for batch prediction |
| `per_class_metrics.csv` | Per-activity classification metrics |
| `selection_summary.json` | Model selection information |
| `requirements.txt` | Required Python dependencies |
| `README.md` | Project documentation |
| `data/UCI HAR Dataset/` | Original UCI dataset directory |

Some evaluation artifacts are generated locally by `train_model.py` and may need to be regenerated after downloading the repository.

---

## 18. Significant Code Changes and Improvements

The project incorporates several improvements to strengthen its methodology and usability.

- Model selection was moved from the official test dataset to a subject-wise validation partition of the official training data.
- The selected algorithm is retrained using every official training record.
- Official test volunteers remain excluded from model training and selection.
- The application no longer loads `X_test.txt` or recalculates the official test confusion matrix during ordinary interface interactions.
- Model performance visualizations use evaluation artifacts generated by `train_model.py`.
- Demonstration records and sample uploads originate from the training partition rather than the official test partition.
- The application uses a six-page sidebar navigation system.
- Activity descriptions, prediction confidence charts, sensor feature previews, and performance dashboards were added.
- The application explicitly informs users that uploaded records do not represent live smartphone sensor readings.
- Dataset limitations and the distinction between demonstration results and official test performance are clearly documented.

---

## 19. System Limitations

Although the developed system achieved promising benchmark classification results, several limitations remain.

- The system is trained using controlled smartphone sensor recordings.
- The dataset only represents waist-mounted smartphone placement.
- The model has not been evaluated across different smartphone positions.
- The original participants are adults aged 19–48.
- Elderly individuals and rehabilitation patients are not specifically represented or evaluated.
- The application requires preprocessed sensor feature vectors.
- Real-time smartphone sensor collection is not implemented.
- Activities with similar sensor patterns, particularly sitting and standing, may be misclassified.
- Only K-Nearest Neighbors and Random Forest were evaluated in the current implementation.
- Performance on unrestricted real-world activities has not been established.

The system is intended as an academic machine learning prototype and should not be considered a validated medical or clinical monitoring system.

---

## 20. Future Work

Future improvements may include:

- Integrating real-time smartphone accelerometer and gyroscope readings.
- Developing a compatible raw sensor preprocessing and feature extraction pipeline.
- Supporting multiple smartphone placements, including pockets, hands, and bags.
- Exploring smartwatch and wearable sensor integration.
- Collecting additional activity datasets representing broader age groups and movement patterns.
- Evaluating the system on elderly participants under appropriate research protocols.
- Exploring additional machine learning algorithms.
- Investigating deep learning approaches, including one-dimensional convolutional neural networks (1D-CNN).
- Exploring TinyML and mobile-device deployment.
- Improving the classification of similar activities, particularly sitting and standing.
- Conducting additional real-world validation outside controlled laboratory conditions.
- Developing a mobile-compatible activity recognition application.

---

## 21. Conclusion

The Smart Human Activity Recognition System demonstrates the application of machine learning in classifying human physical activities using engineered smartphone sensor features.

The project compared K-Nearest Neighbors and Random Forest using a subject-wise validation approach. Random Forest achieved the highest validation weighted F1-score of 92.90% and was selected as the final classification model.

After retraining on the complete official training dataset, Random Forest achieved an official test accuracy of 92.57%, weighted precision of 92.70%, weighted recall of 92.57%, and weighted F1-score of 92.55%.

The developed Streamlit application provides an interactive platform for saved-record activity prediction, batch CSV classification, performance visualization, and prediction history management.

Although the current prototype does not support live smartphone sensor collection, it establishes a foundation for future research and development in human activity recognition, wearable computing, and sensor-based classification.

---

## 22. Project Members

- Axel Garcia
- Lorenzo Alvin B Asibal
- Julius Xander Lumantas

### Academic Information

**University:** Caraga State University – Cabadbaran Campus

**Program:** Bachelor of Science in Computer Engineering

**Course:** CpE Elective 1

**Section:** CSUC3

**Semester:** First Semester

**Academic Year:** 2026–2027

**Project Type:** Final Machine Learning Project

---

## 23. References

### Dataset Reference

Anguita, D., Ghio, A., Oneto, L., Parra, X., & Reyes-Ortiz, J. L. (2013). A Public Domain Dataset for Human Activity Recognition Using Smartphones. European Symposium on Artificial Neural Networks, Computational Intelligence and Machine Learning (ESANN).

UCI Machine Learning Repository:

https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones

Dataset DOI:

https://doi.org/10.24432/C54S4K

### Software Documentation

- Python: https://docs.python.org/3/
- Streamlit: https://docs.streamlit.io/
- Scikit-learn: https://scikit-learn.org/
- Pandas: https://pandas.pydata.org/docs/
- NumPy: https://numpy.org/doc/
- Joblib: https://joblib.readthedocs.io/

---

## 24. Acknowledgment

The project members would like to acknowledge Caraga State University – Cabadbaran Campus and the course instructor for providing guidance and opportunities to apply machine learning concepts through practical system development.

The group also acknowledges the UCI Machine Learning Repository and the original researchers of the Human Activity Recognition Using Smartphones dataset for providing the benchmark dataset used in this project.

---

Developed as an academic final project for CpE Elective 1, A.Y. 2026–2027.

Smart Human Activity Recognition System | Machine Learning | Computer Engineering
