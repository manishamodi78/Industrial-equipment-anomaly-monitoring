# Industrial Equipment Anomaly Monitoring

## Project Abstract

This project focuses on identifying abnormal operating conditions in industrial equipment using historical sensor readings.

The system analyzes sensor parameters such as Temperature, Pressure, Vibration and Humidity to identify unusual equipment behaviour.

It uses machine learning anomaly detection techniques to detect abnormal conditions and supports preventive maintenance planning.

## Project Objectives

- Collect industrial equipment sensor data.
- Clean and preprocess sensor data.
- Perform statistical sensor analysis.
- Understand sensor behaviour using visualization.
- Apply feature engineering techniques.
- Develop machine learning anomaly detection models.
- Compare model performance.
- Create an interactive monitoring dashboard.

## Keywords

- Isolation Forest
- One-Class SVM
- Local Outlier Factor (LOF)
- Sensor Analytics
- Anomaly Detection
- Statistical Analysis
- Predictive Maintenance

## Project Modules

### Module 1: Industrial Sensor Dataset Collection

- Load industrial equipment dataset.
- Understand dataset structure.
- Check rows, columns and data types.
- Identify equipment types and locations.

### Module 2: Sensor Data Cleaning and Preprocessing

- Check missing values.
- Identify duplicate records.
- Handle missing values.
- Remove duplicate records.
- Save cleaned dataset.

### Module 3: Statistical Sensor Analysis

- Calculate Mean, Median and Mode.
- Find Minimum and Maximum values.
- Calculate Standard Deviation.
- Compare Normal and Faulty equipment.
- Perform sensor data visualization.

### Module 4: Feature Engineering

- Apply One-Hot Encoding.
- Convert categorical data into numerical data.
- Select input features.
- Separate target variable.
- Prepare dataset for machine learning.

### Module 5: Anomaly Detection Model Development

- Train Isolation Forest.
- Train One-Class SVM.
- Train Local Outlier Factor (LOF).
- Predict abnormal equipment conditions.

### Module 6: Abnormality Scoring and Evaluation

- Calculate Accuracy.
- Calculate Precision.
- Calculate Recall.
- Calculate F1 Score.
- Compare all three models.
- Select the best model using F1 Score.

### Module 7: Equipment Monitoring Dashboard

- Save trained machine learning models.
- Prepare dashboard dataset.
- Develop Streamlit dashboard.
- Display equipment conditions.
- Compare model predictions.
- Download monitoring report.

## Machine Learning Models

This project uses three anomaly detection algorithms:

1. Isolation Forest
2. One-Class SVM
3. Local Outlier Factor (LOF)

## Sensor Parameters

The system analyzes the following sensor readings:

- Temperature
- Pressure
- Vibration
- Humidity

It also uses equipment and location information.

## Dashboard Features

The Streamlit dashboard includes:

1. Equipment Overview
2. Equipment and Location Filters
3. Sensor Readings
4. Sensor Analysis
5. Machine Learning Model Comparison
6. Actual vs Predicted Status
7. Equipment Monitoring Report
8. Download CSV Report

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib
- Jupyter Notebook

## Project Structure

```text
Industrial-Equipment-Anomaly-Monitoring/
│
├── app.py
├── jupyter.ipynb
├── notebook.ipynb
│
├── equipment_anomaly_data.csv
├── equipment_anomaly_data2.csv
├── cleaned_equipment.csv
├── processed_equipment_data.csv
├── dashboard_data.csv
│
├── equipment_models.pkl
│
└── README.md
```

## Installation and Setup

### Step 1: Clone Repository

```bash
git clone https://github.com/manishamodi78/Industrial-equipment-anomaly-monitoring.git
```

### Step 2: Open Project Folder

```bash
cd industrial-equipment-anomaly-monitoring
```

### Step 3: Install Required Libraries

```bash
pip install pandas numpy scikit-learn matplotlib seaborn streamlit joblib jupyter
```

### Step 4: Run Jupyter Notebook

```bash
jupyter notebook
```

Open `jupyter.ipynb` to explore the complete project workflow.

### Step 5: Run Streamlit Dashboard

```bash
streamlit run app.py
```

## Project Duration

**15 Days**

The project was developed through a day-wise process, starting with dataset collection and ending with the final monitoring dashboard.

## Expected Outcome

The project identifies unusual industrial equipment conditions using machine learning models.

It provides sensor analysis, model comparison and equipment monitoring through an interactive Streamlit dashboard.

The system supports early identification of abnormal equipment behaviour and preventive maintenance planning.

## Project Details

**Project Name:** Industrial Equipment Anomaly Monitoring

**Project Category:** Machine Learning

**Project Type:** Anomaly Detection

**Dashboard:** Streamlit

**Duration:** 15 Days

---

If you find this project useful, consider giving it a star!