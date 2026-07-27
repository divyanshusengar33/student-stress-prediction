# 🎓 Student Stress Level Prediction

## 📌 Project Objective

The objective of this project is to develop a Machine Learning model that predicts a student's stress level based on academic performance, lifestyle habits, and personal factors. By analyzing these factors, the model helps identify whether a student is likely to experience low, medium, or high stress, enabling early awareness and better decision-making.

---

# 🎯 Purpose of the Project

Student stress can negatively affect academic performance, physical health, and mental well-being. The purpose of this project is to:

- Predict student stress levels using Machine Learning.
- Analyze the impact of academic and lifestyle factors on stress.
- Compare multiple classification algorithms to identify the best-performing model.
- Build an interactive Streamlit application for real-time stress prediction.
- Demonstrate an end-to-end Machine Learning workflow from data preprocessing to deployment.

---

# 📂 Dataset Features

The dataset includes the following attributes:

- Student ID
- Age
- Gender
- Academic Year
- Study Hours Per Day
- Sleep Hours Per Day
- Screen Time Hours
- Social Media Hours
- Physical Activity Hours
- Attendance Percentage
- GPA / CGPA
- Extracurricular Hours
- Part-Time Job
- Family Support Score
- Financial Stress Score
- Relationship Status
- BMI
- Commute Time (Minutes)
- Number of Siblings
- Caffeine Cups Per Day

### Target Variable

- **Stress Level**

---

# ⚙️ Steps Followed

## 1. Data Collection

- Loaded the student stress dataset into Python using Pandas.

## 2. Data Exploration

- Displayed the dataset.
- Checked the dataset shape.
- Viewed column names.
- Examined data types.
- Generated statistical summaries.

## 3. Data Preprocessing

- Checked for missing values.
- Removed duplicate records.
- Filled missing numerical values using the median.
- Filled missing categorical values using the mode.
- Encoded categorical variables using Label Encoding.

## 4. Feature Selection

- Selected all input features.
- Separated the target variable (`stress_level`).

## 5. Train-Test Split

- Split the dataset into training and testing sets using an 80:20 ratio.

## 6. Model Training

The following Machine Learning models were trained:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- K-Nearest Neighbors (KNN)
- Support Vector Machine (SVM)
- Gaussian Naive Bayes

(Optional)

- XGBoost
- LightGBM

## 7. Model Evaluation

Each model was evaluated using:

- Accuracy Score
- Classification Report
- Confusion Matrix

## 8. Model Comparison

- Compared the accuracy of all trained models.
- Selected the best-performing model automatically.

## 9. Feature Importance

For tree-based models, feature importance was analyzed to identify the variables that contributed most to stress prediction.

## 10. Model Saving

- Saved the best-performing model using Pickle for deployment.

## 11. Streamlit Deployment

- Built an interactive Streamlit web application.
- Allowed users to enter student information.
- Predicted stress levels in real time using the saved model.

---

# 🤖 Machine Learning Algorithms Used

- Logistic Regression
- Decision Tree
- Random Forest
- K-Nearest Neighbors
- Support Vector Machine
- Gaussian Naive Bayes

---

# 📊 Evaluation Metrics

The project uses the following evaluation metrics:

- Accuracy Score
- Confusion Matrix
- Classification Report
- Feature Importance (for supported models)

---

# 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Plotly
- Streamlit
- Pickle

---

# 💻 Application Features

- User-friendly Streamlit interface
- Real-time stress prediction
- Automatic loading of the trained model
- Input validation
- Prediction result display
- Interactive charts
- Feature importance visualization (when supported)
- Responsive dashboard

---

# 📈 Expected Outcome

The application predicts the student's stress level based on the provided inputs. This prediction can assist users in understanding how academic and lifestyle factors relate to stress and encourage awareness of healthy habits.

---

# ✅ Conclusion

This project demonstrates a complete Machine Learning workflow, including data preprocessing, model training, evaluation, comparison, and deployment. Multiple classification algorithms were tested, and the best-performing model was selected for prediction. The trained model was integrated into a Streamlit web application, enabling users to predict student stress levels through an interactive interface.

The project highlights practical skills in data preprocessing, classification, model evaluation, and deployment while showcasing how Machine Learning can be applied to educational data to support stress analysis.

---

# 🚀 Future Improvements

- Train on a larger and more diverse dataset.
- Incorporate advanced models such as XGBoost and LightGBM.
- Perform hyperparameter tuning for improved performance.
- Add user authentication to the web application.
- Deploy the application on Streamlit Community Cloud.
- Store prediction history in a database.
- Generate downloadable prediction reports.
- Develop a mobile-friendly interface.

---
