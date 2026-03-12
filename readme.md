![IronHack_Logo](https://user-images.githubusercontent.com/92721547/180665853-e52e3369-9973-4c1e-8d88-1ecef1eb8e9e.png)

# Lab | Flask for Data Science Deployment

In this lab, you will deploy a pre-trained machine learning model (regression/classification) using Flask. Create a web interface that allows users to make predictions through their browser.


## Lab Instructions

### Step 1: Find and Prepare Your Data
1. Search for an interesting dataset online (Kaggle, UCI ML Repository, etc.)
2. Choose a regression or classification problem that interests you
3. Train and save your model as a `.pkl` file

### Step 3: Create Flask Application
1. Set up your Flask app and load your saved model
2. Create routes for home page (`/`) and predictions (`/predict`)
3. Handle POST requests and return predictions
4. Add proper error handling for invalid inputs

### Step 4: Build Creative Web Interface
1. Create a `templates/` folder with HTML files
2. Design an engaging and creative interface that fits your data theme
3. Build input forms that match your model's features
4. Create attractive result displays that clearly show predictions
5. Make it visually appealing and user-friendly

### Step 5: Test and Deploy
1. Test your application locally
2. Ensure all functionality works properly
3. Verify error handling and edge cases


## Deliverables

Your Flask application should demonstrate creativity in both data choice and interface design while maintaining professional functionality.

## Submission

- Upon completion, add your deliverables to git. 
- Then commit git and push your branch to the remote.
- Make a pull request and paste the PR link in the submission field in the Student Portal.

<br>

**Good luck!**
------------------------------------------------------------------------------------------
Geo ReadMe
-----------------------------------------------------------------------------------------
# Indie Music Detector 🎸

A machine learning web application that predicts the probability that a song belongs to the **Indie genre** using audio features from Spotify.

The app also visualizes the track in a **2-D genre map** and compares its audio profile to the typical Indie sound.

---

## Features

• Predict **Indie probability** from audio features  
• Analyze songs using **Spotify track links**  
• Interactive **PCA genre map visualization**  
• **Radar chart comparison** vs Indie audio profile  
• Clean **Flask web interface**

---

## Example Workflow

User enters audio features or pastes a Spotify track link.

The application:

1. extracts audio features
2. runs a trained RandomForest model
3. predicts Indie probability
4. plots the song on a genre map
5. compares the audio profile with Indie averages

---

## Technologies Used

Python  
Flask  
Scikit-learn  
Pandas  
NumPy  
Matplotlib  
Spotipy (Spotify API)

---

## Project Structure
lab-flask-ds-deployment
│
├── app.py
├── train_model.py
├── test_model.py
│
├── templates
│ └── index.html
│
├── static
│ ├── user_map.png
│ └── radar_chart.png
│
├── requirements.txt
├── .gitignore
└── README.md


---

## Run the Application

Install dependencies:


pip install -r requirements.txt


Start the server:


python app.py


Open the application:


http://127.0.0.1:5000


---

## Author

Machine Learning deployment project demonstrating:

• model serving  
• probabilistic predictions  
• data visualization  
• Spotify feature integration