# RecommendationS# 🎵 AI-Powered Music Recommendation System

An intelligent music recommendation web application that suggests similar songs based on user preferences using Machine Learning and Natural Language Processing (NLP) techniques.

## 📌 Project Overview

The AI-Powered Music Recommendation System helps users discover songs they may enjoy by analyzing song information and calculating similarities between music tracks.

It uses **TF-IDF Vectorization** and **Cosine Similarity** to recommend songs with similar characteristics.

## 🚀 Features

- 🎧 Search and select songs.
- 🤖 AI-powered music recommendations.
- 🎵 Get recommendations based on song similarity.
- ⚡ Fast recommendation generation.
- 🌐 User-friendly web interface.
- 🔍 Discover new music based on your interests.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Backend programming |
| Flask | Web framework |
| Pandas | Data processing |
| Scikit-learn | Machine Learning |
| TF-IDF | Text feature extraction |
| Cosine Similarity | Similarity calculation |
| HTML | Frontend structure |
| CSS | Frontend styling |

## ⚙️ How It Works

1. Load and preprocess the music dataset.
2. Extract relevant song information.
3. Convert text features into numerical vectors using TF-IDF.
4. Calculate similarity scores using Cosine Similarity.
5. Identify songs with the highest similarity scores.
6. Display recommended songs to the user.

## 📂 Project Structure

```text
MUSICRECOMMENDATION/
│
├── app.py
├── model.py
├── dataset/
│   └── songs.csv
├── templates/
│   └── index.html
├── static/
│   └── style.css
├── requirements.txt
└── README.md
```

*Note: Adjust the folder structure according to your actual project files.*

## 💻 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/faizal-afk/MUSICRECOMMENDATION.git
```

### 2. Navigate to the Project Folder

```bash
cd MUSICRECOMMENDATION
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
python app.py
```

### 5. Open in Browser

```text
http://127.0.0.1:5000/
```

## 🧠 Machine Learning Concepts

- Natural Language Processing (NLP)
- TF-IDF Vectorization
- Cosine Similarity
- Content-Based Filtering
- Data Preprocessing

## 🎯 Future Enhancements

- Spotify API integration.
- Personalized recommendations.
- User login and registration.
- Playlist creation.
- Music preview and playback.
- Improved recommendation accuracy.

## 👨‍💻 Author

**Mohamed Faizal**

- GitHub: https://github.com/faizal-afk

## ⭐ Support

If you find this project interesting, consider giving this repository a star!

---
<img width="870" height="485" alt="image" src="https://github.com/user-attachments/assets/6a108409-32af-4fdb-8f5b-17cb465f242b" />

**Built with Python, Flask, and Machine Learning ❤️**
