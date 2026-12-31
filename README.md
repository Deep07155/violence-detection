# 🛡️ Real-Life Violence Detection System

Upload a short video, and a deep learning model checks whether it contains violence. Built with a **MoBiLSTM** model (MobileNetV2 + Bidirectional LSTM) and **Streamlit**.

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://violence-detection-app.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-orange?logo=tensorflow&logoColor=white)
![Test accuracy](https://img.shields.io/badge/Test%20accuracy-93%25-brightgreen)

## 🌐 Live Demo

**https://violence-detection-app.streamlit.app/**

> The app runs on Streamlit's free plan and sleeps after 12 hours without visitors. If you see the sleep page, click **Yes, get this app back up!**

## ✨ Features

- Upload MP4, AVI, MOV, MKV or WebM videos (up to 200 MB)
- Violence / non-violence verdict with a confidence gauge
- Timeline that shows which parts of a longer video look violent
- Adjustable detection threshold
- Video details, recent analyses and a downloadable JSON report

## ⚙️ How It Works

```text
Video  →  16 sampled frames  →  64×64 RGB  →  MobileNetV2 + BiLSTM  →  Verdict
```

The model scores the whole clip. Longer videos are also split into up to 8 segments, and each segment is scored for the timeline.

## 🧠 Model

| Item | Details |
|---|---|
| Dataset | [Real Life Violence Situations](https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-situations-dataset) (about 2,000 videos, two balanced classes) |
| Architecture | MobileNetV2 (ImageNet weights, last 40 layers fine-tuned) + Bidirectional LSTM |
| Input | 16 frames, 64×64 pixels, RGB |
| Classes | `NonViolence`, `Violence` |
| Split | 1,799 training videos, 200 test videos |
| Test accuracy | **93%** |
| Precision / Recall / F1 | 0.93 (macro average) |

The training code is in `models/Real_Life_Violence_Detation .ipynb` (trained on Kaggle).

## 📁 Project Structure

```text
violence-detection/
├── streamlit_app.py        # Web app (start here)
├── requirements.txt
├── .streamlit/
│   └── config.toml         # Theme and upload limit
├── backend/
│   ├── __init__.py
│   ├── config.py           # Image size, classes, limits
│   ├── video_utils.py      # Frame extraction and preprocessing
│   └── model_service.py    # Loads the model and predicts
└── models/
    ├── Real_Life_Violence_Detation_MoBiLSTM_model.h5
    └── Real_Life_Violence_Detation .ipynb
```

## 💻 Run Locally

You need **Python 3.12**.

```bash
git clone https://github.com/Deep07155/violence-detection.git
cd violence-detection
python -m venv .venv
```

Activate the environment:

```bash
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Linux / macOS
```

Install and start:

```bash
pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

Open http://localhost:8501. On an Apple silicon Mac, change `tensorflow-cpu` to `tensorflow` in `requirements.txt` before installing.

## ☁️ Deploy on Streamlit Community Cloud

1. Push the project to GitHub.
2. On [share.streamlit.io](https://share.streamlit.io), create an app with `streamlit_app.py` as the main file.
3. Under **Advanced settings**, choose **Python 3.12**, then deploy.

## 🔧 Troubleshooting

| Problem | Fix |
|---|---|
| `object has no attribute '_tf_api_names'` | Keep `numpy<2.6` in `requirements.txt` |
| `No matching distribution found for tensorflow-cpu` | Use Python 3.12 |
| Video cannot be read | Convert it to MP4 (H.264) and try again |
| "Oh no" or resource limit message | Reboot the app from **Manage app** and check the logs |

## ⚠️ Limitations

- Only 16 frames are sampled per clip or segment, so very quick actions can be missed.
- The model looks at video only, not sound.
- It can confuse rough sports or play-fighting with violence, and poor lighting or odd camera angles can affect results.
- The 93% score comes from the same dataset used for training, so accuracy on other footage may be lower.
- It is not a real-time surveillance system.

## 🔮 Future Improvements

- [ ] Test on videos from other sources
- [ ] Sample more frames from long videos
- [ ] Add webcam or CCTV stream analysis
- [ ] Make predictions faster (for example, with TensorFlow Lite)

## 👨‍💻 Author

**Deep Panchal**, AI/ML Developer | Python Developer

GitHub: [@Deep07155](https://github.com/Deep07155)

⭐ If you find this project useful, please give it a star.

---

**Disclaimer:** This project is for educational, research and demonstration purposes. Its predictions should not be the sole basis for security decisions or legal judgments.
