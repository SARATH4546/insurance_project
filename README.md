# 🏥 Insurance Prediction API

A machine learning–powered REST API that predicts insurance charges based on user inputs. Built with Python, Flask, and scikit-learn, and fully containerized with Docker for easy deployment.

---

## 📌 Table of Contents

- [Overview](#overview)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Local Setup](#local-setup)
  - [Docker Setup](#docker-setup)
- [API Usage](#api-usage)
- [Environment Variables](#environment-variables)
- [Running Tests](#running-tests)
- [Contributing](#contributing)
- [License](#license)

---

## Overview

This project provides a production-ready REST API for predicting insurance charges using a trained machine learning model. It accepts patient/policyholder details as input and returns a predicted insurance cost. The app is served via **Gunicorn** (4 workers) on port `5000` and is designed to be deployed using Docker.

---

## Tech Stack

| Category       | Technology                          |
|----------------|--------------------------------------|
| Language       | Python 3.9                           |
| ML Framework   | scikit-learn                         |
| Data Processing| pandas                               |
| API Framework  | Flask                                |
| ASGI Server    | Gunicorn + Uvicorn                   |
| Validation     | Pydantic                             |
| Testing        | pytest                               |
| Containerization | Docker & Docker Compose            |
| Config         | python-dotenv                        |

---

## Project Structure

```
insurance_project/
│
├── data/                   # Raw and processed datasets
├── models/                 # Saved trained ML models (.pkl / .joblib)
├── src/
│   └── predict_api.py      # Flask application & prediction endpoints
├── tests/                  # Unit and integration tests
│
├── .env                    # Environment variables (not committed)
├── Dockerfile              # Docker image definition
├── docker-compose.yml      # Multi-container orchestration
└── requirements.txt        # Python dependencies
```

---

## Getting Started

### Prerequisites

- Python 3.9+
- pip
- Docker & Docker Compose (for containerized setup)

---

### Local Setup

1. **Clone the repository**

```bash
git clone https://github.com/SARATH4546/insurance_project.git
cd insurance_project
```

2. **Create a virtual environment**

```bash
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
```

3. **Install dependencies**

```bash
pip install -r requirements.txt
```

4. **Set up environment variables**

```bash
cp .env.example .env
# Edit .env with your configuration
```

5. **Run the Flask app**

```bash
python src/predict_api.py
```

The API will be available at `http://localhost:5000`.

---

### Docker Setup

1. **Build and start the container**

```bash
docker-compose up --build
```

2. **Access the API**

```
http://localhost:5000
```

3. **Stop the containers**

```bash
docker-compose down
```

---

## API Usage

### `POST /predict`

Predict insurance charges for a given policyholder.

**Request Body (JSON):**

```json
{
  "age": 28,
  "sex": "male",
  "bmi": 24.5,
  "children": 1,
  "smoker": "no",
  "region": "southeast"
}
```

**Response:**

```json
{
  "predicted_charges": 4512.73
}
```

### `GET /health`

Returns API health status.

```json
{
  "status": "ok"
}
```

---

## Environment Variables

Create a `.env` file in the project root. Example:

```env
FLASK_ENV=production
MODEL_PATH=models/insurance_model.pkl
```

> ⚠️ Never commit your `.env` file. It is already listed in `.gitignore`.

---

## Running Tests

```bash
pytest tests/
```

To run with verbose output:

```bash
pytest tests/ -v
```

---

## Contributing

Contributions are welcome! To get started:

1. Fork the repository
2. Create a new branch (`git checkout -b feature/your-feature`)
3. Commit your changes (`git commit -m 'Add your feature'`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Open a Pull Request

---

## License

This project is open source and available under the [MIT License](LICENSE).

---

> Built by [SARATH4546](https://github.com/SARATH4546) · Vignan's Institute of Information and Technology, AI Branch
