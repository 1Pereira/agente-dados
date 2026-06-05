# Sea Data Agent

An end-to-end data analysis and data science agent powered by a Large Language Model. The agent receives a CSV file and autonomously executes exploratory analyses, trains predictive models, detects anomalies, forecasts time series, and generates structured reports — all through natural language interaction.

## Overview

Sea Data Agent combines LLM orchestration with a complete data science pipeline. Instead of writing code manually for each analysis, the user describes what they need in plain language and the agent selects, configures, and executes the appropriate tools automatically.

The system is built on a graph-based agent architecture using LangGraph, which allows non-linear decision flows and multi-step reasoning before executing any action.

## Development Story

This project started with the Gemini API as the language model backbone. As the agent grew in complexity — more tools, longer context windows, multi-step reasoning chains — the free tier quickly became a bottleneck. Rate limits interrupted workflows mid-analysis, and the context required to maintain state across a full data science pipeline exceeded what the free quota could reliably handle.

Rather than limiting the agent's capabilities to fit within API constraints, the decision was made to move to local inference using Ollama. This shift removed external dependencies entirely and allowed the agent to run without interruptions regardless of request volume or context length. Several models were tested locally to find the right balance between reasoning quality and response speed for data analysis tasks.

The API limitation that initially felt like an obstacle ended up pushing the project toward a more robust and self-contained architecture — one that works fully offline and can be adapted to any model Ollama supports.

That said, local inference came with its own constraint: limited RAM made it impossible to run heavier, more capable models. The models tested locally delivered reasonable results but fell short of the reasoning quality that a robust model like Gemini 1.5 Pro or GPT-4 would provide. The agent's architecture is fully compatible with any LLM that supports tool calling — swapping the local model for a paid API would unlock significantly better performance across all analysis tasks, particularly in multi-step reasoning and report generation.

## Features

- Autonomous data cleaning and preprocessing
- Full exploratory data analysis (EDA)
- Correlation matrix generation
- Clustering with K-Means
- Outlier detection with Isolation Forest
- Time series forecasting with SARIMA
- Classification and regression model training
- Multi-model comparison with performance metrics
- Feature importance explanation
- Automated report generation
- Real-time streaming responses via SSE

## Architecture

The backend is built with FastAPI and exposes a streaming endpoint that sends agent responses incrementally as they are generated. The agent is orchestrated by a LangGraph StateGraph, which manages the decision loop between reasoning and tool execution.

The frontend is a React application that communicates with the backend through a conversational interface. It includes a CSV upload panel with drag-and-drop support, an interactive data table powered by AG Grid, a graph panel with lightbox visualization, conversation history, and PDF export.

```
User (React Frontend)
        |
        v
  FastAPI Backend (SSE Streaming)
        |
        v
  LangGraph StateGraph
        |
        v
  LLM (Language Model)
        |
        v
  Tool Dispatcher (12 tools)
        |
        v
  Data Pipeline (Pandas, Scikit-learn, Statsmodels)
```

## Tools

The agent has access to 12 integrated tools:

| Tool | Description |
|---|---|
| read_csv | Loads and inspects the uploaded dataset |
| tratar_dados | Handles missing values, encoding and type casting |
| analise_estatistica | Descriptive statistics and distribution analysis |
| gerar_grafico | Generates univariate and bivariate visualizations |
| gerar_matriz_correlacao | Produces a correlation heatmap |
| gerar_clusters | Segments data using K-Means clustering |
| detectar_outliers | Identifies anomalies using Isolation Forest |
| treinar_modelo | Trains classification or regression models |
| comparar_modelos | Benchmarks multiple ML algorithms |
| explicar_importancia | Extracts and visualizes feature importance |
| prever_serie_temporal | Forecasts future values using SARIMA |
| gerar_relatorio | Produces a structured analytical report |

## Tech Stack

**Backend**
- Python
- FastAPI
- LangChain
- LangGraph
- Pandas
- NumPy
- Scikit-learn
- Statsmodels

**Frontend**
- React
- AG Grid
- Axios

**Infrastructure**
- Ollama (local LLM inference)

## Getting Started

### Prerequisites

- Python 3.10 or higher
- Node.js 18 or higher
- Ollama installed and running locally

### Backend

```bash
# Clone the repository
git clone https://github.com/1Pereira/sea-data-agent
cd sea-data-agent

# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Start the backend server
uvicorn main:app --reload
```

### Frontend

```bash
cd frontend

# Install dependencies
npm install

# Start the development server
npm run dev
```

### LLM Configuration

The agent uses a local LLM via Ollama. Pull a model before starting the backend:

```bash
ollama pull qwen2.5:7b
```

You can change the model in the configuration file. Models with larger context windows perform better for multi-step data analysis tasks.

## Usage

1. Start the backend and frontend servers
2. Open the application in your browser
3. Upload a CSV file using the drag-and-drop panel
4. Describe what you want to analyze in natural language
5. The agent will autonomously select and execute the appropriate tools
6. Results, charts and reports are displayed inline in the conversation

### Example prompts

- "Give me a complete exploratory analysis of this dataset"
- "Train a classification model and show me the most important features"
- "Detect outliers and explain which records are anomalous"
- "Forecast the next 6 months of sales based on the historical data"
- "Compare Random Forest, XGBoost and Logistic Regression on this data"

## Project Structure

```
agente-dados/
├── main.py                 # FastAPI application and agent orchestration
├── graficos/               # Local storage for generated charts
├── uploads/                # Temporary storage for uploaded CSV files
├── .env                    # Environment variables (API keys, model config)
├── requirements.txt        # Python dependencies
├── resposta.json           # Cached agent response (debug/inspection)
├── frontend/
│   ├── src/
│   │   ├── assets/
│   │   │   └── react.svg
│   │   ├── services/
│   │   │   └── api.js      # API communication layer
│   │   ├── App.jsx         # Main application component
│   │   ├── App.css
│   │   ├── main.jsx        # React entry point
│   │   └── index.css
│   ├── public/
│   ├── index.html
│   ├── vite.config.js
│   └── package.json
└── README.md
```

## License

This project is licensed under the MIT License.