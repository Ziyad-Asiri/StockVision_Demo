# StockVision_DemoClean

![Status](https://img.shields.io/badge/status-demo-brightgreen)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Version](https://img.shields.io/badge/version-1.0.0-blue)
![License](https://img.shields.io/badge/license-Unspecified-lightgrey)

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [How It Works](#how-it-works)
- [Tech Stack](#tech-stack)
- [Installation](#installation)
- [Usage](#usage)
- [Dependencies](#dependencies)
- [System Requirements](#system-requirements)
- [Project Files](#project-files)
- [Notes](#notes)

## Overview

StockVision_DemoClean is an AI-powered platform for analyzing Saudi stock market trends and predicting short-term price movements. This demo-level system combines historical market data, technical indicators, risk-aware decision logic, and multi-timeframe analysis to help traders decide when to buy, sell, or hold.

The platform is designed specifically for the Saudi stock market and emphasizes a clean, stable presentation build with heuristic prediction logic that is easy to extend into a full machine learning pipeline.

## Key Features

- Predicts stock price direction and expected change for short-term horizons.
- Automatically analyzes historical data and technical indicators.
- Provides buy/sell/hold guidance with risk-aware position sizing.
- Uses multi-timeframe confirmation and momentum-based trend analysis.
- Visualizes candlestick charts, moving averages, and trading signals.
- Supports clean demo operation without external API dependencies.

## How It Works

StockVision_DemoClean uses a simplified agent-based workflow:

- The agent decides whether data loading and refresh are required.
- It chooses between heuristic prediction and technical indicator signals.
- It analyzes multiple timeframes to confirm strength and trend direction.
- It evaluates risk before producing entry, stop-loss, and take-profit recommendations.

The demo implementation includes:

- Market Data Loader
- Machine Learning Predictor (conceptual / demo heuristic)
- Technical Indicators Engine
- Multi-Timeframe Analyzer
- Risk Management Module
- Performance Tracking logic

## Tech Stack

- Python
- Streamlit
- pandas
- numpy
- plotly

## Installation

1. Clone or download the repository.
2. Open a terminal in the project folder.
3. Create a Python virtual environment:

```bash
python -m venv venv
```

4. Activate the virtual environment:

```powershell
venv\Scripts\Activate
```

5. Install required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the demo interface with Streamlit:

```bash
streamlit run app.py
```

Then open the local Streamlit URL shown in the terminal (usually `http://localhost:8501`).

### Example Workflow

- Select a stock from the available list.
- Review the generated candlestick charts and indicators.
- Observe the predicted price direction, probability, and risk plan.
- Use the recommendation to help guide your trading decisions.

## Dependencies

The project dependencies are listed in `requirements.txt`:

- `streamlit>=1.32`
- `pandas>=2.1`
- `numpy>=1.24`
- `plotly>=5.18`

## System Requirements

- Python 3.10 or newer
- Windows, macOS, or Linux with Python support
- Internet access is not required for the demo build once dependencies are installed

## Project Files

- `app.py` — main Streamlit application and demo logic
- `requirements.txt` — Python dependency list
- `stocks.csv` — stock metadata and listings
- `price_points.csv` — market price and volume history

## Notes

- This is a demo clean build intended for presentation and prototype use.
- The prediction engine is currently heuristic and designed to be stable for demonstration.
- The architecture is ready to extend with a full machine learning predictor and live market feeds.
