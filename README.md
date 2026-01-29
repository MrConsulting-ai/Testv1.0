# NHL Game Prediction Model

A machine learning system for predicting NHL game outcomes using team statistics and historical performance data.

## Features

- **Real-time data fetching** from the NHL API
- **Feature engineering** based on team statistics, streaks, and home/away performance
- **XGBoost classifier** for game outcome prediction
- **CLI interface** for easy interaction
- **Model persistence** for reusing trained models

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd Testv1.0

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Train the Model

Train a new prediction model using current NHL standings:

```bash
python main.py train
```

### Predict a Single Game

Predict the outcome of a specific matchup:

```bash
python main.py predict TOR BOS  # Toronto (home) vs Boston (away)
python main.py predict NYR MTL  # Rangers (home) vs Canadiens (away)
```

### Predict Upcoming Games

Get predictions for all scheduled games:

```bash
python main.py schedule
```

### View Current Standings

Display current NHL standings by division:

```bash
python main.py standings
```

## Project Structure

```
Testv1.0/
├── main.py                 # CLI entry point
├── requirements.txt        # Python dependencies
├── README.md              # This file
├── nhl_predictor/         # Main package
│   ├── __init__.py
│   ├── config.py          # Configuration settings
│   ├── data_fetcher.py    # NHL API data fetching
│   ├── preprocessing.py   # Feature engineering
│   └── model.py           # ML model training/prediction
├── data/                  # Data storage
├── models/                # Trained model storage
└── tests/                 # Unit tests
```

## How It Works

### Data Collection

The system fetches real-time data from the NHL API including:
- Team standings and records
- Goals for/against statistics
- Home/away performance
- Recent form (last 10 games)
- Current winning/losing streaks

### Feature Engineering

Features are engineered to capture team strength differentials:
- Points percentage differential
- Goals per game differential
- Home/away record comparison
- Streak momentum
- Recent form comparison

### Model

The prediction model uses XGBoost (Extreme Gradient Boosting), which is effective for tabular data and provides:
- Fast training and prediction
- Feature importance insights
- Robust handling of various data types

## Team Abbreviations

Common NHL team abbreviations:
- **Atlantic**: BOS, BUF, DET, FLA, MTL, OTT, TBL, TOR
- **Metropolitan**: CAR, CBJ, NJD, NYI, NYR, PHI, PIT, WSH
- **Central**: ARI, CHI, COL, DAL, MIN, NSH, STL, WPG
- **Pacific**: ANA, CGY, EDM, LAK, SJS, SEA, VAN, VGK

## Example Output

```
Predicting: BOS @ TOR
----------------------------------------

Boston Bruins @ Toronto Maple Leafs

Predicted Winner: TOR
Confidence: 58.3%

Win Probabilities:
  TOR (Home): 58.3%
  BOS (Away): 41.7%
```

## License

MIT License
