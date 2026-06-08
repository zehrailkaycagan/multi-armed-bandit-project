# 🎰 Multi-Armed Bandit Decision System

A production-oriented **decision optimization system** that dynamically selects the best action (arm) such as campaigns, offers, or user interventions using Multi-Armed Bandit (MAB) algorithms. The system continuously improves its decision policy based on real-time reward feedback.

---

# 🎯 Project Objective

The primary goal of this system is to:

* Dynamically select the best-performing action (arm)
* Continuously learn from reward signals
* Optimize long-term performance through exploration vs exploitation trade-offs
* Provide an end-to-end decision-making pipeline with API, database, and dashboard integration

---

# ⚙️ Key Features

* Hybrid bandit support:

  * **Epsilon-Greedy**
  * **Thompson Sampling**
* Real-time decision and reward update APIs (FastAPI)
* Persistent storage using **SQLite**
* Event logging and arm-level statistics tracking
* Interactive **Streamlit dashboard** for monitoring and analysis
* Simulation engine for algorithm benchmarking and scenario testing

---

# 🧠 System Goal

The system is designed to:

* Select the optimal arm for each decision point
* Update internal statistics based on reward feedback
* Improve decision quality over time through online learning
* Provide a fully observable decision pipeline (API + DB + UI)

---

# 🏗️ System Architecture

```text id="bandit_arch"
Client → FastAPI → Bandit Core Engine → SQLite Database
                         │
                         └────────────→ Streamlit Dashboard
```

---

# 📁 Project Structure

```text id="bandit_structure"
app/
  bandit.py           # Core bandit algorithms (epsilon-greedy, thompson sampling)
  simulation.py       # Simulation engine and scenario testing
  main.py             # FastAPI application
  utils.py            # SQLite helpers and persistence layer

dashboard/
  dashboard.py        # Streamlit analytics dashboard

data/
  bandit.db           # SQLite database (event logs + statistics)

requirements.txt
```

---

# 🚀 Quick Start

## 1. Setup Environment

```powershell id="setup_env"
cd "c:\Users\HP\Desktop\MultI-Armed Bandit Project"
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

---

# ▶️ Running the System

## API Service (Terminal 1)

```powershell id="api_run"
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

## Dashboard (Terminal 2)

```powershell id="dashboard_run"
streamlit run dashboard/dashboard.py --server.address 127.0.0.1 --server.port 8501
```

---

# 🌐 Access Points

* API Documentation: http://127.0.0.1:8000/docs
* Dashboard UI: http://127.0.0.1:8501

---

# 🔌 API Workflow

## 1. Select Arm

`POST /select_arm`

The model selects an arm based on the chosen algorithm and returns a decision identifier.

### Example Request

```json id="select_arm_request"
{
  "algorithmType": "epsilon_greedy",
  "epsilon": 0.12,
  "minEpsilon": 0.02,
  "epsilonDecay": 0.0001
}
```

---

## 2. Submit Reward

`POST /reward`

Updates the selected arm with observed reward feedback.

### Example Request

```json id="reward_request"
{
  "decisionId": "uuid",
  "armId": "C",
  "reward": 1,
  "algorithmType": "epsilon_greedy"
}
```

---

## Data Persistence

* `event_log` → Stores all decisions and outcomes
* `arm_stats` → Aggregated performance statistics per arm

---

# 🧪 Simulation Engine

The simulation module (`app/simulation.py`) provides controlled experimentation tools.

## Core Functions

* `simulateBandit()` → Single-run simulation
* `runSimulationVariations()` → Multi-scenario comparative evaluation

---

## Scenario Types

* **easy_gap** → Clear performance differences between arms
* **medium_gap** → Moderate separation between arms
* **hard_gap** → Closely competing arms

---

## Reward Modes

* **binary** → Click / no-click feedback
* **composite** → Weighted reward (click + conversion value)

---

## Recommended Experiment Settings

* Minimum iterations: **500**
* Reliable evaluation: **1000+ iterations**

---

# 📊 Dashboard Analytics

The Streamlit dashboard provides real-time insights into system performance.

## Key Metrics

1. Total decisions and overall reward rate
2. Arm selection distribution and performance
3. Learning curve over time
4. Recent window-based performance trends
5. Algorithm comparison insights

---

# 🧮 Algorithm Overview

## Epsilon-Greedy

Balances exploration and exploitation using an epsilon probability:

* Explores random arms with probability ε
* Exploits best-known arm otherwise
* Epsilon decays over time for optimization

---

## Thompson Sampling

A Bayesian approach that:

* Samples from posterior distributions
* Naturally balances exploration and exploitation
* Performs well in uncertain environments

---

# 🧩 System Behavior Notes

* Default algorithm: **epsilon-greedy**
* Thompson Sampling includes controlled exploration for robustness
* Dashboard supports both short-term and long-term trend analysis

---

# 🔍 Quality Control

Run static validation:

```powershell id="quality_check"
python -m py_compile app/main.py app/bandit.py app/simulation.py app/utils.py dashboard/dashboard.py
```

---

# 🚀 Future Improvements

* Contextual bandits (user-segment aware decisioning)
* Advanced reward modeling (revenue / LTV-based rewards)
* Experiment tracking & automated benchmarking reports
* Online learning with drift detection
* Multi-objective optimization (CTR + revenue balancing)

---

# 📌 Summary

This system demonstrates a complete **reinforcement learning-based decision engine** with:

* Online learning capability
* Production-ready API layer
* Persistent analytics storage
* Interactive monitoring dashboard
* Simulation-driven evaluation framework
