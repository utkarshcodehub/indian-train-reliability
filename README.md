# Indian Train Reliability Intelligence

**Day 06 of the 21-Day Build Challenge**

🔗 **Live:** [indian-train-reliability.streamlit.app](https://indian-train-reliability.streamlit.app)

---

## What It Does

Indian Railways runs 13,000+ trains daily. Most delay data is buried in raw tables. This app surfaces it as actionable intelligence — reliability scores per train, station delay profiles, route comparisons, and a delay cascade tracker that shows how a delay at one station propagates downstream.

Built with a departure board aesthetic — dark navy, amber accents, monospace fonts. Looks like the thing it's analysing.

---

## Features

- **Train Reliability Score** — composite score from on-time percentage, average delay, and cancellation rate
- **Station Delay DNA** — each station's delay fingerprint: which trains it holds up most, at what times
- **Delay Cascade Tracker** — how delays at upstream stations affect downstream arrivals
- **Route Intelligence** — compare two routes on reliability, typical delay windows, best/worst trains
- **Prediction component** — estimated delay for a given train at a given station based on historical patterns

---

## Stack

| Tool | Use |
|------|-----|
| Python | Core logic |
| Streamlit | UI (4-tab layout) |
| Plotly | All charts |
| Pandas | Data processing |
| Kaggle dataset | Historical Indian Railways delay data |

---

## Data Schema

```
train_number, train_name, station_code, station_name,
average_delay_minutes, pct_right_time, pct_slight_delay,
pct_significant_delay, pct_cancelled_unknown,
scraped_at, source_url
```

Source: [Indian Railways Delay Dataset — Kaggle](https://www.kaggle.com)

---

## How to Run Locally

```bash
git clone https://github.com/yourusername/21-day-build-challenge
cd day-06-train-reliability
pip install -r requirements.txt
# Download the dataset from Kaggle and place it as data/train_delays.csv
streamlit run app.py
```

---

## What I Learned

- Planning before coding pays off — Day 6 was the first day I wrote a complete feature plan before touching the editor, and the build was noticeably smoother
- Shared `PLOT_LAYOUT` dicts in Plotly need care: duplicate keys (like `margin` set both in the base dict and per-chart) cause silent conflicts that only surface at runtime
- A UI theme that matches the domain (departure board for a train app) makes the project feel intentional rather than assembled
