# MAR Data Mining Decision Support Dashboard

> **SIMULATED DATA — FOR SYSTEM DEVELOPMENT AND TESTING ONLY. NOT ACTUAL COMPANY RECORDS.**

Capstone Project 1: *Data Mining-Based Analysis of Service Demand and Project Cost Patterns for MAR Installation & Fabrication Services Using an Interactive Decision Support Dashboard.*
Research domain: Business, Retail, and MSMEs.

The dashboard currently runs on a **simulated** dataset of 150 projects for a fictional version of MAR Installation & Fabrication Services. Nothing shown by this app is a finding about the real business. See `DATASET_README.docx` for how the data were generated and their limitations.

## Project structure

```
MAR-Data-Mining-Dashboard/
├── app.py                              # Streamlit dashboard (data loading, models, 6 modules)
├── requirements.txt                    # Python dependencies
├── MAR_Simulated_Project_Records.csv   # Simulated dataset (150 records)
├── DATASET_README.docx                 # Data dictionary, generation method, limitations
└── README.md
```

## Dashboard modules

| Module | What it does |
|---|---|
| 1. Data Exploration | KPI cards, distributions, missing values, dataset table, summary statistics |
| 2. Data Mining Analysis | Regression (baseline, log-log Linear Regression, Random Forest, 5-fold CV), K-Means clustering (elbow, silhouette, PCA view, profiles), monthly demand with a baseline forecast |
| 3. Interactive Visualization | Cost by service, cost composition, size vs cost, location, customers and leads, seasonality, yearly demand, drill-down |
| 4. Interpretation | Plain-language statements generated from the filtered data |
| 5. Decision Support | Cost estimator with a likely range, rule-based recommended actions, projects that overran their estimate |
| 6. Reporting | Download filtered CSV, Excel summary workbook, printable HTML report (print to PDF) |

Sidebar filters (date range, service, customer type, barangay, status) apply to all modules except model training, which always uses every completed record.

## Run locally

```bash
python -m venv venv
venv\Scripts\activate          # Windows  (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push this folder to a GitHub repository.
2. Go to https://share.streamlit.io, sign in with GitHub, and choose **Create app**.
3. Select the repository and branch, set the main file to `app.py`, and deploy.

Keep the CSV in the same folder as `app.py`.

## Replacing the simulated data with real records

1. Get written permission from the owner of MAR and anonymize customers.
2. Encode the records using the same column names as the CSV (`Project_ID`, `Request_Date`, `Service_Type`, `Customer_Type`, `Barangay`, `Project_Size_Sqm`, `Material_Cost`, `Labor_Cost`, `Other_Cost`, `Estimated_Cost`, `Actual_Cost`, `Project_Status`, `Completion_Days`, `Payment_Status`, `Lead_Source`, `Data_Label`).
3. Replace `MAR_Simulated_Project_Records.csv`, update the `LABEL` text in `app.py`, and report results only from the real data.

## Limitations

- Results describe the simulation rules, not the real business.
- Simulated costs follow clean size-based rules, so model scores will probably look better than they would on real records.
- With about 150 projects, the demand forecast is only a simple baseline and monthly counts are small.
- Seasonality, prices and service mix in the dataset are assumptions.
