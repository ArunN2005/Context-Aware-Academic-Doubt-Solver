# Context-Aware Academic Doubt Solver
Built by Arun N and Adhithia Kumar M | Team 22 | CSE23475 Generative AI

## Setup and Run

1. `pip install -r requirements.txt && pip install fpdf2`
2. Add `OPENAI_API_KEY` to `.env` file
3. `python create_test_data.py`
4. `python ingest.py`
5. `streamlit run app.py`

## Test Cases

**Test 1 - Conceptual:**
- Subject: DSA | Topic: Binary Trees
- Doubt: What is a binary tree and what are its types?

**Test 2 - Numerical:**
- Subject: Thermodynamics | Topic: Carnot Cycle
- Doubt: Calculate the efficiency of a Carnot engine with hot reservoir 800K and cold reservoir 300K

**Test 3 - Application:**
- Subject: DBMS | Topic: SQL Joins
- Doubt: Where are SQL joins used in real applications?
