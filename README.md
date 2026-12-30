# Mimir

**A hospital's listing says it has an ICU. Does the rest of its record back that up?**

Mimir checks 10,088 health facility listings in India and gives every claim one of three answers: backed up, contradicted, or we don't know.

I built it alone in 24 hours for the Hack-Nation Global AI Hackathon (Challenge 4, on Databricks).

![Mimir showing ICU claims across India: 380 corroborated, 2,557 unverified, 5 contradicted](media/overview.png)

**[Watch the 60 second demo](media/mimir-demo.mp4)** (with sound)

> **The live app is offline.** It ran on Databricks with limited credits. The video shows the real app working. Hospital names are blurred on purpose, because a red flag here means "check this", not "this hospital lied".

## The problem

Someone needs an ICU bed tonight. You have a list of 10,088 facilities, and each entry describes itself. Nobody checked.

Trust a wrong listing, and the patient goes to the wrong place. Trust nothing, and you skip good clinics that just have thin paperwork.

So the tool has to tell apart two very different things: **"the records disagree"** and **"the records are empty"**.

## The three answers

| Answer | When you get it | Claims |
|---|---|---|
| 🟢 **Corroborated** | At least 2 of 4 fields support the claim | 4,135 |
| 🔴 **Contradicted** | The listing says 0 doctors, or its own description says the service is not there | 28 |
| 🟡 **Unverified** | Not enough to say either way | 13,937 (77%) |

The four fields are description, equipment, procedures and number of doctors. A claim is one facility plus one service, such as "this hospital has an ICU". There are 18,100 of them across six services: ICU, maternity, emergency, oncology, trauma and NICU.

**An empty field never counts against a facility.** The app shows it as "no data" and moves on.

## The mistake that shaped it

My first version raised **5,113** red flags. When I looked at them, most were just missing data. I was punishing small clinics for thin paperwork, which is the exact thing I set out to avoid.

I changed the rule so that only a real conflict in the records counts. **5,113 became 28.**

One check that the new rule behaves: contradicted claims have 93% of their fields filled in on average, against 77% for unverified ones. The red flags now land on detailed records that disagree with themselves, not on empty ones.

## Rules decide, AI only quotes

![One claim opened up: the listing offers critical care but shows 0 doctors, and the AI quotes the exact lines](media/evidence.png)

- **The answer comes from plain Python rules.** No AI is involved, so the same data gives the same answer every time, and you can read every rule in [`01_trust_scorer.py`](01_trust_scorer.py).
- **The AI finds the proof.** Click a button and Llama 3.3 70B pulls the lines that relate to the claim. It has no say in the answer.
- **A person has the last word.** Someone who has called the hospital can override the answer and leave a note for the next person.

## How it fits together

```
Facility listings (Delta table)
        |
        v
01_trust_scorer.py    plain Python rules, run once as a batch
        |
        v
facility_verdicts     one row per claim (Delta table)
        |
        v
app.py                Streamlit app: search, list, map, evidence, overrides
```

| Tool | What it does here |
|---|---|
| Delta tables | Hold the listings, the answers and saved AI quotes |
| Databricks notebook | Runs the scorer. Spark loads and saves the data, and the rules run in pandas |
| Foundation Model serving | Llama 3.3 70B, for quotes only |
| Vector Search | Lets you describe the care you need in your own words (9,997 rows indexed) |
| Lakebase (Postgres) | Saves overrides, with a Delta table as backup |
| Databricks Apps, Streamlit | Host and run the app |

## What it can't tell you

- **Green does not mean true.** The data is self-reported. Green means the listing agrees with itself, not that someone visited.
- **Red does not mean lying.** "0 doctors" could be a typing mistake. It means call before you rely on it.
- **The word matching is too loose.** It looks for letters inside words, so "laboratory" counts as a maternity claim because it contains "labor", and "particular" counts as ICU because it contains "icu". That affects the totals above. I have not measured how much, and matching whole words is the first thing I would fix.
- **The AI's quotes are not checked by code.** The prompt tells it to copy exact lines, but nothing confirms that it did. The raw record sits right above the quote so you can compare.
- **I never checked it against real visits.** There is no accuracy number here because I don't have one.

Please don't use it to make real medical decisions.

## Run it yourself

You need a Databricks workspace with the Virtue Foundation facility dataset.

1. Import `01_trust_scorer.py` as a notebook and set `SRC` to your table.
2. Run every cell. It creates `workspace.default.facility_verdicts`.
3. For Databricks Apps, copy `app.yaml.example` to `app.yaml` and fill in your values. To run it elsewhere, copy `secrets.toml.example` to `.streamlit/secrets.toml`.
4. Start the app:

```
pip install -r requirements.txt
streamlit run app.py
```

Semantic search also needs a Vector Search endpoint and index. The names are at the top of `app.py`.

## Why "Mimir"

In Norse stories, Mimir guards the well of wisdom. Odin asks him for advice, but the decision stays with Odin. This works the same way.

---

Built by [Lakshya Malik](https://lakshyamalik.com). Thanks to Hack-Nation and Databricks for the challenge.
