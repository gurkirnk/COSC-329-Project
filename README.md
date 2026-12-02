# Bayesian Study Planner

A small Bayesian **decision network** (10 chance variables and 1 decision node)
that picks one of four study actions for today and writes it to a dedicated
Google Calendar. It takes exam dates, concept difficulties, quiz scores and the
student's current stress as input, infers the probability of exam success and
end-of-day stress for every action, and takes the action with the highest
expected utility.

COSC 329 course project.

---

## Contents

1. [Quick start](#quick-start)
2. [Network structure](#network-structure)
3. [Variables](#variables)
4. [CPTs](#cpts)
5. [Inference](#inference)
6. [Utility and decision](#utility-and-decision)
7. [Actions and calendar output](#actions-and-calendar-output)
8. [Scenarios](#scenarios)
9. [Dynamic re-planning](#dynamic-re-planning)
10. [Parameter tuning](#parameter-tuning)
11. [Sensitivity analysis](#sensitivity-analysis)
12. [Limitations](#limitations)
13. [Repository layout](#repository-layout)

---

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest                                               # unit + scenario tests
python -m planner.main --list-scenarios
python -m planner.main --scenario "One weak spot" --dry-run
python -m planner.main --simulate 14 --plot figures/timelines.png
```

No Google account is needed for any of the above: they use the in-memory
`MockCalendar`, and `--dry-run` prints the exact API payloads instead of
sending them.

### Live run against Google Calendar

1. In Google Cloud Console, enable the **Google Calendar API**, create an OAuth
   client of type **Desktop app** and download it as `credentials.json` into the
   repository root (it is git-ignored).
2. Copy `exams.example.yaml` to `exams.yaml` and fill in your concepts, quiz
   scores and current stress.
3. Preview, then run:

```bash
python -m planner.main --live --dry-run   # reads your calendar, writes nothing
python -m planner.main --live             # writes to the "Study Planner" calendar
```

Scopes requested: `calendar.events` and `calendar.readonly` (needed for
free/busy).

---

## Network structure

```mermaid
flowchart TB
    DA([Difficulty A]):::ev --> MA([Mastery A]):::lat
    DB([Difficulty B]):::ev --> MB([Mastery B]):::lat
    DC([Difficulty C]):::ev --> MC([Mastery C]):::lat
    QA[/quiz A/]:::soft -.soft evidence.-> MA
    QB[/quiz B/]:::soft -.soft evidence.-> MB
    QC[/quiz C/]:::soft -.soft evidence.-> MC
    MA --> ES([Exam success]):::q
    MB --> ES
    MC --> ES
    ACT[Action<br/>Intense5h · Targeted2h · Light1h · Rest]:::dec --> ES
    ACT --> ST([End stress]):::q
    DL([Days left]):::ev --> ES
    DL --> ST
    CS([Current stress]):::ev --> ST
    ES --> U{{"U(E, S)"}}:::util
    ST --> U

    classDef ev fill:#d6dbdf,stroke:#566573
    classDef lat fill:#ffffff,stroke:#566573
    classDef q fill:#ffffff,stroke:#c0392b,stroke-width:3px
    classDef dec fill:#fdebd0,stroke:#e67e22
    classDef util fill:#d5f5e3,stroke:#27ae60
    classDef soft fill:#ffffff,stroke:#999,stroke-dasharray:3 3
```

Grey = evidence, white = latent, red outline = query, orange rectangle =
decision, green hexagon = utility. Quiz scores are not nodes; they enter as
virtual (soft) evidence on the mastery nodes.

`Action` has no parents, so conditioning on `Action = a` equals intervening on
it, which makes `EU(a)` well defined. It is a parent of **both** outcome nodes;
otherwise every action would have the same EU (gap 1 in the plan).

## Variables

| Variable | States | Role |
|---|---|---|
| `D_A`, `D_B`, `D_C` (Difficulty) | Easy / Medium / Hard | Evidence, from the user or syllabus rating |
| `M_A`, `M_B`, `M_C` (Mastery) | Low / High | **Latent**; parent is `D_i`; soft evidence from quiz scores |
| `DaysLeft` | 1–2 / 3–7 / 8+ | Evidence, computed from the exam event (America/Vancouver) |
| `CurrentStress` | Low / Med / High | Evidence, from a 1–10 self-report (1–3 / 4–7 / 8–10) |
| `Action` (decision) | Intense5h / Targeted2h / Light1h / Rest | Set to each value in turn |
| `ExamSuccess` | Fail / Pass / Excel | Query; parents `M_A`, `M_B`, `M_C`, `Action`, `DaysLeft` |
| `EndStress` | Low / Med / High | Query; parents `CurrentStress`, `Action`, `DaysLeft` |

Current stress (evidence) and end stress (predicted, scored by the utility) are
separate variables (gap 2). Mastery is latent, never observed directly: if it
were observed, difficulty would be d-separated from the outcome and changing
the difficulty would change nothing (gap 3).

## CPTs

Every table below is generated from the code by `python -m planner.report`, so
the README always matches the model that actually runs.

### Hand-written tables

**P(M_i | D_i).** Harder material is less likely to be mastered without
targeted work.

<!-- GEN:MASTERY:START -->
| D_i | P(M_i=Low) | P(M_i=High) |
|---|---|---|
| Easy | 0.15 | 0.85 |
| Medium | 0.40 | 0.60 |
| Hard | 0.70 | 0.30 |
<!-- GEN:MASTERY:END -->

**Priors on `D_i`, `DaysLeft`, `CurrentStress`, `Action`:** uniform. These
nodes are always observed (or set), so their priors never affect a result.

**Quiz soft evidence** (likelihoods on `M_i`). This is how struggling and
advanced students are expressed. Because it is soft evidence and not an
observation of `M_i`, difficulty still shifts the posterior.

<!-- GEN:QUIZ:START -->
| quiz score | L(Low) | L(High) |
|---|---|---|
| ≥ 80% | 0.2 | 0.9 |
| 50–80% | 0.5 | 0.5 |
| < 50% | 0.8 | 0.2 |
| no quiz | 1.0 | 1.0 |
<!-- GEN:QUIZ:END -->

pgmpy requires each virtual-evidence CPD to sum to 1, so each likelihood pair
is normalised before being passed to `query(..., virtual_evidence=[...])`. Only
the ratio L(High)/L(Low) affects the posterior, so this changes nothing. If an
installed pgmpy lacks `virtual_evidence`, `decide.py` falls back to multiplying
the likelihood into the `M_i` factor and renormalising.

### Generated tables

**ExamSuccess** (96 columns). Base preparedness is the exam-weighted share of
mastered concepts, plus today's action effect scaled by days left, plus future
study opportunity:

```
prep = Σ_i w_i·[M_i = High] + β(a)·r(days) + γ(days)

P(E ≥ Pass)  = σ(k·(prep − 0.50))
P(E = Excel) = σ(k·(prep − 0.85))          k = 8
```

| Term | Values | Rationale |
|---|---|---|
| `w_i` | 1/3 each (per-exam in `exams.yaml`) | exam weight of each concept; must sum to 1 |
| `β(a)` | Intense 0.35, Targeted 0.25 (0.05 if no concept is Low), Light 0.10, Rest 0 | a 5h session is worth about a third of the syllabus; focused work only helps if there is a gap to close |
| `r(days)` | 1–2: 1.0, 3–7: 0.5, 8+: 0.2 | today's session matters most near the exam (gap 5) |
| `γ(days)` | 1–2: 0, 3–7: 0.15, 8+: 0.30 | study opportunity that still remains after today |
| `k` | 8 | slope of the ordered logistic; a 0.25 change in prep moves P(≥Pass) from 0.5 to 0.88 |

<details><summary>Full ExamSuccess table (96 rows)</summary>

<!-- GEN:EXAM_SUCCESS:START -->
| M_A | M_B | M_C | Action | DaysLeft | prep | P(Fail) | P(Pass) | P(Excel) |
|---|---|---|---|---|---|---|---|---|
| Low | Low | Low | Intense5h | 1-2 | 0.350 | 0.769 | 0.213 | 0.018 |
| Low | Low | Low | Intense5h | 3-7 | 0.325 | 0.802 | 0.183 | 0.015 |
| Low | Low | Low | Intense5h | 8+ | 0.370 | 0.739 | 0.240 | 0.021 |
| Low | Low | Low | Targeted2h | 1-2 | 0.250 | 0.881 | 0.111 | 0.008 |
| Low | Low | Low | Targeted2h | 3-7 | 0.275 | 0.858 | 0.132 | 0.010 |
| Low | Low | Low | Targeted2h | 8+ | 0.350 | 0.769 | 0.213 | 0.018 |
| Low | Low | Low | Light1h | 1-2 | 0.100 | 0.961 | 0.037 | 0.002 |
| Low | Low | Low | Light1h | 3-7 | 0.200 | 0.917 | 0.078 | 0.005 |
| Low | Low | Low | Light1h | 8+ | 0.320 | 0.808 | 0.177 | 0.014 |
| Low | Low | Low | Rest | 1-2 | 0.000 | 0.982 | 0.017 | 0.001 |
| Low | Low | Low | Rest | 3-7 | 0.150 | 0.943 | 0.054 | 0.004 |
| Low | Low | Low | Rest | 8+ | 0.300 | 0.832 | 0.156 | 0.012 |
| Low | Low | High | Intense5h | 1-2 | 0.683 | 0.187 | 0.604 | 0.209 |
| Low | Low | High | Intense5h | 3-7 | 0.658 | 0.220 | 0.603 | 0.178 |
| Low | Low | High | Intense5h | 8+ | 0.703 | 0.164 | 0.599 | 0.236 |
| Low | Low | High | Targeted2h | 1-2 | 0.583 | 0.339 | 0.555 | 0.106 |
| Low | Low | High | Targeted2h | 3-7 | 0.608 | 0.296 | 0.578 | 0.126 |
| Low | Low | High | Targeted2h | 8+ | 0.683 | 0.187 | 0.604 | 0.209 |
| Low | Low | High | Light1h | 1-2 | 0.433 | 0.630 | 0.335 | 0.034 |
| Low | Low | High | Light1h | 3-7 | 0.533 | 0.434 | 0.493 | 0.074 |
| Low | Low | High | Light1h | 8+ | 0.653 | 0.227 | 0.601 | 0.172 |
| Low | Low | High | Rest | 1-2 | 0.333 | 0.791 | 0.193 | 0.016 |
| Low | Low | High | Rest | 3-7 | 0.483 | 0.533 | 0.416 | 0.051 |
| Low | Low | High | Rest | 8+ | 0.633 | 0.256 | 0.594 | 0.150 |
| Low | High | Low | Intense5h | 1-2 | 0.683 | 0.187 | 0.604 | 0.209 |
| Low | High | Low | Intense5h | 3-7 | 0.658 | 0.220 | 0.603 | 0.178 |
| Low | High | Low | Intense5h | 8+ | 0.703 | 0.164 | 0.599 | 0.236 |
| Low | High | Low | Targeted2h | 1-2 | 0.583 | 0.339 | 0.555 | 0.106 |
| Low | High | Low | Targeted2h | 3-7 | 0.608 | 0.296 | 0.578 | 0.126 |
| Low | High | Low | Targeted2h | 8+ | 0.683 | 0.187 | 0.604 | 0.209 |
| Low | High | Low | Light1h | 1-2 | 0.433 | 0.630 | 0.335 | 0.034 |
| Low | High | Low | Light1h | 3-7 | 0.533 | 0.434 | 0.493 | 0.074 |
| Low | High | Low | Light1h | 8+ | 0.653 | 0.227 | 0.601 | 0.172 |
| Low | High | Low | Rest | 1-2 | 0.333 | 0.791 | 0.193 | 0.016 |
| Low | High | Low | Rest | 3-7 | 0.483 | 0.533 | 0.416 | 0.051 |
| Low | High | Low | Rest | 8+ | 0.633 | 0.256 | 0.594 | 0.150 |
| Low | High | High | Intense5h | 1-2 | 1.017 | 0.016 | 0.193 | 0.791 |
| Low | High | High | Intense5h | 3-7 | 0.992 | 0.019 | 0.224 | 0.756 |
| Low | High | High | Intense5h | 8+ | 1.037 | 0.013 | 0.170 | 0.817 |
| Low | High | High | Targeted2h | 1-2 | 0.917 | 0.034 | 0.335 | 0.630 |
| Low | High | High | Targeted2h | 3-7 | 0.942 | 0.028 | 0.296 | 0.676 |
| Low | High | High | Targeted2h | 8+ | 1.017 | 0.016 | 0.193 | 0.791 |
| Low | High | High | Light1h | 1-2 | 0.767 | 0.106 | 0.555 | 0.339 |
| Low | High | High | Light1h | 3-7 | 0.867 | 0.051 | 0.416 | 0.533 |
| Low | High | High | Light1h | 8+ | 0.987 | 0.020 | 0.231 | 0.749 |
| Low | High | High | Rest | 1-2 | 0.667 | 0.209 | 0.604 | 0.187 |
| Low | High | High | Rest | 3-7 | 0.817 | 0.074 | 0.493 | 0.434 |
| Low | High | High | Rest | 8+ | 0.967 | 0.023 | 0.259 | 0.718 |
| High | Low | Low | Intense5h | 1-2 | 0.683 | 0.187 | 0.604 | 0.209 |
| High | Low | Low | Intense5h | 3-7 | 0.658 | 0.220 | 0.603 | 0.178 |
| High | Low | Low | Intense5h | 8+ | 0.703 | 0.164 | 0.599 | 0.236 |
| High | Low | Low | Targeted2h | 1-2 | 0.583 | 0.339 | 0.555 | 0.106 |
| High | Low | Low | Targeted2h | 3-7 | 0.608 | 0.296 | 0.578 | 0.126 |
| High | Low | Low | Targeted2h | 8+ | 0.683 | 0.187 | 0.604 | 0.209 |
| High | Low | Low | Light1h | 1-2 | 0.433 | 0.630 | 0.335 | 0.034 |
| High | Low | Low | Light1h | 3-7 | 0.533 | 0.434 | 0.493 | 0.074 |
| High | Low | Low | Light1h | 8+ | 0.653 | 0.227 | 0.601 | 0.172 |
| High | Low | Low | Rest | 1-2 | 0.333 | 0.791 | 0.193 | 0.016 |
| High | Low | Low | Rest | 3-7 | 0.483 | 0.533 | 0.416 | 0.051 |
| High | Low | Low | Rest | 8+ | 0.633 | 0.256 | 0.594 | 0.150 |
| High | Low | High | Intense5h | 1-2 | 1.017 | 0.016 | 0.193 | 0.791 |
| High | Low | High | Intense5h | 3-7 | 0.992 | 0.019 | 0.224 | 0.756 |
| High | Low | High | Intense5h | 8+ | 1.037 | 0.013 | 0.170 | 0.817 |
| High | Low | High | Targeted2h | 1-2 | 0.917 | 0.034 | 0.335 | 0.630 |
| High | Low | High | Targeted2h | 3-7 | 0.942 | 0.028 | 0.296 | 0.676 |
| High | Low | High | Targeted2h | 8+ | 1.017 | 0.016 | 0.193 | 0.791 |
| High | Low | High | Light1h | 1-2 | 0.767 | 0.106 | 0.555 | 0.339 |
| High | Low | High | Light1h | 3-7 | 0.867 | 0.051 | 0.416 | 0.533 |
| High | Low | High | Light1h | 8+ | 0.987 | 0.020 | 0.231 | 0.749 |
| High | Low | High | Rest | 1-2 | 0.667 | 0.209 | 0.604 | 0.187 |
| High | Low | High | Rest | 3-7 | 0.817 | 0.074 | 0.493 | 0.434 |
| High | Low | High | Rest | 8+ | 0.967 | 0.023 | 0.259 | 0.718 |
| High | High | Low | Intense5h | 1-2 | 1.017 | 0.016 | 0.193 | 0.791 |
| High | High | Low | Intense5h | 3-7 | 0.992 | 0.019 | 0.224 | 0.756 |
| High | High | Low | Intense5h | 8+ | 1.037 | 0.013 | 0.170 | 0.817 |
| High | High | Low | Targeted2h | 1-2 | 0.917 | 0.034 | 0.335 | 0.630 |
| High | High | Low | Targeted2h | 3-7 | 0.942 | 0.028 | 0.296 | 0.676 |
| High | High | Low | Targeted2h | 8+ | 1.017 | 0.016 | 0.193 | 0.791 |
| High | High | Low | Light1h | 1-2 | 0.767 | 0.106 | 0.555 | 0.339 |
| High | High | Low | Light1h | 3-7 | 0.867 | 0.051 | 0.416 | 0.533 |
| High | High | Low | Light1h | 8+ | 0.987 | 0.020 | 0.231 | 0.749 |
| High | High | Low | Rest | 1-2 | 0.667 | 0.209 | 0.604 | 0.187 |
| High | High | Low | Rest | 3-7 | 0.817 | 0.074 | 0.493 | 0.434 |
| High | High | Low | Rest | 8+ | 0.967 | 0.023 | 0.259 | 0.718 |
| High | High | High | Intense5h | 1-2 | 1.350 | 0.001 | 0.017 | 0.982 |
| High | High | High | Intense5h | 3-7 | 1.325 | 0.001 | 0.021 | 0.978 |
| High | High | High | Intense5h | 8+ | 1.370 | 0.001 | 0.014 | 0.985 |
| High | High | High | Targeted2h | 1-2 | 1.050 | 0.012 | 0.156 | 0.832 |
| High | High | High | Targeted2h | 3-7 | 1.175 | 0.004 | 0.065 | 0.931 |
| High | High | High | Targeted2h | 8+ | 1.310 | 0.002 | 0.023 | 0.975 |
| High | High | High | Light1h | 1-2 | 1.100 | 0.008 | 0.111 | 0.881 |
| High | High | High | Light1h | 3-7 | 1.200 | 0.004 | 0.054 | 0.943 |
| High | High | High | Light1h | 8+ | 1.320 | 0.001 | 0.021 | 0.977 |
| High | High | High | Rest | 1-2 | 1.000 | 0.018 | 0.213 | 0.769 |
| High | High | High | Rest | 3-7 | 1.150 | 0.005 | 0.078 | 0.917 |
| High | High | High | Rest | 8+ | 1.300 | 0.002 | 0.025 | 0.973 |
<!-- GEN:EXAM_SUCCESS:END -->

</details>

**EndStress** (36 columns). A stress score is mapped to Low/Med/High with an
ordered logistic around two thresholds:

```
score = base(CurrentStress) + δ(a, days) + pressure(days)

P(S ≥ Med)  = σ(k_s·(score − t_med))
P(S = High) = σ(k_s·(score − t_high))      k_s = 1.0, t_med = 1.0, t_high = 2.0
```

| Term | Values | Rationale |
|---|---|---|
| `base` | Low 0, Med 1, High 2 | today's self-reported stress |
| `δ(a)` | Intense +1.25, Targeted +0.3, Light −0.3, Rest −0.5 | long sessions add load; a short review gives a sense of control and lowers anxiety slightly; rest lowers it most |
| `δ(Rest, 1–2 days)` | −0.3 | resting right before an exam calms few people |
| `pressure` | 1–2: +1, 3–7: +0.5, 8+: 0 | stress rises as the exam approaches regardless of action |

The EndStress values above are **tuned**; see
[Parameter tuning](#parameter-tuning) for the plan's original values and why
they were changed.

<details><summary>Full EndStress table (36 rows)</summary>

<!-- GEN:END_STRESS:START -->
| CurrentStress | Action | DaysLeft | score | P(Low) | P(Med) | P(High) |
|---|---|---|---|---|---|---|
| Low | Intense5h | 1-2 | 2.250 | 0.223 | 0.215 | 0.562 |
| Low | Intense5h | 3-7 | 1.750 | 0.321 | 0.241 | 0.438 |
| Low | Intense5h | 8+ | 1.250 | 0.438 | 0.241 | 0.321 |
| Low | Targeted2h | 1-2 | 1.300 | 0.426 | 0.243 | 0.332 |
| Low | Targeted2h | 3-7 | 0.800 | 0.550 | 0.219 | 0.231 |
| Low | Targeted2h | 8+ | 0.300 | 0.668 | 0.177 | 0.154 |
| Low | Light1h | 1-2 | 0.700 | 0.574 | 0.211 | 0.214 |
| Low | Light1h | 3-7 | 0.200 | 0.690 | 0.168 | 0.142 |
| Low | Light1h | 8+ | -0.300 | 0.786 | 0.123 | 0.091 |
| Low | Rest | 1-2 | 0.700 | 0.574 | 0.211 | 0.214 |
| Low | Rest | 3-7 | 0.000 | 0.731 | 0.150 | 0.119 |
| Low | Rest | 8+ | -0.500 | 0.818 | 0.107 | 0.076 |
| Med | Intense5h | 1-2 | 3.250 | 0.095 | 0.127 | 0.777 |
| Med | Intense5h | 3-7 | 2.750 | 0.148 | 0.173 | 0.679 |
| Med | Intense5h | 8+ | 2.250 | 0.223 | 0.215 | 0.562 |
| Med | Targeted2h | 1-2 | 2.300 | 0.214 | 0.211 | 0.574 |
| Med | Targeted2h | 3-7 | 1.800 | 0.310 | 0.240 | 0.450 |
| Med | Targeted2h | 8+ | 1.300 | 0.426 | 0.243 | 0.332 |
| Med | Light1h | 1-2 | 1.700 | 0.332 | 0.243 | 0.426 |
| Med | Light1h | 3-7 | 1.200 | 0.450 | 0.240 | 0.310 |
| Med | Light1h | 8+ | 0.700 | 0.574 | 0.211 | 0.214 |
| Med | Rest | 1-2 | 1.700 | 0.332 | 0.243 | 0.426 |
| Med | Rest | 3-7 | 1.000 | 0.500 | 0.231 | 0.269 |
| Med | Rest | 8+ | 0.500 | 0.622 | 0.195 | 0.182 |
| High | Intense5h | 1-2 | 4.250 | 0.037 | 0.058 | 0.905 |
| High | Intense5h | 3-7 | 3.750 | 0.060 | 0.088 | 0.852 |
| High | Intense5h | 8+ | 3.250 | 0.095 | 0.127 | 0.777 |
| High | Targeted2h | 1-2 | 3.300 | 0.091 | 0.123 | 0.786 |
| High | Targeted2h | 3-7 | 2.800 | 0.142 | 0.168 | 0.690 |
| High | Targeted2h | 8+ | 2.300 | 0.214 | 0.211 | 0.574 |
| High | Light1h | 1-2 | 2.700 | 0.154 | 0.177 | 0.668 |
| High | Light1h | 3-7 | 2.200 | 0.231 | 0.219 | 0.550 |
| High | Light1h | 8+ | 1.700 | 0.332 | 0.243 | 0.426 |
| High | Rest | 1-2 | 2.700 | 0.154 | 0.177 | 0.668 |
| High | Rest | 3-7 | 2.000 | 0.269 | 0.231 | 0.500 |
| High | Rest | 8+ | 1.500 | 0.378 | 0.245 | 0.378 |
<!-- GEN:END_STRESS:END -->

</details>

## Inference

For each action `a`:

```
P(ExamSuccess, EndStress | D_A, D_B, D_C, DaysLeft, CurrentStress, quiz virtual evidence, Action = a)
```

computed exactly with `pgmpy.inference.VariableElimination` (`decide.py`).

A secondary query, `P(M_i = High | evidence)`, is used only for explanation: it
names the weakest concept in the Targeted event title.

`planner/enumerate_exact.py` re-derives every result by brute-force
enumeration without pgmpy; the test suite checks the two agree to 1e-9.

## Utility and decision

```
U(E, S) = u(E) − λ·c(S)
EU(a)   = Σ_{E,S} P(E, S | e, a)·U(E, S)
a*      = argmax_{a feasible today} EU(a)
```

| | Fail | Pass | Excel |
|---|---|---|---|
| `u(E)` | 0 | 70 | 100 |

| | Low | Med | High |
|---|---|---|---|
| `c(S)` | 0 | 20 | 50 |

`λ` is the user's stress aversion (default 1.0, set in `exams.yaml` or with
`--lambda`). An action is feasible if it fits in today's free time (from
free/busy, 08:00–22:00). The EU of **every** action is printed and stored in the
event description, not just the winner's, so you can see the trade-off the
system made.

## Actions and calendar output

| Action | Needs | Event written to "Study Planner" |
|---|---|---|
| `Intense5h` | one 5h gap, or two 2.5h gaps when splitting is allowed | "Intense review: all concepts (mandatory)" |
| `Targeted2h` | one 2h gap | "Focus: Concept B (P(mastery) = 0.34)" |
| `Light1h` | one 1h gap | "Light review" |
| `Rest` | — | all-day "Rest day" (marked free) |

Calendar safety (gaps 7, 8, 12):

* All writes go to a **secondary calendar named "Study Planner"**, created on
  first use. The main calendar is only read (exam events and free/busy).
* Every event carries `extendedProperties.private = {planner: "bayes", run_id,
  action}`. A re-run first deletes **only today's tagged events** on the planner
  calendar, so running twice gives the same result. `MockCalendar` refuses to
  delete untagged events outright.
* `CalendarBackend` is one interface with three implementations:
  `GoogleCalendar`, `MockCalendar` (tests, simulation, grading) and
  `DryRunCalendar` (wraps either one; reads are real, writes are printed).
* Exams are found by searching the main calendar for "Exam"; `exams.yaml` is the
  fallback. With several exams, the nearest one is planned for (gap 10).

## Scenarios

The plan treats these as targets to verify, not guaranteed outputs. Results
with the tuned defaults (`python -m planner.main --scenario NAME` for any row):

<!-- GEN:SCENARIOS:START -->
| scenario | difficulties | quiz | days | stress | expected | chosen | EU[Intense5h] | EU[Targeted2h] | EU[Light1h] | EU[Rest] | match |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Struggling, crunch | Hard/Hard/Hard | 40/40/40 | 1-2 | Med | Intense5h | Intense5h | -11.68 | -12.63 | -15.75 | -19.98 | ✓ |
| Advanced, relaxed | Easy/Easy/Easy | 90/90/90 | 8+ | High | Rest | Rest | 57.30 | 65.37 | 72.07 | 74.17 | ✓ |
| One weak spot | Easy/Easy/Hard | 90/90/40 | 3-7 | Low | Targeted2h | Targeted2h | 63.18 | 70.75 | 70.63 | 67.67 | ✓ |
| Average, stressed | Medium/Medium/Medium | 65/65/65 | 3-7 | High | Light1h | Light1h | 34.72 | 37.30 | 37.37 | 35.10 | ✓ |
| Same student, Easy x3 | Easy/Easy/Easy | 65/65/65 | 3-7 | Med | (differs) | Light1h | 56.72 | 64.42 | 69.13 | 68.87 | — |
| Same student, Hard x3 | Hard/Hard/Hard | 65/65/65 | 3-7 | Med | (differs) | Targeted2h | 13.86 | 18.93 | 18.44 | 15.76 | — |
<!-- GEN:SCENARIOS:END -->

**Key demo:** the last two rows are the same student (same quizzes, days left
and stress) with only the concept difficulties changed. Easy ×3 gets
`Light1h`; Hard ×3 gets `Targeted2h`. Difficulty acts through the latent
mastery prior, which the quiz evidence updates but does not override.

Some margins are thin. In "One weak spot", Targeted beats Light by 0.12 EU;
in "Average, stressed", Light beats Targeted by 0.07 EU. The runner-up in both
is the neighbouring action, so a small parameter change moves the choice one
step along Rest → Light → Targeted → Intense rather than to something
unreasonable. See [Sensitivity analysis](#sensitivity-analysis).

## Dynamic re-planning

`simulate.py` runs one loop per simulated day until the exam (gap 9):

1. Decide on an action using that day's free time.
2. Write it to the mock calendar (replacing that day's tagged events).
3. Update quiz evidence: Intense +15 points on every concept, Targeted +25 on
   the weakest, Light +5 on every concept, Rest 0.
4. Decrement `DaysLeft`, and draw tomorrow's `CurrentStress` from today's
   predicted `P(EndStress | chosen action)` with a seeded RNG
   (`stress_mode="argmax"` is also available).

```bash
python -m planner.main --simulate 14 --plot figures/timelines.png
```

Over 14 days (seed 0) the struggling student moves from Light sessions to
Targeted sessions and ends on an Intense day; the advanced student rests for most
of the period and does light reviews in the last days. The plots are in
`demo.ipynb`.

## Parameter tuning

With the plan's original EndStress values (δ: Intense +1.5, Targeted +0.7,
Light +0.2, Rest −1.0; `k_s = 3`; thresholds 0.5 / 1.5), only 2 of the 4
scenario targets were met: Rest won "One weak spot" and "Average, stressed",
because the stress penalty of any study outweighed its success gain.

A grid search over the EndStress parameters alone (k_s, thresholds, δ) never
in the searched grid produced `Light1h` for "Average, stressed": with δ(Light) > 0, Rest always
dominates Light for a stressed student, since Light's success gain is only
0.10 × 0.5 = 0.05 prep. Every parameter set in the grid that met all four targets had
**δ(Light) < 0**, meaning a short review slightly lowers stress.

The chosen values were the closest to the plan (smallest total change) among
those that met all four targets. Nothing on the ExamSuccess side or in the
utility was changed.

| Parameter | Plan | Tuned | Why the tuned value is plausible |
|---|---|---|---|
| `δ(Intense5h)` | +1.5 | +1.25 | still the most stressful action by a wide margin |
| `δ(Targeted2h)` | +0.7 | +0.3 | 2 hours on a known weak spot is bounded effort |
| `δ(Light1h)` | +0.2 | −0.3 | a short review gives a sense of control; less relief than rest |
| `δ(Rest)` | −1.0 | −0.5 | one rest day relieves about half a stress level |
| `k_s` | 3 | 1.0 | self-reported stress is noisy; a softer mapping |
| `t_med`, `t_high` | 0.5, 1.5 | 1.0, 2.0 | a student must take on a full extra unit of load before moving up a level |

`Params.plan_defaults()` rebuilds the untuned model for comparison.

## Sensitivity analysis

**Chosen action over DaysLeft × share of Hard concepts** (other concepts
Medium, quiz 65%, current stress Med). Closer exams and harder material both
push toward more intense study:

<!-- GEN:HEATMAP:START -->
| difficulty mix | 1-2 | 3-7 | 8+ |
|---|---|---|---|
| 0/3 Hard | Targeted2h | Light1h | Rest |
| 1/3 Hard | Intense5h | Targeted2h | Rest |
| 2/3 Hard | Intense5h | Targeted2h | Light1h |
| 3/3 Hard | Intense5h | Targeted2h | Light1h |
<!-- GEN:HEATMAP:END -->

**λ sweep** for "Average, stressed": the choice moves from success-maximising
(Intense) to stress-avoiding (Rest) as stress aversion grows.

<!-- GEN:LAMBDA:START -->
| lambda | chosen | Intense5h | Targeted2h | Light1h | Rest |
|---|---|---|---|---|---|
| 0.00 | Intense5h | 79.08 | 75.16 | 69.23 | 64.72 |
| 0.25 | Intense5h | 67.99 | 65.70 | 61.26 | 57.32 |
| 0.50 | Intense5h | 56.90 | 56.23 | 53.30 | 49.91 |
| 0.75 | Targeted2h | 45.81 | 46.76 | 45.33 | 42.51 |
| 1.00 | Light1h | 34.72 | 37.30 | 37.37 | 35.10 |
| 1.25 | Light1h | 23.63 | 27.83 | 29.40 | 27.70 |
| 1.50 | Light1h | 12.54 | 18.37 | 21.43 | 20.29 |
| 1.75 | Light1h | 1.45 | 8.90 | 13.47 | 12.89 |
| 2.00 | Light1h | -9.64 | -0.56 | 5.50 | 5.48 |
| 2.25 | Rest | -20.73 | -10.03 | -2.47 | -1.92 |
| 2.50 | Rest | -31.82 | -19.49 | -10.43 | -9.33 |
| 2.75 | Rest | -42.90 | -28.96 | -18.40 | -16.73 |
| 3.00 | Rest | -53.99 | -38.43 | -26.37 | -24.14 |
<!-- GEN:LAMBDA:END -->

**Robustness.** Each scalar parameter (k, k_s, thresholds, β, δ) was scaled
by 0.8 and by 1.2, one at a time, and the scenario re-run:

<!-- GEN:ROBUSTNESS:START -->
| scenario | share of ±20% perturbations that keep the target |
|---|---|
| Struggling, crunch | 86% |
| Advanced, relaxed | 100% |
| One weak spot | 68% |
| Average, stressed | 64% |

<details><summary>Per-parameter detail</summary>

| parameter | factor | Struggling, crunch | Advanced, relaxed | One weak spot | Average, stressed |
|---|---|---|---|---|---|
| k | 0.8 | ✓ | ✓ | ✗ | ✓ |
| k | 1.2 | ✓ | ✓ | ✓ | ✗ |
| k_s | 0.8 | ✓ | ✓ | ✓ | ✗ |
| k_s | 1.2 | ✓ | ✓ | ✗ | ✓ |
| med_threshold | 0.8 | ✓ | ✓ | ✓ | ✗ |
| med_threshold | 1.2 | ✓ | ✓ | ✓ | ✓ |
| high_threshold | 0.8 | ✓ | ✓ | ✗ | ✗ |
| high_threshold | 1.2 | ✓ | ✓ | ✓ | ✓ |
| beta[Intense5h] | 0.8 | ✗ | ✓ | ✓ | ✓ |
| beta[Intense5h] | 1.2 | ✓ | ✓ | ✓ | ✓ |
| beta[Targeted2h] | 0.8 | ✓ | ✓ | ✗ | ✓ |
| beta[Targeted2h] | 1.2 | ✗ | ✓ | ✓ | ✗ |
| beta[Light1h] | 0.8 | ✓ | ✓ | ✓ | ✗ |
| beta[Light1h] | 1.2 | ✓ | ✓ | ✗ | ✓ |
| delta[Intense5h] | 0.8 | ✓ | ✓ | ✓ | ✓ |
| delta[Intense5h] | 1.2 | ✗ | ✓ | ✓ | ✓ |
| delta[Targeted2h] | 0.8 | ✓ | ✓ | ✓ | ✗ |
| delta[Targeted2h] | 1.2 | ✓ | ✓ | ✗ | ✓ |
| delta[Light1h] | 0.8 | ✓ | ✓ | ✓ | ✗ |
| delta[Light1h] | 1.2 | ✓ | ✓ | ✗ | ✓ |
| delta[Rest] | 0.8 | ✓ | ✓ | ✓ | ✓ |
| delta[Rest] | 1.2 | ✓ | ✓ | ✓ | ✓ |

</details>
<!-- GEN:ROBUSTNESS:END -->

The two extreme scenarios (crunch → Intense, advanced → Rest) are stable. The
two middle scenarios sit near decision boundaries, so a ±20% change in one
parameter often moves them to the neighbouring action. This is the honest
result: their targets are met, but not with a large margin.

## Limitations

* **Myopic decision.** The planner optimises one day at a time; it does not
  solve the full sequential problem (that would be an MDP/POMDP over days). The
  `γ(days)` term is a crude stand-in for "there is still time later".
* **Handcrafted parameters.** Every number is a documented guess, not learned
  from data. The robustness table shows which conclusions depend on them.
* **Independent concepts.** Mastery of each concept depends only on its own
  difficulty; real concepts build on each other.
* **Saturating stress cost.** Because `c(S)` caps at High, a student already
  likely to end the day at High stress pays little extra for Intense study.
  This is why, near the exam, a Med/High-stress struggling student is sent to
  Intense while a Low-stress one is sent to Targeted.
* **Coarse bins.** Days left, stress and quiz scores are discretised into
  three bins each, so small changes inside a bin have no effect.
* **One exam at a time.** With several exams, only the nearest is planned for.

## Repository layout

```
planner/
  cpt_formulas.py     # state spaces, Params, generated CPT formulas
  model.py            # network structure + CPTs (pgmpy)
  decide.py           # inference + expected utility
  enumerate_exact.py  # brute-force oracle used by tests and sweeps
  calendar_api.py     # CalendarBackend: Google, Mock, DryRun; free/busy; writing
  simulate.py         # scenarios + multi-day loop + timeline plot
  sensitivity.py      # heatmap, λ sweep, robustness
  report.py           # regenerates the tables in this README
  main.py             # CLI: --scenario, --simulate, --live, --dry-run
tests/                # pytest suite
exams.example.yaml    # template for exams.yaml (live runs)
demo.ipynb            # EU tables, heatmap, λ sweep, timelines
figures/              # generated plots (git-ignored)
```
