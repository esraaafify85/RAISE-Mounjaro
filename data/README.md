# Data dictionary

`mounjaro_survey_deidentified.csv` — one row per participant (N = 154), paired pre- and post-video answers from a single bilingual (English/Arabic) Google Form.

**De-identification:** no names, e-mails or contact details were collected. Submission timestamps were truncated to the date. Free-text comments were screened and contain no identifying information.

| Column (position) | Content | Analysis code |
|---|---|---|
| 1 | Submission date | `date` |
| 2–5 | Age band, sex, heard of Mounjaro, first source | `age`, `sex`, `heard`, `src` |
| 6–14 | Pre-video safety items (doctor, role, social-media trust 1–5, indication, age, side-effect awareness, side effects named, rapid-loss ad, first step) | `pre_*` (domains C1–C8) |
| 15–19 | Video rating (1–5), clarity, points noticed, change of opinion, want more videos | `vidrate`, `clear`, `attn`, `changed`, `more` |
| 20–29 | Post-video safety items and advice item | `post_*`, `advice` |
| 30 | Free-text comment | `comment` |

Safe-response coding of the eight domains (C1–C8) is defined in `src/01_item_tests_ahp_index.py` and Table 4 of the paper. The full questionnaire wording is in `questionnaire.md`.
