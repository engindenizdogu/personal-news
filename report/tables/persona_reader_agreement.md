# Persona–reader agreement (test items)

Test items 364 (8 more on the exclusion list, left out); rated 364; compared 364; ratings outside test 0; rating rows 393 (re-ratings: the last one counts). Time per item: median 4.7 s, 104 items under 3 s.

| | persona: more_like_this | persona: neutral | persona: show_less | reader total |
|---|---:|---:|---:|---:|
| reader: more_like_this | 49 | 43 | 8 | 100 |
| reader: neutral | 46 | 140 | 9 | 195 |
| reader: show_less | 6 | 58 | 5 | 69 |
| persona total | 101 | 241 | 22 | 364 |

| task | accuracy | Cohen's κ |
|---|---:|---:|
| 3 classes | 0.533 | 0.162 |
| binary (more_like_this vs. rest) | 0.717 | 0.292 |

Persona labels as a predictor of the reader's more_like_this: precision 0.485, recall 0.490, F1 0.488 (reader 100, persona 101).

| source | n | reader more_like_this | persona more_like_this | reader show_less | persona show_less |
|---|---:|---:|---:|---:|---:|
| huggingface | 38 | 20 | 24 | 1 | 6 |
| openai | 38 | 18 | 11 | 2 | 4 |
| deepmind | 23 | 16 | 20 | 0 | 0 |
| nature | 38 | 10 | 5 | 5 | 1 |
| conversation_us | 13 | 4 | 3 | 1 | 0 |
| aeon | 5 | 4 | 3 | 0 | 0 |
| sciencedaily | 15 | 3 | 7 | 0 | 0 |
| noahpinion | 5 | 3 | 1 | 2 | 1 |
| phil_1000_word | 3 | 3 | 0 | 0 | 0 |
| cloudflare | 9 | 2 | 2 | 0 | 0 |
| google_ai | 5 | 2 | 3 | 0 | 0 |
| smithsonian_history | 5 | 2 | 3 | 1 | 1 |
| jstor_daily | 3 | 2 | 1 | 1 | 0 |
| hackernoon | 11 | 1 | 0 | 4 | 5 |
| simon_willison | 8 | 1 | 4 | 1 | 0 |
| guardian_business | 5 | 1 | 0 | 1 | 0 |
| nvidia | 5 | 1 | 2 | 1 | 0 |
| pragmatic_engineer | 4 | 1 | 2 | 0 | 0 |
| carbon_brief | 3 | 1 | 0 | 0 | 0 |
| historyextra | 3 | 1 | 0 | 2 | 0 |
| lse_politics | 3 | 1 | 0 | 0 | 0 |
| npr_health | 3 | 1 | 1 | 2 | 0 |
| verge_ai | 3 | 1 | 1 | 0 | 1 |
| coding_horror | 2 | 1 | 0 | 0 | 0 |
| pew | 19 | 0 | 0 | 3 | 0 |
| bbc_us_canada | 13 | 0 | 1 | 9 | 0 |
| bbc_business | 12 | 0 | 0 | 6 | 0 |
| guardian_world | 12 | 0 | 0 | 5 | 1 |
| aljazeera | 11 | 0 | 0 | 5 | 0 |
| bbc_science | 8 | 0 | 0 | 6 | 0 |
| bbc_world | 8 | 0 | 1 | 4 | 1 |
| guardian_environment | 8 | 0 | 0 | 3 | 1 |
| guardian_history | 5 | 0 | 1 | 1 | 0 |
| guardian_philosophy | 5 | 0 | 2 | 1 | 0 |
| stat_news | 5 | 0 | 1 | 2 | 0 |
| techcrunch_ai | 5 | 0 | 0 | 0 | 0 |
| stripe | 3 | 0 | 2 | 0 | 0 |
