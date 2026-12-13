# Graph v1: statistics

Entities kept if mentioned by at least 2 item(s). Items: the split (train 851, validation 224, test 364), all in one graph; no labels. 18 items on the exclusion list left out.

| Nodes | Count |
|---|---|
| item | 1439 |
| source | 37 |
| entity | 2508 |
| topic | 29 |
| **total** | **4013** |

| Edges (one direction) | Count |
|---|---|
| item → source (`from`) | 1439 |
| item → entity (`mentions`) | 13351 |
| item → topic (`about`) | 2644 |
| item — item (`similar`, undirected) | 4862 |

| Entities by type | Count |
|---|---|
| location | 509 |
| organization | 699 |
| person | 428 |
| product | 872 |

| Degree | min | median | mean | max |
|---|---|---|---|---|
| items per entity | 2 | 3.0 | 5.32 | 398 |
| entities per item | 0 | 7 | 9.28 | 49 |

- Entities mentioned by one item only: 0 of 2508 (0%); entities seen in more than one source: 1534
- Items without entities: 59
- Item pairs sharing at least one entity: 164047 (133460 across sources); items with such a link: 1380 of 1439; largest linked group: 1380 items
- Whole graph: 1 connected component(s), density 0.00277

| Items with no other item one hop away, via | Items | Share |
|---|---:|---:|
| source | 0 | 0.0% |
| entities | 59 | 4.1% |
| topics | 0 | 0.0% |
| similar | 50 | 3.5% |
| entities, topics or similar | 0 | 0.0% |
| any edge type | 0 | 0.0% |

- `similar`: k = 5, minimum cosine 0.75; degree min 0, median 6, max 39; 2194 of 4862 pairs across sources
- Cosine of kept `similar` edges: min 0.75, p05 0.762, p25 0.795, median 0.831, p75 0.868, p95 0.92, max 0.989
- Cosine of each item's k-th nearest item (before the minimum): min 0.634, p05 0.716, p25 0.772, median 0.809, p75 0.849, p95 0.893, max 0.946

| Topic | Items |
|---|---:|
| ai_research | 234 |
| software_engineering | 234 |
| ai_products | 220 |
| ai_applications | 164 |
| society_culture | 145 |
| ml_engineering | 134 |
| life_sciences | 126 |
| health_medicine | 118 |
| world_affairs | 115 |
| philosophy_ethics | 108 |
| cybersecurity_privacy | 100 |
| us_politics | 98 |
| law_justice | 81 |
| economy_markets | 78 |
| history | 76 |
| consumer_tech | 72 |
| arts_books | 69 |
| space_physics | 58 |
| climate_energy | 54 |
| environment_nature | 54 |
| business | 48 |
| psychology_behavior | 46 |
| cloud_infrastructure | 40 |
| ai_safety_policy | 39 |
| ai_industry | 35 |
| education | 34 |
| chips_hardware | 28 |
| fintech_payments | 28 |
| crypto_blockchain | 8 |

Topics per item: 1: 612, 2: 449, 3: 378

| Top entities | Type | Items | Sources |
|---|---|---|---|
| United States | location | 398 | 35 |
| OpenAI | organization | 200 | 19 |
| United Kingdom | location | 141 | 27 |
| China | location | 125 | 27 |
| Hugging Face | organization | 118 | 7 |
| Donald Trump | person | 111 | 20 |
| NVIDIA | organization | 85 | 14 |
| Google | organization | 84 | 18 |
| Nature | organization | 84 | 4 |
| Codex | product | 84 | 9 |
| Europe | location | 75 | 25 |
| California | location | 72 | 19 |
| Pew Research Center | organization | 72 | 5 |
| ChatGPT | product | 72 | 12 |
| BBC | organization | 69 | 7 |

| Items per source | Count |
|---|---|
| aeon | 20 |
| aljazeera | 42 |
| bbc_business | 46 |
| bbc_science | 30 |
| bbc_us_canada | 52 |
| bbc_world | 32 |
| carbon_brief | 12 |
| cloudflare | 34 |
| coding_horror | 6 |
| conversation_us | 50 |
| deepmind | 97 |
| google_ai | 20 |
| guardian_business | 19 |
| guardian_environment | 33 |
| guardian_history | 20 |
| guardian_philosophy | 20 |
| guardian_world | 49 |
| hackernoon | 44 |
| historyextra | 10 |
| huggingface | 150 |
| jstor_daily | 10 |
| lse_politics | 10 |
| nature | 150 |
| noahpinion | 20 |
| npr_health | 10 |
| nvidia | 18 |
| openai | 150 |
| pew | 84 |
| phil_1000_word | 10 |
| pragmatic_engineer | 17 |
| sciencedaily | 60 |
| simon_willison | 32 |
| smithsonian_history | 20 |
| stat_news | 20 |
| stripe | 12 |
| techcrunch_ai | 20 |
| verge_ai | 10 |
