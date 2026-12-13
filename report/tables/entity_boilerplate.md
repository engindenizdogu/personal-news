# Boilerplate rule: what each threshold removes (feed's entities, all items)

A line that appears in at least N items of the same source does not count for grounding; an entity mentioned only in such lines is dropped. Review fixes are left out here, so only the rule shows. v1's entities (entities.jsonl) never get the rule.

| measure | off | 2+ items | 3+ items | 5+ items | 10+ items | 20+ items |
|---|---:|---:|---:|---:|---:|---:|
| lines flagged | 0 | 1364 | 490 | 250 | 132 | 79 |
| mentions dropped as boilerplate | 0 | 907 | 668 | 566 | 408 | 365 |
| item-entity links | 44930 | 44023 | 44262 | 44364 | 44522 | 44565 |
| items | 2704 | 2704 | 2704 | 2704 | 2704 | 2704 |
| distinct entities | 24004 | 23902 | 23960 | 23977 | 23995 | 23998 |
| entities in 2plus items | 4152 | 4073 | 4112 | 4127 | 4143 | 4145 |
| items sharing an entity | 2617 | 2593 | 2597 | 2608 | 2612 | 2613 |
| isolated items | 87 | 111 | 107 | 96 | 92 | 91 |

Mentions dropped per source (sources with any):

| source | items | 2+ | 3+ | 5+ | 10+ | 20+ |
|---|---:|---:|---:|---:|---:|---:|
| nature | 225 | 309 | 286 | 273 | 220 | 219 |
| simon_willison | 56 | 156 | 146 | 146 | 146 | 146 |
| pew | 112 | 124 | 67 | 26 | 1 | 0 |
| huggingface | 218 | 34 | 13 | 5 | 0 | 0 |
| bbc_business | 86 | 31 | 16 | 13 | 0 | 0 |
| conversation_us | 100 | 31 | 4 | 0 | 0 | 0 |
| bbc_us_canada | 86 | 28 | 16 | 16 | 0 | 0 |
| lse_politics | 14 | 28 | 28 | 28 | 28 | 0 |
| pragmatic_engineer | 18 | 25 | 25 | 13 | 13 | 0 |
| bbc_science | 54 | 21 | 13 | 13 | 0 | 0 |
| guardian_environment | 61 | 20 | 20 | 20 | 0 | 0 |
| nvidia | 36 | 19 | 9 | 8 | 0 | 0 |
| openai | 640 | 15 | 4 | 1 | 0 | 0 |
| sciencedaily | 130 | 15 | 3 | 0 | 0 | 0 |
| npr_health | 23 | 10 | 9 | 4 | 0 | 0 |
| carbon_brief | 15 | 9 | 0 | 0 | 0 | 0 |
| stat_news | 40 | 9 | 4 | 0 | 0 | 0 |
| guardian_business | 38 | 6 | 0 | 0 | 0 | 0 |
| deepmind | 102 | 5 | 0 | 0 | 0 | 0 |
| historyextra | 18 | 3 | 3 | 0 | 0 | 0 |
| phil_1000_word | 10 | 3 | 0 | 0 | 0 | 0 |
| bbc_world | 58 | 2 | 0 | 0 | 0 | 0 |
| guardian_world | 113 | 2 | 0 | 0 | 0 | 0 |
| smithsonian_history | 22 | 2 | 2 | 0 | 0 | 0 |

Lines that cause drops at 2+ items: 184 (data/audit/boilerplate_lines.csv; `line_items` says from which threshold a line counts).
