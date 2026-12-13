# LLM vs. spaCy entities (en_core_web_sm)

1986 items. A match is the same normalized text (LLM mention or name vs. spaCy span). spaCy labels mapped to our types: ORG→organization, PERSON→person, GPE→location, LOC→location, FAC→location, PRODUCT→product, WORK_OF_ART→product.

| slice | LLM entities | found by spaCy | same type when found | spaCy entities | found by LLM |
|---|---:|---:|---:|---:|---:|
| all | 33416 | 70.3% | 68.6% | 50227 | 49.9% |
| organization | 8555 | 73.6% | 77.9% | 21475 | 43.4% |
| person | 7131 | 85.7% | 92.1% | 15740 | 52.1% |
| product | 11543 | 47.7% | 10.8% | 2530 | 35.3% |
| location | 6187 | 90.2% | 89.6% | 10482 | 63.5% |
| tech | 17321 | 62.1% | 51.2% | 23644 | 50.3% |
| non-tech | 16095 | 79.1% | 83.4% | 26583 | 49.5% |
