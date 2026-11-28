# LLM vs. spaCy entities (en_core_web_sm)

1956 items. A match is the same normalized text (LLM mention or name vs. spaCy span). spaCy labels mapped to our types: ORG→organization, PERSON→person, GPE→location, LOC→location, FAC→location, PRODUCT→product, WORK_OF_ART→product.

| slice | LLM entities | found by spaCy | same type when found | spaCy entities | found by LLM |
|---|---:|---:|---:|---:|---:|
| all | 32932 | 70.1% | 68.4% | 49613 | 49.7% |
| organization | 8428 | 73.5% | 77.7% | 21253 | 43.2% |
| person | 7015 | 85.6% | 92.1% | 15556 | 52.0% |
| product | 11487 | 47.7% | 10.8% | 2520 | 35.4% |
| location | 6002 | 90.2% | 89.7% | 10284 | 63.1% |
| tech | 17305 | 62.1% | 51.3% | 23625 | 50.3% |
| non-tech | 15627 | 79.0% | 83.3% | 25988 | 49.1% |
