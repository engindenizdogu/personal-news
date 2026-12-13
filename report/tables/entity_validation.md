# Entity validation: expert check

Seeded sample (seed 626) of 50 items across sources; 371 extracted entities judged by the author (up to 2 random entities per item, all on the recall items). Prompt: entities_v1.

## Precision (all sampled items)

| slice | entities | real entities (precision) | right type, of real | fully correct |
|---|---:|---:|---:|---:|
| all | 371 | 98.1% | 98.4% | 91.6% |
| organization | 111 | 100.0% | 99.1% | 94.6% |
| person | 86 | 98.8% | 100.0% | 89.5% |
| product | 76 | 92.1% | 94.3% | 81.6% |
| location | 98 | 100.0% | 99.0% | 98.0% |
| tech | 114 | 97.4% | 98.2% | 90.4% |
| non-tech | 257 | 98.4% | 98.4% | 92.2% |

Errors: wrong_name 18, not_entity 7, wrong_type 6
Page boilerplate (author's note): 22 of 371 entities (5.9%), from 7 sources; counted as real entities above. The boilerplate rule removes such mentions from the feed's entities (step 4).

## LLM vs. spaCy on the 20 recall items

Gold set: real entities the LLM found plus the 34 the author listed as missed (342 in total). spaCy model: en_core_web_sm.

| system | entities | precision | recall | right type, of matched |
|---|---:|---:|---:|---:|
| LLM | 311 | 99.0% | 90.1% | 98.7% |
| spaCy | 453 | 57.8% | 76.6% | 73.3% |
