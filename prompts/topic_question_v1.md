<!--
Runtime prompt: topic question for the decision model, version topic_question_v1.
Used by src/pnews/topics.py. Everything after this comment is the `instructions` text of
one yes/no (noul) question, sent once per topic in config/topics.yml.
Placeholder: {desc} (the topic's description). The question key is the topic id.
Do not edit in place once outputs exist; copy to topic_question_v2.md and bump
prompt_version in config/decisions.yml.
-->
Is this a main subject of the article: {desc}? Answer yes only if the article is substantially about it, not if it is mentioned in passing.
