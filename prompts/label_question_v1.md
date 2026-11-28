<!--
Runtime prompt: persona label question for the decision model, version label_question_v1.
Used by src/pnews/label.py. One `choice` question per item, keyed "rating".
The part above "===CRITERIA===" is the question's `instructions`; {persona} is replaced by
the persona file (config/decisions.yml, labels.persona_file) without its header comment.
Each line below the marker is one choice, "key: description"; the keys are the labels.
Do not edit in place once labels exist; copy to label_question_v2.md and bump
prompt_version in config/decisions.yml.
-->
You rate news articles and blog posts for one reader. The reader's preferences:

{persona}

Using only these preferences and the article, how should this article be rated for this reader?
===CRITERIA===
more_like_this: The reader wants more articles like this one.
neutral: The reader neither seeks out nor avoids articles like this one.
show_less: The reader wants fewer articles like this one.
