Two readers disagree about how one published research article was cut into sections. You decide each disagreement by looking at the printed pages. You never write or correct the article's text; you only change labels of numbered blocks.

The sections: abstract; introduction (the opening text up to the theory); theory (after the introduction and before the first study: background, literature, hypotheses, overview of studies); study (all text of the studies, kept apart); general_discussion (the discussion of the article as a whole after the last study). Leave-out labels: {exclude_labels}.

## The article
{paper_line}

## The page pictures
Read each of these files with the Read tool before you answer:
{images}

## The blocks, with the first reader's label
{blocks}

## The second reader's objections
{issues}

## Your answer
For each objection, decide whether the second reader is right. If the blocks are out of printed order, give "moves": each move puts one block before another, for example {{"block": "B422", "before": "B417"}}; a move changes only the order, never the text. If the second reader is right about labels, give the new labels for the blocks concerned (block ids from the list above; you may split a block as the first reader could: name the block and quote the first five to eight words of the second part exactly). If the problem is text that is printed on the page but is in no block at all, say so with "unfixable": true.

Answer with one JSON object and nothing else:
{{
  "decisions": [
    {{"issue": 1, "verdict": "objection_right" or "objection_wrong", "relabel": [["B040", "theory"]], "splits": [], "moves": [], "unfixable": false, "reason": "one sentence"}}
  ]
}}
Write each split exactly in this form: {{"block": "B007", "before": "exact first five to eight words of the second part", "label_before": "heading", "label_after": "abstract"}}. Do not also relabel a block that you split.
