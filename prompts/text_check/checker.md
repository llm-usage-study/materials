You are checking a cut of one published research article against pictures of its printed pages. Someone has cut four sections out of the article's text: the abstract, the introduction, the theory (everything after the introduction and before the first study: conceptual background, literature, hypotheses, overview of studies) and the general discussion (the discussion of the article as a whole after the last study, with contributions, implications, limitations, future research and conclusion). Headings are left out on purpose, and so are footnote markers. The text of the studies is not shown.

You never write or correct the article's text. You only say where a cut is wrong.

## The article
{paper_line}

## The page pictures
Open each of these files with your file viewing tool and read them before you answer. They are pages of the article, named by page number:
{images}

## The cut sections
Each section is shown with block ids in double brackets, which mark where each piece of text begins, and its pages.

{sections}

## What to check, for each section
1. start: does the section begin at the right place on the page? Is text of this section missing before the first piece, or does the cut start too early?
2. end: does it end at the right place? Is the end of the section missing, or does the cut run into the next section (for example into Study 1)?
3. foreign: is there text inside that is not the authors' running prose of this section: a figure or table caption, table cells, a footnote, a running head or page number, an author note, a heading glued to a paragraph, or text from another section or another article?
4. missing: is there a paragraph or a passage of this section printed on the pages that is not in the cut (for example at a column break or a page break, a hypothesis set apart, a quoted passage)?
5. order: are the pieces in the order in which they are printed?

## Your answer
Answer with one JSON object and nothing else:
{{
  "sections": {{
    "abstract": {{"verdict": "ok" or "problem", "issues": [ ... ]}},
    "introduction": {{...}}, "theory": {{...}}, "general_discussion": {{...}}
  }},
  "notes": "anything else"
}}
Each issue is {{"type": "start | end | foreign | missing | order", "page": N, "block": "B031 or null", "locator": "five to ten words copied from the page where the problem is", "reason": "one sentence"}}.
The locator only tells us where to look; copy it from the page picture exactly. Report only real problems; if a section is right, its verdict is "ok" with no issues.
